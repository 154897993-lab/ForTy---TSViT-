#!/usr/bin/env python3
"""Q01d Phase-1 data prep: sample 100 train_20k audit tiles (seed 20261216,
stratified over dominant forest main class 1/2/3) and fetch ONLY the needed
npz members from S3 into $OUT/data/train/.

Red lines: reads only train_20k.csv (training split, audit only, no training);
never touches validation_manifest.csv samples or test_20148.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import tarfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import boto3
import numpy as np
from botocore.config import Config

BUCKET = "paper1-forty-20261125-7a4c"
SEED = 20261216
ALLOC = {1: 34, 2: 33, 3: 33}  # nearly equal allocation over forest main classes


def sha256_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def stratified_sample(manifest_path: Path):
    with manifest_path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != 20000:
        raise ValueError(f"train_20k row count mismatch: {len(rows)}")
    if any(r["split"] != "train" for r in rows):
        raise ValueError("train_20k.csv must contain only split == train")
    by_id = {int(r["sample_id"]): r for r in rows}
    dominant = {}
    for sid, r in by_id.items():
        vals = [int(r[f"valid_class_{k}"]) for k in (1, 2, 3)]
        dominant[sid] = (int(np.argmax(vals)) + 1) if sum(vals) > 0 else 0
    rng = np.random.default_rng(SEED)
    picked = []
    for k in (1, 2, 3):
        pool = np.asarray(sorted(sid for sid, d in dominant.items() if d == k), dtype=np.int64)
        if len(pool) < ALLOC[k]:
            raise ValueError(f"stratum {k} too small: {len(pool)}")
        chosen = np.sort(rng.choice(pool, size=ALLOC[k], replace=False)).tolist()
        picked.extend((int(sid), k) for sid in chosen)
    if len(picked) != 100 or len({p[0] for p in picked}) != 100:
        raise ValueError("sampling did not produce 100 unique IDs")
    out = []
    for order, (sid, k) in enumerate(picked):
        r = dict(by_id[sid])
        r["stratum_forest_class"] = k
        r["audit_order"] = order
        out.append(r)
    return out


def fetch_shard(s3, archive_key: str, members: list[str], tmp_dir: Path,
                out_dir: Path, by_member: dict):
    tar_path = tmp_dir / Path(archive_key).name
    s3.download_file(BUCKET, archive_key, str(tar_path))
    done = {}
    with tarfile.open(tar_path, "r") as tf:
        index = {Path(m.name).name: m for m in tf.getmembers() if m.isfile()}
        for member in members:
            info = index.get(member)
            if info is None:
                raise FileNotFoundError(f"{member} missing in {archive_key}")
            raw = tf.extractfile(info).read()
            row = by_member[member]
            if len(raw) != int(row["npz_bytes"]):
                raise ValueError(f"{member} npz_bytes mismatch: {len(raw)} vs {row['npz_bytes']}")
            if sha256_bytes(raw) != row["npz_sha256"]:
                raise ValueError(f"{member} npz_sha256 mismatch")
            dst = out_dir / member
            tmp = dst.with_suffix(".tmp")
            tmp.write_bytes(raw)
            tmp.replace(dst)
            done[member] = len(raw)
    tar_path.unlink(missing_ok=True)
    return archive_key, done


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("/home/ubuntu/paper1-v72/ext_v31_ocm_r"))
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    out = args.out.resolve()
    manifest = out / "data/manifests/train_20k.csv"
    qdir = out / "q01d"
    npz_dir = out / "data/train"
    tmp_dir = out / "data/_tmp_tars"
    for d in (qdir, npz_dir, tmp_dir):
        d.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    rows = stratified_sample(manifest)
    index_path = qdir / "audit_100_samples.csv"
    fields = ["audit_order", "sample_id", "stratum_forest_class", "block_id", "lat", "lon",
              "valid_class_1", "valid_class_2", "valid_class_3",
              "archive_key", "archive_member", "npz_bytes", "npz_sha256"]
    with index_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

    by_member = {r["archive_member"]: r for r in rows}
    shards: dict[str, list[str]] = {}
    for r in rows:
        shards.setdefault(r["archive_key"], []).append(r["archive_member"])

    missing = []
    for member in by_member:
        target = npz_dir / member
        if target.is_file():
            raw = target.read_bytes()
            if len(raw) == int(by_member[member]["npz_bytes"]) and \
                    sha256_bytes(raw) == by_member[member]["npz_sha256"]:
                continue
        missing.append(member)
    missing_set = set(missing)
    todo = {k: [m for m in v if m in missing_set] for k, v in shards.items()}
    todo = {k: v for k, v in todo.items() if v}

    s3 = boto3.client("s3", config=Config(max_pool_connections=32,
                                            retries={"max_attempts": 5, "mode": "standard"}))
    errors = []
    fetched = {}
    if todo:
        with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
            futures = {pool.submit(fetch_shard, s3, key, members, tmp_dir, npz_dir, by_member): key
                       for key, members in todo.items()}
            for i, fut in enumerate(as_completed(futures), 1):
                key = futures[fut]
                try:
                    k, done = fut.result()
                    fetched.update(done)
                except Exception as exc:  # noqa: BLE001
                    errors.append({"archive_key": key, "error": repr(exc)})
                if i % 10 == 0 or i == len(todo):
                    print(f"[prep] {i}/{len(todo)} shards, {len(fetched)} members, "
                          f"{time.time()-t0:.1f}s, errors={len(errors)}", flush=True)

    summary = {
        "seed": SEED, "allocation": ALLOC, "n_samples": len(rows),
        "strata_counts": {str(k): sum(1 for r in rows if r["stratum_forest_class"] == k)
                          for k in (1, 2, 3)},
        "distinct_shards": len(shards), "members_fetched_now": len(fetched),
        "members_preexisting": 100 - len(missing),
        "total_npz_bytes": int(sum(int(r["npz_bytes"]) for r in rows)),
        "errors": errors, "elapsed_s": round(time.time() - t0, 2),
        "index_csv": str(index_path),
    }
    (qdir / "prep_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary))
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
