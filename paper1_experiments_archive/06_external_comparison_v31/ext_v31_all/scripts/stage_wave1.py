#!/usr/bin/env python3
"""Wave 1 pre-sync: validation tar shards + PASTIS stage0 cache/metadata + PASTIS-A 5-fold weights.

Read-only from S3 bucket paper1-forty-20261125-7a4c. Never touches ForTy test_20148 or PASTIS test.
"""
from __future__ import annotations

import concurrent.futures
import csv
import hashlib
import json
import os
import re
import shutil
import sys
import threading
import time
from pathlib import Path

import boto3
from boto3.s3.transfer import TransferConfig
from botocore.config import Config

BUCKET = "paper1-forty-20261125-7a4c"
OUT = Path("/home/ubuntu/paper1-v72/ext_v31_all")
NV = Path("/opt/dlami/nvme/ext_v31_all")
VAL_DIR = NV / "data_root" / "validation"
PASTIS_ROOT = NV / "pastis_stage0"
PASTIS_CACHE = PASTIS_ROOT / "cache"
PASTIS_META = PASTIS_ROOT / "metadata"
WEIGHTS = OUT / "weights" / "PASTIS_A"
LOG_DIR = OUT / "logs"
FREE_MARGIN_GB = 15.0

_tls = threading.local()


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def client():
    if not hasattr(_tls, "s3"):
        _tls.s3 = boto3.session.Session().client(
            "s3", config=Config(max_pool_connections=32, retries={"max_attempts": 8, "mode": "standard"})
        )
    return _tls.s3


def list_objects(prefix: str):
    out = []
    s3 = client()
    for page in s3.get_paginator("list_objects_v2").paginate(Bucket=BUCKET, Prefix=prefix):
        for obj in page.get("Contents", []):
            out.append((obj["Key"], int(obj["Size"])))
    return out


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def free_gb(path: Path) -> float:
    return shutil.disk_usage(path).free / (1024 ** 3)


def atomic_json(obj, path: Path) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def download_one(item):
    """item = dict(key, dest, size, sha256(optional)). Returns dict result."""
    key, dest, size, expected_sha = item["key"], Path(item["dest"]), int(item["size"]), item.get("sha256")
    dest.parent.mkdir(parents=True, exist_ok=True)
    ok_existing = dest.is_file() and dest.stat().st_size == size
    downloaded = False
    for attempt in range(1, 7):
        try:
            if not ok_existing:
                tmp = dest.with_suffix(dest.suffix + ".part")
                if tmp.exists():
                    tmp.unlink()
                cfg = TransferConfig(max_concurrency=4, multipart_threshold=16 * 1024 * 1024,
                                     multipart_chunksize=16 * 1024 * 1024)
                client().download_file(BUCKET, key, str(tmp), Config=cfg)
                if tmp.stat().st_size != size:
                    raise IOError(f"size mismatch {tmp.stat().st_size} != {size}")
                os.replace(tmp, dest)
                downloaded = True
            actual = sha256_file(dest) if expected_sha else None
            if expected_sha and actual != expected_sha:
                raise IOError(f"sha mismatch {actual} != {expected_sha}")
            return {"key": key, "dest": str(dest), "size": size, "sha256": actual,
                    "downloaded": downloaded}
        except Exception as exc:  # noqa: BLE001
            log(f"RETRY {attempt} {key}: {exc!r}")
            time.sleep(min(2 * attempt, 10))
    raise RuntimeError(f"failed to download {key}")


def run_pool(items, workers, label):
    t0 = time.time()
    done = 0
    total_bytes = 0
    total_expected = sum(int(i["size"]) for i in items)
    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        futs = {pool.submit(download_one, it): it for it in items}
        for fut in concurrent.futures.as_completed(futs):
            res = fut.result()
            results.append(res)
            done += 1
            total_bytes += res["size"]
            if done % 50 == 0 or done == len(items):
                dt = max(time.time() - t0, 1e-6)
                log(f"{label}: {done}/{len(items)} files, {total_bytes/1e9:.2f}/{total_expected/1e9:.2f} GB, "
                    f"{total_bytes/1e6/dt:.1f} MB/s")
    return results


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    for d in (VAL_DIR, PASTIS_CACHE, PASTIS_META, WEIGHTS):
        d.mkdir(parents=True, exist_ok=True)

    # ---------------- discovery ----------------
    val_objs = [(k, s) for k, s in list_objects("forty_v1/v72-staging-20261130/validation/") if k.endswith(".tar")]
    assert len(val_objs) == 1024, f"expected 1024 val tar shards, got {len(val_objs)}"
    for k, _ in val_objs:
        assert re.fullmatch(r"forty_v1/v72-staging-20261130/validation/\d{5}\.tar", k), k
    val_bytes = sum(s for _, s in val_objs)

    meta_objs = list_objects("pastis/v72-stage0-proxy-20261213/metadata/")
    allowed_exact = {"cache_sha256.csv", "channel_map.json", "view_config.json", "stage0_audit.json",
                     "stage0_verification.json", "stage0_s3_receipt.json"}
    meta_selected = []
    for k, s in meta_objs:
        base = k.rsplit("/", 1)[-1]
        if "test" in base.lower():
            continue  # never touch PASTIS test-related metadata
        if base in allowed_exact or re.fullmatch(r"fold[1-5]_(norm_stats\.json|val\.csv)", base):
            meta_selected.append((k, s))
    assert len([k for k, _ in meta_selected if k.endswith("_val.csv")]) == 5, meta_selected
    assert len([k for k, _ in meta_selected if k.endswith("_norm_stats.json")]) == 5, meta_selected
    meta_bytes = sum(s for _, s in meta_selected)

    cache_objs = [(k, s) for k, s in list_objects("pastis/v72-stage0-proxy-20261213/cache/") if k.endswith(".npz")]
    assert len(cache_objs) == 2433, f"expected 2433 PASTIS cache npz, got {len(cache_objs)}"
    cache_bytes = sum(s for _, s in cache_objs)

    weight_items = []
    for fold in range(1, 6):
        base = "pastis/fold1-supplement-20261215/A" if fold == 1 else f"pastis/fold1-supplement-20261215/fold{fold}/A"
        for name in ("best.pt", "receipt.json", "history.json"):
            key = f"{base}/{name}"
            try:
                head = client().head_object(Bucket=BUCKET, Key=key)
            except Exception as exc:  # noqa: BLE001
                if name == "best.pt":
                    raise RuntimeError(f"missing required fold weight {key}: {exc!r}") from exc
                log(f"optional missing {key}: {exc!r}")
                continue
            dest = WEIGHTS / f"fold{fold}" / name
            weight_items.append({"key": key, "dest": str(dest), "size": int(head["ContentLength"])})
    assert len([w for w in weight_items if w["key"].endswith("best.pt")]) == 5, weight_items
    weight_bytes = sum(w["size"] for w in weight_items)

    need_gb = (val_bytes + meta_bytes + cache_bytes + weight_bytes) / (1024 ** 3)
    avail = free_gb(NV)
    log(f"discovered val_tars=1024 ({val_bytes/1e9:.2f} GB), pastis_cache=2433 ({cache_bytes/1e9:.2f} GB), "
        f"meta={len(meta_selected)} ({meta_bytes/1e6:.2f} MB), weights={len(weight_items)} ({weight_bytes/1e6:.1f} MB); "
        f"NVMe free={avail:.1f} GB, need={need_gb:.2f} GB")
    if avail < need_gb + FREE_MARGIN_GB:
        raise RuntimeError(f"insufficient NVMe free space: {avail:.2f} GB < need {need_gb:.2f} + margin {FREE_MARGIN_GB}")

    # ---------------- metadata first (cache hashes needed) ----------------
    meta_results = run_pool([{"key": k, "dest": str(PASTIS_META / k.rsplit('/', 1)[-1]), "size": s}
                             for k, s in meta_selected], workers=8, label="pastis_metadata")
    sha_map = {}
    with (PASTIS_META / "cache_sha256.csv").open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            sha_map[str(row["patch_id"]).strip()] = row["sha256"].strip().lower()
    assert len(sha_map) == 2433, f"cache_sha256.csv rows={len(sha_map)}"

    # ---------------- PASTIS A fold weights ----------------
    weight_results = run_pool(weight_items, workers=6, label="pastis_A_fold_weights")
    weight_sha = {}
    for r in weight_results:
        if r["key"].endswith("best.pt"):
            fold = Path(r["dest"]).parent.name
            weight_sha[fold] = {"key": r["key"], "path": r["dest"], "bytes": r["size"],
                                "sha256": sha256_file(Path(r["dest"]))}
    assert len(weight_sha) == 5

    # ---------------- validation tars (23 GB) ----------------
    val_items = [{"key": k, "dest": str(VAL_DIR / k.rsplit("/", 1)[-1]), "size": s} for k, s in val_objs]
    val_results = run_pool(val_items, workers=16, label="val_tars")

    # ---------------- PASTIS stage0 cache (7 GB, SHA verified) ----------------
    cache_items = []
    for k, s in cache_objs:
        pid = Path(k).stem
        cache_items.append({"key": k, "dest": str(PASTIS_CACHE / f"{pid}.npz"), "size": s,
                            "sha256": sha_map.get(pid)})
    missing_sha = [it["key"] for it in cache_items if not it.get("sha256")]
    if missing_sha:
        raise RuntimeError(f"cache files not in cache_sha256.csv: {missing_sha[:5]}")
    cache_results = run_pool(cache_items, workers=12, label="pastis_cache")

    # ---------------- verify and write manifest ----------------
    assert len(list(VAL_DIR.glob("*.tar"))) == 1024
    assert len(list(PASTIS_CACHE.glob("*.npz"))) == 2433
    manifest = {
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "split": "validation", "official_test_accessed": False, "test_20148_accessed": False,
        "pastis_test_accessed": False,
        "bucket": BUCKET,
        "out_root": str(OUT), "nvme_root": str(NV),
        "validation": {"prefix": "forty_v1/v72-staging-20261130/validation/", "dir": str(VAL_DIR),
                       "files": 1024, "bytes": val_bytes},
        "pastis_metadata": {"files": len(meta_results), "bytes": meta_bytes, "dir": str(PASTIS_META)},
        "pastis_cache": {"prefix": "pastis/v72-stage0-proxy-20261213/cache/", "dir": str(PASTIS_CACHE),
                         "files": 2433, "bytes": cache_bytes, "sha256_verified_all": True,
                         "sha_source": str(PASTIS_META / "cache_sha256.csv")},
        "pastis_A_fold_weights": weight_sha,
        "weights_dir": str(WEIGHTS),
        "free_space_gb_after": {"nvme": round(free_gb(NV), 2), "root": round(free_gb(OUT), 2)},
    }
    lines = [f"{v['sha256']}  {v['path']}" for _, v in sorted(weight_sha.items())]
    (WEIGHTS / "SHA256SUMS.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    atomic_json(manifest, OUT / "logs" / "stage_wave1_manifest.json")
    log("STAGE_WAVE1_DONE " + json.dumps({"nvme_free_gb": round(free_gb(NV), 2),
                                          "root_free_gb": round(free_gb(OUT), 2),
                                          "weights_sha256": {k: v["sha256"] for k, v in weight_sha.items()}},
                                         ensure_ascii=False))


if __name__ == "__main__":
    main()
