# -*- coding: utf-8 -*-
"""Stage A (Zero-Disk Streaming): Index all 1,024 official ForTy test TFRecord shards
directly from public GCS over HTTPS without storing 102.39 GB on disk and without
requiring TensorFlow.

Each shard (~100 MB) is streamed into RAM, parsed with a minimal exact protobuf wire
decoder for (id, lat, lon, segmentation_labels) — skipping image payloads — and
checkpointed per shard for 100% crash-resumability. Produces the exact Stage A outputs
consumed by Stage B (`test_index_full.csv`, `test_index_selected.csv`,
`test_blocks_100km.json`, `stageA_summary.json`).
"""
from __future__ import annotations

import argparse
import json
import math
import struct
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter

GCS_BASE = "https://storage.googleapis.com/forest_typology/forty_v1/1.0.0"
TOTAL_SHARDS = 1024

_TL = threading.local()


def get_session() -> requests.Session:
    s = getattr(_TL, "session", None)
    if s is None:
        s = requests.Session()
        ad = HTTPAdapter(pool_connections=32, pool_maxsize=32)
        s.mount("https://", ad)
        s.mount("http://", ad)
        _TL.session = s
    return s


def block_id_100km(lat: float, lon: float) -> str:
    return f"{math.floor(lat):+03d}_{math.floor(lon):+04d}"


def _read_varint(buf: memoryview, pos: int) -> tuple[int, int]:
    res = 0
    shift = 0
    while True:
        b = buf[pos]
        pos += 1
        res |= (b & 0x7F) << shift
        if not (b & 0x80):
            return res, pos
        shift += 7


def _parse_needed_features(rec: memoryview) -> Dict[str, memoryview]:
    """Extract raw Feature wire slices only for id/lat/lon/segmentation_labels."""
    wanted = {b"id", b"lat", b"lon", b"segmentation_labels"}
    out: Dict[str, memoryview] = {}
    pos, n = 0, len(rec)
    while pos < n:
        tag, pos = _read_varint(rec, pos)
        fn, wt = tag >> 3, tag & 7
        if wt == 2:
            ln, pos = _read_varint(rec, pos)
            sub = rec[pos : pos + ln]
            pos += ln
            if fn == 1:  # Features
                p2, n2 = 0, len(sub)
                while p2 < n2:
                    t2, p2 = _read_varint(sub, p2)
                    l2, p2 = _read_varint(sub, p2)
                    entry = sub[p2 : p2 + l2]
                    p2 += l2
                    pe, ne = 0, len(entry)
                    key_b = None
                    val_b = None
                    while pe < ne:
                        te, pe = _read_varint(entry, pe)
                        fe = te >> 3
                        le, pe = _read_varint(entry, pe)
                        chunk = entry[pe : pe + le]
                        pe += le
                        if fe == 1:
                            key_b = bytes(chunk)
                            if key_b not in wanted:
                                break
                        elif fe == 2:
                            val_b = chunk
                    if key_b in wanted and val_b is not None:
                        out[key_b.decode("ascii")] = val_b
                        if len(out) == 4:
                            return out
        elif wt == 0:
            _, pos = _read_varint(rec, pos)
        elif wt == 1:
            pos += 8
        elif wt == 5:
            pos += 4
        else:
            break
    return out


def _decode_feature(val: memoryview) -> list:
    pos = 0
    tag, pos = _read_varint(val, pos)
    fn = tag >> 3  # 1=bytes_list, 2=float_list, 3=int64_list
    ln, pos = _read_varint(val, pos)
    lst = val[pos : pos + ln]
    p2, n2 = 0, len(lst)
    if fn == 2:
        vals = []
        while p2 < n2:
            t2, p2 = _read_varint(lst, p2)
            w2 = t2 & 7
            if w2 == 2:
                l2, p2 = _read_varint(lst, p2)
                vals.extend(np.frombuffer(lst[p2 : p2 + l2], dtype="<f4").tolist())
                p2 += l2
            elif w2 == 5:
                vals.append(struct.unpack("<f", lst[p2 : p2 + 4])[0])
                p2 += 4
        return vals
    if fn == 3:
        vals = []
        while p2 < n2:
            t2, p2 = _read_varint(lst, p2)
            w2 = t2 & 7
            if w2 == 2:
                l2, p2 = _read_varint(lst, p2)
                end = p2 + l2
                while p2 < end:
                    v, p2 = _read_varint(lst, p2)
                    vals.append(v)
            elif w2 == 0:
                v, p2 = _read_varint(lst, p2)
                vals.append(v)
        return vals
    return []


def parse_tfrecord_bytes(raw_bytes: bytes, shard_name: str) -> List[dict]:
    mv = memoryview(raw_bytes)
    pos, total = 0, len(mv)
    rows: List[dict] = []
    while pos + 12 <= total:
        length = struct.unpack("<Q", mv[pos : pos + 8])[0]
        pos += 12  # length + masked_crc32c
        rec = mv[pos : pos + length]
        pos += length + 4  # data + masked_crc32c
        fm = _parse_needed_features(rec)
        pid = int(_decode_feature(fm["id"])[0])
        lat = float(_decode_feature(fm["lat"])[0])
        lon = float(_decode_feature(fm["lon"])[0])
        lbl = np.asarray(_decode_feature(fm["segmentation_labels"]), dtype=np.int64)
        valid = int((lbl > 0).sum())
        n_nat = int((lbl == 1).sum())
        n_plt = int((lbl == 2).sum())
        n_trc = int((lbl == 3).sum())
        n_f3 = n_nat + n_plt + n_trc
        rows.append({
            "patch_id": pid,
            "lat": lat,
            "lon": lon,
            "block_id_100km": block_id_100km(lat, lon),
            "valid_label_px": valid,
            "natural_px": n_nat,
            "planted_px": n_plt,
            "tree_crops_px": n_trc,
            "forest3_px": n_f3,
            "forest3_frac": round(n_f3 / max(1, valid), 4),
            "has_natural": int(n_nat > 0),
            "has_planted": int(n_plt > 0),
            "has_tree_crops": int(n_trc > 0),
            "shard": shard_name,
        })
    return rows


def fetch_and_index_shard(shard_idx: int, ckpt_dir: Path, retries: int = 5) -> List[dict]:
    shard_name = f"forty_v1-test.tfrecord-{shard_idx:05d}-of-{TOTAL_SHARDS:05d}"
    ckpt_file = ckpt_dir / f"shard_{shard_idx:05d}.json"
    if ckpt_file.is_file() and ckpt_file.stat().st_size > 10:
        return json.loads(ckpt_file.read_text(encoding="utf-8"))

    url = f"{GCS_BASE}/{shard_name}"
    sess = get_session()
    last_err = None
    for att in range(retries):
        try:
            with sess.get(url, stream=True, timeout=(15, 60)) as r:
                r.raise_for_status()
                buf = bytearray()
                for chunk in r.iter_content(chunk_size=262144):
                    if chunk:
                        buf.extend(chunk)
            rows = parse_tfrecord_bytes(bytes(buf), shard_name)
            ckpt_file.write_text(json.dumps(rows), encoding="utf-8")
            return rows
        except Exception as exc:
            last_err = exc
            time.sleep(min(20.0, 1.5 * (2 ** att)))
    raise RuntimeError(f"Failed shard {shard_idx}: {last_err}")


def stratified_subset(df: pd.DataFrame, sample_n: int, seed: int = 20261230, forest_only: bool = True) -> pd.DataFrame:
    pool = df[df["forest3_px"] > 0].copy() if forest_only else df.copy()
    if sample_n <= 0 or sample_n >= len(pool):
        return pool.reset_index(drop=True)
    rng = np.random.default_rng(seed)
    block_groups = {
        b: rng.permutation(g.index.to_numpy()).tolist()
        for b, g in pool.groupby("block_id_100km")
    }
    blocks = sorted(block_groups.keys())
    rng.shuffle(blocks)
    chosen_idxs = []
    pos = 0
    while len(chosen_idxs) < sample_n:
        added = False
        for b in blocks:
            lst = block_groups[b]
            if pos < len(lst):
                chosen_idxs.append(lst[pos])
                added = True
                if len(chosen_idxs) >= sample_n:
                    break
        if not added:
            break
        pos += 1
    return pool.loc[chosen_idxs].sort_values("patch_id").reset_index(drop=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--workers", type=int, default=24)
    p.add_argument("--max-shards", type=int, default=TOTAL_SHARDS)
    p.add_argument("--sample-n", type=int, default=0, help="0=all; >0=stratified subset")
    p.add_argument("--forest-only", action="store_true")
    p.add_argument("--seed", type=int, default=20261230)
    args = p.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = args.out_dir / "shard_index"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    all_rows: List[dict] = []
    failed: List[dict] = []
    shard_ids = list(range(min(TOTAL_SHARDS, args.max_shards)))

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(fetch_and_index_shard, i, ckpt_dir): i for i in shard_ids}
        for done, fut in enumerate(as_completed(futs), 1):
            i = futs[fut]
            try:
                all_rows.extend(fut.result())
            except Exception as exc:
                failed.append({"shard_idx": i, "error": str(exc)})
            if done % 4 == 0 or done == len(shard_ids):
                dt = time.perf_counter() - t0
                rate = done / max(dt, 1e-3)
                eta_min = (len(shard_ids) - done) / max(rate, 1e-6) / 60.0
                print(
                    f"  [Stage A Stream] {done}/{len(shard_ids)} shards | "
                    f"patches={len(all_rows)} fail={len(failed)} | "
                    f"{rate:.2f} shard/s | elapsed={dt/60:.1f}m | ETA={eta_min:.1f}m",
                    flush=True,
                )

    if failed:
        pd.DataFrame(failed).to_csv(args.out_dir / "stageA_failed_shards.csv", index=False)
        raise RuntimeError(f"{len(failed)} shards failed; re-run to resume.")

    df_all = pd.DataFrame(all_rows).sort_values("patch_id").reset_index(drop=True)
    df_all.to_csv(args.out_dir / "test_index_full.csv", index=False)

    df_sel = stratified_subset(df_all, args.sample_n, seed=args.seed, forest_only=args.forest_only)
    df_sel.to_csv(args.out_dir / "test_index_selected.csv", index=False)

    blocks = {}
    for b, g in df_sel.groupby("block_id_100km"):
        blocks[str(b)] = {
            "n_patches": int(len(g)),
            "bbox": [
                round(float(g["lon"].min()) - 0.02, 5),
                round(float(g["lat"].min()) - 0.02, 5),
                round(float(g["lon"].max()) + 0.02, 5),
                round(float(g["lat"].max()) + 0.02, 5),
            ],
            "patch_ids": [int(x) for x in g["patch_id"].tolist()],
        }
    (args.out_dir / "test_blocks_100km.json").write_text(json.dumps(blocks, indent=2), encoding="utf-8")

    summary = {
        "shards_indexed": len(shard_ids),
        "total_patches_indexed": int(len(df_all)),
        "total_forest3_patches": int((df_all["forest3_px"] > 0).sum()),
        "selected_patches": int(len(df_sel)),
        "selected_blocks_100km": int(len(blocks)),
        "selected_has_natural": int((df_sel["natural_px"] > 0).sum()),
        "selected_has_planted": int((df_sel["planted_px"] > 0).sum()),
        "selected_has_tree_crops": int((df_sel["tree_crops_px"] > 0).sum()),
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    (args.out_dir / "stageA_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("Stage A streaming complete:", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
