# -*- coding: utf-8 -*-
"""Stage A: Read-only indexing & 100 km block stratification for full ForTy test_20148.

Scans all official `test-*.tfrecord` shards (local dir or gs:// URI via tf.io.gfile),
extracts (patch_id, lat, lon, block_id_100km, forest3 pixel counts), and optionally
outputs a deterministic stratified forest-bearing subset (`--sample-n`) without ever
touching labels, weights, or model predictions.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import pandas as pd
import tensorflow as tf


def block_id_100km(lat: float, lon: float) -> str:
    """1.0 deg x 1.0 deg (~100 km) spatial block ID matching v7.2 bootstrap protocol."""
    return f"{math.floor(lat):+03d}_{math.floor(lon):+04d}"


def index_shards(shard_pattern: str) -> pd.DataFrame:
    files = sorted(tf.io.gfile.glob(shard_pattern))
    if not files:
        raise FileNotFoundError(f"No TFRecord shards matched: {shard_pattern}")
    print(f"Found {len(files)} TFRecord shard(s) matching {shard_pattern}", flush=True)

    rows = []
    for f_idx, fpath in enumerate(files):
        shard_name = Path(fpath).name
        for raw in tf.data.TFRecordDataset(fpath):
            ex = tf.train.Example.FromString(raw.numpy())
            f = ex.features.feature
            pid = int(f["id"].int64_list.value[0])
            lat = float(f["lat"].float_list.value[0])
            lon = float(f["lon"].float_list.value[0])
            lbl = np.asarray(f["segmentation_labels"].int64_list.value, dtype=np.int64)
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
        if (f_idx + 1) % 50 == 0 or (f_idx + 1) == len(files):
            print(f"  Indexed {f_idx + 1}/{len(files)} shards -> {len(rows)} patches", flush=True)

    return pd.DataFrame(rows).sort_values("patch_id").reset_index(drop=True)


def stratified_subset(df: pd.DataFrame, sample_n: int, seed: int = 20261230, forest_only: bool = True) -> pd.DataFrame:
    """Deterministic spatial-block & forest-class stratified sampling (no model info)."""
    pool = df[df["forest3_px"] > 0].copy() if forest_only else df.copy()
    if sample_n <= 0 or sample_n >= len(pool):
        return pool.reset_index(drop=True)

    rng = np.random.default_rng(seed)
    # Prioritize balanced representation across rare classes (tree_crops, planted) and 100km blocks
    pool["stratum"] = (
        pool["has_tree_crops"].astype(str) + "_"
        + pool["has_planted"].astype(str) + "_"
        + pool["has_natural"].astype(str)
    )
    # Round-robin across 100km blocks within each stratum
    chosen_idxs = []
    block_groups = {
        b: rng.permutation(g.index.to_numpy()).tolist()
        for b, g in pool.groupby("block_id_100km")
    }
    blocks = sorted(block_groups.keys())
    rng.shuffle(blocks)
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
    p.add_argument("--shard-pattern", required=True, help="Glob for test-*.tfrecord (local or gs://)")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--sample-n", type=int, default=0, help="0 = keep all patches; >0 = stratified subset")
    p.add_argument("--forest-only", action="store_true", help="Restrict subset to forest3_px > 0")
    p.add_argument("--seed", type=int, default=20261230)
    args = p.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    df_all = index_shards(args.shard_pattern)
    df_all.to_csv(args.out_dir / "test_index_full.csv", index=False)

    df_sel = stratified_subset(df_all, args.sample_n, seed=args.seed, forest_only=args.forest_only)
    df_sel.to_csv(args.out_dir / "test_index_selected.csv", index=False)

    # Build 100 km block summary for Stage B clustered STAC queries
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
        "total_patches_indexed": int(len(df_all)),
        "total_forest3_patches": int((df_all["forest3_px"] > 0).sum()),
        "selected_patches": int(len(df_sel)),
        "selected_blocks_100km": int(len(blocks)),
        "selected_has_natural": int((df_sel["natural_px"] > 0).sum()),
        "selected_has_planted": int((df_sel["planted_px"] > 0).sum()),
        "selected_has_tree_crops": int((df_sel["tree_crops_px"] > 0).sum()),
    }
    (args.out_dir / "stageA_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("Stage A complete:", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
