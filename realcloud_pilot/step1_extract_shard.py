# -*- coding: utf-8 -*-
"""Step 1: Parse official ForTy test shard (read-only) and verify coordinates.

Reads `_build_jag/forty_sample/test-00000.tfrecord` (20 patches), extracts
(patch_id, lat, lon) and read-only forest-class pixel counts, cross-checks
against `sample_points.json`, and writes `outputs/pilot_patches_20.csv`.
Does NOT modify any TFRecord, label, or model weight.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import pandas as pd
import tensorflow as tf

BASE_DIR = Path(__file__).resolve().parents[2]  # .../12.13
TFRECORD_PATH = BASE_DIR / "_build_jag" / "forty_sample" / "test-00000.tfrecord"
SAMPLE_POINTS_PATH = BASE_DIR / "_build_jag" / "forty_sample" / "sample_points.json"
OUT_DIR = Path(__file__).resolve().parent / "outputs"


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if not TFRECORD_PATH.is_file():
        raise FileNotFoundError(f"Missing TFRecord: {TFRECORD_PATH}")

    rows = []
    for raw in tf.data.TFRecordDataset(str(TFRECORD_PATH)):
        ex = tf.train.Example.FromString(raw.numpy())
        f = ex.features.feature
        pid = int(f["id"].int64_list.value[0])
        lat = float(f["lat"].float_list.value[0])
        lon = float(f["lon"].float_list.value[0])
        labels = np.asarray(f["segmentation_labels"].int64_list.value, dtype=np.int64)
        valid = int((labels > 0).sum())
        n_nat = int((labels == 1).sum())
        n_plt = int((labels == 2).sum())
        n_trc = int((labels == 3).sum())
        n_forest3 = n_nat + n_plt + n_trc
        rows.append({
            "patch_id": pid,
            "lat": lat,
            "lon": lon,
            "valid_label_px": valid,
            "natural_px": n_nat,
            "planted_px": n_plt,
            "tree_crops_px": n_trc,
            "forest3_px": n_forest3,
            "forest3_frac": round(n_forest3 / max(1, valid), 4),
            "shard": TFRECORD_PATH.name,
        })

    df = pd.DataFrame(rows)
    # Cross-check against sample_points.json if present
    if SAMPLE_POINTS_PATH.is_file():
        ref = json.loads(SAMPLE_POINTS_PATH.read_text(encoding="utf-8"))
        assert len(ref) == len(df), f"Count mismatch: {len(ref)} vs {len(df)}"
        for r, row in zip(ref, rows):
            assert int(r["id"]) == row["patch_id"], f"ID mismatch: {r['id']} vs {row['patch_id']}"
            assert abs(float(r["lat"]) - row["lat"]) < 1e-5
            assert abs(float(r["lon"]) - row["lon"]) < 1e-5
        print(f"Verified 20/20 patch IDs and coordinates match {SAMPLE_POINTS_PATH.name}")

    out_csv = OUT_DIR / "pilot_patches_20.csv"
    out_json = OUT_DIR / "pilot_patches_20.json"
    df.to_csv(out_csv, index=False)
    out_json.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(f"Wrote {out_csv} ({len(df)} patches, forest3>0: {(df['forest3_px']>0).sum()}/20)")


if __name__ == "__main__":
    main()
