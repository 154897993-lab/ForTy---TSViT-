#!/usr/bin/env python
"""v8.1 gate 1: 100-batch distribution test for per-sample random cloud sampling.

Reads 160k train_parent.csv via ForTyV72Dataset(rand_cloud_v81=True), batch_size=32,
100 batches (3,200 samples), and hard-asserts:
  - cloud_haze_v2.py SHA-256 frozen
  - coverage   in [0.10, 0.70], mean ~= 0.40 +/- 0.02
  - alpha_op   in [0.35, 0.85], mean ~= 0.60 +/- 0.02
  - sampling granularity: coverage per_sample, alpha_op per_sample
  - epoch 1 vs epoch 2 derived seeds differ
Writes fastcheck/v81_dist_test_100b.json.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

WORK = Path("/home/ubuntu/paper1-v72/step3_160k_gaohui")
REPO = WORK / "repo"
INPUTS = Path("/home/ubuntu/paper1-v72/step2a_seed20261113/inputs")
DATA_ROOT = Path("/opt/dlami/nvme/p1-v73-160k-baselines/data_npz")
CLOUD_SHA = "19b34161d244cd5c29e669d09a9b7f1e434d1cd7355f6edcad882312cccb81da"
TRAIN_SHA = "aa0adf990bd9f1fed917202e781b996ac98451fa9da7d9463dc51f5abe79270e"

sys.path.insert(0, str(REPO))
from v72_data import ForTyV72Dataset, NormStats, file_sha256  # noqa: E402
import cloud_haze_v2 as v2  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train-manifest", type=Path, default=INPUTS / "train_parent.csv")
    p.add_argument("--data-root", type=Path, default=DATA_ROOT)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--batches", type=int, default=100)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=20261113)
    p.add_argument("--output", type=Path, default=WORK / "fastcheck" / "v81_dist_test_100b.json")
    args = p.parse_args()

    cloud_sha = file_sha256(REPO / "cloud_haze_v2.py")
    train_sha = file_sha256(args.train_manifest)
    assert cloud_sha == CLOUD_SHA, f"cloud_haze_v2.py SHA changed: {cloud_sha}"
    assert train_sha == TRAIN_SHA, f"train_parent.csv SHA changed: {train_sha}"

    norm = NormStats.from_json(INPUTS / "norm_stats.json")
    ds = ForTyV72Dataset(
        args.train_manifest, "train", norm,
        data_root=args.data_root, storage="tar_npz", scale_mode="reflectance",
        mode="dual", train_seed=args.seed, epoch=1, augment_geom=False,
        allow_test=False, verify_sha256=False,
        rand_cloud_v81=True, rand_cloud_mode="sample",
        cov_min=0.10, cov_max=0.70, alpha_min=0.35, alpha_max=0.85,
    )
    loader = DataLoader(
        ds, batch_size=args.batch_size, shuffle=False,
        num_workers=args.workers, pin_memory=False, drop_last=False,
    )

    covs: list[np.ndarray] = []
    alphas: list[np.ndarray] = []
    applied: list[np.ndarray] = []
    ids: list[np.ndarray] = []
    used_batches = 0
    for i, batch in enumerate(loader):
        if i >= args.batches:
            break
        covs.append(batch["cloud_coverage"].cpu().numpy())
        alphas.append(batch["cloud_alpha_op"].cpu().numpy())
        applied.append(batch["cloud_applied"].cpu().numpy())
        ids.append(batch["id"].cpu().numpy())
        used_batches += 1

    cov = np.concatenate(covs).astype(np.float64)
    alpha = np.concatenate(alphas).astype(np.float64)
    app = np.concatenate(applied).astype(np.float64)
    sid_all = np.concatenate(ids).astype(np.int64)
    n = int(cov.size)
    if n == 0:
        raise RuntimeError("no samples collected")

    cov_stats = {"min": float(cov.min()), "max": float(cov.max()), "mean": float(cov.mean())}
    alpha_stats = {"min": float(alpha.min()), "max": float(alpha.max()), "mean": float(alpha.mean())}
    applied_fraction = float(app.mean())

    sid0 = int(sid_all[0])
    alpha_seed_e1 = int(v2.derived_seed("rand_alpha_v81", args.seed, 1, sid0))
    alpha_seed_e2 = int(v2.derived_seed("rand_alpha_v81", args.seed, 2, sid0))
    cov_seed_e1 = int(v2.derived_seed("train_cloud_params", args.seed, 1, sid0))
    cov_seed_e2 = int(v2.derived_seed("train_cloud_params", args.seed, 2, sid0))
    assert alpha_seed_e1 != alpha_seed_e2, "epoch 1/2 alpha seeds must differ"
    assert cov_seed_e1 != cov_seed_e2, "epoch 1/2 coverage seeds must differ"

    assertions = {
        "cloud_sha_frozen": cloud_sha == CLOUD_SHA,
        "train_sha_frozen": train_sha == TRAIN_SHA,
        "cov_min_ge_0.10": cov_stats["min"] >= 0.10,
        "cov_max_le_0.70": cov_stats["max"] <= 0.70,
        "cov_mean_within_0.02": abs(cov_stats["mean"] - 0.40) <= 0.02,
        "alpha_min_ge_0.35": alpha_stats["min"] >= 0.35,
        "alpha_max_le_0.85": alpha_stats["max"] <= 0.85,
        "alpha_mean_within_0.02": abs(alpha_stats["mean"] - 0.60) <= 0.02,
        "applied_fraction_ge_0.999": applied_fraction >= 0.999,
        "epoch_seeds_differ": (alpha_seed_e1 != alpha_seed_e2 and cov_seed_e1 != cov_seed_e2),
    }
    passed = all(bool(v) for v in assertions.values())

    out = {
        "protocol": "step3_160k_v81_rand_cloud_dist_gate",
        "split": "train",
        "official_test_accessed": False,
        "cloud_haze_v2_sha256": cloud_sha,
        "train_manifest_sha256": train_sha,
        "train_manifest": str(args.train_manifest),
        "seed": args.seed,
        "batch_size": int(args.batch_size),
        "batches_used": int(used_batches),
        "samples": n,
        "rand_cloud_mode": "sample",
        "granularity": {"coverage": "per_sample", "alpha_op": "per_sample"},
        "coverage": {**cov_stats, "expected_mean": 0.40, "tolerance": 0.02,
                     "range": [0.10, 0.70]},
        "alpha_op": {**alpha_stats, "expected_mean": 0.60, "tolerance": 0.02,
                     "range": [0.35, 0.85]},
        "cloud_applied_fraction": applied_fraction,
        "epoch_seed_check": {
            "sample_id": sid0,
            "alpha_seed_epoch1": alpha_seed_e1,
            "alpha_seed_epoch2": alpha_seed_e2,
            "coverage_seed_epoch1": cov_seed_e1,
            "coverage_seed_epoch2": cov_seed_e2,
            "different": True,
        },
        "assertions": assertions,
        "passed": passed,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(json.dumps(out, ensure_ascii=False, indent=2))
    if not passed:
        raise SystemExit("GATE 1 FAILED")


if __name__ == "__main__":
    main()
