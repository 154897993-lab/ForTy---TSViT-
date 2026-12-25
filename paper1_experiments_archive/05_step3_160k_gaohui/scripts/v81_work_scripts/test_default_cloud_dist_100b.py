#!/usr/bin/env python
"""Default-mode gate: 100-batch distribution test with --rand-cloud-v81 OFF.

Verifies the locked default cloud sampler:
  - coverage ~ U(0.20, 0.65), mean ~= 0.425 +/- 0.02
  - alpha_op strictly in {0.35, 0.60, 0.85} (no interpolation)
  - cloud_haze_v2.py SHA-256 remains frozen
Writes fastcheck/default_dist_test_100b.json.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from torch.utils.data import DataLoader

WORK = Path("/home/ubuntu/paper1-v72/step3_160k_gaohui")
REPO = WORK / "repo"
INPUTS = Path("/home/ubuntu/paper1-v72/step2a_seed20261113/inputs")
DATA_ROOT = Path("/opt/dlami/nvme/p1-v73-160k-baselines/data_npz")
CLOUD_SHA = "19b34161d244cd5c29e669d09a9b7f1e434d1cd7355f6edcad882312cccb81da"
TRAIN_SHA = "aa0adf990bd9f1fed917202e781b996ac98451fa9da7d9463dc51f5abe79270e"

sys.path.insert(0, str(REPO))
from v72_data import ForTyV72Dataset, NormStats, file_sha256  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train-manifest", type=Path, default=INPUTS / "train_parent.csv")
    p.add_argument("--data-root", type=Path, default=DATA_ROOT)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--batches", type=int, default=100)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=20261113)
    p.add_argument("--output", type=Path,
                   default=WORK / "fastcheck" / "default_dist_test_100b.json")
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
        rand_cloud_v81=False,
    )
    loader = DataLoader(
        ds, batch_size=args.batch_size, shuffle=False,
        num_workers=args.workers, pin_memory=False, drop_last=False,
    )

    covs: list[np.ndarray] = []
    alphas: list[np.ndarray] = []
    applied: list[np.ndarray] = []
    used_batches = 0
    for i, batch in enumerate(loader):
        if i >= args.batches:
            break
        covs.append(batch["cloud_coverage"].cpu().numpy())
        alphas.append(batch["cloud_alpha_op"].cpu().numpy())
        applied.append(batch["cloud_applied"].cpu().numpy())
        used_batches += 1

    cov = np.concatenate(covs).astype(np.float64)
    alpha_raw = np.concatenate(alphas).astype(np.float64)
    app = np.concatenate(applied).astype(np.float64)
    n = int(cov.size)
    if n == 0:
        raise RuntimeError("no samples collected")

    cov_stats = {"min": float(cov.min()), "max": float(cov.max()), "mean": float(cov.mean())}
    alpha_round = np.round(alpha_raw, 6)
    expected = np.array([0.35, 0.60, 0.85], dtype=np.float64)
    unique = np.unique(alpha_round)
    counts = {f"{v:.2f}": int(np.sum(np.isclose(alpha_round, v, atol=1e-6))) for v in expected}
    # Every sample must be one of the three locked values (no interpolation).
    nearest = np.min(np.abs(alpha_round[:, None] - expected[None, :]), axis=1)
    no_interpolation = bool(np.all(nearest <= 1e-6))
    alpha_values_exact = bool(len(unique) == 3 and np.allclose(unique, expected, atol=1e-6))
    applied_fraction = float(app.mean())

    assertions = {
        "cloud_sha_frozen": cloud_sha == CLOUD_SHA,
        "train_sha_frozen": train_sha == TRAIN_SHA,
        "cov_min_ge_0.20": cov_stats["min"] >= 0.20,
        "cov_max_le_0.65": cov_stats["max"] <= 0.65,
        "cov_mean_within_0.02_of_0.425": abs(cov_stats["mean"] - 0.425) <= 0.02,
        "alpha_exactly_three_locked_values": alpha_values_exact,
        "alpha_no_interpolation": no_interpolation,
        "applied_fraction_ge_0.999": applied_fraction >= 0.999,
    }
    passed = all(bool(v) for v in assertions.values())

    out = {
        "protocol": "step3_160k_default_cloud_dist_gate_100b",
        "rand_cloud_v81": False,
        "split": "train",
        "official_test_accessed": False,
        "cloud_haze_v2_sha256": cloud_sha,
        "train_manifest_sha256": train_sha,
        "train_manifest": str(args.train_manifest),
        "seed": args.seed,
        "batch_size": int(args.batch_size),
        "batches_used": int(used_batches),
        "samples": n,
        "coverage": {**cov_stats, "expected_mean": 0.425, "tolerance": 0.02,
                     "range": [0.20, 0.65]},
        "alpha_op": {
            "expected_values": [0.35, 0.60, 0.85],
            "observed_unique": [float(x) for x in unique],
            "counts": counts,
            "no_interpolation": no_interpolation,
        },
        "cloud_applied_fraction": applied_fraction,
        "assertions": assertions,
        "passed": passed,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(json.dumps(out, ensure_ascii=False, indent=2))
    if not passed:
        raise SystemExit("DEFAULT-MODE GATE FAILED")


if __name__ == "__main__":
    main()
