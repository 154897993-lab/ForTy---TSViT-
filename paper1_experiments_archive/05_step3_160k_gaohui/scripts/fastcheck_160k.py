"""Fast 40k/80k quick-check (S0 + F_cloud only, ~3 min on val_2000.csv, NO SCG).

Supports standard v7.2 ForestUNet checkpoints (A / G / DualSup / CAC*).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

WORK = Path("/home/ubuntu/paper1-v72/step3_160k_gaohui")
REPO = WORK / "repo"
INPUTS = Path("/home/ubuntu/paper1-v72/step2a_seed20261113/inputs")
DATA_ROOT = Path("/opt/dlami/nvme/p1-v73-160k-baselines/data_npz")

sys.path.insert(0, str(REPO))
sys.path.insert(0, str(WORK / "scripts"))
import cloud_haze_v2 as cloud  # noqa: E402
from eval_single_fast_2c1 import Args, CloudScenesDataset  # noqa: E402
from eval_v72 import SCENARIOS, scenario_key  # noqa: E402
from metrics_reference import summarize  # noqa: E402
from v72_data import file_sha256  # noqa: E402
from v72_eval_common import load_checkpoint, require_frozen_cloud, validation_data, write_json  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--val-manifest", type=Path, default=INPUTS / "val_2000.csv")
    p.add_argument("--data-root", type=Path, default=DATA_ROOT)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--device", default="cuda:0")
    args = p.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)

    cloud_sha = require_frozen_cloud()
    device = torch.device(args.device)
    data_args = Args(val_manifest=args.val_manifest, norm_stats=INPUTS / "norm_stats.json",
                     data_root=args.data_root, storage="tar_npz", scale_mode="reflectance",
                     skip_sha256_check=True, batch_size=args.batch_size, workers=args.workers,
                     device=args.device)
    norm, base_dataset, _ = validation_data(data_args, need_blocks=False)
    model, ckpt = load_checkpoint(args.checkpoint, norm.sha256)
    model.to(device).eval()

    cms = {s_idx: torch.zeros(81, dtype=torch.int64, device=device) for s_idx in range(len(SCENARIOS))}
    loader = DataLoader(CloudScenesDataset(base_dataset, norm), batch_size=args.batch_size,
                        shuffle=False, num_workers=args.workers, pin_memory=False, prefetch_factor=1)
    t0 = time.perf_counter()
    with torch.inference_mode():
        for batch in loader:
            label = batch["label_raw"].to(device, dtype=torch.int64)
            valid = batch["valid_mask"].to(device)
            lv9 = 9 * label[valid]
            views = batch["views"]
            for s_idx in range(len(SCENARIOS)):
                pred = model(views[:, s_idx].to(device, non_blocking=True)).argmax(dim=1) + 1
                cms[s_idx] += torch.bincount(lv9 + pred[valid], minlength=81)
    elapsed = time.perf_counter() - t0

    scores = {scenario_key(sc, cs): summarize(cms[i].reshape(9, 9).cpu().numpy())
              for i, (sc, cs) in enumerate(SCENARIOS)}
    s0 = scores["S0"]["forest_macro_f1"] * 100.0
    f_cloud = float(np.mean([scores[f"{sc}:{s}"]["forest_macro_f1"]
                             for sc in ("S1", "S2", "S3") for s in cloud.EVAL_CLOUD_SEEDS])) * 100.0
    out = {
        "protocol": "step3_160k_fastcheck_v1", "split": "validation", "official_test_accessed": False,
        "cloud_haze_v2_sha256": cloud_sha, "val_manifest": str(args.val_manifest),
        "samples": len(base_dataset), "checkpoint": str(args.checkpoint),
        "checkpoint_sha256": file_sha256(args.checkpoint),
        "group": ckpt.get("group"), "seed": ckpt.get("seed"),
        "epoch": ckpt.get("epoch"), "global_step": ckpt.get("global_step"),
        "S0": round(s0, 3), "F_cloud": round(f_cloud, 3),
        "S0_planted": round(scores["S0"]["f1"][1] * 100.0, 3),
        "elapsed_seconds": round(elapsed, 1),
    }
    write_json(args.output, out)
    print(json.dumps(out, indent=2), flush=True)


if __name__ == "__main__":
    main()
