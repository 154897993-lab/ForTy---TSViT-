"""Evaluate ONLY epoch_5.pt on full val_19661:
  Stage 1 (~3 min): S0-only.
  Stage 2 (~20 min): S0 + S1-S3 ONLY if S0 >= 63.5 (else skip and record S0-only).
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

WORK = Path("/home/ubuntu/paper1-v72/step2c_v73_2c1")
REPO = WORK / "repo"
INPUTS = Path("/home/ubuntu/paper1-v72/step2a_seed20261113/inputs")
DATA_ROOT = Path("/opt/dlami/nvme/paper1-v72-step2a/data_npz")
VAL_SHA256 = "9e9f41aa8b3777654bf44f20ea3abecd3e509706541ea4ed33e8caef7ed24ac3"

sys.path.insert(0, str(REPO))
sys.path.insert(0, str(WORK / "scripts"))
import cloud_haze_v2 as cloud  # noqa: E402
from eval_single_fast_2c1 import Args, CloudScenesDataset  # noqa: E402
from eval_v72 import SCENARIOS, scenario_key  # noqa: E402
from forty_adapter import flatten_s2  # noqa: E402
from metrics_reference import summarize  # noqa: E402
from v72_data import file_sha256  # noqa: E402
from v72_eval_common import (  # noqa: E402
    load_checkpoint, require_frozen_cloud, validation_data, write_csv, write_json,
)


def _pct(v):
    return None if v is None else float(v) * 100.0


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--s0-gate", type=float, default=63.5)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--device", default="cuda:0")
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    cloud_sha = require_frozen_cloud()
    val_manifest = INPUTS / "validation_manifest.csv"
    norm_stats = INPUTS / "norm_stats.json"
    if file_sha256(val_manifest) != VAL_SHA256:
        raise RuntimeError("validation_manifest.csv hash changed")
    device = torch.device(args.device)

    data_args = Args(val_manifest=val_manifest, norm_stats=norm_stats,
                     data_root=DATA_ROOT, storage="tar_npz", scale_mode="reflectance",
                     skip_sha256_check=True, batch_size=32, workers=args.workers,
                     device=args.device)
    norm, base_dataset, _ = validation_data(data_args, need_blocks=False)
    expected = len(base_dataset)

    model, _ = load_checkpoint(args.checkpoint, norm.sha256)
    model.to(device).eval()

    # Stage 1: S0-only
    s0_loader = DataLoader(base_dataset, batch_size=32, shuffle=False,
                           num_workers=args.workers, pin_memory=False, prefetch_factor=2)
    s0_cm = torch.zeros(81, dtype=torch.int64, device=device)
    t0 = time.perf_counter()
    with torch.inference_mode():
        for batch in s0_loader:
            x = flatten_s2(batch["s2_clean"]).to(device, non_blocking=True)
            label = batch["label_raw"].to(device, dtype=torch.int64)
            valid = batch["valid_mask"].to(device)
            pred = model(x).argmax(dim=1) + 1
            s0_cm += torch.bincount(9 * label[valid] + pred[valid], minlength=81)
    s0_scores = summarize(s0_cm.reshape(9, 9).cpu().numpy())
    s0_val = round(_pct(s0_scores["forest_macro_f1"]), 3)
    s0_nat = round(_pct(s0_scores["f1"][0]), 3)
    s0_plt = round(_pct(s0_scores["f1"][1]), 3)
    s0_trc = round(_pct(s0_scores["f1"][2]), 3)
    print(f"[ep5-s0] {args.name}: S0={s0_val:.3f} (nat={s0_nat:.3f} plt={s0_plt:.3f} trc={s0_trc:.3f}) "
          f"in {time.perf_counter() - t0:.1f}s (gate>={args.s0_gate})", flush=True)

    result = {
        "name": args.name, "epoch": 5, "split": "validation", "official_test_accessed": False,
        "cloud_haze_v2_sha256": cloud_sha, "checkpoint": str(args.checkpoint),
        "checkpoint_sha256": file_sha256(args.checkpoint), "samples": expected,
        "s0": s0_val, "s0_natural": s0_nat, "s0_planted": s0_plt, "s0_tree_crops": s0_trc,
        "s0_passed_gate": bool(s0_val >= args.s0_gate),
        "s1": None, "s2": None, "s3": None, "f_cloud": None, "fcloud_planted": None,
    }

    if s0_val < args.s0_gate:
        print(f"[ep5-skip] {args.name}: S0={s0_val:.3f} < {args.s0_gate}, skipping S1-S3 per gate.", flush=True)
        write_json(args.output / "epoch5_eval.json", result)
        write_csv(args.output / "epoch5_eval.csv", [result], tuple(result.keys()))
        return

    # Stage 2: S1-S3 cloud eval
    print(f"[ep5-cloud] {args.name}: S0={s0_val:.3f} >= {args.s0_gate}, running S0+S1-S3...", flush=True)
    cms = {s_idx: torch.zeros(81, dtype=torch.int64, device=device) for s_idx in range(len(SCENARIOS))}
    loader = DataLoader(CloudScenesDataset(base_dataset, norm), batch_size=args.batch_size,
                        shuffle=False, num_workers=args.workers, pin_memory=False, prefetch_factor=1)
    t1 = time.perf_counter()
    seen = 0
    with torch.inference_mode():
        for bidx, batch in enumerate(loader):
            label = batch["label_raw"].to(device, dtype=torch.int64)
            valid = batch["valid_mask"].to(device)
            lv9 = 9 * label[valid]
            views = batch["views"]
            for s_idx in range(len(SCENARIOS)):
                optical = views[:, s_idx].to(device, non_blocking=True)
                pred = model(optical).argmax(dim=1) + 1
                cms[s_idx] += torch.bincount(lv9 + pred[valid], minlength=81)
            seen += int(label.shape[0])
            if (bidx + 1) % 300 == 0 or seen == expected:
                el = time.perf_counter() - t1
                rate = seen / max(el, 1e-6)
                eta = (expected - seen) / max(rate, 1e-6) / 60.0
                print(f"[ep5-cloud] {args.name} {seen}/{expected} ({el:.1f}s, {rate:.1f} tiles/s, ETA {eta:.1f} min)", flush=True)

    scene_scores = {}
    pooled = np.zeros((9, 9), dtype=np.int64)
    for s_idx, (scene, cseed) in enumerate(SCENARIOS):
        cm = cms[s_idx].reshape(9, 9).cpu().numpy()
        scene_scores[scenario_key(scene, cseed)] = summarize(cm)
        if scene != "S0":
            pooled += cm
    across = {sc: float(np.mean([scene_scores[f"{sc}:{s}"]["forest_macro_f1"]
                                 for s in cloud.EVAL_CLOUD_SEEDS])) for sc in ("S1", "S2", "S3")}
    f_cloud = float(np.mean([scene_scores[f"{sc}:{s}"]["forest_macro_f1"]
                             for sc in ("S1", "S2", "S3") for s in cloud.EVAL_CLOUD_SEEDS]))
    ps = summarize(pooled)
    result.update({
        "s1": round(_pct(across["S1"]), 3),
        "s2": round(_pct(across["S2"]), 3),
        "s3": round(_pct(across["S3"]), 3),
        "f_cloud": round(_pct(f_cloud), 3),
        "fcloud_planted": round(_pct(ps["f1"][1]), 3),
        "elapsed_cloud_seconds": round(time.perf_counter() - t1, 1),
    })
    write_json(args.output / "epoch5_eval.json", result)
    write_csv(args.output / "epoch5_eval.csv", [result], tuple(result.keys()))
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
