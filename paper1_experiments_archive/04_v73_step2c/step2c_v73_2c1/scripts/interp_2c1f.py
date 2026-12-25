"""Step 2C-1F Step 1: Single-pass weight interpolation theta(t) = (1-t)*theta_A + t*theta_alpha0.2.

Evaluates t in {0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.50, 0.70, 0.85} on full val_19661
(S0 + S1-S3, NO SCG) in ONE single pass over the dataset with 4-worker parallel cloud
generation and GPU torch.bincount confusion accumulation.
No BN recalibration is performed initially (per leader instruction).
"""
from __future__ import annotations

import argparse
import csv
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
CKPT_A = Path("/home/ubuntu/paper1-v72/step2a_seed20261113/train/A/best.pt")
CKPT_A02 = WORK / "train" / "CleanBN_a02_l10_seed20261113" / "best.pt"
VAL_SHA256 = "9e9f41aa8b3777654bf44f20ea3abecd3e509706541ea4ed33e8caef7ed24ac3"
T_VALUES = (0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.50, 0.70, 0.85)

sys.path.insert(0, str(REPO))
sys.path.insert(0, str(WORK / "scripts"))
import cloud_haze_v2 as cloud  # noqa: E402
from eval_single_fast_2c1 import Args, CloudScenesDataset  # noqa: E402
from eval_v72 import SCENARIOS, scenario_key  # noqa: E402
from metrics_reference import summarize  # noqa: E402
from v72_data import file_sha256  # noqa: E402
from v72_eval_common import (  # noqa: E402
    build_forest_unet, require_frozen_cloud, validation_data, write_csv, write_json,
)


def interpolate_state(state_a: dict, state_b: dict, t: float) -> dict:
    out = {}
    for k in state_a:
        va, vb = state_a[k], state_b[k]
        if va.is_floating_point():
            out[k] = ((1.0 - t) * va.float() + t * vb.float()).to(va.dtype)
        else:
            out[k] = vb.clone()
    return out


def _pct(v):
    return None if v is None else float(v) * 100.0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt-a", type=Path, default=CKPT_A)
    parser.add_argument("--ckpt-b", type=Path, default=CKPT_A02)
    parser.add_argument("--output", type=Path, default=WORK / "eval" / "interp_A_to_a02_seed20261113")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    cloud_sha = require_frozen_cloud()
    val_manifest = INPUTS / "validation_manifest.csv"
    norm_stats = INPUTS / "norm_stats.json"
    if file_sha256(val_manifest) != VAL_SHA256:
        raise RuntimeError("validation_manifest.csv hash changed")

    device = torch.device(args.device)
    ckpt_a = torch.load(args.ckpt_a, map_location="cpu", weights_only=True)
    ckpt_b = torch.load(args.ckpt_b, map_location="cpu", weights_only=True)
    state_a, state_b = ckpt_a["state_dict"], ckpt_b["state_dict"]
    assert set(state_a) == set(state_b), "state_dict keys mismatch between A and alpha=0.2"

    models = {}
    for t in T_VALUES:
        m = build_forest_unet(ckpt_a["model_config"]["base_channels"])
        m.load_state_dict(interpolate_state(state_a, state_b, t), strict=True)
        m.to(device).eval()
        models[t] = m

    data_args = Args(val_manifest=val_manifest, norm_stats=norm_stats,
                     data_root=DATA_ROOT, storage="tar_npz", scale_mode="reflectance",
                     skip_sha256_check=True, batch_size=args.batch_size, workers=args.workers,
                     device=args.device)
    norm, base_dataset, _ = validation_data(data_args, need_blocks=False)
    expected = len(base_dataset)

    confusions = {(t, s_idx): torch.zeros(81, dtype=torch.int64, device=device)
                  for t in T_VALUES for s_idx in range(len(SCENARIOS))}

    loader = DataLoader(CloudScenesDataset(base_dataset, norm), batch_size=args.batch_size,
                        shuffle=False, num_workers=args.workers, pin_memory=False, prefetch_factor=1)

    print(f"[interp-2c1f] {len(T_VALUES)} models (t={T_VALUES}) on {device}, {expected} samples", flush=True)
    started = time.perf_counter()
    seen = 0
    with torch.inference_mode():
        for batch_idx, batch in enumerate(loader):
            label = batch["label_raw"].to(device, dtype=torch.int64)
            valid = batch["valid_mask"].to(device)
            label_valid_9 = 9 * label[valid]
            views = batch["views"]  # [B, 10, 40, 128, 128]
            for s_idx in range(len(SCENARIOS)):
                optical = views[:, s_idx].to(device, non_blocking=True)
                for t, model in models.items():
                    pred = model(optical).argmax(dim=1) + 1
                    confusions[(t, s_idx)] += torch.bincount(label_valid_9 + pred[valid], minlength=81)
            seen += int(label.shape[0])
            if (batch_idx + 1) % 200 == 0 or seen == expected:
                el = time.perf_counter() - started
                rate = seen / max(el, 1e-6)
                eta = (expected - seen) / max(rate, 1e-6) / 60.0
                print(f"[interp-2c1f] {seen}/{expected} ({el:.1f}s, {rate:.1f} tiles/s, ETA {eta:.1f} min)", flush=True)

    elapsed = time.perf_counter() - started
    rows = []
    for t in T_VALUES:
        scene_scores = {}
        pooled = np.zeros((9, 9), dtype=np.int64)
        for s_idx, (scene, cseed) in enumerate(SCENARIOS):
            cm = confusions[(t, s_idx)].reshape(9, 9).cpu().numpy()
            scene_scores[scenario_key(scene, cseed)] = summarize(cm)
            if scene != "S0":
                pooled += cm
        across = {sc: float(np.mean([scene_scores[f"{sc}:{s}"]["forest_macro_f1"]
                                     for s in cloud.EVAL_CLOUD_SEEDS])) for sc in ("S1", "S2", "S3")}
        f_cloud = float(np.mean([scene_scores[f"{sc}:{s}"]["forest_macro_f1"]
                                 for sc in ("S1", "S2", "S3") for s in cloud.EVAL_CLOUD_SEEDS]))
        s0 = scene_scores["S0"]
        pooled_scores = summarize(pooled)
        row = {
            "t": t,
            "s0": round(_pct(s0["forest_macro_f1"]), 3),
            "s1": round(_pct(across["S1"]), 3),
            "s2": round(_pct(across["S2"]), 3),
            "s3": round(_pct(across["S3"]), 3),
            "f_cloud": round(_pct(f_cloud), 3),
            "s0_natural": round(_pct(s0["f1"][0]), 3),
            "s0_planted": round(_pct(s0["f1"][1]), 3),
            "s0_tree_crops": round(_pct(s0["f1"][2]), 3),
            "fcloud_planted": round(_pct(pooled_scores["f1"][1]), 3),
            "pass_gate": bool(_pct(s0["forest_macro_f1"]) >= 63.33 and _pct(f_cloud) >= 58.5),
        }
        rows.append(row)
        print(f"[interp] t={t:.2f} | S0={row['s0']:.3f} (plt={row['s0_planted']:.3f}) | "
              f"S1={row['s1']:.3f} S2={row['s2']:.3f} S3={row['s3']:.3f} | "
              f"F_cloud={row['f_cloud']:.3f} | pass={row['pass_gate']}", flush=True)

    fields = ("t", "s0", "s1", "s2", "s3", "f_cloud", "s0_natural", "s0_planted",
              "s0_tree_crops", "fcloud_planted", "pass_gate")
    write_csv(args.output / "interp_A_to_a02.csv", rows, fields)
    eligible = [r for r in rows if r["f_cloud"] >= 58.5]
    best_eligible = max(eligible, key=lambda r: r["s0"]) if eligible else None
    summary = {
        "protocol": "step2c1f_interp_A_to_a02_no_bn_recal",
        "split": "validation", "official_test_accessed": False,
        "cloud_haze_v2_sha256": cloud_sha,
        "ckpt_a": str(args.ckpt_a), "ckpt_a_sha256": file_sha256(args.ckpt_a),
        "ckpt_b": str(args.ckpt_b), "ckpt_b_sha256": file_sha256(args.ckpt_b),
        "samples": expected, "elapsed_seconds": round(elapsed, 1),
        "best_with_fcloud_ge_58_5": best_eligible,
        "any_pass_s0_ge_63_33_and_fcloud_ge_58_5": any(r["pass_gate"] for r in rows),
        "rows": rows,
    }
    write_json(args.output / "interp_A_to_a02.json", summary)
    print(json.dumps({"any_pass": summary["any_pass_s0_ge_63_33_and_fcloud_ge_58_5"],
                      "best_eligible": best_eligible}, indent=2), flush=True)


if __name__ == "__main__":
    main()
