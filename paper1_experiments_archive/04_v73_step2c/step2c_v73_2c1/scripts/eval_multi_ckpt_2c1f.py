"""Single-pass fast S0 + S1-S3 evaluation of all saved epoch checkpoints in a 2C-1F FT run."""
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
from metrics_reference import summarize  # noqa: E402
from v72_data import file_sha256  # noqa: E402
from v72_eval_common import (  # noqa: E402
    load_checkpoint, require_frozen_cloud, validation_data, write_csv, write_json,
)


def _pct(v):
    return None if v is None else float(v) * 100.0


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train-dir", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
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
                     skip_sha256_check=True, batch_size=args.batch_size, workers=args.workers,
                     device=args.device)
    norm, base_dataset, _ = validation_data(data_args, need_blocks=False)
    expected = len(base_dataset)

    ckpts = sorted(args.train_dir.glob("epoch_*.pt"), key=lambda x: int(x.stem.split("_")[1]))
    if not ckpts:
        raise RuntimeError(f"No epoch_*.pt found in {args.train_dir}")

    models = []
    for path in ckpts:
        ep = int(path.stem.split("_")[1])
        m, _ = load_checkpoint(path, norm.sha256)
        m.to(device).eval()
        models.append((ep, path, file_sha256(path), m))

    confusions = {(ep, s_idx): torch.zeros(81, dtype=torch.int64, device=device)
                  for ep, _, _, _ in models for s_idx in range(len(SCENARIOS))}
    loader = DataLoader(CloudScenesDataset(base_dataset, norm), batch_size=args.batch_size,
                        shuffle=False, num_workers=args.workers, pin_memory=False, prefetch_factor=1)

    print(f"[eval-ft] {len(models)} epoch checkpoints on {device}, {expected} samples", flush=True)
    started = time.perf_counter()
    seen = 0
    with torch.inference_mode():
        for batch_idx, batch in enumerate(loader):
            label = batch["label_raw"].to(device, dtype=torch.int64)
            valid = batch["valid_mask"].to(device)
            label_valid_9 = 9 * label[valid]
            views = batch["views"]
            for s_idx in range(len(SCENARIOS)):
                optical = views[:, s_idx].to(device, non_blocking=True)
                for ep, _, _, model in models:
                    pred = model(optical).argmax(dim=1) + 1
                    confusions[(ep, s_idx)] += torch.bincount(label_valid_9 + pred[valid], minlength=81)
            seen += int(label.shape[0])
            if (batch_idx + 1) % 200 == 0 or seen == expected:
                el = time.perf_counter() - started
                rate = seen / max(el, 1e-6)
                eta = (expected - seen) / max(rate, 1e-6) / 60.0
                print(f"[eval-ft] {seen}/{expected} ({el:.1f}s, {rate:.1f} tiles/s, ETA {eta:.1f} min)", flush=True)

    elapsed = time.perf_counter() - started
    rows = []
    for ep, path, sha, _ in models:
        scene_scores = {}
        pooled = np.zeros((9, 9), dtype=np.int64)
        for s_idx, (scene, cseed) in enumerate(SCENARIOS):
            cm = confusions[(ep, s_idx)].reshape(9, 9).cpu().numpy()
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
            "epoch": ep,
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
            "checkpoint": str(path), "sha256": sha,
        }
        rows.append(row)
        print(f"[eval-ft] ep={ep} | S0={row['s0']:.3f} (plt={row['s0_planted']:.3f}) | "
              f"S1={row['s1']:.3f} S2={row['s2']:.3f} S3={row['s3']:.3f} | "
              f"F_cloud={row['f_cloud']:.3f} | pass={row['pass_gate']}", flush=True)

    fields = ("epoch", "s0", "s1", "s2", "s3", "f_cloud", "s0_natural", "s0_planted",
              "s0_tree_crops", "fcloud_planted", "pass_gate", "checkpoint", "sha256")
    write_csv(args.output / "ft_epochs_eval.csv", rows, fields)
    eligible = [r for r in rows if r["s0"] >= 63.33]
    best_by_gate = max(eligible, key=lambda r: r["f_cloud"]) if eligible else None
    best_by_s0 = max(rows, key=lambda r: r["s0"])
    write_json(args.output / "ft_epochs_eval.json", {
        "protocol": "step2c1f_ft_epochs_eval_v1",
        "split": "validation", "official_test_accessed": False,
        "cloud_haze_v2_sha256": cloud_sha, "samples": expected,
        "elapsed_seconds": round(elapsed, 1),
        "any_pass_s0_ge_63_33_and_fcloud_ge_58_5": any(r["pass_gate"] for r in rows),
        "best_s0_ge_63_33_max_fcloud": best_by_gate,
        "best_clean_s0_only": best_by_s0,
        "rows": rows,
    })
    print(json.dumps({"any_pass": any(r["pass_gate"] for r in rows),
                      "best_by_gate": best_by_gate, "best_by_s0": best_by_s0}, indent=2), flush=True)


if __name__ == "__main__":
    main()
