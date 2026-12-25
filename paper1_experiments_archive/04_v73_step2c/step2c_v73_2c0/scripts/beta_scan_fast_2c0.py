"""Fast parallel U-CAC beta interpolation scan on full val_19661.

Uses 4 DataLoader workers to generate S1/S2/S3 x 3 cloud seeds in parallel,
evaluates beta in {0.0, 0.25, 0.5, 0.75} on GPU via torch.bincount, and reads
beta=1.0 directly from the completed 03_eval/CAC_seed*_epoch*/eval_summary.json.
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

WORK = Path("/home/ubuntu/paper1-v72/step2c_v73_2c0")
REPO = WORK / "repo"
INPUTS = Path("/home/ubuntu/paper1-v72/step2a_seed20261113/inputs")
DATA_ROOT = Path("/opt/dlami/nvme/paper1-v72-step2a/data_npz")
SEED_DIRS = {
    20261113: Path("/home/ubuntu/paper1-v72/step2a_seed20261113"),
    20261114: Path("/home/ubuntu/paper1-v72/step2b_seed20261114"),
    20261115: Path("/home/ubuntu/paper1-v72/step2b_seed20261115"),
}
VAL_SHA256 = "9e9f41aa8b3777654bf44f20ea3abecd3e509706541ea4ed33e8caef7ed24ac3"
BETAS = (0.0, 0.25, 0.5, 0.75, 1.0)

sys.path.insert(0, str(REPO))
sys.path.insert(0, str(WORK / "scripts"))
import cloud_haze_v2 as cloud  # noqa: E402
from eval_and_beta_fast_2c0 import Args, CloudScenesDataset, _pct, baseline_rows, read_json  # noqa: E402
from eval_v72 import SCENARIOS, scenario_key  # noqa: E402
from metrics_reference import summarize  # noqa: E402
from v72_data import file_sha256  # noqa: E402
from v72_eval_common import load_checkpoint, require_frozen_cloud, validation_data, write_csv, write_json  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selection", type=Path, default=WORK / "02_s0_scan" / "selection_2c0.json")
    parser.add_argument("--val-manifest", type=Path, default=INPUTS / "validation_manifest.csv")
    parser.add_argument("--norm-stats", type=Path, default=INPUTS / "norm_stats.json")
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", type=Path, default=WORK / "05_beta")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    require_frozen_cloud()
    if file_sha256(args.val_manifest) != VAL_SHA256:
        raise RuntimeError("validation_manifest.csv hash changed")
    device = torch.device(args.device)

    data_args = Args(val_manifest=args.val_manifest, norm_stats=args.norm_stats,
                     data_root=args.data_root, storage="tar_npz", scale_mode="reflectance",
                     skip_sha256_check=True, batch_size=args.batch_size, workers=args.workers,
                     device=args.device)
    norm, base_dataset, _ = validation_data(data_args, need_blocks=False)
    expected = len(base_dataset)

    selections = read_json(args.selection)["selections"]
    selected_cac = {int(r["seed"]): r for r in selections if r["group"] == "CAC"}
    seeds = sorted(selected_cac)
    if seeds != [20261113, 20261114, 20261115]:
        raise RuntimeError(f"Missing U-CAC selections: {seeds}")
    weights_manifest = list(csv.DictReader((WORK / "00_stage" / "weights_manifest_2c0.csv").open(encoding="utf8")))

    cac_info = {}
    for seed in seeds:
        sel = selected_cac[seed]
        epoch = int(sel["selected_epoch"])
        recal_path = Path(sel["checkpoint"])
        model, checkpoint = load_checkpoint(recal_path, norm.sha256, group="CAC")
        model.to(device).eval()

        matches = [w for w in weights_manifest if w["group"] == "CAC"
                   and int(w["seed"]) == seed and int(w["epoch"]) == epoch]
        if len(matches) != 1:
            raise RuntimeError(f"Expected 1 original checkpoint for CAC/{seed}/ep{epoch}")
        orig_state = torch.load(matches[0]["checkpoint"], map_location="cpu", weights_only=True)["state_dict"]
        clean_state = checkpoint["state_dict"]
        bns = [(name, m) for name, m in model.named_modules() if isinstance(m, torch.nn.BatchNorm2d)]
        if len(bns) != 18:
            raise RuntimeError(f"Expected 18 BN layers for CAC/{seed}")
        bn_stats = {
            name: (orig_state[f"{name}.running_mean"].to(device),
                   orig_state[f"{name}.running_var"].to(device),
                   clean_state[f"{name}.running_mean"].to(device),
                   clean_state[f"{name}.running_var"].to(device))
            for name, _ in bns
        }
        eval_summary = read_json(WORK / "03_eval" / f"CAC_seed{seed}_epoch{epoch:02d}" / "eval_summary.json")
        cac_info[seed] = {
            "epoch": epoch, "checkpoint_sha256": sel["checkpoint_sha256"],
            "model": model, "bns": bns, "bn_stats": bn_stats,
            "beta1_summary": eval_summary,
        }

    beta_confusions = {
        (seed, beta, s_idx): torch.zeros(81, dtype=torch.int64, device=device)
        for seed in seeds for beta in BETAS[:-1] for s_idx in range(len(SCENARIOS))
    }

    def set_beta(seed: int, beta: float) -> None:
        info = cac_info[seed]
        for name, module in info["bns"]:
            old_m, old_v, clean_m, clean_v = info["bn_stats"][name]
            module.running_mean.copy_((1.0 - beta) * old_m + beta * clean_m)
            module.running_var.copy_((1.0 - beta) * old_v + beta * clean_v)

    cloud_ds = CloudScenesDataset(base_dataset, norm)
    loader = DataLoader(cloud_ds, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.workers, pin_memory=False, prefetch_factor=1)

    print(f"[beta-fast] 3 U-CAC seeds x 4 betas (beta=1.0 reused from 03_eval) on {device}, "
          f"{expected} samples, batch_size={args.batch_size}, workers={args.workers}", flush=True)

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
                for seed in seeds:
                    model = cac_info[seed]["model"]
                    for beta in BETAS[:-1]:
                        set_beta(seed, beta)
                        pred = model(optical).argmax(dim=1) + 1
                        beta_confusions[(seed, beta, s_idx)] += torch.bincount(
                            label_valid_9 + pred[valid], minlength=81
                        )
            seen += int(label.shape[0])
            if (batch_idx + 1) % 100 == 0 or seen == expected:
                el = time.perf_counter() - started
                rate = seen / max(el, 1e-6)
                eta = (expected - seen) / max(rate, 1e-6) / 60.0
                print(f"[beta-fast] {seen}/{expected} ({el:.1f}s, {rate:.1f} tiles/s, ETA {eta:.1f} min)", flush=True)

    if seen != expected:
        raise RuntimeError(f"Scanned {seen} samples, expected {expected}")
    print(f"[beta-fast] finished in {time.perf_counter() - started:.1f}s", flush=True)

    per_seed = {}
    rows = []
    for seed in seeds:
        info = cac_info[seed]
        for beta in BETAS:
            scene_scores = {}
            pooled = np.zeros((9, 9), dtype=np.int64)
            cm_s0 = None
            for s_idx, (scene, cloud_seed) in enumerate(SCENARIOS):
                key = scenario_key(scene, cloud_seed)
                if beta == 1.0:
                    cm = np.asarray(info["beta1_summary"]["scenarios"][key]["confusion"], dtype=np.int64)
                else:
                    cm = beta_confusions[(seed, beta, s_idx)].reshape(9, 9).cpu().numpy()
                if scene == "S0":
                    cm_s0 = cm
                else:
                    pooled += cm
                scene_scores[key] = summarize(cm)
            across = {
                scene: float(np.mean([scene_scores[f"{scene}:{s}"]["forest_macro_f1"]
                                      for s in cloud.EVAL_CLOUD_SEEDS]))
                for scene in ("S1", "S2", "S3")
            }
            f_cloud = float(np.mean([scene_scores[f"{scene}:{s}"]["forest_macro_f1"]
                                     for scene in ("S1", "S2", "S3") for s in cloud.EVAL_CLOUD_SEEDS]))
            s0 = scene_scores["S0"]
            pooled_scores = summarize(pooled)
            row = {
                "point_type": "beta_scan", "seed": seed,
                "epoch": info["epoch"], "beta": beta,
                "s0": s0["forest_macro_f1"] * 100.0,
                "s1": across["S1"] * 100.0, "s2": across["S2"] * 100.0, "s3": across["S3"] * 100.0,
                "f_cloud": f_cloud * 100.0,
                "s0_f1_natural": _pct(s0["f1"][0]), "s0_f1_planted": _pct(s0["f1"][1]),
                "s0_f1_tree_crops": _pct(s0["f1"][2]),
                "fcloud_f1_natural": _pct(pooled_scores["f1"][0]),
                "fcloud_f1_planted": _pct(pooled_scores["f1"][1]),
                "fcloud_f1_tree_crops": _pct(pooled_scores["f1"][2]),
                "valid_pixels": int(cm_s0.sum()),
                "checkpoint_sha256": info["checkpoint_sha256"],
                "source_eval_summary": "",
            }
            rows.append(row)
        per_seed[seed] = rows[-len(BETAS):]
    rows.extend(row for seed in seeds for row in baseline_rows(seed))

    fields = ("point_type", "seed", "epoch", "beta", "s0", "s1", "s2", "s3", "f_cloud",
              "s0_f1_natural", "s0_f1_planted", "s0_f1_tree_crops",
              "fcloud_f1_natural", "fcloud_f1_planted", "fcloud_f1_tree_crops",
              "valid_pixels", "checkpoint_sha256", "source_eval_summary")
    write_csv(args.output / "ucac_beta_scan.csv", rows, fields)

    aggregate = {}
    for beta in BETAS:
        beta_rows = [r for r in rows if r["point_type"] == "beta_scan" and r["beta"] == beta]
        aggregate[str(beta)] = {
            "s0_mean": float(np.mean([r["s0"] for r in beta_rows])),
            "s0_sd": float(np.std([r["s0"] for r in beta_rows], ddof=1)),
            "f_cloud_mean": float(np.mean([r["f_cloud"] for r in beta_rows])),
            "f_cloud_sd": float(np.std([r["f_cloud"] for r in beta_rows], ddof=1)),
            "s0_f1_planted_mean": float(np.mean([r["s0_f1_planted"] for r in beta_rows])),
            "fcloud_f1_planted_mean": float(np.mean([r["fcloud_f1_planted"] for r in beta_rows])),
        }
    write_json(args.output / "ucac_beta_scan.json", {
        "protocol": "step2c0_ucac_beta_scan_v1", "betas": list(BETAS),
        "val_manifest_sha256": VAL_SHA256, "samples": expected,
        "metric_units": "percent", "f_cloud": "mean of nine cloudy scenario forest macro F1",
        "per_seed": {str(seed): per_seed[seed] for seed in seeds},
        "aggregate": aggregate,
    })
    print(json.dumps({"beta_aggregate": aggregate}), flush=True)


if __name__ == "__main__":
    main()
