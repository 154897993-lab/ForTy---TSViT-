"""Fast two-stage Step 2C-1F evaluator:
  Stage 1 (~3.5 min): S0-only scan on full val_19661 across all saved epochs
                      (+ epoch_last_recal.pt + optional same-basin WiSE-FT t points).
  Stage 2 (~22 min):  Single-pass S0 + S1-S3 cloud eval ONLY on candidates that
                      achieve S0 >= 63.33% (or top-2 S0 if none reach 63.33%).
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
WISEFT_TS = (0.3, 0.5, 0.7, 0.85)

sys.path.insert(0, str(REPO))
sys.path.insert(0, str(WORK / "scripts"))
import cloud_haze_v2 as cloud  # noqa: E402
from eval_single_fast_2c1 import Args, CloudScenesDataset  # noqa: E402
from eval_v72 import SCENARIOS, scenario_key  # noqa: E402
from forty_adapter import flatten_s2  # noqa: E402
from metrics_reference import summarize  # noqa: E402
from v72_data import file_sha256  # noqa: E402
from v72_eval_common import (  # noqa: E402
    build_forest_unet, load_checkpoint, require_frozen_cloud, validation_data, write_csv, write_json,
)


def _pct(v):
    return None if v is None else float(v) * 100.0


def interp_state(sa: dict, sb: dict, t: float) -> dict:
    return {k: (((1.0 - t) * sa[k].float() + t * sb[k].float()).to(sa[k].dtype)
                if sa[k].is_floating_point() else sb[k].clone())
            for k in sa}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train-dir", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--wiseft-anchor", type=Path, default=None,
                   help="If set, also include same-basin WiSE-FT (A <-> epoch_last_recal) at t in (0.3,0.5,0.7,0.85)")
    p.add_argument("--s0-threshold", type=float, default=63.33)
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

    # Collect candidate models
    candidates = []  # (name, model, meta_dict)
    for path in sorted(args.train_dir.glob("epoch_*.pt"),
                       key=lambda x: (999 if "recal" in x.stem else int(x.stem.split("_")[1]))):
        m, _ = load_checkpoint(path, norm.sha256)
        m.to(device).eval()
        candidates.append((path.stem, m, {"source": str(path), "sha256": file_sha256(path)}))

    if args.wiseft_anchor is not None:
        recal_ckpt = args.train_dir / "epoch_last_recal.pt"
        if not recal_ckpt.is_file():
            recal_ckpt = sorted(args.train_dir.glob("epoch_*.pt"))[-1]
        sa = torch.load(args.wiseft_anchor, map_location="cpu", weights_only=True)["state_dict"]
        sb_full = torch.load(recal_ckpt, map_location="cpu", weights_only=True)
        sb = sb_full["state_dict"]
        bc = sb_full["model_config"]["base_channels"]
        for t in WISEFT_TS:
            m = build_forest_unet(bc)
            m.load_state_dict(interp_state(sa, sb, t), strict=True)
            m.to(device).eval()
            candidates.append((f"wiseft_t{t:.2f}", m, {"source": f"wiseft({args.wiseft_anchor.name},{recal_ckpt.name},t={t})", "t": t}))

    # --- STAGE 1: S0-only scan (~3.5 min) ---
    print(f"[stage1-s0] scanning {len(candidates)} candidates on val_19661 S0 only...", flush=True)
    s0_loader = DataLoader(base_dataset, batch_size=32, shuffle=False,
                           num_workers=args.workers, pin_memory=False, prefetch_factor=2)
    s0_cms = {name: torch.zeros(81, dtype=torch.int64, device=device) for name, _, _ in candidates}
    t0 = time.perf_counter()
    seen = 0
    with torch.inference_mode():
        for batch in s0_loader:
            x = flatten_s2(batch["s2_clean"]).to(device, non_blocking=True)
            label = batch["label_raw"].to(device, dtype=torch.int64)
            valid = batch["valid_mask"].to(device)
            lv9 = 9 * label[valid]
            for name, m, _ in candidates:
                pred = m(x).argmax(dim=1) + 1
                s0_cms[name] += torch.bincount(lv9 + pred[valid], minlength=81)
            seen += int(label.shape[0])
    s0_elapsed = time.perf_counter() - t0
    print(f"[stage1-s0] finished {seen} samples in {s0_elapsed:.1f}s", flush=True)

    s0_rows = []
    for name, _, meta in candidates:
        cm = s0_cms[name].reshape(9, 9).cpu().numpy()
        sc = summarize(cm)
        row = {
            "name": name,
            "s0": round(_pct(sc["forest_macro_f1"]), 3),
            "s0_natural": round(_pct(sc["f1"][0]), 3),
            "s0_planted": round(_pct(sc["f1"][1]), 3),
            "s0_tree_crops": round(_pct(sc["f1"][2]), 3),
            "pass_s0": bool(_pct(sc["forest_macro_f1"]) >= args.s0_threshold),
            "source": meta["source"],
        }
        s0_rows.append(row)
        print(f"[s0] {name:18s} | S0={row['s0']:.3f} (nat={row['s0_natural']:.3f} plt={row['s0_planted']:.3f} trc={row['s0_tree_crops']:.3f}) | pass_s0={row['pass_s0']}", flush=True)

    write_csv(args.output / "s0_screen.csv", s0_rows,
              ("name", "s0", "s0_natural", "s0_planted", "s0_tree_crops", "pass_s0", "source"))
    write_json(args.output / "s0_screen.json", {
        "split": "validation", "official_test_accessed": False,
        "cloud_haze_v2_sha256": cloud_sha, "samples": expected,
        "elapsed_seconds": round(s0_elapsed, 1), "rows": s0_rows,
    })

    # Select candidates for Stage 2 S1-S3 cloud eval: all passing S0 >= threshold (or top-2 if none)
    passing_names = {r["name"] for r in s0_rows if r["pass_s0"]}
    if not passing_names:
        top2 = sorted(s0_rows, key=lambda r: r["s0"], reverse=True)[:2]
        passing_names = {r["name"] for r in top2}
        print(f"[stage2] no candidate reached S0>={args.s0_threshold}; evaluating top-2 S0 for diagnostics: {sorted(passing_names)}", flush=True)
    else:
        print(f"[stage2] evaluating {len(passing_names)} S0-passing candidates on S0+S1-S3: {sorted(passing_names)}", flush=True)

    selected = [(n, m, meta) for n, m, meta in candidates if n in passing_names]
    # Free unused models
    for n, m, _ in candidates:
        if n not in passing_names:
            del m
    torch.cuda.empty_cache()

    # --- STAGE 2: Single-pass S0 + S1-S3 eval on selected candidates ---
    confusions = {(name, s_idx): torch.zeros(81, dtype=torch.int64, device=device)
                  for name, _, _ in selected for s_idx in range(len(SCENARIOS))}
    cloud_loader = DataLoader(CloudScenesDataset(base_dataset, norm), batch_size=args.batch_size,
                              shuffle=False, num_workers=args.workers, pin_memory=False, prefetch_factor=1)
    t1 = time.perf_counter()
    seen = 0
    with torch.inference_mode():
        for batch_idx, batch in enumerate(cloud_loader):
            label = batch["label_raw"].to(device, dtype=torch.int64)
            valid = batch["valid_mask"].to(device)
            lv9 = 9 * label[valid]
            views = batch["views"]
            for s_idx in range(len(SCENARIOS)):
                optical = views[:, s_idx].to(device, non_blocking=True)
                for name, m, _ in selected:
                    pred = m(optical).argmax(dim=1) + 1
                    confusions[(name, s_idx)] += torch.bincount(lv9 + pred[valid], minlength=81)
            seen += int(label.shape[0])
            if (batch_idx + 1) % 200 == 0 or seen == expected:
                el = time.perf_counter() - t1
                rate = seen / max(el, 1e-6)
                eta = (expected - seen) / max(rate, 1e-6) / 60.0
                print(f"[stage2-cloud] {seen}/{expected} ({el:.1f}s, {rate:.1f} tiles/s, ETA {eta:.1f} min)", flush=True)

    cloud_elapsed = time.perf_counter() - t1
    cloud_rows = []
    for name, _, meta in selected:
        scene_scores = {}
        pooled = np.zeros((9, 9), dtype=np.int64)
        for s_idx, (scene, cseed) in enumerate(SCENARIOS):
            cm = confusions[(name, s_idx)].reshape(9, 9).cpu().numpy()
            scene_scores[scenario_key(scene, cseed)] = summarize(cm)
            if scene != "S0":
                pooled += cm
        across = {sc: float(np.mean([scene_scores[f"{sc}:{s}"]["forest_macro_f1"]
                                     for s in cloud.EVAL_CLOUD_SEEDS])) for sc in ("S1", "S2", "S3")}
        f_cloud = float(np.mean([scene_scores[f"{sc}:{s}"]["forest_macro_f1"]
                                 for sc in ("S1", "S2", "S3") for s in cloud.EVAL_CLOUD_SEEDS]))
        s0 = scene_scores["S0"]
        ps = summarize(pooled)
        row = {
            "name": name,
            "s0": round(_pct(s0["forest_macro_f1"]), 3),
            "s1": round(_pct(across["S1"]), 3),
            "s2": round(_pct(across["S2"]), 3),
            "s3": round(_pct(across["S3"]), 3),
            "f_cloud": round(_pct(f_cloud), 3),
            "s0_natural": round(_pct(s0["f1"][0]), 3),
            "s0_planted": round(_pct(s0["f1"][1]), 3),
            "s0_tree_crops": round(_pct(s0["f1"][2]), 3),
            "fcloud_planted": round(_pct(ps["f1"][1]), 3),
            "pass_both": bool(_pct(s0["forest_macro_f1"]) >= 63.33 and _pct(f_cloud) >= 58.5),
            "source": meta["source"],
        }
        cloud_rows.append(row)
        print(f"[cloud] {name:18s} | S0={row['s0']:.3f} (plt={row['s0_planted']:.3f}) | "
              f"S1={row['s1']:.3f} S2={row['s2']:.3f} S3={row['s3']:.3f} | "
              f"F_cloud={row['f_cloud']:.3f} (plt={row['fcloud_planted']:.3f}) | PASS={row['pass_both']}", flush=True)

    write_csv(args.output / "cloud_eval_passing.csv", cloud_rows,
              ("name", "s0", "s1", "s2", "s3", "f_cloud", "s0_natural", "s0_planted",
               "s0_tree_crops", "fcloud_planted", "pass_both", "source"))
    write_json(args.output / "cloud_eval_passing.json", {
        "split": "validation", "official_test_accessed": False,
        "cloud_haze_v2_sha256": cloud_sha, "samples": expected,
        "elapsed_seconds": round(cloud_elapsed, 1),
        "any_pass": any(r["pass_both"] for r in cloud_rows),
        "rows": cloud_rows,
    })
    print(json.dumps({"any_pass": any(r["pass_both"] for r in cloud_rows), "count": len(cloud_rows)}), flush=True)


if __name__ == "__main__":
    main()
