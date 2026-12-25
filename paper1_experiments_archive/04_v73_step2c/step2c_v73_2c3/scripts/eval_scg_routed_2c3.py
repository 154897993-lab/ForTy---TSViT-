"""Track 2 cross-engine SCG check for M2 gate + A / CAC* hard routing.

Reuses the 4-worker ScgScenesDataset from eval_scg_gated_2c3.py and the stock
eval_scg_v72 block writer.  Every SCG cloudy view is routed at tau = 0.5 by the
frozen M2 gate; the payload additionally records what fraction of SCG cloud
views the M2 gate sends to CAC* (the core cross-engine over-fitting evidence).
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

WORK = Path("/home/ubuntu/paper1-v72/step2c_v73_2c3")
REPO = WORK / "repo"
SCRIPTS = WORK / "scripts"
INPUTS = Path("/home/ubuntu/paper1-v72/step2a_seed20261113/inputs")
DATA_ROOT = Path("/opt/dlami/nvme/paper1-v72-step2a/data_npz")
VAL_SHA256 = "9e9f41aa8b3777654bf44f20ea3abecd3e509706541ea4ed33e8caef7ed24ac3"
SCG_ROWS = 4989

sys.path.insert(0, str(REPO))
sys.path.insert(0, str(SCRIPTS))

import cloud_haze_v2 as cloud  # noqa: E402
from eval_scg_v72 import (  # noqa: E402
    BLOCK_FILE, SCG_COMMIT, SCG_OPTIONS, block_rows, load_scg, scg_view,
)
from eval_scg_gated_2c3 import ScgScenesDataset  # noqa: E402
from eval_gated_fast_2c3 import (  # noqa: E402
    Args, FastMetricsGPU, gpu_boundary_labels, load_gated_checkpoint,
)
from eval_track2_routed_2c3 import routed_forward  # noqa: E402
from v72_data import file_sha256  # noqa: E402
from v72_eval_common import (  # noqa: E402
    RUN_GROUPS, eval_metadata, load_checkpoint, require_frozen_cloud,
    validation_data, write_csv, write_json,
)
from v72_metrics import metric_definitions  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gate-checkpoint", type=Path, required=True)
    p.add_argument("--expert-a", type=Path,
                   default=Path("/home/ubuntu/paper1-v72/step2a_seed20261113/train/A/best.pt"))
    p.add_argument("--expert-cac", type=Path,
                   default=Path("/home/ubuntu/paper1-v72/step2c_v73_2c1/train/"
                                "Step2_FT_fromA02_a01_g05_mu0_5ep_seed20261113/epoch_5.pt"))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--val-manifest", type=Path, default=INPUTS / "validation_manifest.csv")
    p.add_argument("--norm-stats", type=Path, default=INPUTS / "norm_stats.json")
    p.add_argument("--data-root", type=Path, default=DATA_ROOT)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--check-samples", type=int, default=3)
    p.add_argument("--tau", type=float, default=0.5)
    args = p.parse_args()

    if not 0.0 < args.tau < 1.0:
        raise ValueError(f"tau must lie in (0,1), got {args.tau}")
    require_frozen_cloud()
    if file_sha256(args.val_manifest) != VAL_SHA256:
        raise RuntimeError("validation_manifest.csv hash changed")
    add_cloud, version = load_scg()
    device = torch.device(args.device)

    data_args = Args(val_manifest=args.val_manifest, norm_stats=args.norm_stats,
                     data_root=args.data_root, storage="tar_npz", scale_mode="reflectance",
                     skip_sha256_check=True, batch_size=args.batch_size,
                     workers=args.workers, device=args.device)
    norm, base_dataset, blocks = validation_data(data_args, need_blocks=True)
    expected = len(base_dataset)
    if expected != 19661:
        raise RuntimeError(f"Validation count mismatch: {expected}")

    checked = []
    for idx in range(args.check_samples):
        item = base_dataset[idx]
        sid = item["id"]
        x = item["s2_clean_ref"].numpy() if isinstance(item["s2_clean_ref"], torch.Tensor) else item["s2_clean_ref"]
        o = item["obs_mask"].numpy() if isinstance(item["obs_mask"], torch.Tensor) else item["obs_mask"]
        for seed in cloud.EVAL_CLOUD_SEEDS:
            y, season, mask = scg_view(add_cloud, x, o, sid, seed)
            again, same_season, second_mask = scg_view(add_cloud, x, o, sid, seed)
            delta = float(np.max(np.abs(y - again)))
            mask_delta = float(np.max(np.abs(mask - second_mask)))
            if same_season != season or delta != 0 or mask_delta != 0:
                raise ValueError("SatelliteCloudGenerator replay is not deterministic")
            checked.append({
                "sample_id": sid, "seed": seed, "season": cloud.SEASONS[season],
                "cloud_max_abs_delta": delta, "mask_max_abs_delta": mask_delta,
                "changed_observed_values": int(np.count_nonzero(y[o] != x[o])),
                "mask_max": float(mask.max()),
            })
    base_dataset.close()

    gate_model, gate_ckpt = load_gated_checkpoint(args.gate_checkpoint, norm.sha256)
    expert_a_sha = file_sha256(args.expert_a)
    if expert_a_sha != gate_ckpt["a_checkpoint_sha256"]:
        raise ValueError("expert A SHA-256 does not match the A checkpoint recorded by M2")
    gate_model.to(device).eval()
    expert_a = gate_model.backbone_a
    expert_a.eval()

    expert_cac, cac_ckpt = load_checkpoint(args.expert_cac, norm.sha256)
    if cac_ckpt["group"] not in RUN_GROUPS:
        raise ValueError(f"Unexpected CAC* group: {cac_ckpt['group']!r}")
    if cac_ckpt["model_config"] != gate_ckpt["adapter_config"]["model_config"]:
        raise ValueError("CAC* model_config differs from the frozen A configuration")
    expert_cac = expert_cac.to(device).eval()
    for model in (gate_model, expert_a, expert_cac):
        for param in model.parameters():
            param.requires_grad_(False)

    meta_args = Args(val_manifest=args.val_manifest, norm_stats=args.norm_stats,
                     checkpoint=args.gate_checkpoint)
    meta = eval_metadata(meta_args, gate_ckpt, "SatelliteCloudGenerator")
    meta.update({
        "track": "track2_m2_gate_hard_route_scg",
        "routing_tau": args.tau,
        "gate_checkpoint": str(args.gate_checkpoint),
        "gate_checkpoint_sha256": file_sha256(args.gate_checkpoint),
        "expert_a_checkpoint": str(args.expert_a),
        "expert_a_checkpoint_sha256": expert_a_sha,
        "expert_cac_checkpoint": str(args.expert_cac),
        "expert_cac_checkpoint_sha256": file_sha256(args.expert_cac),
        "expert_cac_group": cac_ckpt["group"],
        "expert_cac_epoch": cac_ckpt["epoch"],
        "routing": "clean (g < tau) -> A; cloud (g >= tau) -> CAC*",
    })

    metrics = {cseed: FastMetricsGPU(device) for cseed in cloud.EVAL_CLOUD_SEEDS}
    routed_counts = {cseed: 0 for cseed in cloud.EVAL_CLOUD_SEEDS}
    totals = {cseed: 0 for cseed in cloud.EVAL_CLOUD_SEEDS}
    loader = DataLoader(ScgScenesDataset(base_dataset, norm), batch_size=args.batch_size,
                        shuffle=False, num_workers=args.workers, pin_memory=False,
                        prefetch_factor=1)
    started = time.perf_counter()
    seen = 0
    with torch.inference_mode():
        for bidx, batch in enumerate(loader):
            ids = batch["id"].tolist()
            block_ids = [blocks[sid] for sid in ids]
            label = batch["label_raw"].to(device, dtype=torch.int64)
            valid = batch["valid_mask"].to(device)
            bsz = label.shape[0]
            sample_offsets = (torch.arange(bsz, device=device, dtype=torch.int64) * 81)[:, None, None]
            target_b = gpu_boundary_labels(label, valid)
            views = batch["views"]
            for s_idx, cseed in enumerate(cloud.EVAL_CLOUD_SEEDS):
                optical = views[:, s_idx].to(device, non_blocking=True)
                logits, _, is_cloud = routed_forward(
                    gate_model.gate, expert_a, expert_cac, optical, args.tau)
                if not bool(torch.isfinite(logits).all()):
                    raise RuntimeError("Non-finite routed SCG logits")
                routed_counts[cseed] += int(is_cloud.sum().item())
                totals[cseed] += bsz
                conf, idx_pred = logits.softmax(dim=1).max(dim=1)
                metrics[cseed].add_batch(idx_pred + 1, conf, label, valid,
                                         target_b, block_ids, sample_offsets)
            seen += bsz
            if (bidx + 1) % 200 == 0 or seen == expected:
                el = time.perf_counter() - started
                print(f"[track2-scg] {seen}/{expected} ({el:.1f}s, "
                      f"{seen/max(el,1e-6):.1f} tiles/s)", flush=True)

    if seen != expected:
        raise RuntimeError(f"Only processed {seen}/{expected} SCG tiles")

    try:
        gate_model(torch.zeros((1, 44, 128, 128), device=device))
    except ValueError:
        rejects_mask = True
    else:
        rejects_mask = False
    if not rejects_mask:
        raise ValueError("Gate model did not reject 44-channel input")

    stock_metrics = {cseed: m.to_stock_metrics() for cseed, m in metrics.items()}
    results = {str(cseed): m.report() for cseed, m in stock_metrics.items()}
    f1 = [row["forest_macro_f1"] for row in results.values()]
    rows = block_rows(stock_metrics)
    if len(rows) != SCG_ROWS:
        raise RuntimeError(f"Expected {SCG_ROWS} SCG rows, got {len(rows)}")

    total_routed = int(sum(routed_counts.values()))
    total_views = int(sum(totals.values()))
    per_seed = {
        str(seed): {
            "total": int(totals[seed]),
            "routed_to_cac_count": int(routed_counts[seed]),
            "routed_to_cac_pct": 100.0 * routed_counts[seed] / max(1, totals[seed]),
        }
        for seed in cloud.EVAL_CLOUD_SEEDS
    }
    scg_routed_pct = 100.0 * total_routed / max(1, total_views)

    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output / BLOCK_FILE, rows, tuple(rows[0].keys()))
    payload = {
        **meta,
        "scg_commit": SCG_COMMIT, "scg_version": version,
        "scenario": "one independent cloudy season; not an S1/S2/S3 replica",
        "cloud_options": SCG_OPTIONS, "eval_cloud_seeds": list(cloud.EVAL_CLOUD_SEEDS),
        "zero_finetuning": True, "passed": True, "finite_logits": True,
        "obs_zeroing_verified": True, "optical_input_channels": 40,
        "rejects_44_channel_input": rejects_mask,
        "samples": seen, "reproducibility": checked, "metrics": results,
        "metric_definitions": metric_definitions(),
        "mean_forest_macro_f1_across_cloud_seeds": float(np.mean(f1)) if None not in f1 else None,
        "block_unit": "1-degree block", "block_definition": "V==1 pixels grouped by manifest block_id",
        "block_summary": BLOCK_FILE, "block_count": len(rows),
        "reference_scg_metrics_match": False,
        "scg_routed_to_cloud_count": total_routed,
        "scg_routed_to_cloud_total": total_views,
        "scg_routed_to_cloud_pct": scg_routed_pct,
        "routing": {
            "tau": args.tau,
            "rule": "clean (g < tau) -> A; cloud (g >= tau) -> CAC*",
            "scg_routed_to_cloud_count": total_routed,
            "scg_routed_to_cloud_total": total_views,
            "scg_routed_to_cloud_pct": scg_routed_pct,
            "per_seed": per_seed,
            "gate_checkpoint_sha256": meta["gate_checkpoint_sha256"],
            "expert_a_checkpoint_sha256": expert_a_sha,
            "expert_cac_checkpoint_sha256": meta["expert_cac_checkpoint_sha256"],
        },
    }
    write_json(args.output / "scg_interface_check.json", payload)
    print(json.dumps({
        "checkpoint": str(args.gate_checkpoint), "samples": seen, "blocks": len(rows),
        "scg_mean_f1": round(payload["mean_forest_macro_f1_across_cloud_seeds"] * 100.0, 3),
        "scg_routed_to_cloud_count": total_routed,
        "scg_routed_to_cloud_total": total_views,
        "scg_routed_to_cloud_pct": round(scg_routed_pct, 6),
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
