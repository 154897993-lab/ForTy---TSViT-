"""Track 2: M2 image-level gate + single-expert hard routing on val_19661.

Routing rule (fixed tau = 0.5 for the main result):
    g <  tau  -> clean expert A
    g >= tau  -> cloud expert 2C-2 CAC*

The pass reuses the 4-worker CloudScenesDataset and GPU FastMetricsGPU from
eval_gated_fast_2c3.py, so the S0/S1-S3 outputs are byte-for-byte compatible
with the stock eval_v72 writer.  The gate is loaded from the frozen M2
epoch_12 checkpoint (only gate.* is used); expert A is the exact A backbone
recorded by that checkpoint, and expert CAC* is loaded read-only from the
2C-2 checkpoint.

routing_stats.json records:
  * clean S0 misrouted-to-CAC* count / rate (acceptance threshold < 0.5%);
  * cloud S1/S2/S3 misrouted-to-A count / rate (total and per scene);
  * a zero-cost tau in {0.3, 0.5, 0.7, 0.9} diagnostic table from the same g
    vectors.  The main result stays locked at tau = 0.5.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import torch
from torch.utils.data import DataLoader

WORK = Path("/home/ubuntu/paper1-v72/step2c_v73_2c3")
REPO = WORK / "repo"
SCRIPTS = WORK / "scripts"
INPUTS = Path("/home/ubuntu/paper1-v72/step2a_seed20261113/inputs")
DATA_ROOT = Path("/opt/dlami/nvme/paper1-v72-step2a/data_npz")
VAL_SHA256 = "9e9f41aa8b3777654bf44f20ea3abecd3e509706541ea4ed33e8caef7ed24ac3"

sys.path.insert(0, str(REPO))
sys.path.insert(0, str(SCRIPTS))

import cloud_haze_v2 as cloud  # noqa: E402
from eval_v72 import SCENARIOS, write_evaluation  # noqa: E402
from eval_gated_fast_2c3 import (  # noqa: E402
    Args, CloudScenesDataset, FastMetricsGPU, gpu_boundary_labels,
    load_gated_checkpoint, scenario_label,
)
from v72_data import file_sha256  # noqa: E402
from v72_eval_common import (  # noqa: E402
    RUN_GROUPS, eval_metadata, load_checkpoint, require_frozen_cloud, validation_data,
)

TAU_SWEEP = (0.3, 0.5, 0.7, 0.9)


@torch.inference_mode()
def routed_forward(gate, expert_a, expert_cac, x: torch.Tensor, tau: float = 0.5):
    """Strict single-expert forward: each expert sees only its routed subset."""
    if x.ndim != 4 or x.shape[1] != 40:
        raise ValueError(f"Expected [B,40,H,W], got {tuple(x.shape)}")
    _, g = gate(x)                       # [B, 1, 1, 1]
    is_cloud = (g.reshape(-1) >= tau)    # [B] bool
    logits = torch.empty((x.shape[0], 8, x.shape[2], x.shape[3]),
                         device=x.device, dtype=torch.float32)
    idx_clean = torch.nonzero(~is_cloud, as_tuple=False).reshape(-1)
    idx_cloud = torch.nonzero(is_cloud, as_tuple=False).reshape(-1)
    if idx_clean.numel() > 0:
        logits[idx_clean] = expert_a(x[idx_clean]).float()
    if idx_cloud.numel() > 0:
        logits[idx_cloud] = expert_cac(x[idx_cloud]).float()
    return logits, g.reshape(-1), is_cloud


def _tensor_stats(g: torch.Tensor) -> dict:
    return {
        "n": int(g.numel()),
        "mean": float(g.mean().item()),
        "p05": float(torch.quantile(g, 0.05).item()),
        "p95": float(torch.quantile(g, 0.95).item()),
        "min": float(g.min().item()),
        "max": float(g.max().item()),
    }


def build_routing_stats(g_by_key: dict, tau: float) -> dict:
    clean_g = g_by_key[("S0", None)]
    clean_total = int(clean_g.numel())
    clean_mis = int((clean_g >= tau).sum().item())

    cloud_keys = [k for k in g_by_key if k[0] in ("S1", "S2", "S3")]
    cloud_all = torch.cat([g_by_key[k] for k in cloud_keys])
    cloud_total = int(cloud_all.numel())
    cloud_mis = int((cloud_all < tau).sum().item())

    per_scenario = {}
    for key, g in g_by_key.items():
        n = int(g.numel())
        name = scenario_label(key)
        if key[0] == "S0":
            mis = int((g >= tau).sum().item())
            per_scenario[name] = {
                "total": n,
                "misrouted_to_cac_count": mis,
                "misrouted_to_cac_rate_pct": 100.0 * mis / max(1, n),
            }
        else:
            mis = int((g < tau).sum().item())
            per_scenario[name] = {
                "total": n,
                "misrouted_to_a_count": mis,
                "misrouted_to_a_rate_pct": 100.0 * mis / max(1, n),
                "routed_to_cac_count": n - mis,
                "routed_to_cac_pct": 100.0 * (n - mis) / max(1, n),
            }

    per_scene = {}
    for scene in ("S1", "S2", "S3"):
        g_scene = torch.cat([g for k, g in g_by_key.items() if k[0] == scene])
        n = int(g_scene.numel())
        mis = int((g_scene < tau).sum().item())
        per_scene[scene] = {
            "total": n,
            "misrouted_count": mis,
            "misrouted_rate_pct": 100.0 * mis / max(1, n),
            "routed_to_cac_count": n - mis,
            "routed_to_cac_pct": 100.0 * (n - mis) / max(1, n),
        }

    tau_table = {}
    for t in TAU_SWEEP:
        c_mis = int((clean_g >= t).sum().item())
        cld_mis = int((cloud_all < t).sum().item())
        scene_rows = {}
        for scene in ("S1", "S2", "S3"):
            g_scene = torch.cat([g for k, g in g_by_key.items() if k[0] == scene])
            n = int(g_scene.numel())
            mis = int((g_scene < t).sum().item())
            scene_rows[scene] = {
                "misrouted_count": mis,
                "misrouted_rate_pct": 100.0 * mis / max(1, n),
            }
        tau_table[f"{t:.1f}"] = {
            "tau": t,
            "clean_misrouted_count": c_mis,
            "clean_misrouted_rate_pct": 100.0 * c_mis / max(1, clean_total),
            "cloud_misrouted_count": cld_mis,
            "cloud_misrouted_rate_pct": 100.0 * cld_mis / max(1, cloud_total),
            "per_scene": scene_rows,
        }

    return {
        "split": "validation",
        "official_test_accessed": False,
        "routing_rule": "clean if g < tau (expert A); cloud if g >= tau (expert CAC*)",
        "main_tau": tau,
        "clean_total": clean_total,
        "clean_misrouted_count": clean_mis,
        "clean_misrouted_rate_pct": 100.0 * clean_mis / max(1, clean_total),
        "cloud_total": cloud_total,
        "cloud_misrouted_count": cloud_mis,
        "cloud_misrouted_rate_pct": 100.0 * cloud_mis / max(1, cloud_total),
        "per_scene": per_scene,
        "per_scenario": per_scenario,
        "tau_table": tau_table,
        "gate_stats": {scenario_label(k): _tensor_stats(g) for k, g in g_by_key.items()},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gate-checkpoint", type=Path, required=True,
                        help="M2 multiscale checkpoint; only its gate is used")
    parser.add_argument("--expert-a", type=Path,
                        default=Path("/home/ubuntu/paper1-v72/step2a_seed20261113/train/A/best.pt"))
    parser.add_argument("--expert-cac", type=Path,
                        default=Path("/home/ubuntu/paper1-v72/step2c_v73_2c1/train/"
                                     "Step2_FT_fromA02_a01_g05_mu0_5ep_seed20261113/epoch_5.pt"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--val-manifest", type=Path, default=INPUTS / "validation_manifest.csv")
    parser.add_argument("--norm-stats", type=Path, default=INPUTS / "norm_stats.json")
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--tau", type=float, default=0.5)
    args = parser.parse_args()

    if not 0.0 < args.tau < 1.0:
        raise ValueError(f"tau must lie in (0,1), got {args.tau}")
    require_frozen_cloud()
    if file_sha256(args.val_manifest) != VAL_SHA256:
        raise RuntimeError("validation_manifest.csv hash changed")
    device = torch.device(args.device)

    data_args = Args(val_manifest=args.val_manifest, norm_stats=args.norm_stats,
                     data_root=args.data_root, storage="tar_npz", scale_mode="reflectance",
                     skip_sha256_check=True, batch_size=args.batch_size,
                     workers=args.workers, device=args.device)
    norm, base_dataset, blocks = validation_data(data_args, need_blocks=True)
    expected = len(base_dataset)
    if expected != 19661:
        raise RuntimeError(f"Validation count mismatch: {expected}")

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
    meta = eval_metadata(meta_args, gate_ckpt, "cloud_haze_v2")
    meta.update({
        "track": "track2_m2_gate_hard_route",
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

    metrics = {key: FastMetricsGPU(device) for key in SCENARIOS}
    g_chunks = defaultdict(list)
    loader = DataLoader(CloudScenesDataset(base_dataset, norm), batch_size=args.batch_size,
                        shuffle=False, num_workers=args.workers, pin_memory=False,
                        prefetch_factor=1)
    started = time.perf_counter()
    seen = 0
    with torch.inference_mode():
        for batch_idx, batch in enumerate(loader):
            ids = batch["id"].tolist()
            block_ids = [blocks[sid] for sid in ids]
            label = batch["label_raw"].to(device, dtype=torch.int64)
            valid = batch["valid_mask"].to(device)
            bsz = label.shape[0]
            sample_offsets = (torch.arange(bsz, device=device, dtype=torch.int64) * 81)[:, None, None]
            target_b = gpu_boundary_labels(label, valid)
            views = batch["views"]
            for s_idx, scen_key in enumerate(SCENARIOS):
                optical = views[:, s_idx].to(device, non_blocking=True)
                logits, g_flat, _ = routed_forward(
                    gate_model.gate, expert_a, expert_cac, optical, args.tau)
                if not bool(torch.isfinite(logits).all()):
                    raise RuntimeError(f"Non-finite logits on {scen_key}")
                g_chunks[scen_key].append(g_flat.float().cpu())
                conf, idx_pred = logits.softmax(dim=1).max(dim=1)
                metrics[scen_key].add_batch(idx_pred + 1, conf, label, valid,
                                            target_b, block_ids, sample_offsets)
            seen += bsz
            if (batch_idx + 1) % 200 == 0 or seen == expected:
                el = time.perf_counter() - started
                rate = seen / max(el, 1e-6)
                eta = (expected - seen) / max(rate, 1e-6) / 60.0
                print(f"[track2-routed] {seen}/{expected} ({el:.1f}s, "
                      f"{rate:.1f} tiles/s, ETA {eta:.1f} min)", flush=True)

    if seen != expected:
        raise RuntimeError(f"Only processed {seen}/{expected} validation tiles")
    elapsed = time.perf_counter() - started
    stock_results = {k: v.to_stock_metrics() for k, v in metrics.items()}
    means = write_evaluation(args.output, meta, stock_results, samples=expected, elapsed=elapsed)

    g_by_key = {k: torch.cat(v) for k, v in g_chunks.items()}
    routing = build_routing_stats(g_by_key, args.tau)
    routing.update({
        "cloud_haze_v2_sha256": require_frozen_cloud(),
        "gate_checkpoint": str(args.gate_checkpoint),
        "gate_checkpoint_sha256": meta["gate_checkpoint_sha256"],
        "expert_a_checkpoint": str(args.expert_a),
        "expert_a_checkpoint_sha256": expert_a_sha,
        "expert_cac_checkpoint": str(args.expert_cac),
        "expert_cac_checkpoint_sha256": meta["expert_cac_checkpoint_sha256"],
        "expert_cac_group": cac_ckpt["group"],
        "expert_cac_epoch": cac_ckpt["epoch"],
    })
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "routing_stats.json").write_text(
        json.dumps(routing, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    summary_path = args.output / "eval_summary.json"
    payload = json.loads(summary_path.read_text(encoding="utf-8"))
    payload["routing_stats"] = routing
    summary_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
                            encoding="utf-8")

    print(json.dumps({
        "checkpoint": str(args.gate_checkpoint),
        "samples": expected,
        "elapsed_seconds": round(elapsed, 1),
        "metrics": means,
        "clean_misrouted_count": routing["clean_misrouted_count"],
        "clean_misrouted_rate_pct": routing["clean_misrouted_rate_pct"],
        "cloud_misrouted_count": routing["cloud_misrouted_count"],
        "cloud_misrouted_rate_pct": routing["cloud_misrouted_rate_pct"],
        "tau_table": routing["tau_table"],
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
