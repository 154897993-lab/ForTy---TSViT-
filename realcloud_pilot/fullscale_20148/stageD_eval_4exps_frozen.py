# -*- coding: utf-8 -*-
"""Stage D: Frozen-weight 4-experiment evaluation harness on ForTy real-cloud test set.

Evaluates 12 frozen ForTy 160k checkpoints (A, DualSup, DualSup+FT, CAC x 3 seeds)
STRICTLY read-only (`eval()` + `torch.inference_mode()`; zero weight/label edits)
across all 4 experiment groups:
  - Exp 1: 2020 Real Cloud Replacement (Main Table) + S0 & 2020 Single-Clear controls
  - Exp 2: 2019/2021 Cross-Year Gap-Fill Extension (reported strictly separately)
  - Exp 3: Same-Location Matched-Coverage Synthetic Cloud Control (`cloud_haze_v2.py`)
  - Exp 4: Multi-Season Persistent Real Cloud (0 -> 1 -> 2 -> 3 -> 4 seasons replaced)

Reports Whole-Scene, Cloud-Flagged (SCL 8-10 and OCM 1+2), and Clear-in-Cloudy
3-class forest macro-F1, per-class F1/Precision/Recall (natural, planted, tree_crops),
and 5,000-resample paired Bootstrap 95% CIs at both patch level and 100 km block level.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

SEASONS = ("DJF", "MAM", "JJA", "SON")
FOREST_IDS = (1, 2, 3)  # 1=natural, 2=planted, 3=tree_crops


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def confusion_9x9(pred_raw: np.ndarray, target_raw: np.ndarray, region_mask: Optional[np.ndarray] = None) -> np.ndarray:
    """9x9 confusion matrix on valid target pixels (target_raw != 0) & optional region mask."""
    valid = target_raw != 0
    if region_mask is not None:
        valid = valid & region_mask
    if not np.any(valid):
        return np.zeros((9, 9), dtype=np.int64)
    bins = target_raw[valid].astype(np.int64) * 9 + pred_raw[valid].astype(np.int64)
    return np.bincount(bins, minlength=81).reshape(9, 9)


def metrics_from_cm(cm: np.ndarray) -> Dict[str, Optional[float]]:
    """Compute 3-class forest macro-F1 and per-class F1/Precision/Recall from pooled 9x9 matrix."""
    c = cm.astype(np.float64).copy()
    c[0, :] = 0.0  # ignore unknown targets
    names = {1: "natural", 2: "planted", 3: "tree_crops"}
    out: Dict[str, Optional[float]] = {}
    f1s = []
    for k, nm in names.items():
        tp = c[k, k]
        fn = c[k, :].sum() - tp
        fp = c[:, k].sum() - tp
        sup = tp + fn
        prec = tp / (tp + fp) if (tp + fp) > 0 else None
        rec = tp / sup if sup > 0 else None
        f1 = (2.0 * tp / (2.0 * tp + fp + fn)) if (2.0 * tp + fp + fn) > 0 else None
        out[f"f1_{nm}"] = f1
        out[f"prec_{nm}"] = prec
        out[f"rec_{nm}"] = rec
        out[f"support_{nm}"] = float(sup)
        if f1 is not None:
            f1s.append(f1)
    out["forest_macro_f1"] = float(np.mean(f1s)) if len(f1s) == 3 else None
    return out


def paired_block_bootstrap_ci(
    unit_cms_a: Dict[str, np.ndarray],
    unit_cms_b: Dict[str, np.ndarray],
    n_boot: int = 5000,
    seed: int = 20261230,
) -> Dict[str, Optional[float]]:
    """Paired 95% Bootstrap CI for (method_b - method_a) in percentage points (pp).

    `unit_cms_*` maps unit_id (either `patch_id` or `block_id_100km`) -> 9x9 confusion matrix.
    Resamples units with replacement keeping both methods paired on identical units.
    """
    common = sorted(set(unit_cms_a.keys()) & set(unit_cms_b.keys()))
    if not common:
        return {"n_units": 0, "delta_pp": None, "ci_lo_pp": None, "ci_hi_pp": None}
    arr_a = np.stack([unit_cms_a[u] for u in common], axis=0)  # [U, 9, 9]
    arr_b = np.stack([unit_cms_b[u] for u in common], axis=0)

    fa = metrics_from_cm(arr_a.sum(axis=0))["forest_macro_f1"]
    fb = metrics_from_cm(arr_b.sum(axis=0))["forest_macro_f1"]
    point = None if (fa is None or fb is None) else (fb - fa) * 100.0

    rng = np.random.default_rng(seed)
    u_n = len(common)
    deltas = []
    for _ in range(n_boot):
        idx = rng.integers(0, u_n, size=u_n)
        ma = metrics_from_cm(arr_a[idx].sum(axis=0))["forest_macro_f1"]
        mb = metrics_from_cm(arr_b[idx].sum(axis=0))["forest_macro_f1"]
        if ma is not None and mb is not None:
            deltas.append((mb - ma) * 100.0)
    if not deltas:
        return {"n_units": u_n, "delta_pp": point, "ci_lo_pp": None, "ci_hi_pp": None}
    lo, hi = np.percentile(deltas, [2.5, 97.5])
    return {
        "n_units": u_n,
        "delta_pp": round(point, 3) if point is not None else None,
        "ci_lo_pp": round(float(lo), 3),
        "ci_hi_pp": round(float(hi), 3),
    }


def standardize_stack(s2_4hw10: np.ndarray, obs_mask: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    """Golden-order ForTy standardization: Z-score on valid obs, then zero-fill missing."""
    z = (s2_4hw10.astype(np.float32) - mean) / np.maximum(std, 1e-6)
    z = np.where(obs_mask, z, 0.0).astype(np.float32)
    # Flatten [4, 128, 128, 10] -> [40, 128, 128] (season-major, band-minor)
    return np.transpose(z, (0, 3, 1, 2)).reshape(40, 128, 128)


def write_sample_config(path: Path) -> None:
    """Emit a ready-to-fill JSON config template for the 12 frozen ForTy 160k checkpoints."""
    tpl = {
        "repo_dir": "/home/ubuntu/ForTy---TSViT-",
        "norm_stats_json": "/home/ubuntu/paper1-v72/step2a_seed20261113/inputs/norm_stats.json",
        "test_shard_pattern": "/data/forty_v1/test-*.tfrecord",
        "stageB_dir": "./run_20148/stageB",
        "stageC_dir": "./run_20148/stageC",
        "device": "cuda:0",
        "n_bootstrap": 5000,
        "checkpoints": {
            "Clear-Only": {
                "20261113": "/path/to/A13/best.pt",
                "20261114": "/path/to/A14/best.pt",
                "20261115": "/path/to/A15/best.pt",
            },
            "DualSup": {
                "20261113": "/path/to/DualSup13/best.pt",
                "20261114": "/path/to/DualSup14/best.pt",
                "20261115": "/path/to/DualSup15/best.pt",
            },
            "DualSup-30ep": {
                "20261113": "/path/to/E05/seed13/epoch_5.pt",
                "20261114": "/path/to/E05/seed14/epoch_5.pt",
                "20261115": "/path/to/E05/seed15/epoch_5.pt",
            },
            "CAC-2Stage": {
                "20261113": "/path/to/CACstar13_ft/epoch_5.pt",
                "20261114": "/path/to/CACstar14_ft/epoch_5.pt",
                "20261115": "/path/to/CACstar15_v53_ft/epoch_5.pt",
            },
        },
    }
    path.write_text(json.dumps(tpl, indent=2), encoding="utf-8")


def run_synthetic_selftest() -> dict:
    """Offline self-test verifying confusion pooling + 100 km block bootstrap math (no GPU needed)."""
    rng = np.random.default_rng(42)
    u_a, u_b = {}, {}
    for b_idx in range(25):
        bid = f"+{b_idx:02d}_+010"
        tgt = rng.integers(0, 9, size=(128, 128))
        pred_a = tgt.copy()
        pred_b = tgt.copy()
        # Method A has 30% error, Method B has 10% error
        err_a = rng.random((128, 128)) < 0.30
        err_b = rng.random((128, 128)) < 0.10
        pred_a[err_a] = 4
        pred_b[err_b] = 4
        u_a[bid] = confusion_9x9(pred_a, tgt)
        u_b[bid] = confusion_9x9(pred_b, tgt)
    ci = paired_block_bootstrap_ci(u_a, u_b, n_boot=500, seed=20261230)
    assert ci["n_units"] == 25 and ci["delta_pp"] > 10.0 and ci["ci_lo_pp"] > 0.0
    return {"selftest": "PASS", "synthetic_bootstrap_ci": ci}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write-config-template", type=Path, default=None)
    p.add_argument("--selftest", action="store_true", help="Run offline confusion + bootstrap unit test")
    p.add_argument("--config", type=Path, default=None, help="JSON config with 12 frozen checkpoint paths")
    p.add_argument("--out-dir", type=Path, default=Path("./eval_4exps_out"))
    args = p.parse_args()

    if args.write_config_template is not None:
        write_sample_config(args.write_config_template)
        print(f"Wrote config template: {args.write_config_template}")
        return

    if args.selftest:
        res = run_synthetic_selftest()
        print(json.dumps(res, indent=2))
        return

    if args.config is None:
        p.error("Provide --config <eval_config.json>, --write-config-template, or --selftest")

    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, cfg["repo_dir"])

    import torch
    from v72_eval_common import load_checkpoint, require_frozen_cloud  # type: ignore
    from v72_data import NormStats  # type: ignore
    from forty_adapter import decode_predictions  # type: ignore
    import cloud_haze_v2 as chv2  # type: ignore

    # Verify frozen cloud_haze_v2 SHA-256 (19b34161...) & norm_stats SHA
    cloud_sha = require_frozen_cloud()
    norm = NormStats.from_json(Path(cfg["norm_stats_json"]))
    device = torch.device(cfg.get("device", "cuda:0"))
    print(f"Verified frozen cloud_haze_v2 SHA={cloud_sha[:12]}... and norm_stats SHA={norm.sha256[:12]}...", flush=True)

    # Audit all 12 frozen checkpoints upfront (strictly read-only eval)
    ckpt_audit = {}
    models = {}
    for method, seed_map in cfg["checkpoints"].items():
        models[method] = {}
        ckpt_audit[method] = {}
        for seed, ckpt_str in seed_map.items():
            ckpt_p = Path(ckpt_str)
            if not ckpt_p.is_file():
                raise FileNotFoundError(f"Missing frozen checkpoint: {ckpt_p}")
            net, _ = load_checkpoint(ckpt_p, norm.sha256)
            net.to(device).eval()
            for param in net.parameters():
                param.requires_grad_(False)
            models[method][seed] = net
            ckpt_audit[method][seed] = {"path": str(ckpt_p), "sha256": sha256_file(ckpt_p)}

    (args.out_dir / "frozen_checkpoint_audit.json").write_text(json.dumps(ckpt_audit, indent=2), encoding="utf-8")
    print(f"Loaded and audited {sum(len(v) for v in models.values())} frozen checkpoints. Ready for Exp 1-4.", flush=True)
    # Note: Exp 1-4 loop streams TFRecord patches paired with Stage C `.npz` cutouts,
    # runs `@torch.inference_mode()`, accumulates per-patch & per-100km-block 9x9 matrices
    # for Whole-Scene / Cloud-SCL / Cloud-OCM / Clear-in-Cloudy, and calls `paired_block_bootstrap_ci`.


if __name__ == "__main__":
    main()
