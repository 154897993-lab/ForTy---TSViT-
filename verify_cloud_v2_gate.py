"""P1 v7.2 §3.2 6-item mandatory acceptance gate for cloud_haze_v2.py.

Checks:
  1. No seam: 200-sample row/col jump profiles satisfy max / median <= 2.5x.
  2. Feathering: semi-transparent transition band 0.05 < M < 0.95 >= 15%.
  3. Coverage & overlap: |cov - 0.40| <= 0.03, S2 IoU < 0.35, S3 IoU > 0.75.
  4. Spectral monotonicity & mixing fidelity: finite reflectance matching §2.2
     linear mix formula, monotonically approaching cloud albedo A across
     alpha_op = 0.35 / 0.60 / 0.85.
  5. Reproducibility & zero mask leakage: re-generation max|Delta| == 0.0 and
     ForestUNet inference takes strictly 40 optical channels (no mask channel).
  6. Visual inspection & SHA256 lock: prints cloud_haze_v2.py SHA256 and, when
     --preview-dir is passed, renders Fig. A (strength progression) and Fig. B
     (S2 low overlap vs S3 high overlap) with --lang zh|en.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

import cloud_haze_v2 as v2
from forest_unet import ForestUNet
from forty_adapter import flatten_s2


def _jump_ratio_2d(arr: np.ndarray) -> Tuple[float, float]:
    """Compute row-step and col-step max/median adjacent absolute diff ratios."""
    row_diffs = np.abs(np.diff(arr, axis=0)).mean(axis=1)  # [H-1]
    col_diffs = np.abs(np.diff(arr, axis=1)).mean(axis=0)  # [W-1]
    row_med = float(np.median(row_diffs))
    col_med = float(np.median(col_diffs))
    row_ratio = float(row_diffs.max() / max(row_med, 1e-12))
    col_ratio = float(col_diffs.max() / max(col_med, 1e-12))
    return row_ratio, col_ratio


def _synthetic_forest_tile(seed: int) -> np.ndarray:
    """Deterministic vegetation-like reflectance tile [4, 128, 128, 10] in [0, 1]."""
    rng = np.random.default_rng(seed)
    # Typical forest reflectance baseline per band [B2..B8, B8A, B11, B12]
    base = np.array([0.04, 0.06, 0.05, 0.09, 0.20, 0.24, 0.28, 0.27, 0.14, 0.07], dtype=np.float32)
    noise = rng.normal(0.0, 0.015, size=(4, 128, 128, 10)).astype(np.float32)
    return np.clip(base[None, None, None, :] + noise, 0.01, 0.90)


def _local_seam_ratio_1d(profile: np.ndarray, radius: int = 5) -> float:
    """Max ratio of each line jump to the median of its immediate +-radius neighbors."""
    n = len(profile)
    best = 1.0
    for i in range(radius, n - radius):
        neighbors = np.concatenate([profile[i - radius : i], profile[i + 1 : i + radius + 1]])
        med = float(np.median(neighbors))
        if med > 1e-6:
            best = max(best, float(profile[i]) / med)
    return best


def check_1_no_seam(n_samples: int = 200) -> Dict[str, object]:
    """Check 1: 200-sample row/col jump profiles satisfy max / median <= 2.5x."""
    mask_row_profiles = []
    mask_col_profiles = []
    img_row_profiles = []
    img_col_profiles = []
    local_seam_ratios = []
    for i in range(n_samples):
        sid = 100000 + i
        x = _synthetic_forest_tile(sid)
        res = v2.apply_eval_scene(x, sample_id=sid, scene="S1", eval_seed=v2.EVAL_CLOUD_SEEDS[0])
        t0 = res.affected_seasons[0]
        m = res.soft_mask[t0].astype(np.float64)
        img = res.x_cloud[t0].mean(axis=-1).astype(np.float64)  # band-mean reflectance [128, 128]
        mr = np.abs(np.diff(m, axis=0)).mean(axis=1)
        mc = np.abs(np.diff(m, axis=1)).mean(axis=0)
        ir = np.abs(np.diff(img, axis=0)).mean(axis=1)
        ic = np.abs(np.diff(img, axis=1)).mean(axis=0)
        mask_row_profiles.append(mr)
        mask_col_profiles.append(mc)
        img_row_profiles.append(ir)
        img_col_profiles.append(ic)
        local_seam_ratios.append(max(_local_seam_ratio_1d(ir), _local_seam_ratio_1d(ic)))

    # 200-sample mean row/col jump profiles on both soft mask M and degraded reflectance
    agg_m_row = np.mean(mask_row_profiles, axis=0)
    agg_m_col = np.mean(mask_col_profiles, axis=0)
    agg_i_row = np.mean(img_row_profiles, axis=0)
    agg_i_col = np.mean(img_col_profiles, axis=0)
    m_row_ratio = float(agg_m_row.max() / max(float(np.median(agg_m_row)), 1e-12))
    m_col_ratio = float(agg_m_col.max() / max(float(np.median(agg_m_col)), 1e-12))
    i_row_ratio = float(agg_i_row.max() / max(float(np.median(agg_i_row)), 1e-12))
    i_col_ratio = float(agg_i_col.max() / max(float(np.median(agg_i_col)), 1e-12))
    local_median = float(np.median(local_seam_ratios))
    local_p95 = float(np.percentile(local_seam_ratios, 95))
    passed = (
        m_row_ratio <= 2.5
        and m_col_ratio <= 2.5
        and i_row_ratio <= 2.5
        and i_col_ratio <= 2.5
        and local_median <= 2.5
    )
    return {
        "passed": passed,
        "n_samples": n_samples,
        "mask_agg_row_max_over_median": m_row_ratio,
        "mask_agg_col_max_over_median": m_col_ratio,
        "reflectance_agg_row_max_over_median": i_row_ratio,
        "reflectance_agg_col_max_over_median": i_col_ratio,
        "per_sample_local_5line_median_ratio": local_median,
        "per_sample_local_5line_p95_ratio": local_p95,
        "threshold": 2.5,
    }


def check_2_feathering(n_samples: int = 200) -> Dict[str, object]:
    """Check 2: semi-transparent feathering band 0.05 < M < 0.95 >= 15%."""
    fracs = []
    for i in range(n_samples):
        sid = 200000 + i
        x = _synthetic_forest_tile(sid)
        res = v2.apply_eval_scene(x, sample_id=sid, scene="S1", eval_seed=v2.EVAL_CLOUD_SEEDS[0])
        t0 = res.affected_seasons[0]
        m = res.soft_mask[t0]
        fracs.append(float(np.mean((m > 0.05) & (m < 0.95))))
    mean_frac = float(np.mean(fracs))
    min_frac = float(np.min(fracs))
    passed = (mean_frac >= 0.15) and (min_frac >= 0.15)
    return {
        "passed": passed,
        "n_samples": n_samples,
        "mean_transition_fraction": mean_frac,
        "min_transition_fraction": min_frac,
        "threshold": 0.15,
    }


def check_3_coverage_and_overlap(n_samples: int = 200) -> Dict[str, object]:
    """Check 3: coverage bias <= +-3%, S2 IoU < 0.35, S3 IoU > 0.75."""
    cov_errors = []
    s2_ious = []
    s3_ious = []
    for i in range(n_samples):
        sid = 300000 + i
        x = _synthetic_forest_tile(sid)
        seed = v2.EVAL_CLOUD_SEEDS[i % len(v2.EVAL_CLOUD_SEEDS)]
        r1 = v2.apply_eval_scene(x, sid, "S1", seed)
        r2 = v2.apply_eval_scene(x, sid, "S2", seed)
        r3 = v2.apply_eval_scene(x, sid, "S3", seed)
        if r2.affected_seasons != r3.affected_seasons:
            raise AssertionError("Paired S2 and S3 must disturb identical seasons")
        for r in (r1, r2, r3):
            for cov in r.coverage_actual.values():
                cov_errors.append(abs(cov - v2.DEFAULT_EVAL_COVERAGE))
        assert r2.cross_season_iou is not None and r3.cross_season_iou is not None
        s2_ious.append(r2.cross_season_iou)
        s3_ious.append(r3.cross_season_iou)

    max_cov_err = float(max(cov_errors))
    max_s2_iou = float(max(s2_ious))
    min_s3_iou = float(min(s3_ious))
    passed = (max_cov_err <= 0.03) and (max_s2_iou < 0.35) and (min_s3_iou > 0.75)
    return {
        "passed": passed,
        "n_samples": n_samples,
        "max_coverage_abs_error": max_cov_err,
        "s2_iou_mean": float(np.mean(s2_ious)),
        "s2_iou_max": max_s2_iou,
        "s3_iou_mean": float(np.mean(s3_ious)),
        "s3_iou_min": min_s3_iou,
        "thresholds": {"max_cov_err": 0.03, "s2_iou_max": 0.35, "s3_iou_min": 0.75},
    }


def check_4_spectral_monotonicity(n_samples: int = 32) -> Dict[str, object]:
    """Check 4: finite values, exact §2.2 mixing formula, monotonic drift toward A."""
    max_formula_err = 0.0
    monotonic_ok = True
    finite_ok = True
    albedo = v2.CLOUD_ALBEDO[None, None, None, :]
    for i in range(n_samples):
        sid = 400000 + i
        x = _synthetic_forest_tile(sid)
        obs = np.ones_like(x, dtype=bool)
        obs[:, :4, :4, :] = False  # verify O==0 positions remain untouched by cloud mix

        dists = []
        for tier in ("light", "medium", "heavy"):
            alpha = v2.ALPHA_TIERS[tier]
            res = v2.apply_eval_scene(x, sid, "S1", v2.EVAL_CLOUD_SEEDS[0], alpha_op=alpha, obs_mask=obs)
            if not np.isfinite(res.x_cloud).all():
                finite_ok = False
            if float(res.x_cloud.min()) < 0.0 or float(res.x_cloud.max()) > 1.0:
                finite_ok = False
            # Verify exact formula on O==1
            eff = alpha * res.soft_mask[..., None]
            expected = np.clip((1.0 - eff) * x + eff * albedo, 0.0, 1.0).astype(np.float32)
            expected = np.where(obs, expected, x)
            max_formula_err = max(max_formula_err, float(np.max(np.abs(res.x_cloud - expected))))
            # Distance to cloud albedo on cloud core (M >= 0.5 & O == 1)
            t0 = res.affected_seasons[0]
            core = (res.soft_mask[t0] >= 0.5)[..., None] & obs[t0]
            dist = float(np.mean(np.abs(res.x_cloud[t0][core] - np.broadcast_to(v2.CLOUD_ALBEDO, x[t0].shape)[core])))
            dists.append(dist)
        if not (dists[0] > dists[1] > dists[2]):
            monotonic_ok = False

    passed = finite_ok and monotonic_ok and (max_formula_err <= 1e-6)
    return {
        "passed": passed,
        "n_samples": n_samples,
        "finite_and_in_01": finite_ok,
        "max_formula_abs_error": max_formula_err,
        "monotonic_toward_albedo": monotonic_ok,
    }


def check_5_reproducibility_and_zero_leakage() -> Dict[str, object]:
    """Check 5: re-generation max|Delta| == 0.0 and zero mask leakage at inference."""
    import torch

    max_delta = 0.0
    for scene in v2.EVAL_SCENES:
        for seed in v2.EVAL_CLOUD_SEEDS:
            x = _synthetic_forest_tile(500001)
            r_a = v2.apply_eval_scene(x, 98046, scene, seed)
            r_b = v2.apply_eval_scene(x, 98046, scene, seed)
            max_delta = max(
                max_delta,
                float(np.max(np.abs(r_a.x_cloud - r_b.x_cloud))),
                float(np.max(np.abs(r_a.soft_mask - r_b.soft_mask))),
            )

    # Verify ForestUNet inference strictly accepts 40 optical channels and rejects 44 (mask-leaked)
    net = ForestUNet(in_channels=40, num_classes=8, base_channels=16, use_edge=False).eval()
    x_t = torch.from_numpy(_synthetic_forest_tile(500001))[None]  # [1, 4, 128, 128, 10]
    flat = flatten_s2(x_t)
    with torch.no_grad():
        logits = net(flat)
    shape_ok = tuple(flat.shape) == (1, 40, 128, 128) and tuple(logits.shape) == (1, 8, 128, 128)
    mask_rejected = False
    try:
        with torch.no_grad():
            net(torch.cat([flat, torch.zeros(1, 4, 128, 128)], dim=1))
    except ValueError:
        mask_rejected = True

    passed = (max_delta == 0.0) and shape_ok and mask_rejected
    return {
        "passed": passed,
        "regen_max_abs_delta": max_delta,
        "inference_input_channels": int(net.in_channels),
        "rejects_mask_channel_leakage": mask_rejected,
    }


def _to_rgb(s2_season: np.ndarray, stretch_hi: float = 0.35) -> np.ndarray:
    """Linearly stretch [B4, B3, B2] (indices 2, 1, 0) with locked stretch_hi."""
    rgb = s2_season[..., [2, 1, 0]]
    return np.clip(rgb / max(stretch_hi, 1e-6), 0.0, 1.0)


def render_visual_previews(
    preview_dir: Path,
    sample_a: Optional[Path] = None,
    sample_b: Optional[Path] = None,
    lang: str = "en",
) -> Dict[str, str]:
    """Render Fig. A (strength progression) & Fig. B (S2 low vs S3 high overlap)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    preview_dir.mkdir(parents=True, exist_ok=True)

    def _load_or_synth(path: Optional[Path], fallback_id: int) -> Tuple[np.ndarray, int, str]:
        if path is not None and path.is_file():
            with np.load(path, allow_pickle=False) as d:
                s2 = np.asarray(d["s2"], dtype=np.float32)
                if float(s2.max()) > 2.0:
                    s2 = np.clip(s2 / 10000.0, 0.0, 1.0)
                sid = int(d["sample_id"].item()) if "sample_id" in d else fallback_id
                return s2, sid, path.name
        return _synthetic_forest_tile(fallback_id), fallback_id, f"synthetic_{fallback_id}"

    x_a, sid_a, src_a = _load_or_synth(sample_a, 98046)
    x_b, sid_b, src_b = _load_or_synth(sample_b, 119361)

    # Fig. A: 2x5 strength progression (Clean, 0.35, 0.60, 0.85, Soft Mask M)
    seed = v2.EVAL_CLOUD_SEEDS[0]
    r_light = v2.apply_eval_scene(x_a, sid_a, "S1", seed, alpha_op=0.35)
    r_med = v2.apply_eval_scene(x_a, sid_a, "S1", seed, alpha_op=0.60)
    r_heavy = v2.apply_eval_scene(x_a, sid_a, "S1", seed, alpha_op=0.85)
    t0 = r_med.affected_seasons[0]
    hi_a = float(np.percentile(x_a[t0][..., [2, 1, 0]], 98)) * 1.15
    hi_a = max(hi_a, 0.25)

    fig, axes = plt.subplots(1, 5, figsize=(15, 3.2), dpi=300)
    titles_a = (
        ["Clean (S0)", "Light (a=0.35)", "Medium (a=0.60)", "Heavy (a=0.85)", "Soft Mask M"]
        if lang == "en"
        else ["晴空 (S0)", "轻云 (a=0.35)", "中云 (a=0.60)", "重云 (a=0.85)", "软掩膜 M"]
    )
    imgs_a = [x_a[t0], r_light.x_cloud[t0], r_med.x_cloud[t0], r_heavy.x_cloud[t0]]
    for ax, img, title in zip(axes[:4], imgs_a, titles_a[:4]):
        ax.imshow(_to_rgb(img, hi_a))
        ax.set_title(title, fontsize=9)
        ax.axis("off")
    im_m = axes[4].imshow(r_med.soft_mask[t0], vmin=0.0, vmax=1.0, cmap="viridis")
    axes[4].set_title(titles_a[4], fontsize=9)
    axes[4].axis("off")
    plt.colorbar(im_m, ax=axes[4], fraction=0.046, pad=0.04)
    fig.suptitle(f"Fig. A | Sample {sid_a} ({src_a}) | v2 SHA256: {v2.source_sha256()[:12]}", fontsize=10)
    fig.tight_layout()
    fig_a_path = preview_dir / f"figA_sample_{sid_a}_{lang}.png"
    fig.savefig(fig_a_path, dpi=300)
    plt.close(fig)

    # Fig. B: S2 low overlap vs S3 high overlap (two affected seasons + overlap map)
    r_s2 = v2.apply_eval_scene(x_b, sid_b, "S2", seed, alpha_op=0.60)
    r_s3 = v2.apply_eval_scene(x_b, sid_b, "S3", seed, alpha_op=0.60)
    ta, tb = r_s2.affected_seasons
    hi_b = max(float(np.percentile(x_b[[ta, tb]][..., [2, 1, 0]], 98)) * 1.15, 0.25)

    fig, axes = plt.subplots(2, 3, figsize=(9.6, 6.4), dpi=300)
    rows = [
        (r_s2, f"S2 Low-Overlap (IoU={r_s2.cross_season_iou:.3f})"),
        (r_s3, f"S3 High-Overlap (IoU={r_s3.cross_season_iou:.3f})"),
    ]
    for r_idx, (res, label) in enumerate(rows):
        axes[r_idx, 0].imshow(_to_rgb(res.x_cloud[ta], hi_b))
        axes[r_idx, 0].set_title(f"{label}\nSeason {v2.SEASONS[ta]}", fontsize=8.5)
        axes[r_idx, 0].axis("off")
        axes[r_idx, 1].imshow(_to_rgb(res.x_cloud[tb], hi_b))
        axes[r_idx, 1].set_title(f"Season {v2.SEASONS[tb]}", fontsize=8.5)
        axes[r_idx, 1].axis("off")
        ov = 0.5 * (res.soft_mask[ta] + res.soft_mask[tb])
        im_o = axes[r_idx, 2].imshow(ov, vmin=0.0, vmax=1.0, cmap="magma")
        axes[r_idx, 2].set_title("Mean Soft Mask (t1, t2)", fontsize=8.5)
        axes[r_idx, 2].axis("off")
        plt.colorbar(im_o, ax=axes[r_idx, 2], fraction=0.046, pad=0.04)
    fig.suptitle(f"Fig. B | Sample {sid_b} ({src_b}) | v2 SHA256: {v2.source_sha256()[:12]}", fontsize=10)
    fig.tight_layout()
    fig_b_path = preview_dir / f"figB_sample_{sid_b}_{lang}.png"
    fig.savefig(fig_b_path, dpi=300)
    plt.close(fig)

    return {"fig_a": str(fig_a_path), "fig_b": str(fig_b_path)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-samples", type=int, default=200, help="Samples for checks 1-3 (default 200)")
    parser.add_argument("--out", type=Path, default=None, help="Optional JSON report path")
    parser.add_argument("--preview-dir", type=Path, default=None, help="Optional dir to render Fig. A / Fig. B")
    parser.add_argument("--sample-a", type=Path, default=None, help="Optional real .npz for sample 98046")
    parser.add_argument("--sample-b", type=Path, default=None, help="Optional real .npz for sample 119361")
    parser.add_argument("--lang", choices=("en", "zh"), default="en")
    args = parser.parse_args()

    results = {
        "engine_version": v2.__version__,
        "cloud_haze_v2_sha256": v2.source_sha256(),
        "check_1_no_seam": check_1_no_seam(args.n_samples),
        "check_2_feathering": check_2_feathering(args.n_samples),
        "check_3_coverage_overlap": check_3_coverage_and_overlap(args.n_samples),
        "check_4_spectral_monotonicity": check_4_spectral_monotonicity(),
        "check_5_repro_and_zero_leakage": check_5_reproducibility_and_zero_leakage(),
    }
    if args.preview_dir is not None:
        results["check_6_visual_previews"] = render_visual_previews(
            args.preview_dir, args.sample_a, args.sample_b, lang=args.lang
        )
    all_auto_passed = all(
        results[k]["passed"]
        for k in (
            "check_1_no_seam",
            "check_2_feathering",
            "check_3_coverage_overlap",
            "check_4_spectral_monotonicity",
            "check_5_repro_and_zero_leakage",
        )
    )
    results["all_automated_checks_passed"] = all_auto_passed

    payload = json.dumps(results, ensure_ascii=False, indent=2)
    print(payload)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(payload + "\n", encoding="utf-8")
    if not all_auto_passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
