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


_FOREST_CLASS_NAMES = {
    "en": {1: "Natural Forest", 2: "Planted Forest", 3: "Tree Crops"},
    "zh": {1: "天然林", 2: "人工林", 3: "树作物"},
}


def _configure_matplotlib_fonts(lang: str) -> None:
    import matplotlib
    import matplotlib.font_manager as fm

    matplotlib.rcParams["axes.unicode_minus"] = False
    if lang == "zh":
        available = {f.name for f in fm.fontManager.ttflist}
        preferred = [
            "WenQuanYi Micro Hei",
            "WenQuanYi Zen Hei",
            "Noto Sans CJK SC",
            "Noto Sans CJK JP",
            "Source Han Sans SC",
            "Microsoft YaHei",
            "SimHei",
            "DejaVu Sans",
        ]
        chosen = [name for name in preferred if name in available]
        if chosen:
            matplotlib.rcParams["font.sans-serif"] = chosen + ["DejaVu Sans"]
    else:
        matplotlib.rcParams["font.sans-serif"] = ["DejaVu Sans"]


def _summarize_forest_classes(labels: Optional[np.ndarray], lang: str) -> Tuple[str, Dict[str, int]]:
    counts = {"natural_1": 0, "planted_2": 0, "tree_crops_3": 0}
    if labels is None:
        return ("Synthetic" if lang == "en" else "合成瓦片"), counts
    total = max(int(labels.size), 1)
    c1 = int(np.sum(labels == 1))
    c2 = int(np.sum(labels == 2))
    c3 = int(np.sum(labels == 3))
    counts = {"natural_1": c1, "planted_2": c2, "tree_crops_3": c3}
    parts = []
    names = _FOREST_CLASS_NAMES[lang]
    for cid, cnt in ((1, c1), (2, c2), (3, c3)):
        if cnt > 0:
            pct = 100.0 * cnt / total
            if pct >= 1.0:
                parts.append(f"{names[cid]} (cls {cid}, {pct:.1f}%)" if lang == "en" else f"{names[cid]} (类{cid}, {pct:.1f}%)")
    if not parts:
        return ("Non-forest" if lang == "en" else "非林地"), counts
    return " / ".join(parts), counts


def _center_zoom(img: np.ndarray, scale: int = 2) -> np.ndarray:
    """Return a center crop for 2x local detail inspection."""
    h, w = img.shape[:2]
    ch, cw = h // scale, w // scale
    y0, x0 = (h - ch) // 2, (w - cw) // 2
    return img[y0 : y0 + ch, x0 : x0 + cw]


def render_visual_previews(
    preview_dir: Path,
    sample_a: Optional[Path] = None,
    sample_b: Optional[Path] = None,
    sample_a2: Optional[Path] = None,
    lang: str = "en",
) -> Dict[str, object]:
    """Render Fig. A (2x5 strength progression) & Fig. B (2x5 S2 low vs S3 high overlap)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    _configure_matplotlib_fonts(lang)
    preview_dir.mkdir(parents=True, exist_ok=True)

    def _load_or_synth(
        path: Optional[Path], fallback_id: int
    ) -> Tuple[np.ndarray, Optional[np.ndarray], Optional[np.ndarray], int, str]:
        if path is not None and path.is_file():
            with np.load(path, allow_pickle=False) as d:
                s2 = np.asarray(d["s2"], dtype=np.float32)
                if float(s2.max()) > 2.0:
                    s2 = np.clip(s2 / 10000.0, 0.0, 1.0)
                labels = None
                if "labels" in d:
                    labels = np.asarray(d["labels"])
                elif "label" in d:
                    labels = np.asarray(d["label"])
                obs = np.asarray(d["observation_mask"], dtype=bool) if "observation_mask" in d else None
                sid = int(d["sample_id"].item()) if "sample_id" in d else fallback_id
                return s2, labels, obs, sid, path.name
        return _synthetic_forest_tile(fallback_id), None, None, fallback_id, f"synthetic_{fallback_id}"

    x_a, lbl_a, obs_a, sid_a, src_a = _load_or_synth(sample_a, 98046)
    x_b, lbl_b, obs_b, sid_b, src_b = _load_or_synth(sample_b, 119361)
    has_a2 = sample_a2 is not None and sample_a2.is_file()
    if has_a2:
        x_a2, lbl_a2, obs_a2, sid_a2, src_a2 = _load_or_synth(sample_a2, 30314)
    else:
        x_a2 = lbl_a2 = obs_a2 = sid_a2 = src_a2 = None

    cls_a_str, cls_a_cnt = _summarize_forest_classes(lbl_a, lang)
    cls_b_str, cls_b_cnt = _summarize_forest_classes(lbl_b, lang)
    cls_a2_str, cls_a2_cnt = _summarize_forest_classes(lbl_a2, lang) if has_a2 else ("", {"natural_1": 0, "planted_2": 0, "tree_crops_3": 0})

    sha_short = v2.source_sha256()[:12]
    seed = v2.EVAL_CLOUD_SEEDS[0]

    # ------------------------------------------------------------------
    # Fig. A: 2x5 fixed-coverage strength progression
    # Row 0: Sample A (98046) Clean / Light 0.35 / Medium 0.60 / Heavy 0.85 / Soft Mask M
    # Row 1: Sample A2 (e.g. 30314 tree_crops) if provided, else 2x local zoom + |Cloud-Clean|
    # ------------------------------------------------------------------
    r_a_l = v2.apply_eval_scene(x_a, sid_a, "S1", seed, alpha_op=0.35, obs_mask=obs_a)
    r_a_m = v2.apply_eval_scene(x_a, sid_a, "S1", seed, alpha_op=0.60, obs_mask=obs_a)
    r_a_h = v2.apply_eval_scene(x_a, sid_a, "S1", seed, alpha_op=0.85, obs_mask=obs_a)
    t0_a = r_a_m.affected_seasons[0]
    cov_a = r_a_m.coverage_actual[t0_a]
    hi_a = max(float(np.percentile(x_a[t0_a][..., [2, 1, 0]], 98)) * 1.15, 0.25)

    fig, axes = plt.subplots(2, 5, figsize=(16.8, 7.8), dpi=300)
    col_titles_a = (
        [
            f"Clean (S0)\nStretch [0, {hi_a:.2f}]",
            "Light (α_op=0.35)",
            "Medium (α_op=0.60)",
            "Heavy (α_op=0.85)",
            f"Soft Mask M\n(cov={cov_a*100:.1f}%)",
        ]
        if lang == "en"
        else [
            f"晴空 (S0)\n锁定拉伸 [0, {hi_a:.2f}]",
            "轻云 (α_op=0.35)",
            "中云 (α_op=0.60)",
            "重云 (α_op=0.85)",
            f"软掩膜 M\n(云量={cov_a*100:.1f}%)",
        ]
    )
    imgs_a = [x_a[t0_a], r_a_l.x_cloud[t0_a], r_a_m.x_cloud[t0_a], r_a_h.x_cloud[t0_a]]
    for c_idx, (img, title) in enumerate(zip(imgs_a, col_titles_a[:4])):
        axes[0, c_idx].imshow(_to_rgb(img, hi_a))
        axes[0, c_idx].set_title(title, fontsize=9.5)
        axes[0, c_idx].set_xticks([])
        axes[0, c_idx].set_yticks([])
    im_ma = axes[0, 4].imshow(r_a_m.soft_mask[t0_a], vmin=0.0, vmax=1.0, cmap="viridis")
    axes[0, 4].set_title(col_titles_a[4], fontsize=9.5)
    axes[0, 4].set_xticks([])
    axes[0, 4].set_yticks([])
    cb_a0 = fig.colorbar(im_ma, ax=axes[0, 4], fraction=0.046, pad=0.04)
    cb_a0.set_ticks([0.0, 0.25, 0.5, 0.75, 1.0])
    cb_a0.ax.tick_params(labelsize=8)
    row0_label = (
        f"Sample {sid_a}\n{cls_a_str}\nSeason: {v2.SEASONS[t0_a]}"
        if lang == "en"
        else f"样本 {sid_a}\n{cls_a_str}\n季节: {v2.SEASONS[t0_a]}"
    )
    axes[0, 0].set_ylabel(row0_label, fontsize=9, fontweight="bold")

    if has_a2 and x_a2 is not None and sid_a2 is not None:
        r_a2_l = v2.apply_eval_scene(x_a2, sid_a2, "S1", seed, alpha_op=0.35, obs_mask=obs_a2)
        r_a2_m = v2.apply_eval_scene(x_a2, sid_a2, "S1", seed, alpha_op=0.60, obs_mask=obs_a2)
        r_a2_h = v2.apply_eval_scene(x_a2, sid_a2, "S1", seed, alpha_op=0.85, obs_mask=obs_a2)
        t0_a2 = r_a2_m.affected_seasons[0]
        cov_a2 = r_a2_m.coverage_actual[t0_a2]
        hi_a2 = max(float(np.percentile(x_a2[t0_a2][..., [2, 1, 0]], 98)) * 1.15, 0.25)
        col_titles_a2 = (
            [
                f"Clean (S0)\nStretch [0, {hi_a2:.2f}]",
                "Light (α_op=0.35)",
                "Medium (α_op=0.60)",
                "Heavy (α_op=0.85)",
                f"Soft Mask M\n(cov={cov_a2*100:.1f}%)",
            ]
            if lang == "en"
            else [
                f"晴空 (S0)\n锁定拉伸 [0, {hi_a2:.2f}]",
                "轻云 (α_op=0.35)",
                "中云 (α_op=0.60)",
                "重云 (α_op=0.85)",
                f"软掩膜 M\n(云量={cov_a2*100:.1f}%)",
            ]
        )
        imgs_a2 = [x_a2[t0_a2], r_a2_l.x_cloud[t0_a2], r_a2_m.x_cloud[t0_a2], r_a2_h.x_cloud[t0_a2]]
        for c_idx, (img, title) in enumerate(zip(imgs_a2, col_titles_a2[:4])):
            axes[1, c_idx].imshow(_to_rgb(img, hi_a2))
            axes[1, c_idx].set_title(title, fontsize=9.5)
            axes[1, c_idx].set_xticks([])
            axes[1, c_idx].set_yticks([])
        im_ma2 = axes[1, 4].imshow(r_a2_m.soft_mask[t0_a2], vmin=0.0, vmax=1.0, cmap="viridis")
        axes[1, 4].set_title(col_titles_a2[4], fontsize=9.5)
        axes[1, 4].set_xticks([])
        axes[1, 4].set_yticks([])
        cb_a1 = fig.colorbar(im_ma2, ax=axes[1, 4], fraction=0.046, pad=0.04)
        cb_a1.set_ticks([0.0, 0.25, 0.5, 0.75, 1.0])
        cb_a1.ax.tick_params(labelsize=8)
        row1_label = (
            f"Sample {sid_a2}\n{cls_a2_str}\nSeason: {v2.SEASONS[t0_a2]}"
            if lang == "en"
            else f"样本 {sid_a2}\n{cls_a2_str}\n季节: {v2.SEASONS[t0_a2]}"
        )
        axes[1, 0].set_ylabel(row1_label, fontsize=9, fontweight="bold")
        suptitle_a = (
            f"Fig. A | Fixed-Coverage Strength Progression — Samples {sid_a} & {sid_a2} | v2 SHA256: {sha_short}"
            if lang == "en"
            else f"图 A｜固定云量强度渐变对比（样本 {sid_a} & {sid_a2}）｜v2 SHA256: {sha_short}"
        )
    else:
        zoom_titles = (
            ["2x Zoom: Clean", "2x Zoom: Light (0.35)", "2x Zoom: Medium (0.60)", "2x Zoom: Heavy (0.85)", "|Heavy - Clean| (RGB mean)"]
            if lang == "en"
            else ["2× 局部放大：晴空", "2× 局部放大：轻云", "2× 局部放大：中云", "2× 局部放大：重云", "差值 |重云 - 晴空|"]
        )
        for c_idx, (img, title) in enumerate(zip(imgs_a, zoom_titles[:4])):
            axes[1, c_idx].imshow(_center_zoom(_to_rgb(img, hi_a), scale=2))
            axes[1, c_idx].set_title(title, fontsize=9.5)
            axes[1, c_idx].set_xticks([])
            axes[1, c_idx].set_yticks([])
        diff_a = np.abs(r_a_h.x_cloud[t0_a][..., [2, 1, 0]] - x_a[t0_a][..., [2, 1, 0]]).mean(axis=-1)
        im_da = axes[1, 4].imshow(diff_a, vmin=0.0, vmax=1.0, cmap="inferno")
        axes[1, 4].set_title(zoom_titles[4], fontsize=9.5)
        axes[1, 4].set_xticks([])
        axes[1, 4].set_yticks([])
        cb_a1 = fig.colorbar(im_da, ax=axes[1, 4], fraction=0.046, pad=0.04)
        cb_a1.set_ticks([0.0, 0.25, 0.5, 0.75, 1.0])
        cb_a1.ax.tick_params(labelsize=8)
        axes[1, 0].set_ylabel(
            f"Sample {sid_a}\n2x Local Zoom" if lang == "en" else f"样本 {sid_a}\n2× 局部放大",
            fontsize=9,
            fontweight="bold",
        )
        suptitle_a = (
            f"Fig. A | Fixed-Coverage Strength Progression — Sample {sid_a} ({src_a}) | v2 SHA256: {sha_short}"
            if lang == "en"
            else f"图 A｜固定云量强度渐变（样本 {sid_a}）｜v2 SHA256: {sha_short}"
        )

    note_a = (
        "Note: RGB [B4, B3, B2] uses locked clean-S0 linear stretch per row. Simulated strength α_op ∈ {0.35, 0.60, 0.85} controls linear reflectance mixing and is distinct from physical cloud optical thickness (COT/AOD)."
        if lang == "en"
        else "注：每行真彩 [B4, B3, B2] 锁定晴空 S0 线性拉伸；模拟强度 α_op ∈ {0.35, 0.60, 0.85} 为反射率线性混合系数，不同于物理云光学厚度（COT/AOD）。"
    )
    fig.suptitle(suptitle_a, fontsize=11.5, fontweight="bold", y=0.975)
    fig.text(0.5, 0.015, note_a, ha="center", va="bottom", fontsize=8.5, color="#333333")
    fig.subplots_adjust(left=0.065, right=0.955, top=0.885, bottom=0.06, hspace=0.28, wspace=0.14)
    fig_a_path = preview_dir / f"figA_sample_{sid_a}_{lang}.png"
    fig.savefig(fig_a_path, dpi=300, format="png")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Fig. B: 2x5 S2 low overlap (IoU < 0.35) vs S3 high overlap (IoU > 0.75)
    # Row 0: S2 — [t1 Clean, t1 Cloud, t2 Clean, t2 Cloud, Overlap Mask 0.5*(M1+M2)]
    # Row 1: S3 — [t1 Clean, t1 Cloud, t2 Clean, t2 Cloud, Overlap Mask 0.5*(M1+M2)]
    # ------------------------------------------------------------------
    r_s2 = v2.apply_eval_scene(x_b, sid_b, "S2", seed, alpha_op=0.60, obs_mask=obs_b)
    r_s3 = v2.apply_eval_scene(x_b, sid_b, "S3", seed, alpha_op=0.60, obs_mask=obs_b)
    ta, tb = r_s2.affected_seasons
    hi_b = max(float(np.percentile(x_b[[ta, tb]][..., [2, 1, 0]], 98)) * 1.15, 0.25)

    fig, axes = plt.subplots(2, 5, figsize=(16.8, 7.8), dpi=300)
    rows_b = [
        (
            r_s2,
            f"S2 Low-Overlap\nIoU = {r_s2.cross_season_iou:.3f} (< 0.35)"
            if lang == "en"
            else f"S2 低重叠\n跨季 IoU = {r_s2.cross_season_iou:.3f} (< 0.35)",
        ),
        (
            r_s3,
            f"S3 High-Overlap\nIoU = {r_s3.cross_season_iou:.3f} (> 0.75)"
            if lang == "en"
            else f"S3 高重叠\n跨季 IoU = {r_s3.cross_season_iou:.3f} (> 0.75)",
        ),
    ]
    for r_idx, (res, row_label) in enumerate(rows_b):
        cov_ta = res.coverage_actual[ta] * 100.0
        cov_tb = res.coverage_actual[tb] * 100.0
        titles_row = (
            [
                f"{v2.SEASONS[ta]} Clean (S0)",
                f"{v2.SEASONS[ta]} Cloud (α_op=0.60, {cov_ta:.1f}%)",
                f"{v2.SEASONS[tb]} Clean (S0)",
                f"{v2.SEASONS[tb]} Cloud (α_op=0.60, {cov_tb:.1f}%)",
                f"Overlap 0.5(M1+M2)\nIoU = {res.cross_season_iou:.3f}",
            ]
            if lang == "en"
            else [
                f"{v2.SEASONS[ta]} 晴空原图 (S0)",
                f"{v2.SEASONS[ta]} 含云 (α_op=0.60, {cov_ta:.1f}%)",
                f"{v2.SEASONS[tb]} 晴空原图 (S0)",
                f"{v2.SEASONS[tb]} 含云 (α_op=0.60, {cov_tb:.1f}%)",
                f"跨季重叠掩膜 0.5(M1+M2)\nIoU = {res.cross_season_iou:.3f}",
            ]
        )
        panels = [x_b[ta], res.x_cloud[ta], x_b[tb], res.x_cloud[tb]]
        for c_idx, (img, title) in enumerate(zip(panels, titles_row[:4])):
            axes[r_idx, c_idx].imshow(_to_rgb(img, hi_b))
            axes[r_idx, c_idx].set_title(title, fontsize=9.0)
            axes[r_idx, c_idx].set_xticks([])
            axes[r_idx, c_idx].set_yticks([])
        ov = 0.5 * (res.soft_mask[ta] + res.soft_mask[tb])
        im_o = axes[r_idx, 4].imshow(ov, vmin=0.0, vmax=1.0, cmap="magma")
        axes[r_idx, 4].set_title(titles_row[4], fontsize=9.0)
        axes[r_idx, 4].set_xticks([])
        axes[r_idx, 4].set_yticks([])
        cb_b = fig.colorbar(im_o, ax=axes[r_idx, 4], fraction=0.046, pad=0.04)
        cb_b.set_ticks([0.0, 0.25, 0.5, 0.75, 1.0])
        cb_b.ax.tick_params(labelsize=8)
        axes[r_idx, 0].set_ylabel(row_label, fontsize=9, fontweight="bold")

    suptitle_b = (
        f"Fig. B | Sample {sid_b} ({cls_b_str}) — S2 Low vs S3 High Cross-Season Overlap | v2 SHA256: {sha_short}"
        if lang == "en"
        else f"图 B｜样本 {sid_b}（{cls_b_str}）S2 低重叠与 S3 高重叠对照｜v2 SHA256: {sha_short}"
    )
    note_b = (
        f"Note: Locked clean-S0 RGB stretch [0, {hi_b:.2f}] across both rows. Paired S2/S3 disturb identical seasons ({v2.SEASONS[ta]}, {v2.SEASONS[tb]}) at α_op=0.60 (simulated linear-mixing strength, distinct from physical optical thickness COT/AOD)."
        if lang == "en"
        else f"注：两行真彩锁定同一晴空 S0 线性拉伸 [0, {hi_b:.2f}]；配对 S2/S3 扰动相同两季（{v2.SEASONS[ta]}, {v2.SEASONS[tb]}），α_op=0.60 为模拟混合强度，不同于物理光学厚度（COT/AOD）。"
    )
    fig.suptitle(suptitle_b, fontsize=11.5, fontweight="bold", y=0.975)
    fig.text(0.5, 0.015, note_b, ha="center", va="bottom", fontsize=8.5, color="#333333")
    fig.subplots_adjust(left=0.065, right=0.955, top=0.885, bottom=0.06, hspace=0.28, wspace=0.14)
    fig_b_path = preview_dir / f"figB_sample_{sid_b}_{lang}.png"
    fig.savefig(fig_b_path, dpi=300, format="png")
    plt.close(fig)

    covered = {
        "natural_1": (cls_a_cnt["natural_1"] + cls_a2_cnt["natural_1"] + cls_b_cnt["natural_1"]) > 0,
        "planted_2": (cls_a_cnt["planted_2"] + cls_a2_cnt["planted_2"] + cls_b_cnt["planted_2"]) > 0,
        "tree_crops_3": (cls_a_cnt["tree_crops_3"] + cls_a2_cnt["tree_crops_3"] + cls_b_cnt["tree_crops_3"]) > 0,
    }
    return {
        "fig_a": str(fig_a_path),
        "fig_b": str(fig_b_path),
        "lang": lang,
        "dpi": 300,
        "sample_a": {"sample_id": sid_a, "source": src_a, "forest_pixels": cls_a_cnt, "stretch_hi": round(hi_a, 4)},
        "sample_a2": (
            {"sample_id": sid_a2, "source": src_a2, "forest_pixels": cls_a2_cnt}
            if has_a2
            else None
        ),
        "sample_b": {
            "sample_id": sid_b,
            "source": src_b,
            "forest_pixels": cls_b_cnt,
            "stretch_hi": round(hi_b, 4),
            "s2_iou": round(float(r_s2.cross_season_iou), 4),
            "s3_iou": round(float(r_s3.cross_season_iou), 4),
        },
        "forest_classes_covered": covered,
        "all_three_forest_classes_covered": all(covered.values()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-samples", type=int, default=200, help="Samples for checks 1-3 (default 200)")
    parser.add_argument("--out", type=Path, default=None, help="Optional JSON report path")
    parser.add_argument("--preview-dir", type=Path, default=None, help="Optional dir to render Fig. A / Fig. B")
    parser.add_argument("--sample-a", type=Path, default=None, help="Optional real .npz for sample 98046")
    parser.add_argument("--sample-a2", type=Path, default=None, help="Optional second real .npz for Fig. A row 2 (e.g. tree_crops sample 30314)")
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
            args.preview_dir, args.sample_a, args.sample_b, sample_a2=args.sample_a2, lang=args.lang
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
