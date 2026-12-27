"""ForTy P1 v7.2 clean synthetic cloud generator (cloud_haze_v2.py).

Physically isolated from the legacy fe65c15f engine (no imports from ruan_vendor
or cloud_haze/cloud_haze.py). Strictly adheres to P1 v7.2 §2.2 & §3.2:
- 256x256 4-octave continuous non-periodic fractal canvas, directly cropped to
  128x128 (zero np.roll / zero circular wrap).
- Smoothstep feathering anchored at delta = 0.12 * std(F), producing continuous
  soft mask M in [0, 1] (zero hard truncation via np.where(..., 0.0)).
- Linear reflectance mixing in [0, 1] with 10-band SWIR-decaying cloud albedo A
  and three optical strength tiers alpha_op in {0.35, 0.60, 0.85}.
- Frozen evaluation scenarios S0/S1/S2/S3 (paired S2/S3: S2 IoU < 0.35,
  S3 IoU > 0.75, coverage error <= +-3%) and frozen EVAL_CLOUD_SEEDS.
- Deterministic training-view cloud sampling shared across DualSup and CAC,
  plus same-tile 4-cloud permutation (Fig. 3) helper.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

__version__ = "2.0.0-v7.2"

# Exact v7.2 §2.2 constants
SEASONS: Tuple[str, ...] = ("DJF", "MAM", "JJA", "SON")
BANDS: Tuple[str, ...] = ("B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B11", "B12")
CLOUD_ALBEDO: np.ndarray = np.array(
    [0.88, 0.87, 0.86, 0.85, 0.84, 0.83, 0.82, 0.81, 0.72, 0.65],
    dtype=np.float32,
)
ALPHA_TIERS: Dict[str, float] = {
    "light": 0.35,
    "medium": 0.60,
    "heavy": 0.85,
}
MAIN_ALPHA: float = ALPHA_TIERS["medium"]
EVAL_CLOUD_SEEDS: Tuple[int, int, int] = (20261201, 20261202, 20261203)
EVAL_SCENES: Tuple[str, ...] = ("S0", "S1", "S2", "S3")

DEFAULT_CANVAS_SIZE: int = 256
DEFAULT_TILE_SIZE: int = 128
# 4-octave fractal scales (spacing in pixels, fBm weight) on the 256x256 canvas
OCTAVE_SPECS: Tuple[Tuple[int, float], ...] = (
    (64, 0.52),
    (32, 0.27),
    (16, 0.14),
    (8, 0.07),
)
# Smoothstep feathering unit delta = 0.12 * std(F); transition spans +-FEATHER_DELTA_MULT * delta
# around the quantile threshold tau so M >= 0.5 <=> F >= tau exactly and 0.05 < M < 0.95 >= 15%.
DELTA_STD_FACTOR: float = 0.12
FEATHER_DELTA_MULT: float = 4.5

S2_MAX_IOU: float = 0.35
S3_MIN_IOU: float = 0.75
DEFAULT_EVAL_COVERAGE: float = 0.40


def source_sha256() -> str:
    """Return SHA256 digest of this cloud_haze_v2.py file."""
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def derived_seed(*tokens: object) -> int:
    """Platform-independent 64-bit deterministic seed from arbitrary tokens."""
    h = hashlib.sha256()
    h.update(__version__.encode("utf-8"))
    for token in tokens:
        h.update(b"\x1f")
        h.update(str(token).encode("utf-8"))
    return int.from_bytes(h.digest()[:8], "little", signed=False)


def smoothstep(x: np.ndarray) -> np.ndarray:
    """Standard cubic Hermite smoothstep mapping [0, 1] -> [0, 1] continuously."""
    t = np.clip(x, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def generate_fractal_canvas(
    seed: int,
    canvas_size: int = DEFAULT_CANVAS_SIZE,
    octaves: Sequence[Tuple[int, float]] = OCTAVE_SPECS,
) -> np.ndarray:
    """Generate a 2D 4-octave continuous fractal field without circular wrapping.

    Uses smoothstep-interpolated value noise on a non-periodic lattice of size
    canvas_size x canvas_size (default 256x256). Never calls np.roll or FFT wrap.
    """
    if canvas_size < 16:
        raise ValueError(f"canvas_size must be >= 16, got {canvas_size}")
    rng = np.random.default_rng(int(seed))
    field = np.zeros((canvas_size, canvas_size), dtype=np.float64)
    coords = np.arange(canvas_size, dtype=np.float64)
    for spacing, weight in octaves:
        if spacing <= 0 or weight <= 0:
            raise ValueError(f"Invalid octave spec ({spacing}, {weight})")
        pos = coords / float(spacing)
        idx0 = np.floor(pos).astype(np.int64)
        frac = smoothstep(pos - idx0)
        grid_n = int(idx0[-1]) + 2
        lattice = rng.random((grid_n, grid_n), dtype=np.float64)
        fy = frac[:, None]
        fx = frac[None, :]
        top = lattice[idx0[:, None], idx0] * (1.0 - fx) + lattice[idx0[:, None], idx0 + 1] * fx
        bot = lattice[(idx0 + 1)[:, None], idx0] * (1.0 - fx) + lattice[(idx0 + 1)[:, None], idx0 + 1] * fx
        field += float(weight) * (top * (1.0 - fy) + bot * fy)
    return field


def crop_canvas(
    canvas: np.ndarray,
    y0: int,
    x0: int,
    tile_size: int = DEFAULT_TILE_SIZE,
) -> np.ndarray:
    """Direct in-bounds crop of tile_size x tile_size from a larger canvas."""
    h, w = canvas.shape
    if y0 < 0 or x0 < 0 or y0 + tile_size > h or x0 + tile_size > w:
        raise ValueError(
            f"Crop ({y0}, {x0}) with tile_size={tile_size} out of bounds for canvas {(h, w)}"
        )
    return canvas[y0 : y0 + tile_size, x0 : x0 + tile_size].copy()


def field_to_soft_mask(
    field: np.ndarray,
    target_coverage: float,
    delta_std_factor: float = DELTA_STD_FACTOR,
    feather_mult: float = FEATHER_DELTA_MULT,
) -> np.ndarray:
    """Convert a continuous 2D field to a smoothstep-feathered soft mask M in [0, 1].

    Threshold tau is set to the (1 - target_coverage) quantile of F.
    With delta = delta_std_factor * std(F) (0.12 * std(F)) and symmetric half-width
    half_w = feather_mult * delta:
        M = smoothstep((F - (tau - half_w)) / (2 * half_w))
    Properties:
    - M >= 0.5 holds iff F >= tau, matching target_coverage with near-zero bias.
    - Strictly continuous smoothstep transition (no hard binary truncation).
    """
    field = np.asarray(field, dtype=np.float64)
    if field.ndim != 2 or field.size == 0 or not np.isfinite(field).all():
        raise ValueError("Expected finite nonempty 2D fractal field")
    if not (0.0 <= target_coverage <= 1.0):
        raise ValueError(f"target_coverage must be in [0, 1], got {target_coverage}")
    if target_coverage == 0.0:
        return np.zeros(field.shape, dtype=np.float32)
    if target_coverage == 1.0:
        return np.ones(field.shape, dtype=np.float32)

    sigma = float(np.std(field))
    if sigma <= 1e-12:
        raise ValueError("Degenerate constant fractal field")
    tau = float(np.quantile(field, 1.0 - float(target_coverage)))
    delta = float(delta_std_factor) * sigma
    half_w = float(feather_mult) * delta
    u = (field - (tau - half_w)) / (2.0 * half_w)
    soft = smoothstep(u).astype(np.float32)
    return np.clip(soft, 0.0, 1.0)


def binary_mask(soft_mask: np.ndarray, threshold: float = 0.5) -> np.ndarray:
    """Reporting binary cloud mask defined by M >= 0.5 per v7.2 §2.2."""
    return np.asarray(soft_mask, dtype=np.float32) >= float(threshold)


def mask_iou(mask_a: np.ndarray, mask_b: np.ndarray, threshold: float = 0.5) -> float:
    """Compute IoU between two soft or boolean masks (binarized at M >= 0.5)."""
    a = mask_a if mask_a.dtype == np.bool_ else binary_mask(mask_a, threshold)
    b = mask_b if mask_b.dtype == np.bool_ else binary_mask(mask_b, threshold)
    union = int(np.logical_or(a, b).sum())
    if union == 0:
        return 0.0
    inter = int(np.logical_and(a, b).sum())
    return float(inter) / float(union)


def mix_reflectance(
    x_clean: np.ndarray,
    soft_mask: np.ndarray,
    alpha_op: float = MAIN_ALPHA,
    obs_mask: Optional[np.ndarray] = None,
    albedo: np.ndarray = CLOUD_ALBEDO,
) -> np.ndarray:
    """Linear reflectance mixing in [0, 1] per v7.2 §2.2.

    Args:
        x_clean: float array of shape [4, H, W, 10] in [0, 1] reflectance domain.
        soft_mask: float array of shape [4, H, W] in [0, 1].
        alpha_op: optical opacity scalar in [0, 1] (0.35 / 0.60 / 0.85).
        obs_mask: optional binary observation mask O broadcastable to [4, H, W, 10].
            Positions with O == 0 are left unmodified so golden-order Z-score zeroing
            handles missing observations cleanly.
        albedo: 10-band cloud albedo vector.
    """
    x = np.asarray(x_clean, dtype=np.float32)
    m = np.asarray(soft_mask, dtype=np.float32)
    a = np.asarray(albedo, dtype=np.float32)
    if x.ndim != 4 or x.shape[0] != 4 or x.shape[-1] != 10:
        raise ValueError(f"Expected x_clean [4, H, W, 10], got {x.shape}")
    if m.shape != x.shape[:3]:
        raise ValueError(f"Expected soft_mask {x.shape[:3]}, got {m.shape}")
    if a.shape != (10,):
        raise ValueError(f"Expected 10-band albedo, got {a.shape}")
    if not (0.0 <= float(alpha_op) <= 1.0):
        raise ValueError(f"alpha_op must be in [0, 1], got {alpha_op}")
    if not np.isfinite(m).all() or float(m.min()) < 0.0 or float(m.max()) > 1.0:
        raise ValueError("soft_mask must be finite and within [0, 1]")

    eff = float(alpha_op) * m[..., None]  # [4, H, W, 1]
    mixed = np.clip((1.0 - eff) * x + eff * a[None, None, None, :], 0.0, 1.0).astype(np.float32)
    if obs_mask is not None:
        o = np.broadcast_to(np.asarray(obs_mask, dtype=bool), x.shape)
        mixed = np.where(o, mixed, x).astype(np.float32)
    return mixed


@dataclass(frozen=True)
class SceneResult:
    """Output of a v2 cloud scene realization."""

    x_cloud: np.ndarray          # [4, H, W, 10] float32 reflectance in [0, 1]
    soft_mask: np.ndarray        # [4, H, W] float32 M in [0, 1]
    scene: str                   # S0 / S1 / S2 / S3 / train
    alpha_op: float
    affected_seasons: Tuple[int, ...]
    coverage_actual: Dict[int, float]
    cross_season_iou: Optional[float]
    seed: int


def _sample_single_mask(
    seed: int,
    target_coverage: float,
    tile_size: int = DEFAULT_TILE_SIZE,
    canvas_size: int = DEFAULT_CANVAS_SIZE,
) -> Tuple[np.ndarray, np.ndarray, Tuple[int, int]]:
    """Sample one 256x256 canvas and a random in-bounds 128x128 crop."""
    rng = np.random.default_rng(int(seed))
    canvas = generate_fractal_canvas(int(rng.integers(0, 2**63)), canvas_size=canvas_size)
    max_off = canvas_size - tile_size
    y0 = int(rng.integers(0, max_off + 1))
    x0 = int(rng.integers(0, max_off + 1))
    crop = crop_canvas(canvas, y0, x0, tile_size=tile_size)
    mask = field_to_soft_mask(crop, target_coverage)
    return mask, canvas, (y0, x0)


def sample_paired_low_overlap_masks(
    seed: int,
    target_coverage: float = DEFAULT_EVAL_COVERAGE,
    max_iou: float = S2_MAX_IOU,
    tile_size: int = DEFAULT_TILE_SIZE,
    canvas_size: int = DEFAULT_CANVAS_SIZE,
    max_attempts: int = 128,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Generate two same-coverage soft masks (Ma, Mb) with binary IoU < max_iou.

    Used for both S2 evaluation and Fig. 3 same-tile 4-cloud permutation.
    """
    base_mask, _, _ = _sample_single_mask(
        derived_seed("pair_base", seed), target_coverage, tile_size, canvas_size
    )
    best_mask = None
    best_iou = 2.0
    for attempt in range(max_attempts):
        cand, _, _ = _sample_single_mask(
            derived_seed("pair_low", seed, attempt), target_coverage, tile_size, canvas_size
        )
        cur_iou = mask_iou(base_mask, cand)
        if cur_iou < float(max_iou):
            return base_mask, cand, cur_iou
        if cur_iou < best_iou:
            best_iou = cur_iou
            best_mask = cand
    raise RuntimeError(
        f"Failed to sample low-overlap mask with IoU < {max_iou} in {max_attempts} attempts "
        f"(best={best_iou:.4f})"
    )


def sample_paired_s2_s3_masks(
    seed: int,
    target_coverage: float = DEFAULT_EVAL_COVERAGE,
    s2_max_iou: float = S2_MAX_IOU,
    s3_min_iou: float = S3_MIN_IOU,
    tile_size: int = DEFAULT_TILE_SIZE,
    canvas_size: int = DEFAULT_CANVAS_SIZE,
    max_attempts: int = 128,
) -> Dict[str, Tuple[np.ndarray, np.ndarray, float]]:
    """Generate strictly paired S2 (low overlap) & S3 (high overlap) two-season masks.

    S2 and S3 share the exact same first-season mask M0 so any performance gap
    between S2 and S3 isolates cross-season overlap geometry at fixed coverage.
    """
    m0, canvas, (y0, x0) = _sample_single_mask(
        derived_seed("paired_s2_s3_anchor", seed), target_coverage, tile_size, canvas_size
    )

    # S2 second mask: independent continuous canvas until IoU < s2_max_iou
    m1_s2 = None
    iou_s2 = 2.0
    for attempt in range(max_attempts):
        cand, _, _ = _sample_single_mask(
            derived_seed("paired_s2_second", seed, attempt), target_coverage, tile_size, canvas_size
        )
        cur_iou = mask_iou(m0, cand)
        if cur_iou < float(s2_max_iou):
            m1_s2 = cand
            iou_s2 = cur_iou
            break
    if m1_s2 is None:
        raise RuntimeError(f"Failed to sample S2 mask with IoU < {s2_max_iou}")

    # S3 second mask: small in-bounds shift on the SAME 256x256 canvas, shrinking
    # displacement toward (0, 0) if needed to guarantee IoU > s3_min_iou (0.75)
    rng = np.random.default_rng(derived_seed("paired_s3_shift", seed))
    max_off = canvas_size - tile_size
    dy = int(rng.integers(-6, 7))
    dx = int(rng.integers(-6, 7))
    if dy == 0 and dx == 0:
        dy = 2
    m1_s3 = m0.copy()
    iou_s3 = 1.0
    while True:
        ny = int(np.clip(y0 + dy, 0, max_off))
        nx = int(np.clip(x0 + dx, 0, max_off))
        if (ny, nx) != (y0, x0):
            cand_s3 = field_to_soft_mask(crop_canvas(canvas, ny, nx, tile_size), target_coverage)
            cur_iou = mask_iou(m0, cand_s3)
            if cur_iou > float(s3_min_iou):
                m1_s3 = cand_s3
                iou_s3 = cur_iou
                break
        if dy == 0 and dx == 0:
            # Fallback to 1-pixel nudge if feasible, else exact anchor
            for ndy, ndx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                ny, nx = y0 + ndy, x0 + ndx
                if 0 <= ny <= max_off and 0 <= nx <= max_off:
                    cand_s3 = field_to_soft_mask(
                        crop_canvas(canvas, ny, nx, tile_size), target_coverage
                    )
                    cur_iou = mask_iou(m0, cand_s3)
                    if cur_iou > float(s3_min_iou):
                        m1_s3 = cand_s3
                        iou_s3 = cur_iou
                        break
            break
        dy = int(dy / 2)
        dx = int(dx / 2)

    return {
        "S2": (m0, m1_s2, float(iou_s2)),
        "S3": (m0, m1_s3, float(iou_s3)),
    }


def apply_eval_scene(
    x_clean: np.ndarray,
    sample_id: int,
    scene: str,
    eval_seed: int,
    alpha_op: float = MAIN_ALPHA,
    target_coverage: float = DEFAULT_EVAL_COVERAGE,
    obs_mask: Optional[np.ndarray] = None,
) -> SceneResult:
    """Apply frozen evaluation scene S0 / S1 / S2 / S3 to a single tile [4, 128, 128, 10].

    S2 and S3 deterministically draw the exact same affected season pair (t1, t2)
    and shared first-season mask for a given (sample_id, eval_seed).
    """
    if scene not in EVAL_SCENES:
        raise ValueError(f"Unknown scene {scene!r}; expected one of {EVAL_SCENES}")
    x = np.asarray(x_clean, dtype=np.float32)
    if x.ndim != 4 or x.shape[0] != 4 or x.shape[-1] != 10:
        raise ValueError(f"Expected tile shape [4, H, W, 10], got {x.shape}")
    h, w = x.shape[1], x.shape[2]
    if h != w:
        raise ValueError(f"Expected square tile, got {(h, w)}")

    soft_stack = np.zeros((4, h, w), dtype=np.float32)
    if scene == "S0":
        return SceneResult(
            x_cloud=x.copy(),
            soft_mask=soft_stack,
            scene="S0",
            alpha_op=0.0,
            affected_seasons=(),
            coverage_actual={},
            cross_season_iou=None,
            seed=int(eval_seed),
        )

    pair_seed = derived_seed("eval_pair", int(eval_seed), int(sample_id))
    season_rng = np.random.default_rng(derived_seed("eval_seasons", int(eval_seed), int(sample_id)))
    season_order = season_rng.permutation(4).tolist()

    if scene == "S1":
        t0 = int(season_order[0])
        m0, _, _ = _sample_single_mask(
            derived_seed("eval_s1", int(eval_seed), int(sample_id)),
            target_coverage=target_coverage,
            tile_size=h,
            canvas_size=max(DEFAULT_CANVAS_SIZE, h * 2),
        )
        soft_stack[t0] = m0
        affected = (t0,)
        cross_iou = None
    else:
        t0, t1 = sorted((int(season_order[0]), int(season_order[1])))
        paired = sample_paired_s2_s3_masks(
            seed=pair_seed,
            target_coverage=target_coverage,
            tile_size=h,
            canvas_size=max(DEFAULT_CANVAS_SIZE, h * 2),
        )
        m0, m1, cross_iou = paired[scene]
        soft_stack[t0] = m0
        soft_stack[t1] = m1
        affected = (t0, t1)

    x_cloud = mix_reflectance(x, soft_stack, alpha_op=alpha_op, obs_mask=obs_mask)
    cov_actual = {t: float(binary_mask(soft_stack[t]).mean()) for t in affected}
    return SceneResult(
        x_cloud=x_cloud,
        soft_mask=soft_stack,
        scene=scene,
        alpha_op=float(alpha_op),
        affected_seasons=affected,
        coverage_actual=cov_actual,
        cross_season_iou=cross_iou,
        seed=int(eval_seed),
    )


def sample_training_cloud_params(
    train_seed: int,
    epoch: int,
    sample_id: int,
    *,
    apply_prob: float = 1.0,
    min_seasons: int = 1,
    max_seasons: int = 3,
    coverage_range: Tuple[float, float] = (0.20, 0.65),
    alpha_choices: Tuple[float, ...] = (0.35, 0.60, 0.85),
    overlap_prob: float = 0.5,
) -> Dict[str, object]:
    """Deterministic step-level parameter draw shared by DualSup, CAC, and G.

    Depending only on (train_seed, epoch, sample_id) guarantees exact step-level
    pairing across DualSup, CAC, and G regardless of DataLoader worker count.
    """
    rng = np.random.default_rng(
        derived_seed("train_cloud_params", int(train_seed), int(epoch), int(sample_id))
    )
    applied = bool(rng.random() < float(apply_prob))
    if not applied:
        return {
            "applied": False,
            "seasons": (),
            "coverage": 0.0,
            "alpha_op": 0.0,
            "overlap": False,
            "sample_id": int(sample_id),
        }
    n_seasons = int(rng.integers(int(min_seasons), int(max_seasons) + 1))
    seasons = tuple(sorted(int(s) for s in rng.choice(4, size=n_seasons, replace=False).tolist()))
    coverage = float(rng.uniform(float(coverage_range[0]), float(coverage_range[1])))
    alpha_op = float(alpha_choices[int(rng.integers(0, len(alpha_choices)))])
    overlap = bool(n_seasons >= 2 and rng.random() < float(overlap_prob))
    return {
        "applied": True,
        "seasons": seasons,
        "coverage": coverage,
        "alpha_op": alpha_op,
        "overlap": overlap,
        "sample_id": int(sample_id),
    }


def apply_training_cloud(
    x_clean: np.ndarray,
    sample_id: int,
    train_seed: int,
    epoch: int,
    obs_mask: Optional[np.ndarray] = None,
    *,
    apply_prob: float = 1.0,
    min_seasons: int = 1,
    max_seasons: int = 3,
    coverage_range: Tuple[float, float] = (0.20, 0.65),
    alpha_choices: Tuple[float, ...] = (0.35, 0.60, 0.85),
    overlap_prob: float = 0.5,
) -> SceneResult:
    """Generate deterministic v2 training cloud view for DualSup / CAC."""
    x = np.asarray(x_clean, dtype=np.float32)
    h, w = x.shape[1], x.shape[2]
    params = sample_training_cloud_params(
        train_seed=train_seed,
        epoch=epoch,
        sample_id=sample_id,
        apply_prob=apply_prob,
        min_seasons=min_seasons,
        max_seasons=max_seasons,
        coverage_range=coverage_range,
        alpha_choices=alpha_choices,
        overlap_prob=overlap_prob,
    )
    soft_stack = np.zeros((4, h, w), dtype=np.float32)
    if not params["applied"]:
        return SceneResult(
            x_cloud=x.copy(),
            soft_mask=soft_stack,
            scene="train",
            alpha_op=0.0,
            affected_seasons=(),
            coverage_actual={},
            cross_season_iou=None,
            seed=int(train_seed),
        )

    seasons: Tuple[int, ...] = params["seasons"]  # type: ignore[assignment]
    coverage = float(params["coverage"])
    alpha_op = float(params["alpha_op"])
    overlap = bool(params["overlap"])
    canvas_size = max(DEFAULT_CANVAS_SIZE, h * 2)

    if overlap and len(seasons) >= 2:
        anchor_seed = derived_seed("train_ovl_anchor", train_seed, epoch, sample_id)
        m0, canvas, (y0, x0) = _sample_single_mask(anchor_seed, coverage, h, canvas_size)
        soft_stack[seasons[0]] = m0
        max_off = canvas_size - h
        for s in seasons[1:]:
            rng = np.random.default_rng(derived_seed("train_ovl_shift", train_seed, epoch, sample_id, s))
            dy = int(rng.integers(-6, 7))
            dx = int(rng.integers(-6, 7))
            ny = int(np.clip(y0 + dy, 0, max_off))
            nx = int(np.clip(x0 + dx, 0, max_off))
            soft_stack[s] = field_to_soft_mask(crop_canvas(canvas, ny, nx, h), coverage)
    else:
        for s in seasons:
            m_seed = derived_seed("train_indep", train_seed, epoch, sample_id, s)
            m_s, _, _ = _sample_single_mask(m_seed, coverage, h, canvas_size)
            soft_stack[s] = m_s

    x_cloud = mix_reflectance(x, soft_stack, alpha_op=alpha_op, obs_mask=obs_mask)
    cov_actual = {t: float(binary_mask(soft_stack[t]).mean()) for t in seasons}
    cross_iou = None
    if len(seasons) >= 2:
        ious = [
            mask_iou(soft_stack[seasons[i]], soft_stack[seasons[j]])
            for i in range(len(seasons))
            for j in range(i + 1, len(seasons))
        ]
        cross_iou = float(np.mean(ious))
    return SceneResult(
        x_cloud=x_cloud,
        soft_mask=soft_stack,
        scene="train",
        alpha_op=alpha_op,
        affected_seasons=seasons,
        coverage_actual=cov_actual,
        cross_season_iou=cross_iou,
        seed=int(train_seed),
    )


def build_four_permutation_views(
    x_clean: np.ndarray,
    sample_id: int,
    eval_seed: int,
    alpha_op: float = MAIN_ALPHA,
    target_coverage: float = DEFAULT_EVAL_COVERAGE,
    obs_mask: Optional[np.ndarray] = None,
) -> Dict[str, object]:
    """Construct the Fig. 3 same-tile 4-cloud permutation counterbalanced views.

    Fixes two seasons (t1, t2) and two 40%-coverage low-overlap masks (Ma, Mb):
      High overlap: (Ma, Ma), (Mb, Mb)
      Low  overlap: (Ma, Mb), (Mb, Ma)
    Returns the four degraded tiles, masks Ma/Mb, affected seasons, and IoU.
    """
    x = np.asarray(x_clean, dtype=np.float32)
    h, w = x.shape[1], x.shape[2]
    season_rng = np.random.default_rng(derived_seed("perm4_seasons", int(eval_seed), int(sample_id)))
    t1, t2 = sorted(int(s) for s in season_rng.choice(4, size=2, replace=False).tolist())
    ma, mb, ab_iou = sample_paired_low_overlap_masks(
        seed=derived_seed("perm4_masks", int(eval_seed), int(sample_id)),
        target_coverage=target_coverage,
        max_iou=S2_MAX_IOU,
        tile_size=h,
        canvas_size=max(DEFAULT_CANVAS_SIZE, h * 2),
    )

    def _make(m_t1: np.ndarray, m_t2: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        stack = np.zeros((4, h, w), dtype=np.float32)
        stack[t1] = m_t1
        stack[t2] = m_t2
        return mix_reflectance(x, stack, alpha_op=alpha_op, obs_mask=obs_mask), stack

    views = {
        "high_aa": _make(ma, ma),
        "high_bb": _make(mb, mb),
        "low_ab": _make(ma, mb),
        "low_ba": _make(mb, ma),
    }
    return {
        "sample_id": int(sample_id),
        "eval_seed": int(eval_seed),
        "seasons": (t1, t2),
        "alpha_op": float(alpha_op),
        "ma": ma,
        "mb": mb,
        "ma_coverage": float(binary_mask(ma).mean()),
        "mb_coverage": float(binary_mask(mb).mean()),
        "ab_iou": float(ab_iou),
        "views": views,
    }
