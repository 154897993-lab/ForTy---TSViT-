"""Opt-in continuous-field clouds. The fe65c15f vendor engine stays frozen."""

from dataclasses import dataclass

import numpy as np

from ruan_vendor.vendor.cloud_haze import (
    C_OVERLAP_IOU_MIN,
    MAX_COVERAGE,
    MIN_COVERAGE,
    CloudHazeEngine as FrozenCloudHazeEngine,
    _rng_shift,
    _season_mask_seed,
    iou,
)

__version__ = "1.1.0-20261126"
FEATHER_WIDTH_PX = 2.5
TEXTURE_SCALES = ((48, 0.58), (24, 0.27), (12, 0.11), (6, 0.04))


@dataclass(frozen=True)
class CloudMask:
    """A reporting core and a separate opacity field with a feathered halo."""

    binary: np.ndarray
    soft: np.ndarray

    def __post_init__(self):
        b, s = self.binary, self.soft
        if b.ndim != 2 or b.dtype != np.bool_ or s.shape != b.shape:
            raise ValueError("Expected a 2D boolean core and a same-sized soft mask")
        if not np.isfinite(s).all() or np.any((s < 0) | (s > 1)):
            raise ValueError("Soft mask must be finite and in [0, 1]")
        if np.any(b & (s <= 0)):
            raise ValueError("Every core pixel must have positive opacity")

    def metadata(self, shift=(0, 0)):
        return {
            "binary": self.binary,
            "soft": self.soft,
            "coverage_actual": float(self.binary.mean()),
            "shift": shift,
        }


def _smoothstep(x):
    t = np.clip(x, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def continuous_field(shape, seed, padding=0):
    """Sample a smooth finite field on a canvas larger than the image.

    The coarse components form connected cloud clusters. The weaker short-scale
    components shape their edges. No component uses periodic boundary conditions.
    """
    h, w = shape
    if min(h, w) < 1 or padding < 0:
        raise ValueError("Invalid field size or padding")
    height, width = h + 2 * padding, w + 2 * padding
    rng = np.random.default_rng(seed)
    field = np.zeros((height, width), dtype=np.float64)
    for spacing, weight in TEXTURE_SCALES:
        y = np.arange(height, dtype=np.float64) / spacing
        x = np.arange(width, dtype=np.float64) / spacing
        y0, x0 = y.astype(int), x.astype(int)
        dy, dx = _smoothstep(y - y0)[:, None], _smoothstep(x - x0)[None, :]
        points = rng.random((y0[-1] + 2, x0[-1] + 2))
        top = points[y0[:, None], x0] * (1 - dx) + points[y0[:, None], x0 + 1] * dx
        bottom = points[(y0 + 1)[:, None], x0] * (1 - dx) + points[(y0 + 1)[:, None], x0 + 1] * dx
        field += weight * (top * (1 - dy) + bottom * dy)
    return field


def shifted_window(canvas, shape, padding, shift):
    """Use an in-bounds window of a larger field for signed (row, column) shifts."""
    h, w = shape
    dy, dx = shift
    if canvas.shape != (h + 2 * padding, w + 2 * padding):
        raise ValueError("Canvas size does not match the declared padding")
    if max(abs(dy), abs(dx)) > padding:
        raise ValueError("Shift exceeds available field; cannot wrap around")
    y, x = padding - dy, padding - dx
    return canvas[y:y + h, x:x + w]


def feather_opacity(field, core, width=FEATHER_WIDTH_PX):
    """Feather on both sides of the core using a bounded distance to its edge."""
    if not np.isfinite(width) or width <= 0:
        raise ValueError("Feather width must be finite and positive")
    if not core.any():
        return np.zeros(core.shape, dtype=np.float32)
    radius = int(np.ceil(width + 0.5))
    h, w = core.shape
    padded = np.pad(core, radius, mode="edge")
    distance2 = np.full(core.shape, (width + 0.5) ** 2, dtype=np.float64)
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            d2 = dy * dy + dx * dx
            if not 0 < d2 < (width + 0.5) ** 2:
                continue
            neighbor = padded[radius + dy:radius + dy + h, radius + dx:radius + dx + w]
            different = neighbor != core
            distance2[different] = np.minimum(distance2[different], d2)
    distance = np.sqrt(distance2) - 0.5
    signed = np.where(core, distance, -distance)
    fade = _smoothstep(0.5 + signed / (2.0 * width))
    edge_value = float(field[core].min())
    texture = np.clip((field - edge_value) / max(float(field.max()) - edge_value, 1e-12), 0, 1)
    return (fade * (0.38 + 0.62 * texture)).astype(np.float32)


def mask_from_field(field, coverage):
    """Keep the requested core area; feathering may extend opacity outside it."""
    field = np.asarray(field)
    if field.ndim != 2 or not field.size or not np.isfinite(field).all():
        raise ValueError("Expected a nonempty, finite 2D cloud field")
    if not 0 <= coverage <= 1:
        raise ValueError("Coverage must be in [0, 1]")
    count = round(field.size * coverage)
    core = np.zeros(field.shape, dtype=bool)
    if count:
        flat = field.ravel()
        cutoff = np.partition(flat, flat.size - count)[flat.size - count]
        selected = flat > cutoff
        missing = count - int(selected.sum())
        if missing:
            selected[np.flatnonzero(flat == cutoff)[:missing]] = True
        core = selected.reshape(field.shape)
    return CloudMask(core, feather_opacity(field, core))


def _overlap_window(canvas, shape, padding, coverage, anchor, offset, base):
    """Reduce the relative displacement until the reporting core meets the IoU floor."""
    relative = tuple(x - y for x, y in zip(offset, anchor))
    while relative != (0, 0):
        shift = tuple(x + y for x, y in zip(anchor, relative))
        candidate = mask_from_field(shifted_window(canvas, shape, padding, shift), coverage)
        if iou(base.binary, candidate.binary) >= C_OVERLAP_IOU_MIN:
            return candidate, shift
        relative = tuple(int(x / 2) for x in relative)
    return base, anchor


def paired_masks(shape, seed, coverage, independent_offsets, overlap_offsets, *, min_padding=64):
    """Generate S2/S3 from one finite canvas and a shared first-season window.

    Offsets use signed (row, column) displacements. Returns scene keys mapped to
    two CloudMask objects and their effective offsets. The second S3 offset
    may move towards the common anchor to enforce the original IoU floor.
    """
    p0, p1 = [tuple(x) for x in independent_offsets]
    q0, q1 = [tuple(x) for x in overlap_offsets]
    if p0 != q0:
        raise ValueError("Paired scenes must share the first-season offset")
    padding = max(min_padding, *(abs(x) for shift in (p0, p1, q1) for x in shift))
    canvas = continuous_field(shape, seed, padding)
    base = mask_from_field(shifted_window(canvas, shape, padding, p0), coverage)
    independent = mask_from_field(shifted_window(canvas, shape, padding, p1), coverage)
    overlap, effective = _overlap_window(canvas, shape, padding, coverage, p0, q1, base)
    return {
        "S2": ((base, independent), (p0, p1)),
        "S3": ((base, overlap), (p0, effective)),
    }


class CloudHazeEngine(FrozenCloudHazeEngine):
    """Use v1.1 masks with the original optical mixing and haze equations.

    External masks must provide both their binary core and their soft opacity
    as CloudMask. A positive halo must not silently expand the reporting region.
    """

    @staticmethod
    def _make_mask(seed, shape_hw, coverage, coverage_jitter=0.03):
        rng = np.random.default_rng(seed)
        target = float(np.clip(coverage + rng.uniform(-coverage_jitter, coverage_jitter),
                               MIN_COVERAGE, MAX_COVERAGE))
        field_seed = int(rng.integers(0, 2**32))
        result = mask_from_field(continuous_field(shape_hw, field_seed), target).metadata()
        result["coverage_target"] = target
        return result

    def _build_season_masks(self, seed, shape_thwc, p, seasons, mask, overlap, overlap_shift):
        shape = tuple(shape_thwc[1:3])
        if not seasons:
            return {}
        if mask is not None:
            if not isinstance(mask, CloudMask) or mask.binary.shape != shape:
                raise ValueError("v1.1 requires a same-size CloudMask with explicit binary and soft arrays")
            return {season: mask.metadata() for season in seasons}
        if not overlap:
            return {
                season: self._make_mask(_season_mask_seed(seed, season), shape, p["cloud_coverage"])
                for season in seasons
            }

        # Keep the target sampled by _make_mask, including an overriding
        # training wrapper's choice of zero coverage jitter.
        target = self._make_mask(seed, shape, p["cloud_coverage"])["coverage_target"]
        padding = max(0, int(overlap_shift))
        canvas = continuous_field(shape, seed, padding)
        base = mask_from_field(shifted_window(canvas, shape, padding, (0, 0)), target)
        result = {seasons[0]: base.metadata()}
        for season in seasons[1:]:
            requested = _rng_shift(np.random.default_rng(int(seed) + season), padding)
            placed, effective = _overlap_window(canvas, shape, padding, target, (0, 0), requested, base)
            result[season] = placed.metadata(effective)
        for item in result.values():
            item["coverage_target"] = target
        return result

    def degrade(self, *args, **kwargs):
        result = super().degrade(*args, **kwargs)
        if isinstance(result, tuple):
            result[1]["engine"] = f"cloud_haze v{__version__}"
            result[1]["feather_width_px"] = FEATHER_WIDTH_PX
        return result
