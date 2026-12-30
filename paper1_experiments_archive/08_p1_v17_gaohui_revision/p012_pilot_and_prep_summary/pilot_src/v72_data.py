"""P1 v7.2 dataset loader, dual-layer masks (O/V), normalization & sync geometry.

Implements P1 v7.2 §2.1 strictly:
  - Locked season order [DJF, MAM, JJA, SON] and 10 bands [B2..B8, B8A, B11, B12].
  - Dual-layer mask separation:
      O[t, h, w, b] in {0, 1}: observation validity (stats & [0,1] cloud mix;
          O == 0 MUST be set to 0.0 strictly AFTER Z-score standardization).
      V[h, w] in {0, 1}: effective pixel mask (excludes UNK_ID=0 & all-missing
          pixels; governs supervised CE, KL numerator/denominator, and metrics).
  - Synchronized geometric augmentation (H-flip, V-flip, k*90 deg rotation)
    shared across (X_clean, X_cloud, M, O, V, y). ColorJitter is forbidden.
  - Group G rectangular erasing fills 0.0 (band mean) AFTER Z-score on O == 1,
    matching training cloud probability, target area, and affected seasons.
  - Pluggable manifest & S3/local reader ready to bind to Ruan's
    train_3k_DRAFT.csv / val manifest / norm_stats.json once delivered.
"""

from __future__ import annotations

from collections import OrderedDict
import csv
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import tarfile
from typing import Dict, List, Optional, Sequence, Tuple
from urllib.parse import urlparse

import numpy as np
import torch
from torch.utils.data import Dataset

import cloud_haze_v2 as v2
from forty_adapter import BANDS, IGNORE_INDEX, SEASONS, encode_labels
from record_io import read_example

UNK_ID: int = 0
TILE_SHAPE: Tuple[int, int, int, int] = (4, 128, 128, 10)


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


class NormStats:
    """Frozen train-only Z-score statistics loaded from norm_stats.json.

    Accepts per-band (10,) or per-season-band (4, 10) arrays under common keys
    so Ruan's delivered norm_stats.json binds cleanly without rewriting math.
    """

    def __init__(
        self,
        mean: np.ndarray,
        std: np.ndarray,
        sha256_hex: Optional[str] = None,
        source_path: Optional[str] = None,
    ) -> None:
        m = np.asarray(mean, dtype=np.float32)
        s = np.asarray(std, dtype=np.float32)
        if m.shape != s.shape or m.shape not in ((10,), (4, 10)):
            raise ValueError(f"Expected mean/std shape (10,) or (4, 10), got {m.shape} / {s.shape}")
        if not (np.isfinite(m).all() and np.isfinite(s).all()) or bool((s <= 0).any()):
            raise ValueError("norm_stats mean must be finite and std strictly positive")
        self.mean = m.reshape((1, 1, 1, 10) if m.shape == (10,) else (4, 1, 1, 10))
        self.std = s.reshape((1, 1, 1, 10) if s.shape == (10,) else (4, 1, 1, 10))
        self.sha256 = sha256_hex
        self.source_path = source_path

    @classmethod
    def from_json(cls, path: Path | str, expected_sha256: Optional[str] = None) -> "NormStats":
        p = Path(path).resolve()
        digest = file_sha256(p)
        if expected_sha256 is not None and digest != expected_sha256:
            raise ValueError(f"norm_stats.json SHA256 mismatch: expected {expected_sha256}, got {digest}")
        raw = json.loads(p.read_text(encoding="utf-8-sig"))
        mean = None
        std = None
        for mk, sk in (
            ("mean", "std"),
            ("band_mean", "band_std"),
            ("s2_mean", "s2_std"),
            ("channel_mean", "channel_std"),
        ):
            if mk in raw and sk in raw:
                mean, std = raw[mk], raw[sk]
                break
        if mean is None or std is None:
            raise ValueError(f"Unsupported norm_stats.json keys: {sorted(raw.keys())}")
        if "split" in raw and str(raw["split"]).strip().lower() != "train":
            raise ValueError(f"norm_stats.json must be train-only, got split={raw['split']!r}")
        band_list = raw.get("band_order") or raw.get("bands")
        if band_list is not None and list(band_list) != list(BANDS):
            raise ValueError(f"norm_stats band order mismatch: {band_list} vs {list(BANDS)}")
        season_list = raw.get("season_order") or raw.get("seasons")
        if season_list is not None and list(season_list) != list(SEASONS):
            raise ValueError(f"norm_stats season order mismatch: {season_list} vs {list(SEASONS)}")
        return cls(np.asarray(mean, dtype=np.float32), np.asarray(std, dtype=np.float32), digest, str(p))

    @classmethod
    def default_smoke(cls) -> "NormStats":
        """Placeholder Sentinel-2 reflectance stats for offline synthetic unit tests ONLY."""
        mean = np.array([0.05, 0.07, 0.06, 0.10, 0.21, 0.25, 0.29, 0.28, 0.15, 0.08], dtype=np.float32)
        std = np.array([0.03, 0.03, 0.03, 0.04, 0.06, 0.07, 0.08, 0.08, 0.05, 0.04], dtype=np.float32)
        return cls(mean, std, sha256_hex="synthetic-smoke-only", source_path="synthetic")

    def standardize_with_obs_mask(self, x_reflectance: np.ndarray, obs_mask: np.ndarray) -> np.ndarray:
        """Golden order: Z-score in float32, then set O == 0 strictly to 0.0."""
        x = np.asarray(x_reflectance, dtype=np.float32)
        o = np.broadcast_to(np.asarray(obs_mask, dtype=bool), x.shape)
        z = (x - self.mean) / self.std
        z = np.where(o, z, 0.0).astype(np.float32)
        if not np.isfinite(z).all():
            raise ValueError("Non-finite value produced during Z-score standardization")
        return z


def normalize_reflectance(
    s2_raw: np.ndarray,
    scale_mode: str = "reflectance",
) -> np.ndarray:
    """Convert raw S2 array to [0, 1] reflectance domain without double scaling.

    scale_mode:
      - 'reflectance': already in [0, 1] (forbids dividing by 10000 again).
      - 'dn': raw Sentinel-2 L2A DN -> divide by 10000.0 and clip to [0, 1].
    """
    arr = np.asarray(s2_raw, dtype=np.float32)
    if arr.shape != TILE_SHAPE:
        raise ValueError(f"Expected S2 shape {TILE_SHAPE}, got {arr.shape}")
    if scale_mode == "dn":
        arr = np.clip(arr / 10000.0, 0.0, 1.0)
    elif scale_mode == "reflectance":
        # Guard against accidentally passing unscaled DN as reflectance
        finite_vals = arr[np.isfinite(arr)]
        if finite_vals.size > 0 and float(np.percentile(finite_vals, 99)) > 5.0:
            raise ValueError(
                "Input looks like unscaled DN (>5.0) while scale_mode='reflectance'; "
                "verify first-shard units per v7.2 §2.1!"
            )
        arr = np.clip(arr, 0.0, 1.0)
    else:
        raise ValueError(f"Unknown scale_mode {scale_mode!r}; expected 'reflectance' or 'dn'")
    return arr.astype(np.float32)


def normalize_obs_mask(
    s2: np.ndarray,
    raw_obs_mask: Optional[np.ndarray],
) -> np.ndarray:
    """Produce boolean observation mask O of shape [4, 128, 128, 10]."""
    finite = np.isfinite(s2)
    if raw_obs_mask is None:
        return finite.astype(bool)
    m = np.asarray(raw_obs_mask)
    if m.shape == (4, 128, 128):
        m = m[..., None]
    elif m.shape == (4, 128, 128, 1):
        pass
    elif m.shape != TILE_SHAPE:
        raise ValueError(f"Unsupported s2_mask shape {m.shape}; expected [4,128,128(,1|10)]")
    o = np.broadcast_to(m.astype(bool), TILE_SHAPE) & finite
    return o.copy()


def build_valid_pixel_mask(raw_label: np.ndarray, obs_mask: np.ndarray) -> np.ndarray:
    """Effective pixel mask V_i in {0,1}: excludes UNK_ID=0 AND all-missing pixels."""
    lbl = np.asarray(raw_label)
    if lbl.shape != (128, 128):
        raise ValueError(f"Expected label shape (128, 128), got {lbl.shape}")
    has_any_obs = np.asarray(obs_mask, dtype=bool).any(axis=(0, 3))  # [128, 128]
    return (lbl != UNK_ID) & has_any_obs


def sync_geometric_augment(
    arrays: Dict[str, np.ndarray],
    seed: int,
    epoch: int,
    sample_id: int,
) -> Tuple[Dict[str, np.ndarray], Dict[str, int]]:
    """Shared H-flip / V-flip / k*90 deg rotation across all spatial tensors.

    Spatial axes:
      - 4D [4, H, W, 10]: axes (1, 2)
      - 3D [4, H, W]:     axes (1, 2)
      - 2D [H, W]:        axes (0, 1)
    ColorJitter is strictly forbidden by v7.2 §2.1.
    """
    rng = np.random.default_rng(v2.derived_seed("sync_geom", int(seed), int(epoch), int(sample_id)))
    hflip = int(rng.integers(0, 2))
    vflip = int(rng.integers(0, 2))
    rot_k = int(rng.integers(0, 4))

    out: Dict[str, np.ndarray] = {}
    for key, arr in arrays.items():
        if arr is None:
            continue
        if arr.ndim in (3, 4):
            ax_h, ax_w = 1, 2
        elif arr.ndim == 2:
            ax_h, ax_w = 0, 1
        else:
            raise ValueError(f"Unexpected array ndim {arr.ndim} for {key}")
        val = arr
        if hflip:
            val = np.flip(val, axis=ax_w)
        if vflip:
            val = np.flip(val, axis=ax_h)
        if rot_k:
            val = np.rot90(val, k=rot_k, axes=(ax_h, ax_w))
        out[key] = np.ascontiguousarray(val)
    return out, {"hflip": hflip, "vflip": vflip, "rot_k": rot_k}


def apply_g_rect_erase_zscore(
    x_zscore: np.ndarray,
    obs_mask: np.ndarray,
    sample_id: int,
    train_seed: int,
    epoch: int,
    cloud_params: Dict[str, object],
    aspect_range: Tuple[float, float] = (0.5, 2.0),
) -> Tuple[np.ndarray, np.ndarray]:
    """Group G: budget-matched rectangular erasing in Z-score space (v7.2 §4.1).

    Shares (applied, seasons, target_coverage) with training clouds from the same
    (train_seed, epoch, sample_id) draw. Sets erased valid observations (O==1)
    to 0.0 (band mean after Z-score).
    """
    out = np.asarray(x_zscore, dtype=np.float32).copy()
    o = np.broadcast_to(np.asarray(obs_mask, dtype=bool), out.shape)
    erase_mask = np.zeros((4, 128, 128), dtype=bool)
    if not cloud_params.get("applied"):
        return out, erase_mask
    seasons = cloud_params["seasons"]
    coverage = float(cloud_params["coverage"])
    h, w = 128, 128
    area = coverage * h * w
    for season in seasons:
        rng = np.random.default_rng(
            v2.derived_seed("g_v72_rect", int(train_seed), int(epoch), int(sample_id), int(season))
        )
        low = max(aspect_range[0], area / (h * h))
        high = min(aspect_range[1], (w * w) / area)
        if low > high:
            low = high = math.sqrt(low * high)
        ratio = float(np.exp(rng.uniform(math.log(low), math.log(high))))
        rh = max(1, min(h, int(round(math.sqrt(area / ratio)))))
        rw = max(1, min(w, int(round(area / rh))))
        y0 = int(rng.integers(0, h - rh + 1))
        x0 = int(rng.integers(0, w - rw + 1))
        erase_mask[int(season), y0 : y0 + rh, x0 : x0 + rw] = True
        # Fill 0.0 on erased positions (O==0 is already 0.0 after Z-score)
        region_o = o[int(season), y0 : y0 + rh, x0 : x0 + rw, :]
        out[int(season), y0 : y0 + rh, x0 : x0 + rw, :] = np.where(
            region_o, 0.0, out[int(season), y0 : y0 + rh, x0 : x0 + rw, :]
        )
    return out, erase_mask


def _has_sealed_split_path(value):
    parts = str(value).lower().replace("\\", "/").rstrip("/").split("/")
    return (any(part in ("test", "test_20148", "testing") for part in parts[:-1])
            or bool(re.search(r"(?:^|[-_.])test(?:ing|_20148)?(?:$|[-_.])", parts[-1])))


def read_v72_manifest(
    path: Path | str,
    split: Optional[str] = None,
    allow_test: bool = False,
) -> List[Dict[str, object]]:
    """Read manifest CSV with strict test-split sealing guard."""
    p = Path(path).resolve()
    if not allow_test and _has_sealed_split_path(p):
        raise ValueError("Sealed ForTy test manifest cannot be opened without allow_test=True")
    with p.open("r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError(f"Empty manifest: {p}")

    seen = set()
    parsed: List[Dict[str, object]] = []
    for raw in rows:
        sid_raw = raw.get("sample_id") or raw.get("id")
        if sid_raw is None or str(sid_raw).strip() == "":
            raise ValueError(f"Manifest row missing sample_id/id: {raw}")
        sid = int(sid_raw)
        if sid in seen:
            raise ValueError(f"Duplicate sample_id {sid} in manifest {p}")
        seen.add(sid)

        row_split = (raw.get("split") or split or "").strip().lower()
        if row_split in ("val", "valid"):
            row_split = "validation"
        location_keys = ("archive_key", "source_shard", "s3_uri", "s3_path", "s3_key", "npz_path", "path", "shard")
        if not allow_test and (
            row_split in ("test", "test_20148", "testing")
            or any(_has_sealed_split_path(raw[key]) for key in location_keys if raw.get(key))
        ):
            raise ValueError("Sealed ForTy test split cannot be opened without allow_test=True")
        if split is not None:
            want = "validation" if split in ("val", "valid", "validation") else split
            if row_split and row_split != want:
                continue

        entry: Dict[str, object] = dict(raw)
        entry["sample_id"] = sid
        entry["split"] = row_split or (split or "train")
        parsed.append(entry)
    if not parsed:
        raise ValueError(f"No rows matched split={split!r} in {p}")
    return parsed


def _load_s3_bytes(s3_uri: str, s3_client=None) -> bytes:
    parsed = urlparse(s3_uri)
    if parsed.scheme != "s3" or not parsed.netloc or not parsed.path:
        raise ValueError(f"Invalid S3 URI: {s3_uri}")
    if s3_client is None:
        try:
            import boto3
        except ImportError as exc:
            raise ImportError(
                "Reading s3:// URIs directly requires boto3 (pip install boto3) or --s3-local-mirror"
            ) from exc
        s3_client = boto3.client("s3")
    resp = s3_client.get_object(Bucket=parsed.netloc, Key=parsed.path.lstrip("/"))
    return resp["Body"].read()


def _extract_member_from_s3_tar(
    bucket: str,
    archive_key: str,
    member_name: str,
    s3_client=None,
) -> bytes:
    """Stream an S3 .tar object once and return raw bytes of member_name."""
    if s3_client is None:
        try:
            import boto3
        except ImportError as exc:
            raise ImportError(
                "Reading S3 .tar archives requires boto3 (pip install boto3)"
            ) from exc
        s3_client = boto3.client("s3")
    resp = s3_client.get_object(Bucket=bucket, Key=archive_key.lstrip("/"))
    body = resp["Body"]
    try:
        with tarfile.open(fileobj=body, mode="r|") as tf:
            for member in tf:
                if member.isfile() and (
                    member.name == member_name or Path(member.name).name == member_name
                ):
                    extracted = tf.extractfile(member)
                    if extracted is None:
                        break
                    return extracted.read()
    finally:
        body.close()
    raise FileNotFoundError(f"Member {member_name!r} not found in s3://{bucket}/{archive_key}")


class ForTyV72Dataset(Dataset):
    """ForTy v7.2 dataset supporting Ruan's tar+npz staging layout, local npz, and S3."""

    def __init__(
        self,
        manifest_path: Path | str,
        split: str,
        norm_stats: NormStats,
        *,
        data_root: Optional[Path | str] = None,
        s3_bucket: Optional[str] = None,
        s3_prefix: Optional[str] = None,
        storage: str = "auto",
        scale_mode: str = "reflectance",
        mode: str = "dual",
        train_seed: int = 20261113,
        epoch: int = 1,
        augment_geom: bool = True,
        eval_scene: str = "S0",
        eval_seed: int = v2.EVAL_CLOUD_SEEDS[0],
        eval_alpha: float = v2.MAIN_ALPHA,
        allow_test: bool = False,
        verify_sha256: bool = True,
        max_open_tars: int = 32,
        limit: Optional[int] = None,
        rand_cloud_v81: bool = False,
        cov_min: float = 0.10,
        cov_max: float = 0.70,
        alpha_min: float = 0.35,
        alpha_max: float = 0.85,
        rand_cloud_mode: str = "sample",
    ) -> None:
        self.rows = read_v72_manifest(manifest_path, split=split, allow_test=allow_test)
        if limit is not None:
            self.rows = self.rows[: int(limit)]
        self.split = split
        self.norm_stats = norm_stats
        self.data_root = Path(data_root).resolve() if data_root is not None else None
        self.s3_bucket = s3_bucket.strip().replace("s3://", "").strip("/") if s3_bucket else None
        self.s3_prefix = s3_prefix.rstrip("/") if s3_prefix else None
        self.storage = storage
        self.scale_mode = scale_mode
        self.mode = mode  # 'clean' | 'g' | 'dual' | 'eval'
        self.train_seed = int(train_seed)
        self.epoch = int(epoch)
        self.augment_geom = bool(augment_geom)
        self.eval_scene = eval_scene
        self.eval_seed = int(eval_seed)
        self.eval_alpha = float(eval_alpha)
        self.verify_sha256 = bool(verify_sha256)
        self.max_open_tars = max(1, int(max_open_tars))
        # v8.1 continuous random cloud concentration (external sampling; cloud_haze_v2 unchanged)
        self.rand_cloud_v81 = bool(rand_cloud_v81)
        self.rand_cloud_mode = str(rand_cloud_mode)
        self.cov_min = float(cov_min)
        self.cov_max = float(cov_max)
        self.alpha_min = float(alpha_min)
        self.alpha_max = float(alpha_max)
        if self.rand_cloud_mode != "sample":
            raise ValueError("v8.1 currently supports rand_cloud_mode='sample' only")
        if not (0.0 <= self.cov_min < self.cov_max <= 1.0):
            raise ValueError(f"invalid coverage range [{self.cov_min}, {self.cov_max}]")
        if not (0.0 <= self.alpha_min < self.alpha_max <= 1.0):
            raise ValueError(f"invalid alpha range [{self.alpha_min}, {self.alpha_max}]")
        self._s3_client = None
        self._tar_cache: OrderedDict[str, Tuple[tarfile.TarFile, Dict[str, tarfile.TarInfo]]] = OrderedDict()

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def close(self) -> None:
        while self._tar_cache:
            _, (tf, _) = self._tar_cache.popitem(last=False)
            try:
                tf.close()
            except Exception:
                pass

    def __del__(self) -> None:
        self.close()

    def __len__(self) -> int:
        return len(self.rows)

    def _get_tar_handle(self, tar_path: Path) -> Tuple[tarfile.TarFile, Dict[str, tarfile.TarInfo]]:
        key = str(tar_path)
        if key in self._tar_cache:
            self._tar_cache.move_to_end(key)
            return self._tar_cache[key]
        if len(self._tar_cache) >= self.max_open_tars:
            _, (old_tf, _) = self._tar_cache.popitem(last=False)
            old_tf.close()
        tf = tarfile.open(tar_path, mode="r")
        index = {Path(m.name).name: m for m in tf.getmembers() if m.isfile()}
        self._tar_cache[key] = (tf, index)
        return tf, index

    def _parse_npz_bytes(
        self, raw_bytes: bytes, row: Dict[str, object]
    ) -> Tuple[np.ndarray, Optional[np.ndarray], np.ndarray]:
        expected_bytes = row.get("npz_bytes")
        if expected_bytes not in (None, "") and len(raw_bytes) != int(expected_bytes):
            raise ValueError(
                f"Sample {row['sample_id']} npz_bytes mismatch: "
                f"expected {expected_bytes}, got {len(raw_bytes)}"
            )
        expected_sha = row.get("npz_sha256")
        if self.verify_sha256 and expected_sha not in (None, ""):
            actual_sha = hashlib.sha256(raw_bytes).hexdigest()
            if actual_sha != str(expected_sha).strip().lower():
                raise ValueError(
                    f"Sample {row['sample_id']} npz_sha256 mismatch: "
                    f"expected {expected_sha}, got {actual_sha}"
                )
        with np.load(io.BytesIO(raw_bytes), allow_pickle=False) as d:
            if "sample_id" in d or "id" in d:
                rec_id = int(np.asarray(d["sample_id"] if "sample_id" in d else d["id"]).item())
                if rec_id != int(row["sample_id"]):
                    raise ValueError(f"NPZ sample_id {rec_id} != manifest sample_id {row['sample_id']}")
            s2 = np.asarray(d["s2"], dtype=np.float32)
            lbl = None
            for lk in ("labels", "segmentation_labels", "label", "y"):
                if lk in d:
                    lbl = np.asarray(d[lk])
                    break
            if lbl is None:
                raise KeyError(f"No label array found in npz keys: {list(d.keys())}")
            obs = None
            for ok in ("observation_mask", "s2_mask", "valid_mask", "obs_mask", "O"):
                if ok in d:
                    obs = np.asarray(d[ok])
                    break
            if "valid_pixel_mask" in d:
                expected_v = np.asarray(d["valid_pixel_mask"], dtype=bool)
                computed_v = build_valid_pixel_mask(lbl, normalize_obs_mask(s2, obs))
                if not np.array_equal(expected_v, computed_v):
                    raise ValueError(
                        f"Sample {row['sample_id']} valid_pixel_mask mismatch with (labels!=0 & O.any): "
                        f"diff_pixels={int(np.count_nonzero(expected_v != computed_v))}"
                    )
        return s2, obs, lbl

    def _read_tar_npz_record(
        self, row: Dict[str, object]
    ) -> Tuple[np.ndarray, Optional[np.ndarray], np.ndarray]:
        archive_key = str(row["archive_key"]).strip()
        member_name = str(row.get("archive_member") or f"{row['sample_id']}.npz").strip()
        split_name = str(row["split"]).strip()

        # 1) Fast path: pre-extracted local .npz under data_root
        if self.data_root is not None:
            for cand in (
                self.data_root / split_name / member_name,
                self.data_root / member_name,
            ):
                if cand.is_file():
                    return self._parse_npz_bytes(cand.read_bytes(), row)

            # 2) Local .tar archive under data_root
            tar_name = Path(archive_key).name
            for tar_cand in (
                self.data_root / archive_key,
                self.data_root / split_name / tar_name,
                self.data_root / tar_name,
            ):
                if tar_cand.is_file():
                    tf, idx = self._get_tar_handle(tar_cand)
                    info = idx.get(Path(member_name).name)
                    if info is None:
                        raise FileNotFoundError(f"{member_name} missing in local tar {tar_cand}")
                    extracted = tf.extractfile(info)
                    if extracted is None:
                        raise FileNotFoundError(f"Cannot extract {member_name} from {tar_cand}")
                    return self._parse_npz_bytes(extracted.read(), row)

        # 3) On-demand S3 streaming (optionally caching extracted .npz into data_root)
        bucket = self.s3_bucket
        key = archive_key
        if not bucket and self.s3_prefix and self.s3_prefix.startswith("s3://"):
            parsed = urlparse(self.s3_prefix)
            bucket = parsed.netloc
            if parsed.path.strip("/") and not key.startswith(parsed.path.strip("/")):
                key = f"{parsed.path.strip('/')}/{key.lstrip('/')}"
        if not bucket:
            raise FileNotFoundError(
                f"Cannot find local npz/tar for sample {row['sample_id']} ({archive_key}::{member_name}) "
                f"under data_root={self.data_root} and no --s3-bucket was provided."
            )
        if self._s3_client is None:
            import boto3
            self._s3_client = boto3.client("s3")
        raw_bytes = _extract_member_from_s3_tar(bucket, key, member_name, self._s3_client)
        result = self._parse_npz_bytes(raw_bytes, row)
        if self.data_root is not None:
            cache_path = self.data_root / split_name / member_name
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = cache_path.with_suffix(".npz.tmp")
            tmp.write_bytes(raw_bytes)
            os.replace(tmp, cache_path)
        return result

    def _resolve_location(self, row: Dict[str, object]) -> str:
        for key in ("s3_uri", "s3_path", "s3_key", "npz_path", "path", "shard"):
            val = row.get(key)
            if val:
                s = str(val).strip()
                if s.startswith("s3://"):
                    return s
                if self.data_root is not None:
                    return str((self.data_root / s).resolve())
                if self.s3_prefix is not None:
                    return f"{self.s3_prefix}/{s.lstrip('/')}"
                return s
        rel = f"{row['split']}/{row['sample_id']}.npz"
        if self.data_root is not None:
            return str((self.data_root / rel).resolve())
        if self.s3_prefix is not None:
            return f"{self.s3_prefix}/{rel}"
        raise ValueError(f"Cannot resolve sample path for row {row}")

    def _read_raw_record(self, row: Dict[str, object]) -> Tuple[np.ndarray, Optional[np.ndarray], np.ndarray]:
        fmt = self.storage
        if fmt == "auto":
            if row.get("archive_key") and row.get("archive_member"):
                fmt = "tar_npz"
            elif row.get("byte_offset") not in (None, "") and row.get("shard"):
                fmt = "tfrecord"
            else:
                fmt = "npz"

        if fmt == "tar_npz":
            return self._read_tar_npz_record(row)

        loc = self._resolve_location(row)
        is_s3 = loc.startswith("s3://")
        if fmt == "npz":
            if is_s3:
                if self._s3_client is None:
                    import boto3
                    self._s3_client = boto3.client("s3")
                raw_bytes = _load_s3_bytes(loc, self._s3_client)
            else:
                raw_bytes = Path(loc).read_bytes()
            return self._parse_npz_bytes(raw_bytes, row)

        if fmt == "tfrecord":
            if is_s3:
                raise NotImplementedError(
                    "Random-offset TFRecord reading directly over s3:// requires local shard sync/cache "
                    "(--data-root)."
                )
            ex = read_example(Path(loc), int(row["byte_offset"]))
            s2 = np.asarray(ex["s2"], dtype=np.float32)
            lbl = np.asarray(ex["segmentation_labels"])
            obs = np.asarray(ex["s2_mask"]) if "s2_mask" in ex else None
            return s2, obs, lbl

        raise ValueError(f"Unsupported storage format: {fmt}")

    def __getitem__(self, index: int) -> Dict[str, object]:
        row = self.rows[index]
        sid = int(row["sample_id"])
        s2_raw, obs_raw, lbl_raw = self._read_raw_record(row)
        return self._process_sample(sid, s2_raw, obs_raw, lbl_raw)

    def _process_sample(
        self,
        sid: int,
        s2_raw: np.ndarray,
        obs_raw: Optional[np.ndarray],
        lbl_raw: np.ndarray,
    ) -> Dict[str, object]:
        # 1) Reflectance domain [0, 1] + Observation mask O + Effective mask V
        obs = normalize_obs_mask(s2_raw, obs_raw)
        x_clean_ref = normalize_reflectance(np.where(obs, s2_raw, 0.0), scale_mode=self.scale_mode)
        valid_v = build_valid_pixel_mask(lbl_raw, obs)

        # 2) Cloud overlay strictly in [0, 1] reflectance domain (before Z-score!)
        soft_mask = np.zeros((4, 128, 128), dtype=np.float32)
        cloud_params = None
        if self.mode == "dual":
            if self.rand_cloud_v81:
                # v8.1: alpha_op independently ~ U(alpha_min, alpha_max) per sample,
                # coverage independently ~ U(cov_min, cov_max) inside apply_training_cloud.
                # cloud_haze_v2.py is NOT modified; its external range/choices hooks are used.
                alpha_rng = np.random.default_rng(
                    v2.derived_seed("rand_alpha_v81", int(self.train_seed), int(self.epoch), int(sid))
                )
                alpha_i = float(alpha_rng.uniform(self.alpha_min, self.alpha_max))
                cloud_params = v2.sample_training_cloud_params(
                    self.train_seed, self.epoch, sid,
                    coverage_range=(self.cov_min, self.cov_max),
                    alpha_choices=(alpha_i,),
                )
                cloud_params = dict(cloud_params)
                cloud_params["alpha_i"] = alpha_i
                res = v2.apply_training_cloud(
                    x_clean_ref, sid, self.train_seed, self.epoch, obs_mask=obs,
                    coverage_range=(self.cov_min, self.cov_max),
                    alpha_choices=(alpha_i,),
                )
            else:
                res = v2.apply_training_cloud(x_clean_ref, sid, self.train_seed, self.epoch, obs_mask=obs)
                cloud_params = v2.sample_training_cloud_params(self.train_seed, self.epoch, sid)
            x_cloud_ref = res.x_cloud
            soft_mask = res.soft_mask
        elif self.mode == "eval":
            res = v2.apply_eval_scene(
                x_clean_ref, sid, self.eval_scene, self.eval_seed, alpha_op=self.eval_alpha, obs_mask=obs
            )
            x_cloud_ref = res.x_cloud
            soft_mask = res.soft_mask
        elif self.mode == "g":
            cloud_params = v2.sample_training_cloud_params(self.train_seed, self.epoch, sid)
            x_cloud_ref = x_clean_ref.copy()
        else:
            x_cloud_ref = x_clean_ref.copy()

        # 3) Synchronized geometric augmentation across (X_clean, X_cloud, M, O, V, y)
        geometry = {"hflip": 0, "vflip": 0, "rot_k": 0}
        if self.augment_geom:
            aug, geometry = sync_geometric_augment(
                {
                    "x_clean": x_clean_ref,
                    "x_cloud": x_cloud_ref,
                    "soft_mask": soft_mask,
                    "obs": obs,
                    "valid_v": valid_v,
                    "label": np.asarray(lbl_raw, dtype=np.int64),
                },
                seed=self.train_seed,
                epoch=self.epoch,
                sample_id=sid,
            )
            x_clean_ref = aug["x_clean"]
            x_cloud_ref = aug["x_cloud"]
            soft_mask = aug["soft_mask"]
            obs = aug["obs"]
            valid_v = aug["valid_v"]
            lbl = aug["label"]
        else:
            lbl = np.asarray(lbl_raw, dtype=np.int64)

        # 4) Golden-order Z-score standardization -> O == 0 strictly filled with 0.0 AFTER Z-score
        x_clean_z = self.norm_stats.standardize_with_obs_mask(x_clean_ref, obs)
        x_cloud_z = self.norm_stats.standardize_with_obs_mask(x_cloud_ref, obs)

        if self.mode == "g" and cloud_params is not None:
            x_clean_z, erase_mask = apply_g_rect_erase_zscore(
                x_clean_z, obs, sid, self.train_seed, self.epoch, cloud_params
            )
            soft_mask = erase_mask.astype(np.float32)

        lbl_tensor = torch.from_numpy(lbl.copy())
        target_enc = encode_labels(lbl_tensor)
        # Ensure all-missing pixels also carry IGNORE_INDEX in encoded target
        v_tensor = torch.from_numpy(valid_v.copy())
        target_enc = torch.where(v_tensor, target_enc, torch.full_like(target_enc, IGNORE_INDEX))

        return {
            "id": sid,
            "geometry": geometry,
            "s2_clean_ref": torch.from_numpy(x_clean_ref.copy()),
            "s2_clean": torch.from_numpy(x_clean_z.copy()),
            "s2_cloud": torch.from_numpy(x_cloud_z.copy()),
            "soft_mask": torch.from_numpy(soft_mask.copy()),
            "obs_mask": torch.from_numpy(obs.copy()),
            "valid_mask": v_tensor,
            "label_raw": lbl_tensor,
            "target": target_enc,
            # Scalar cloud metadata for the v8.1 distribution gate (training ignores these).
            "cloud_applied": float(bool(cloud_params and cloud_params.get("applied"))),
            "cloud_coverage": float(cloud_params.get("coverage", 0.0)) if cloud_params else 0.0,
            "cloud_alpha_op": float(cloud_params.get("alpha_op", 0.0)) if cloud_params else 0.0,
        }


class SyntheticForTyV72Dataset(ForTyV72Dataset):
    """Offline synthetic dataset for unit tests / Step 1 code verification ONLY."""

    def __init__(
        self,
        num_samples: int,
        norm_stats: NormStats,
        *,
        mode: str = "dual",
        train_seed: int = 20261113,
        epoch: int = 1,
        augment_geom: bool = True,
        eval_scene: str = "S0",
        eval_seed: int = v2.EVAL_CLOUD_SEEDS[0],
        id_offset: int = 900000,
    ) -> None:
        self.rows = [{"sample_id": id_offset + i, "split": "synthetic"} for i in range(int(num_samples))]
        self.split = "synthetic"
        self.norm_stats = norm_stats
        self.data_root = None
        self.s3_bucket = None
        self.s3_prefix = None
        self.storage = "synthetic"
        self.scale_mode = "reflectance"
        self.mode = mode
        self.train_seed = int(train_seed)
        self.epoch = int(epoch)
        self.augment_geom = bool(augment_geom)
        self.eval_scene = eval_scene
        self.eval_seed = int(eval_seed)
        self.eval_alpha = v2.MAIN_ALPHA
        self.verify_sha256 = False
        self.max_open_tars = 1
        self.rand_cloud_v81 = False
        self.rand_cloud_mode = "sample"
        self.cov_min = 0.10
        self.cov_max = 0.70
        self.alpha_min = 0.35
        self.alpha_max = 0.85
        self._s3_client = None
        self._tar_cache = OrderedDict()

    def _read_raw_record(self, row: Dict[str, object]) -> Tuple[np.ndarray, Optional[np.ndarray], np.ndarray]:
        sid = int(row["sample_id"])
        rng = np.random.default_rng(v2.derived_seed("synthetic_tile", sid))
        # Healthy forest reflectance (B8 > B4 holds on >95% of forest pixels)
        base = np.array([0.04, 0.06, 0.05, 0.09, 0.21, 0.25, 0.30, 0.29, 0.14, 0.07], dtype=np.float32)
        s2 = np.clip(base[None, None, None, :] + rng.normal(0.0, 0.015, size=TILE_SHAPE).astype(np.float32), 0.01, 0.90)
        obs = np.ones(TILE_SHAPE, dtype=bool)
        # Inject missing-observation patches (some single-season, some all-season)
        obs[0, :8, :8, :] = False
        obs[:, 120:, 120:, :] = False
        s2[~obs] = np.nan  # test that golden order sanitizes NaN in O==0 cleanly
        lbl = rng.integers(1, 9, size=(128, 128), dtype=np.int64)
        lbl[:8, 120:] = UNK_ID
        # Ensure all 3 forest classes exist
        lbl[10:20, 10:20] = 1
        lbl[20:30, 10:20] = 2
        lbl[30:40, 10:20] = 3
        return s2, obs, lbl
