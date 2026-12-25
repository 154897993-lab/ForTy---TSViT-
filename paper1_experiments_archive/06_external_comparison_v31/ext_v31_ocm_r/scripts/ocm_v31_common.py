#!/usr/bin/env python3
"""Shared helpers for OCM-R Phase 2 (cache build, evaluation, benchmarking).

All functions are deterministic and reuse the Phase-1 locked preprocessing
(see $OUT/q01d/q01d_report.json -> locked_preprocessing):
  * bands [2,1,6] (B4,B3,B8), physical reflectance [0,1]
  * obs_mask == False -> -1.0 per band, no_data_value=-1.0, apply_no_data_mask=True
  * omnicloudmask predict_from_batch(batch_size=16, inference_dtype=float32)
  * strict fp32: torch.backends.cudnn.allow_tf32=False / cuda.matmul.allow_tf32=False
"""
from __future__ import annotations

import csv
import hashlib
import io
import sys
import tarfile
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parents[1]
REPO = OUT / "repo"
for _p in (str(REPO), str(OUT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import q01d_ocm_audit as qa  # noqa: E402  (sets strict fp32 TF32 flags)
import cloud_haze_v2 as cloud  # noqa: E402
from v72_data import (  # noqa: E402
    NormStats, build_valid_pixel_mask, file_sha256, normalize_obs_mask,
    normalize_reflectance,
)

DATA_ROOT = Path("/opt/dlami/nvme/ocm_ext_v31/data_root")
VAL_TAR_DIR = DATA_ROOT / "validation"
CACHE_DIR = OUT / "ocm_cache"
CACHE_SAMPLES_DIR = CACHE_DIR / "samples"
CACHE_META_DIR = CACHE_DIR / "meta"
EVAL_DIR = OUT / "eval"
VAL_MANIFEST = OUT / "data/manifests/validation_manifest.csv"
NORM_STATS = OUT / "data/manifests/norm_stats.json"
VAL_MANIFEST_SHA = "9e9f41aa8b3777654bf44f20ea3abecd3e509706541ea4ed33e8caef7ed24ac3"

EVAL_CLOUD_SEEDS = tuple(cloud.EVAL_CLOUD_SEEDS)
ALPHA_OP = float(cloud.MAIN_ALPHA)            # 0.60
TARGET_COV = float(cloud.DEFAULT_EVAL_COVERAGE)  # 0.40

TAG_INFO = {}
for _sc in ("S1", "S2", "S3"):
    for _sd in EVAL_CLOUD_SEEDS:
        TAG_INFO[f"{_sc}_{_sd}"] = (_sc, int(_sd))
for _sd in EVAL_CLOUD_SEEDS:
    TAG_INFO[f"SCG_{_sd}"] = ("SCG", int(_sd))
TAGS = tuple(TAG_INFO.keys())
EVAL_SCENARIOS = (("S0", None),) + tuple(
    (sc, sd) for sc in ("S1", "S2", "S3") for sd in EVAL_CLOUD_SEEDS
) + tuple(("SCG", sd) for sd in EVAL_CLOUD_SEEDS)


def scenario_key(scene, seed):
    return scene if seed is None else f"{scene}:{seed}"


def utcnow():
    from datetime import datetime, timezone
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def load_manifest():
    with VAL_MANIFEST.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != 19661 or any(r["split"] != "validation" for r in rows):
        raise ValueError("unexpected validation manifest")
    for r in rows:
        r["sid"] = int(r["sample_id"])
        r["shard_idx"] = int(Path(r["archive_key"]).stem)
    return rows


def shard_groups(rows):
    groups = {}
    for r in rows:
        groups.setdefault(r["shard_idx"], []).append(r)
    return [(idx, groups[idx]) for idx in sorted(groups)]


def val_tar_path(shard_idx):
    return VAL_TAR_DIR / f"{int(shard_idx):05d}.tar"


def parse_npz_bytes(raw, row, verify=True):
    if verify:
        if len(raw) != int(row["npz_bytes"]):
            raise ValueError(f"{row['sample_id']} npz_bytes mismatch")
        if hashlib.sha256(raw).hexdigest() != str(row["npz_sha256"]).strip().lower():
            raise ValueError(f"{row['sample_id']} npz_sha256 mismatch")
    with np.load(io.BytesIO(raw), allow_pickle=False) as d:
        s2 = np.asarray(d["s2"], dtype=np.float32)
        obs_raw = np.asarray(d["observation_mask"])
        labels = np.asarray(d["labels"])
        valid = np.asarray(d["valid_pixel_mask"], dtype=bool)
        rec_id = int(np.asarray(d["sample_id"]).item())
    if rec_id != int(row["sample_id"]):
        raise ValueError(f"npz sample_id {rec_id} != manifest {row['sample_id']}")
    obs = normalize_obs_mask(s2, obs_raw)
    if not np.array_equal(valid, build_valid_pixel_mask(labels, obs)):
        raise ValueError(f"{row['sample_id']} valid_pixel_mask mismatch")
    x_clean = normalize_reflectance(np.where(obs, s2, 0.0), scale_mode="reflectance")
    return {"x_clean": x_clean, "obs": obs, "labels": labels, "valid": valid}


def eval_scenes_for_seed(x_clean, sid, seed, obs, alpha_op=ALPHA_OP, target_coverage=TARGET_COV):
    """Bit-identical fused S1/S2/S3 realization for one (sample, seed).

    Replicates cloud_haze_v2.apply_eval_scene step by step while sharing the
    single sample_paired_s2_s3_masks() call between S2 and S3.
    Returns {scene: (x_cloud_ref float32 [4,H,W,10], soft_mask float32 [4,H,W])}.
    """
    x = np.asarray(x_clean, dtype=np.float32)
    if x.ndim != 4 or x.shape[0] != 4 or x.shape[-1] != 10:
        raise ValueError("expected [4,H,W,10]")
    h, w = x.shape[1], x.shape[2]
    if h != w:
        raise ValueError("expected square tile")
    canvas = max(cloud.DEFAULT_CANVAS_SIZE, h * 2)
    season_rng = np.random.default_rng(cloud.derived_seed("eval_seasons", int(seed), int(sid)))
    season_order = season_rng.permutation(4).tolist()
    out = {}
    # S1
    t0 = int(season_order[0])
    m0, _, _ = cloud._sample_single_mask(
        cloud.derived_seed("eval_s1", int(seed), int(sid)),
        target_coverage=target_coverage, tile_size=h, canvas_size=canvas)
    soft = np.zeros((4, h, w), dtype=np.float32)
    soft[t0] = m0
    out["S1"] = (cloud.mix_reflectance(x, soft, alpha_op=alpha_op, obs_mask=obs), soft)
    # S2 / S3 share the same paired masks call
    t0p, t1p = sorted((int(season_order[0]), int(season_order[1])))
    paired = cloud.sample_paired_s2_s3_masks(
        seed=cloud.derived_seed("eval_pair", int(seed), int(sid)),
        target_coverage=target_coverage, tile_size=h, canvas_size=canvas)
    for sc in ("S2", "S3"):
        ma, mb, _ = paired[sc]
        soft = np.zeros((4, h, w), dtype=np.float32)
        soft[t0p] = ma
        soft[t1p] = mb
        out[sc] = (cloud.mix_reflectance(x, soft, alpha_op=alpha_op, obs_mask=obs), soft)
    return out


def frame_content_hash(inp_chw_frame, obs3_frame):
    """Content hash of the 3-band physical OCM input (incl. sentinel fill) + obs_mask."""
    h = hashlib.sha256()
    h.update(np.ascontiguousarray(inp_chw_frame, dtype=np.float32).tobytes())
    h.update(np.ascontiguousarray(obs3_frame, dtype=bool).tobytes())
    return h.hexdigest()


def reconstruct_cls(s0_cls, mod_seasons, mod_cls):
    cls = np.array(s0_cls, dtype=np.uint8, copy=True)
    if len(mod_seasons):
        cls[np.asarray(mod_seasons, dtype=np.int64)] = mod_cls
    return cls


def cache_shard_path(shard_idx):
    return CACHE_SAMPLES_DIR / f"{int(shard_idx):04d}.npz"


def load_cache_shard(shard_idx):
    return np.load(cache_shard_path(shard_idx), allow_pickle=False)
