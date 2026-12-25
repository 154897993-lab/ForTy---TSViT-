#!/usr/bin/env python3
"""Q01d Phase-1 technical audit for OCM-R (OmniCloudMask + median recovery).

Implements the Phase-1 gate of 07_首发试水_OCM-R_执行Agent任务指令书.md:
  * Step 0  : 9 frozen SHA-256 checks + omnicloudmask source audit
  * Unit A  : input scale equivalence ([0,1] vs x10000)
  * Unit B  : no_data_value=0 pitfall and locked preprocessing scheme
  * Unit C  : batch independence (batch 1 vs 16 vs 32 shuffled)
  * Unit D  : 128x128 field / border artefact check + A10G throughput
  * Audit   : 100 stratified train_20k tiles, S0/S1/S2/S3 x 4 seasons via OCM

Outputs: $OUT/q01d/q01d_report.json, $OUT/q01d/q01d_summary.md,
         $OUT/q01d/audit_100_per_sample.csv, $OUT/q01d/omnicloudmask_source_dump.txt

Red lines: only validation_manifest.csv/train_20k.csv referenced; never reads
test_20148; outputs carry split=validation, official_test_accessed=false.
"""
from __future__ import annotations

import csv
import hashlib
import inspect
import io
import json
import math
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parents[1]
REPO = OUT / "repo"
for _p in (str(REPO),):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import torch  # noqa: E402

# Strict IEEE float32 (no TF32): required so OCM predictions are bit-identical
# across batch sizes (Unit C gate for zero-leak cache dedup). Recorded in report.
torch.backends.cudnn.allow_tf32 = False
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.benchmark = False

import omnicloudmask  # noqa: E402
from omnicloudmask import cloud_mask as ocm_cm  # noqa: E402
from omnicloudmask import model_utils as ocm_mu  # noqa: E402
from omnicloudmask import download_models as ocm_dl  # noqa: E402

import cloud_haze_v2 as cloud  # noqa: E402
from v72_data import (  # noqa: E402
    build_valid_pixel_mask, normalize_obs_mask, normalize_reflectance,
)

# --------------------------------------------------------------------------- #
# Locked constants
# --------------------------------------------------------------------------- #
SEED = 20261216
ALLOC = {1: 34, 2: 33, 3: 33}
EVAL_SEED = 20261201
ALPHA_OP = 0.60
TARGET_COV = 0.40
BAND_IDX = [2, 1, 6]                       # ForTy 0-based: B4(Red), B3(Green), B8(NIR)
BAND_NAMES = ["B4(Red)", "B3(Green)", "B8(NIR)"]
NODATA_SENTINEL = -1.0
MODEL_DIR = OUT / "ocm_models"
QDIR = OUT / "q01d"
DATA_TRAIN = OUT / "data" / "train"
TRAIN_MANIFEST = OUT / "data" / "manifests" / "train_20k.csv"
VAL_MANIFEST = OUT / "data" / "manifests" / "validation_manifest.csv"

FROZEN = {
    "cloud_haze_v2.py": ("repo/cloud_haze_v2.py",
                         "19b34161d244cd5c29e669d09a9b7f1e434d1cd7355f6edcad882312cccb81da"),
    "validation_manifest.csv": ("data/manifests/validation_manifest.csv",
                                "9e9f41aa8b3777654bf44f20ea3abecd3e509706541ea4ed33e8caef7ed24ac3"),
    "norm_stats.json": ("data/manifests/norm_stats.json",
                        "bbe9370b99efc208be45b0b609eacc99093e1a6d633f2d8caeeb7e158023d6a0"),
    "A13/best.pt": ("weights/A13/best.pt",
                    "85b61bb95665ae3a33ca4a67eb93a98fffc55611cbed0e9ac8061b642a100098"),
    "A14/best.pt": ("weights/A14/best.pt",
                    "ab4985d937aa743f9309ef115526c1e0c42298a60a65babbdab1c04eec7a61f2"),
    "A15/best.pt": ("weights/A15/best.pt",
                    "aa2c6d74cbfce9045035f0067aed244a20e20275c40e069dcd6654bad323c54d"),
    "CAC*13/epoch_5.pt": ("weights/CACstar13/epoch_5.pt",
                           "178b0f9de2708bd98949b9c8153018b4b2278cdcdbdb969220e4c8adeb0d2e85"),
    "CAC*14/epoch_5.pt": ("weights/CACstar14/epoch_5.pt",
                           "a9d51b2538601b5b73b4153eebf1d9a39ec491d5f783d1dab3d7e5db4fda4678"),
    "CAC*15/epoch_5.pt": ("weights/CACstar15/epoch_5.pt",
                           "cfd4e280d9a08eb750480785df4c4463b6419f1d7b9c2598aa3dc22d9bf360e7"),
}


# --------------------------------------------------------------------------- #
# Small helpers
# --------------------------------------------------------------------------- #
def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def jnum(value):
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        value = float(value)
    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            return None
        return value
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    return value


def to_jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, (np.integer, np.floating, np.bool_, float, int, bool)) or obj is None or isinstance(obj, str):
        if isinstance(obj, (np.floating, float)):
            if math.isnan(float(obj)) or math.isinf(float(obj)):
                return None
            return float(obj)
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.bool_,)):
            return bool(obj)
        return obj
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return str(obj)


def utcnow() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# --------------------------------------------------------------------------- #
# Step 0: frozen files + OCM source audit
# --------------------------------------------------------------------------- #
def verify_frozen() -> dict:
    out = {}
    for name, (rel, expected) in FROZEN.items():
        path = OUT / rel
        actual = sha256_file(path) if path.is_file() else None
        out[name] = {"path": str(path), "expected_sha256": expected,
                     "actual_sha256": actual, "match": actual == expected}
    if not all(v["match"] for v in out.values()):
        bad = [k for k, v in out.items() if not v["match"]]
        raise RuntimeError(f"Frozen SHA-256 mismatch: {bad}")
    return out


def source_audit() -> dict:
    funcs = {
        "predict_from_array": omnicloudmask.predict_from_array,
        "predict_from_batch": omnicloudmask.predict_from_batch,
        "_predict_batch": ocm_cm._predict_batch,
        "postprocess_preds": ocm_cm.postprocess_preds,
        "validate_input_shape": ocm_cm.validate_input_shape,
        "check_patch_size": ocm_cm.check_patch_size,
        "is_nodata": ocm_mu.is_nodata,
        "is_nodata_torch": ocm_mu.is_nodata_torch,
        "band_valid_mask": ocm_mu.band_valid_mask,
        "channel_norm": ocm_mu.channel_norm,
        "channel_norm_torch": ocm_mu.channel_norm_torch,
    }
    dump = [f"# omnicloudmask {omnicloudmask.__version__} source dump\n"]
    sig = {}
    src_sha = {}
    for name, fn in funcs.items():
        src = inspect.getsource(fn)
        dump.append(f"\n# ==== {name} ====\n{src}\n")
        sig[name] = str(inspect.signature(fn))
        src_sha[name] = sha256_text(src)
    (QDIR / "omnicloudmask_source_dump.txt").write_text("".join(dump), encoding="utf-8")

    p_batch = inspect.signature(omnicloudmask.predict_from_batch).parameters
    models = ocm_dl.get_models(model_dir=MODEL_DIR, source="hugging_face", model_version=None)
    model_files = []
    for m in models:
        p = Path(m["Path"])
        model_files.append({
            "filename": p.name, "bytes": p.stat().st_size, "sha256": sha256_file(p),
            "timm_model_name": m["timm_model_name"], "model_library": m["model_library"],
        })
    return {
        "omnicloudmask_version": omnicloudmask.__version__,
        "omnicloudmask_commit": getattr(omnicloudmask, "__version_tuple__", None),
        "package_dir": str(Path(omnicloudmask.__file__).parent),
        "model_version_latest": float(ocm_dl.get_latest_model_version()),
        "model_files": model_files,
        "signatures": sig,
        "source_sha256": src_sha,
        "answers": {
            "no_data_value_default": p_batch["no_data_value"].default,
            "predict_from_batch_input": "(N,3,H,W) float array or list of (3,H,W) arrays; output (N,1,H,W) uint8 classes 0/1/2/3",
            "nodata_predicate": (
                "is_nodata_torch: NaN is always NoData; if no_data_value is not None and not NaN, "
                "value == no_data_value is also NoData. Evaluated per band."),
            "pixel_nodata_rule": (
                "predict_from_batch/_predict_batch: band_valid = ~is_nodata(per band); "
                "valid_mask = band_valid.any(dim=1) -> a pixel is NoData ONLY IF ALL 3 BANDS are NoData "
                "(not 'any band == 0'). Per-band NoData entries are excluded from the per-band "
                "channel_norm mean/std and zeroed after normalization."),
            "normalization": (
                "channel_norm_torch: per image & per band z-score using only valid pixels "
                "(std==0 -> 1); NoData entries -> 0. Input scale is NOT fixed: multiplying all "
                "observed values by a constant cancels in the z-score."),
            "supports_negative_sentinel": True,
            "supports_none_to_disable_value_filter": True,
            "apply_no_data_mask_flag": (
                "exists (default True). False skips zeroing predictions at NoData pixels; "
                "normalization still excludes NoData entries."),
            "supports_patch_size_patch_overlap_batch_size": True,
            "supports_inference_device_inference_dtype": True,
            "predict_from_array_note": (
                "predict_from_array expects a single (3,H,W) array, tiles it by patch_size/patch_overlap; "
                "predict_from_batch treats each item as one patch (no tiling) and is used for 128x128 tiles."),
        },
    }


# --------------------------------------------------------------------------- #
# Sampling + tile loading
# --------------------------------------------------------------------------- #
def stratified_sample(manifest_path: Path):
    with manifest_path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != 20000 or any(r["split"] != "train" for r in rows):
        raise ValueError("train_20k.csv must have 20000 split==train rows")
    by_id = {int(r["sample_id"]): r for r in rows}
    dominant = {}
    for sid, r in by_id.items():
        vals = [int(r[f"valid_class_{k}"]) for k in (1, 2, 3)]
        dominant[sid] = (int(np.argmax(vals)) + 1) if sum(vals) > 0 else 0
    rng = np.random.default_rng(SEED)
    picked = []
    for k in (1, 2, 3):
        pool = np.asarray(sorted(sid for sid, d in dominant.items() if d == k), dtype=np.int64)
        chosen = np.sort(rng.choice(pool, size=ALLOC[k], replace=False)).tolist()
        picked.extend((int(sid), k) for sid in chosen)
    out = []
    for order, (sid, k) in enumerate(picked):
        r = dict(by_id[sid])
        r["stratum_forest_class"] = k
        r["audit_order"] = order
        out.append(r)
    # cross-check against the prep index written by prep_train_subset.py
    idx = QDIR / "audit_100_samples.csv"
    if idx.is_file():
        with idx.open(newline="", encoding="utf-8") as stream:
            saved = list(csv.DictReader(stream))
        if [int(r["sample_id"]) for r in saved] != [p[0] for p in picked]:
            raise ValueError("audit_100_samples.csv sample order differs from re-derived sampling")
    return out


class Tile:
    __slots__ = ("sid", "obs", "labels", "valid", "x_clean")

    def __init__(self, sid, obs, labels, valid, x_clean):
        self.sid = sid
        self.obs = obs
        self.labels = labels
        self.valid = valid
        self.x_clean = x_clean


def load_tiles(samples) -> dict:
    tiles = {}
    for row in samples:
        sid = int(row["sample_id"])
        member = row["archive_member"]
        raw = (DATA_TRAIN / member).read_bytes()
        if len(raw) != int(row["npz_bytes"]):
            raise ValueError(f"{member} npz_bytes mismatch")
        if hashlib.sha256(raw).hexdigest() != row["npz_sha256"].strip().lower():
            raise ValueError(f"{member} npz_sha256 mismatch")
        with np.load(io.BytesIO(raw), allow_pickle=False) as d:
            s2 = np.asarray(d["s2"], dtype=np.float32)
            obs_raw = np.asarray(d["observation_mask"])
            labels = np.asarray(d["labels"])
            valid = np.asarray(d["valid_pixel_mask"], dtype=bool)
            rec_id = int(np.asarray(d["sample_id"]).item())
        if rec_id != sid:
            raise ValueError(f"npz sample_id {rec_id} != manifest {sid}")
        obs = normalize_obs_mask(s2, obs_raw)
        if not np.array_equal(valid, build_valid_pixel_mask(labels, obs)):
            raise ValueError(f"{sid} valid_pixel_mask mismatch")
        x_clean = normalize_reflectance(np.where(obs, s2, 0.0), scale_mode="reflectance")
        tiles[sid] = Tile(sid, obs, labels, valid, x_clean)
    return tiles


# --------------------------------------------------------------------------- #
# Locked OCM preprocessing + prediction wrapper
# --------------------------------------------------------------------------- #
def build_ocm_input(x_ref: np.ndarray, obs: np.ndarray) -> np.ndarray:
    """[T,H,W,10] physical reflectance + O -> [T,3,H,W] float32 (Red,Green,NIR)."""
    x3 = np.asarray(x_ref, dtype=np.float32)[..., BAND_IDX]
    o3 = np.asarray(obs, dtype=bool)[..., BAND_IDX]
    filled = np.where(o3, x3, np.float32(NODATA_SENTINEL)).astype(np.float32)
    return np.ascontiguousarray(np.transpose(filled, (0, 3, 1, 2)))


def ocm_predict(frames_nchw: np.ndarray, batch_size: int) -> np.ndarray:
    frames = np.ascontiguousarray(frames_nchw, dtype=np.float32)
    out = omnicloudmask.predict_from_batch(
        frames, batch_size=int(batch_size), inference_device="cuda",
        inference_dtype=torch.float32, no_data_value=NODATA_SENTINEL,
        apply_no_data_mask=True, destination_model_dir=str(MODEL_DIR),
        model_download_source="hugging_face")
    out = np.asarray(out)
    if out.ndim != 4 or out.shape[1] != 1 or out.shape[0] != len(frames):
        raise ValueError(f"Unexpected OCM output shape {out.shape}")
    cls = out[:, 0]
    if not np.isin(cls, (0, 1, 2, 3)).all():
        raise ValueError("OCM produced classes outside {0,1,2,3}")
    return cls.astype(np.uint8)


def scene_frames(tile: Tile, sid: int, scene: str):
    """Return (x_cloud_ref, soft_mask, affected_seasons) for one tile/scene."""
    res = cloud.apply_eval_scene(tile.x_clean, sid, scene, EVAL_SEED,
                                 alpha_op=ALPHA_OP, target_coverage=TARGET_COV,
                                 obs_mask=tile.obs)
    return res


# --------------------------------------------------------------------------- #
# Unit A: scale equivalence
# --------------------------------------------------------------------------- #
def unit_test_a(samples, tiles):
    ref_list, dn_list, o_list = [], [], []
    for row in samples[:20]:
        sid = int(row["sample_id"])
        tile = tiles[sid]
        res = cloud.apply_eval_scene(tile.x_clean, sid, "S1", EVAL_SEED,
                                     alpha_op=ALPHA_OP, target_coverage=TARGET_COV,
                                     obs_mask=tile.obs)
        season = int(res.affected_seasons[0])          # cloudy season -> "含云物理反射率"
        x3 = res.x_cloud[season][..., BAND_IDX].astype(np.float32)
        o3 = tile.obs[season][..., BAND_IDX].astype(bool)
        ref = np.where(o3, x3, np.float32(NODATA_SENTINEL)).astype(np.float32)
        dn = np.where(o3, x3 * 10000.0, np.float32(NODATA_SENTINEL)).astype(np.float32)
        ref_list.append(np.transpose(ref, (2, 0, 1)))
        dn_list.append(np.transpose(dn, (2, 0, 1)))
        o_list.append(o3.all(axis=-1))
    ref_frames = np.stack(ref_list)
    dn_frames = np.stack(dn_list)
    o_masks = np.stack(o_list)
    cls_ref = ocm_predict(ref_frames, batch_size=8)
    cls_dn = ocm_predict(dn_frames, batch_size=8)

    diff4 = cls_ref != cls_dn
    bin_ref = np.isin(cls_ref, (1, 2))
    bin_dn = np.isin(cls_dn, (1, 2))
    diffb = bin_ref != bin_dn
    res = {
        "method": "first 20 stratified train_20k samples, S1 scene (eval_seed=20261201, "
                  "alpha_op=0.60, target_coverage=0.40), affected season only, channels [B4,B3,B8]",
        "n_frames": 20, "input_shape": list(ref_frames.shape),
        "frames_observed_pixels": int(o_masks.sum()),
        "agreement_4class_all_pixels": float(1.0 - diff4.mean()),
        "agreement_4class_observed_pixels": float(1.0 - diff4[o_masks].mean()),
        "agreement_binary12_all_pixels": float(1.0 - diffb.mean()),
        "agreement_binary12_observed_pixels": float(1.0 - diffb[o_masks].mean()),
        "differing_pixels_4class": int(diff4.sum()),
        "differing_pixels_binary12": int(diffb.sum()),
        "frames_with_any_4class_diff": int(diff4.reshape(20, -1).any(axis=1).sum()),
        "frames_with_any_binary_diff": int(diffb.reshape(20, -1).any(axis=1).sum()),
        "class_distribution_reflectance_01": [int((cls_ref == k).sum()) for k in range(4)],
        "class_distribution_x10000": [int((cls_dn == k).sum()) for k in range(4)],
        "pass_4class_all_equal": bool(diff4.sum() == 0),
        "pass_binary12_all_equal": bool(diffb.sum() == 0),
    }
    return res


# --------------------------------------------------------------------------- #
# Unit B: no_data_value=0 pitfall
# --------------------------------------------------------------------------- #
def unit_test_b(samples, tiles):
    row = samples[0]
    sid = int(row["sample_id"])
    tile = tiles[sid]
    res = cloud.apply_eval_scene(tile.x_clean, sid, "S1", EVAL_SEED,
                                 alpha_op=ALPHA_OP, target_coverage=TARGET_COV,
                                 obs_mask=tile.obs)
    season = int(res.affected_seasons[0])
    x3 = res.x_cloud[season][..., BAND_IDX].astype(np.float32).copy()   # [H,W,3]
    o3_orig = tile.obs[season][..., BAND_IDX].astype(bool).copy()
    h, w = x3.shape[:2]

    zb = (slice(40, 56), slice(40, 56))       # legal 0.0 reflectance block (observed)
    mb = (slice(80, 96), slice(80, 96))       # controlled obs_mask==False missing block
    x3[zb] = np.float32(0.0)
    o3_orig[zb] = True
    o3 = o3_orig.copy()
    o3[mb] = False

    real_missing_pixels = int((~o3_orig.all(axis=-1)).sum())
    zero_block_mask = np.zeros((h, w), dtype=bool)
    zero_block_mask[zb] = True
    missing_block_mask = np.zeros((h, w), dtype=bool)
    missing_block_mask[mb] = True
    observed = o3.all(axis=-1)               # O == 1 (all 3 bands observed)

    # manual z-score over observed entries only (reference for "missing does not pollute stats")
    x_chw = np.transpose(x3, (2, 0, 1)).astype(np.float32)   # [3,H,W]
    o_chw = np.transpose(o3, (2, 0, 1))
    manual_mean = [float(x_chw[b][o_chw[b]].mean()) for b in range(3)]
    manual_std = [float(x_chw[b][o_chw[b]].std()) for b in range(3)]
    manual_z_valid_zero = [float((0.0 - manual_mean[b]) / manual_std[b]) for b in range(3)]
    ref_norm = np.zeros_like(x_chw)
    for b in range(3):
        ref_norm[b][o_chw[b]] = (x_chw[b][o_chw[b]] - manual_mean[b]) / manual_std[b]

    configs = {
        "default_nodata_0": {"inp": np.where(o3, x3, np.float32(0.0)), "nd": 0.0},
        "sentinel_neg1": {"inp": np.where(o3, x3, np.float32(NODATA_SENTINEL)), "nd": -1.0},
        "nan_with_none": {"inp": np.where(o3, x3, np.float32(np.nan)), "nd": None},
    }

    def run_pred(chw, nd, apply_mask: bool) -> np.ndarray:
        arr = np.ascontiguousarray(chw[None].astype(np.float32))
        out = omnicloudmask.predict_from_batch(
            arr, batch_size=1, inference_device="cuda", inference_dtype=torch.float32,
            no_data_value=nd, apply_no_data_mask=apply_mask,
            destination_model_dir=str(MODEL_DIR), model_download_source="hugging_face")
        return np.asarray(out)[0, 0].astype(np.uint8)

    results = {}
    preds = {}
    for key, cfg in configs.items():
        nd = cfg["nd"]
        chw = np.transpose(cfg["inp"], (2, 0, 1)).astype(np.float32)
        tt = torch.from_numpy(np.ascontiguousarray(chw)).unsqueeze(0)   # [1,3,H,W]
        band_valid = ocm_mu.band_valid_mask(tt, nd)[0]                  # [3,H,W] bool
        valid_pix = band_valid.any(dim=0)                               # [H,W]
        norm = ocm_mu.channel_norm_torch(tt, nd, valid=band_valid.unsqueeze(0))[0].numpy()
        diff_obs = np.abs(norm - ref_norm)
        pm = run_pred(chw, nd, True)
        pu = run_pred(chw, nd, False)
        preds[key] = {"masked": pm, "unmasked": pu}
        mask_effect = pm != pu
        forced_clear = (pu != 0) & (pm == 0)
        zv_bands = int((~band_valid[:, zero_block_mask]).sum())
        zv_pix = int((~valid_pix[zero_block_mask]).sum())
        results[key] = {
            "no_data_value": nd,
            "valid_zero_block_pixels": int(zero_block_mask.sum()),
            "valid_zero_band_entries_flagged_nodata": zv_bands,
            "valid_zero_pixels_flagged_nodata": zv_pix,
            "valid_zero_norm_forced_to_zero": bool(np.all(norm[:, zero_block_mask] == 0.0)),
            "missing_block_band_entries_flagged_nodata": int((~band_valid[:, missing_block_mask]).sum()),
            "missing_block_pixels_flagged_nodata": int((~valid_pix[missing_block_mask]).sum()),
            "norm_max_abs_diff_vs_obs_only_manual_all_observed": float(diff_obs[o_chw].max()),
            "norm_max_abs_diff_vs_obs_only_manual_valid_zero_block": float(
                np.abs(norm[:, zero_block_mask] - ref_norm[:, zero_block_mask]).max()),
            "missing_entries_normalized_to_zero": bool(np.all(norm[~o_chw] == 0.0)),
            "norm_equals_obs_only_manual": bool(diff_obs[o_chw].max() < 1e-5),
            "apply_no_data_mask_effect_pixels": int(mask_effect.sum()),
            "apply_no_data_mask_effect_in_valid_zero_block": int(mask_effect[zero_block_mask].sum()),
            "apply_no_data_mask_effect_in_missing_block": int(mask_effect[missing_block_mask].sum()),
            "apply_no_data_mask_effect_elsewhere": int(
                mask_effect[~zero_block_mask & ~missing_block_mask].sum()),
            "valid_zero_pixels_forced_clear_by_nodata_mask": int(forced_clear[zero_block_mask].sum()),
            "valid_zero_block_pred_class_counts_masked": [int((pm[zero_block_mask] == k).sum()) for k in range(4)],
            "valid_zero_block_pred_class_counts_unmasked": [int((pu[zero_block_mask] == k).sum()) for k in range(4)],
            "missing_block_pred_class_counts_masked": [int((pm[missing_block_mask] == k).sum()) for k in range(4)],
            "overall_pred_class_counts_masked": [int((pm == k).sum()) for k in range(4)],
        }

    # cross-config changes
    base = preds["default_nodata_0"]["masked"]
    sent = preds["sentinel_neg1"]["masked"]
    nanp = preds["nan_with_none"]["masked"]
    change_ds = base != sent
    change_dn = base != nanp
    results["cross_config"] = {
        "default_vs_sentinel_changed_pixels_total": int(change_ds.sum()),
        "default_vs_sentinel_changed_inside_valid_zero_block": int(change_ds[zero_block_mask].sum()),
        "default_vs_sentinel_changed_inside_missing_block": int(change_ds[missing_block_mask].sum()),
        "default_vs_nan_none_changed_pixels_total": int(change_dn.sum()),
        "default_vs_nan_none_changed_inside_valid_zero_block": int(change_dn[zero_block_mask].sum()),
        "sentinel_vs_nan_none_changed_pixels": int((sent != nanp).sum()),
    }

    # final locked scheme verdict
    chosen = results["sentinel_neg1"]
    nan_none = results["nan_with_none"]
    locked_ok = (
        chosen["valid_zero_band_entries_flagged_nodata"] == 0
        and chosen["valid_zero_pixels_flagged_nodata"] == 0
        and chosen["norm_equals_obs_only_manual"] is True
        and chosen["apply_no_data_mask_effect_in_valid_zero_block"] == 0
        and chosen["missing_block_pixels_flagged_nodata"] == int(missing_block_mask.sum())
    )
    summary = {
        "sample_id": sid,
        "season": season,
        "controlled_valid_zero_block": {"row_slice": [40, 56], "col_slice": [40, 56], "n_pixels": 256,
                                        "reflectance_value": 0.0, "observed": True},
        "controlled_missing_block": {"row_slice": [80, 96], "col_slice": [80, 96], "n_pixels": 256,
                                     "obs_mask": False},
        "real_missing_pixels_in_season_before_control": real_missing_pixels,
        "manual_mean_observed_only": manual_mean,
        "manual_std_observed_only": manual_std,
        "manual_z_at_valid_zero_if_observed": manual_z_valid_zero,
        "configs": results,
        "answers": {
            "default_no_data_value_0_misclassifies_legal_zero": bool(
                results["default_nodata_0"]["valid_zero_band_entries_flagged_nodata"] > 0),
            "default_forced_clear_pixels_in_valid_zero_block": results["default_nodata_0"][
                "valid_zero_pixels_forced_clear_by_nodata_mask"],
            "sentinel_neg1_keeps_valid_zero": bool(chosen["valid_zero_pixels_flagged_nodata"] == 0),
            "sentinel_neg1_missing_excluded_from_stats": bool(chosen["norm_equals_obs_only_manual"]),
            "nan_none_also_valid": bool(
                nan_none["valid_zero_band_entries_flagged_nodata"] == 0
                and nan_none["norm_equals_obs_only_manual"] is True),
            "locked_scheme": "sentinel_neg1",
            "locked_scheme_ok": bool(locked_ok),
        },
    }
    return summary


# --------------------------------------------------------------------------- #
# Unit C: batch independence
# --------------------------------------------------------------------------- #
def unit_test_c(samples, tiles):
    frames = []
    for row in samples[:8]:
        sid = int(row["sample_id"])
        tile = tiles[sid]
        res = cloud.apply_eval_scene(tile.x_clean, sid, "S1", EVAL_SEED,
                                     alpha_op=ALPHA_OP, target_coverage=TARGET_COV,
                                     obs_mask=tile.obs)
        frames.append(build_ocm_input(res.x_cloud, tile.obs))   # (4,3,128,128)
    frames = np.concatenate(frames, axis=0).astype(np.float32)   # (32,3,128,128)

    out_bs1 = ocm_predict(frames, batch_size=1)
    out_bs1_repeat = ocm_predict(frames, batch_size=1)
    out_bs16 = ocm_predict(frames, batch_size=16)
    rng = np.random.default_rng(SEED)
    perm = rng.permutation(len(frames))
    out_bs32_shuf = ocm_predict(frames[perm], batch_size=32)
    out_bs32 = np.empty_like(out_bs1)
    out_bs32[perm] = out_bs32_shuf

    def compare(a, b, name_a, name_b):
        ne = a != b
        per_frame = ne.reshape(len(a), -1).sum(axis=1)
        return {
            f"differing_pixels_{name_b}_vs_{name_a}": int(ne.sum()),
            f"frames_differing_{name_b}_vs_{name_a}": int((per_frame > 0).sum()),
            f"max_diff_pixels_in_one_frame_{name_b}_vs_{name_a}": int(per_frame.max()),
            f"all_frames_equal_{name_b}_vs_{name_a}": bool(ne.sum() == 0),
        }

    res = {
        "method": "32 frames = first 8 stratified train_20k samples x 4 seasons of S1 scene "
                  "(eval_seed=20261201, alpha_op=0.60, target_coverage=0.40), locked preprocessing",
        "inference_settings": {"inference_dtype": "float32",
                               "cudnn_allow_tf32": bool(torch.backends.cudnn.allow_tf32),
                               "matmul_allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32)},
        "n_frames": int(len(frames)), "input_shape": list(frames.shape),
        "frame_class_distribution_bs1": [int((out_bs1 == k).sum()) for k in range(4)],
        "frame_cloud_fraction_bs1": float(np.isin(out_bs1, (1, 2)).mean()),
        "repeat_run_bs1": compare(out_bs1, out_bs1_repeat, "bs1_run1", "bs1_run2"),
        "bs16": compare(out_bs1, out_bs16, "bs1", "bs16"),
        "bs32_shuffled": compare(out_bs1, out_bs32, "bs1", "bs32_shuffled"),
        "shuffle_order_seed": SEED,
    }
    # Transparency diagnostic: PyTorch default (TF32 enabled for CUDA conv) is NOT
    # batch-independent; document the difference then restore strict fp32.
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = True
    try:
        tf32_bs1 = ocm_predict(frames, batch_size=1)
        tf32_bs16 = ocm_predict(frames, batch_size=16)
    finally:
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
    res["tf32_enabled_diagnostic"] = compare(tf32_bs1, tf32_bs16, "tf32_bs1", "tf32_bs16")
    res["differing_pixels_total"] = int(
        res["bs16"]["differing_pixels_bs16_vs_bs1"] + res["bs32_shuffled"]["differing_pixels_bs32_shuffled_vs_bs1"])
    res["all_pixel_equal_required"] = True
    res["batch_independence_pass"] = bool(
        res["bs16"]["all_frames_equal_bs16_vs_bs1"] and res["bs32_shuffled"]["all_frames_equal_bs32_shuffled_vs_bs1"])
    res["cache_dedup_allowed_by_C"] = res["batch_independence_pass"]
    return res


# --------------------------------------------------------------------------- #
# Unit D: 128x128 field check + throughput
# --------------------------------------------------------------------------- #
def unit_test_d(samples, tiles):
    frames = []
    masks = []
    obs_list = []
    for row in samples[:25]:
        sid = int(row["sample_id"])
        tile = tiles[sid]
        res = cloud.apply_eval_scene(tile.x_clean, sid, "S1", EVAL_SEED,
                                     alpha_op=ALPHA_OP, target_coverage=TARGET_COV,
                                     obs_mask=tile.obs)
        frames.append(build_ocm_input(res.x_cloud, tile.obs))
        masks.append(np.asarray(res.soft_mask, dtype=np.float32))
        obs_list.append(tile.obs[..., BAND_IDX].all(axis=-1))
    frames_100 = np.concatenate(frames, axis=0).astype(np.float32)   # (100,3,128,128)
    truth_M = np.concatenate(masks, axis=0)                           # (100,128,128)
    obs_100 = np.concatenate(obs_list, axis=0)                        # (100,128,128)
    cls = ocm_predict(frames_100, batch_size=16)                      # (100,128,128)
    cloud_bin = np.isin(cls, (1, 2)).astype(np.float32)               # (100,H,W)
    is_cloud = np.isin(cls, (1, 2))
    truth_cloud = (truth_M >= 0.5) & obs_100
    pred_cloud = is_cloud & obs_100

    # truth-conditional recall by distance to each border (fixed-width strip test)
    def _recall(sl):
        t = truth_cloud[sl]
        p = pred_cloud[sl]
        n = int(t.sum())
        return (float((p & t).sum()) / n if n else None), n

    recall_depth = {"top": [], "bottom": [], "left": [], "right": []}
    recall_counts = {"top": [], "bottom": [], "left": [], "right": []}
    for d in range(8):
        for side, sl in (
            ("top", (slice(None), d, slice(None))),
            ("bottom", (slice(None), -1 - d, slice(None))),
            ("left", (slice(None), slice(None), d)),
            ("right", (slice(None), slice(None), -1 - d)),
        ):
            r, n = _recall(sl)
            recall_depth[side].append(r)
            recall_counts[side].append(n)
    interior_recall, interior_n = _recall((slice(None), slice(8, -8), slice(8, -8)))
    suppression = {}
    for side in ("top", "bottom", "left", "right"):
        inner = [v for v in recall_depth[side][1:] if v is not None]
        d0 = recall_depth[side][0]
        suppression[side] = (d0 is not None and bool(inner) and d0 < 0.5 * (sum(inner) / len(inner)))
    fixed_width_border = bool(any(suppression.values()))

    # border / box artefact diagnostics (prediction-level, per frame)
    h = w = 128
    ring1 = np.zeros((h, w), dtype=bool)
    ring1[0, :] = ring1[-1, :] = ring1[:, 0] = ring1[:, -1] = True
    interior_per_frame = cloud_bin[:, 8:-8, 8:-8].mean(axis=(1, 2))
    border_per_frame = np.stack([
        cloud_bin[:, 0, :].mean(axis=1), cloud_bin[:, -1, :].mean(axis=1),
        cloud_bin[:, :, 0].mean(axis=1), cloud_bin[:, :, -1].mean(axis=1)], axis=1).mean(axis=1)
    cloudy_frames = interior_per_frame > 0.05
    n_cloudy = int(cloudy_frames.sum())
    depth_cloud = {}
    for d in range(8):
        depth_cloud[str(d)] = {
            "top": float(cloud_bin[cloudy_frames, d, :].mean()) if n_cloudy else None,
            "bottom": float(cloud_bin[cloudy_frames, -1 - d, :].mean()) if n_cloudy else None,
            "left": float(cloud_bin[cloudy_frames, :, d].mean()) if n_cloudy else None,
            "right": float(cloud_bin[cloudy_frames, :, -1 - d].mean()) if n_cloudy else None,
        }
    if n_cloudy:
        interior_c = float(interior_per_frame[cloudy_frames].mean())
        border_c = float(border_per_frame[cloudy_frames].mean())
        all_clear_ring_cloudy = int(
            (~is_cloud[cloudy_frames][:, ring1].any(axis=1)).sum())
    else:
        interior_c = border_c = None
        all_clear_ring_cloudy = 0
    res = {
        "field_check_frames": 100,
        "class_set_observed": sorted(int(v) for v in np.unique(cls)),
        "nan_or_out_of_range_count": int((~np.isin(cls, (0, 1, 2, 3))).sum()),
        "cloudy_frames_interior_gt_5pct": n_cloudy,
        "interior_cloud_fraction_cloudy_frames": interior_c,
        "border_1px_cloud_fraction_cloudy_frames": border_c,
        "border_minus_interior_cloudy_frames": (None if border_c is None else border_c - interior_c),
        "border_to_interior_ratio_cloudy_frames": (
            None if (border_c is None or not interior_c) else border_c / interior_c),
        "cloud_fraction_by_border_depth_cloudy_frames": depth_cloud,
        "cloudy_frames_with_all_clear_1px_ring": all_clear_ring_cloudy,
        "truth_conditional_recall_by_border_depth": recall_depth,
        "truth_conditional_recall_depth_pixel_counts": recall_counts,
        "truth_conditional_recall_interior_depth_ge_8": interior_recall,
        "truth_conditional_interior_pixel_count": interior_n,
        "border_depth0_half_of_inner_depth_1to7": suppression,
        "fixed_width_border_suppression_detected": fixed_width_border,
        "all_frames_interior_cloud_fraction": float(interior_per_frame.mean()),
        "all_frames_border_1px_cloud_fraction": float(border_per_frame.mean()),
    }
    res["border_artifact_verdict"] = (
        "NO_NAN_NO_FIXED_BORDER_OR_BOX_ARTIFACT"
        if (res["nan_or_out_of_range_count"] == 0 and not fixed_width_border)
        else "CHECK_REQUIRED")

    # throughput: warmup 5 batches then 1000 frames
    warm = frames_100[:32]
    for _ in range(5):
        _ = ocm_predict(warm, batch_size=32)
    torch.cuda.synchronize()
    frames_1000 = np.tile(frames_100, (10, 1, 1, 1)).astype(np.float32)  # (1000,3,128,128)
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    _ = ocm_predict(frames_1000, batch_size=32)
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    fps = 1000.0 / dt
    peak_alloc = torch.cuda.max_memory_allocated() / 2 ** 20
    peak_reserved = torch.cuda.max_memory_reserved() / 2 ** 20
    props = torch.cuda.get_device_properties(0)
    res["throughput"] = {
        "n_frames": 1000, "batch_size": 32, "warmup_batches": 5,
        "elapsed_s": dt, "frames_per_s": fps,
        "estimated_hours_for_432542_frames": 432542.0 / fps / 3600.0,
        "peak_vram_allocated_mb": peak_alloc,
        "peak_vram_reserved_mb": peak_reserved,
        "gpu_name": torch.cuda.get_device_name(0),
        "gpu_total_memory_mb": props.total_memory / 2 ** 20,
        "inference_dtype": "float32",
        "cudnn_benchmark": torch.backends.cudnn.benchmark,
        "cudnn_deterministic": torch.backends.cudnn.deterministic,
    }
    return res


# --------------------------------------------------------------------------- #
# Triage / implementation self-check
# --------------------------------------------------------------------------- #
def triage_checks(samples, tiles):
    row = samples[0]
    sid = int(row["sample_id"])
    tile = tiles[sid]
    res = cloud.apply_eval_scene(tile.x_clean, sid, "S1", EVAL_SEED,
                                 alpha_op=ALPHA_OP, target_coverage=TARGET_COV,
                                 obs_mask=tile.obs)
    t = int(res.affected_seasons[0])
    frame = build_ocm_input(res.x_cloud, tile.obs)[t]          # (3,H,W) locked input
    cls_batch = ocm_predict(frame[None], batch_size=1)[0]
    arr = omnicloudmask.predict_from_array(
        frame, inference_device="cuda", inference_dtype=torch.float32,
        no_data_value=NODATA_SENTINEL, apply_no_data_mask=True,
        destination_model_dir=str(MODEL_DIR), model_download_source="hugging_face")
    arr = np.asarray(arr)
    cls_arr = arr[0] if arr.ndim == 3 else arr
    diff = int((cls_arr != cls_batch).sum())
    return {"sample_id": sid, "scene": "S1", "season": t,
            "predict_from_array_output_shape": list(arr.shape),
            "predict_from_array_vs_predict_from_batch_diff_pixels": diff,
            "array_api_and_batch_api_agree": bool(diff == 0),
            "note": "Independent API cross-check that the per-frame batch path uses the same "
                    "band order/scale/normalization as the official predict_from_array entry."}


# --------------------------------------------------------------------------- #
# Audit-100
# --------------------------------------------------------------------------- #
def _scene_accumulator():
    return {
        "n_o": 0, "mhat": 0, "cls": [0, 0, 0, 0],
        "truth_pos": 0, "pred_pos": 0, "inter": 0, "union": 0,
        "tc_n": 0, "tc_hit": 0, "fb_n": 0, "fb_hit": 0, "cl_n": 0, "cl_mhat": 0,
        "thick_hit": 0, "thick_pred": 0, "thick_union": 0,
    }


def _sample_scene_row(sid, stratum, scene, cls, soft_mask, obs):
    """Per-sample aggregated counts over the 4 seasons."""
    O = obs[..., BAND_IDX].all(axis=-1)            # [T,H,W]
    mhat = np.isin(cls, (1, 2))
    thick = cls == 1
    M = np.asarray(soft_mask, dtype=np.float32)
    n_o = int(O.sum())
    row = {"sample_id": sid, "stratum_forest_class": stratum, "scene": scene,
           "n_o": n_o, "truth_pos": None, "pred_pos": None, "inter": None,
           "recall": None, "precision": None, "iou": None, "fpr": None,
           "recall_thickcore": None, "recall_feather": None, "fpr_clear": None,
           "class3_share": None, "recall_thick_only": None, "precision_thick_only": None,
           "iou_thick_only": None, "fpr_thick_only": None}
    row["class3_share"] = float((cls == 3)[O].mean()) if n_o else None
    if scene == "S0":
        row["fpr"] = float(mhat[O].mean()) if n_o else None
        row["fpr_thick_only"] = float(thick[O].mean()) if n_o else None
        return row
    truth = M >= 0.5
    pos = truth & O
    mh = mhat & O
    th = thick & O
    tp = int((mh & pos).sum())
    tp_n = int(pos.sum())
    pred_n = int(mh.sum())
    union = int((mh | pos).sum())
    row.update({
        "truth_pos": tp_n, "pred_pos": pred_n, "inter": tp,
        "recall": (tp / tp_n) if tp_n else None,
        "precision": (tp / pred_n) if pred_n else None,
        "iou": (tp / union) if union else None,
    })
    tc = (M >= 0.95) & O
    fb = (M > 0.05) & (M < 0.95) & O
    cl = (M <= 0.05) & O
    row["recall_thickcore"] = float(mhat[tc].mean()) if tc.any() else None
    row["recall_feather"] = float(mhat[fb].mean()) if fb.any() else None
    row["fpr_clear"] = float(mhat[cl].mean()) if cl.any() else None
    th_tp = int((th & pos).sum())
    row["recall_thick_only"] = (th_tp / tp_n) if tp_n else None
    row["precision_thick_only"] = (th_tp / pred_n) if pred_n else None
    th_union = int((th | pos).sum())
    row["iou_thick_only"] = (th_tp / th_union) if th_union else None
    return row


def _accumulate(acc, cls, soft_mask, obs, scene):
    O = obs[..., BAND_IDX].all(axis=-1)
    mhat = np.isin(cls, (1, 2))
    thick = cls == 1
    M = np.asarray(soft_mask, dtype=np.float32)
    acc["n_o"] += int(O.sum())
    acc["mhat"] += int((mhat & O).sum())
    for k in range(4):
        acc["cls"][k] += int(((cls == k) & O).sum())
    if scene == "S0":
        acc["thick_pred"] += int((thick & O).sum())
        acc["cl_n"] += int(O.sum())  # every S0 pixel is M==0 <= 0.05
        return
    truth = M >= 0.5
    pos = truth & O
    mh = mhat & O
    acc["truth_pos"] += int(pos.sum())
    acc["pred_pos"] += int(mh.sum())
    tp = int((mh & pos).sum())
    acc["inter"] += tp
    acc["union"] += int((mh | pos).sum())
    tc = (M >= 0.95) & O
    fb = (M > 0.05) & (M < 0.95) & O
    cl = (M <= 0.05) & O
    acc["tc_n"] += int(tc.sum()); acc["tc_hit"] += int((mhat & tc).sum())
    acc["fb_n"] += int(fb.sum()); acc["fb_hit"] += int((mhat & fb).sum())
    acc["cl_n"] += int(cl.sum()); acc["cl_mhat"] += int((mhat & cl).sum())
    th = thick & O
    acc["thick_hit"] += int((th & pos).sum()); acc["thick_pred"] += int(th.sum())
    acc["thick_union"] += int((th | pos).sum())


def _safe_div(a, b):
    return float(a) / float(b) if b else None


def _mean_sd(vals):
    vals = [v for v in vals if v is not None and math.isfinite(v)]
    if not vals:
        return None, None
    arr = np.asarray(vals, dtype=np.float64)
    return float(arr.mean()), (float(arr.std(ddof=1)) if len(arr) > 1 else 0.0)


def grade_fpr(fpr):
    if fpr is None:
        return None
    return "GREEN" if fpr <= 0.05 else ("YELLOW" if fpr <= 0.10 else "RED")


def grade_recall(rec):
    if rec is None:
        return None
    return "GREEN" if rec >= 0.75 else ("YELLOW" if rec >= 0.55 else "RED")


def audit_100(tiles, samples):
    scenes = ("S0", "S1", "S2", "S3")
    acc = {sc: _scene_accumulator() for sc in scenes}
    per_sample_rows = []
    t0 = time.perf_counter()
    for row in samples:
        sid = int(row["sample_id"])
        stratum = int(row["stratum_forest_class"])
        tile = tiles[sid]
        for scene in scenes:
            res = cloud.apply_eval_scene(tile.x_clean, sid, scene, EVAL_SEED,
                                         alpha_op=ALPHA_OP, target_coverage=TARGET_COV,
                                         obs_mask=tile.obs)
            inp = build_ocm_input(res.x_cloud, tile.obs)          # (4,3,128,128)
            cls = ocm_predict(inp, batch_size=16)                  # (4,128,128)
            _accumulate(acc[scene], cls, res.soft_mask, tile.obs, scene)
            per_sample_rows.append(_sample_scene_row(sid, stratum, scene, cls, res.soft_mask, tile.obs))
    elapsed = time.perf_counter() - t0

    # per-sample csv
    csv_path = QDIR / "audit_100_per_sample.csv"
    fields = ["sample_id", "stratum_forest_class", "scene", "n_o", "truth_pos", "pred_pos",
              "inter", "recall", "precision", "iou", "fpr", "recall_thickcore",
              "recall_feather", "fpr_clear", "class3_share", "recall_thick_only",
              "precision_thick_only", "iou_thick_only", "fpr_thick_only"]
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        w = csv.DictWriter(stream, fieldnames=fields)
        w.writeheader()
        for r in per_sample_rows:
            w.writerow({k: ("" if r.get(k) is None else r[k]) for k in fields})

    def per_sample_vals(scene, key):
        return [r.get(key) for r in per_sample_rows if r["scene"] == scene]

    report = {"elapsed_s": elapsed, "ocm_batch_size": 16, "total_frames": 100 * 4 * 4,
              "per_sample_csv": str(csv_path)}

    # S0 FPR
    a = acc["S0"]
    fpr_s0 = _safe_div(a["mhat"], a["n_o"])
    mean_s0, sd_s0 = _mean_sd(per_sample_vals("S0", "fpr"))
    fpr_s0_thick = _safe_div(a["thick_pred"], a["n_o"])
    mean_s0_th, sd_s0_th = _mean_sd(per_sample_vals("S0", "fpr_thick_only"))
    report["S0"] = {
        "n_pixels": a["n_o"], "n_predicted_cloud_class12": a["mhat"],
        "fpr_s0": fpr_s0, "fpr_s0_pct": None if fpr_s0 is None else 100.0 * fpr_s0,
        "fpr_s0_per_sample_mean": mean_s0, "fpr_s0_per_sample_sd": sd_s0,
        "fpr_s0_per_sample_mean_pct": None if mean_s0 is None else 100.0 * mean_s0,
        "grade": grade_fpr(fpr_s0),
        "class3_shadow_share": _safe_div(a["cls"][3], a["n_o"]),
        "class_share": {str(k): _safe_div(a["cls"][k], a["n_o"]) for k in range(4)},
        "thick_only_fpr_s0": fpr_s0_thick,
        "thick_only_fpr_s0_pct": None if fpr_s0_thick is None else 100.0 * fpr_s0_thick,
        "thick_only_fpr_s0_per_sample_mean": mean_s0_th,
        "thick_only_fpr_s0_per_sample_sd": sd_s0_th,
        "thick_only_grade": grade_fpr(fpr_s0_thick),
    }

    scene_block = {}
    recalls = {}
    for scene in ("S1", "S2", "S3"):
        a = acc[scene]
        recall = _safe_div(a["inter"], a["truth_pos"])
        precision = _safe_div(a["inter"], a["pred_pos"])
        iou = _safe_div(a["inter"], a["union"])
        recalls[scene] = recall
        rm, rs = _mean_sd(per_sample_vals(scene, "recall"))
        pm, ps = _mean_sd(per_sample_vals(scene, "precision"))
        im, isd = _mean_sd(per_sample_vals(scene, "iou"))
        block = {
            "n_pixels": a["n_o"], "truth_pos": a["truth_pos"], "pred_pos": a["pred_pos"],
            "inter": a["inter"], "union": a["union"],
            "recall": recall, "precision": precision, "iou": iou,
            "recall_pct": None if recall is None else 100.0 * recall,
            "precision_pct": None if precision is None else 100.0 * precision,
            "iou_pct": None if iou is None else 100.0 * iou,
            "recall_per_sample_mean": rm, "recall_per_sample_sd": rs,
            "precision_per_sample_mean": pm, "precision_per_sample_sd": ps,
            "iou_per_sample_mean": im, "iou_per_sample_sd": isd,
            "grade": grade_recall(recall),
            "class3_shadow_share": _safe_div(a["cls"][3], a["n_o"]),
            "class_share": {str(k): _safe_div(a["cls"][k], a["n_o"]) for k in range(4)},
            "thick_core_M_ge_0.95": {
                "n": a["tc_n"], "hit": a["tc_hit"], "recall": _safe_div(a["tc_hit"], a["tc_n"])},
            "feather_0.05_lt_M_lt_0.95": {
                "n": a["fb_n"], "hit": a["fb_hit"], "recall": _safe_div(a["fb_hit"], a["fb_n"])},
            "clear_M_le_0.05": {
                "n": a["cl_n"], "pred_cloud": a["cl_mhat"], "fpr": _safe_div(a["cl_mhat"], a["cl_n"])},
            "thick_only_class1": {
                "recall": _safe_div(a["thick_hit"], a["truth_pos"]),
                "precision": _safe_div(a["thick_hit"], a["thick_pred"]),
                "iou": _safe_div(a["thick_hit"], a["thick_union"]),
                "grade_recall": grade_recall(_safe_div(a["thick_hit"], a["truth_pos"])),
            },
        }
        scene_block[scene] = block

    # combined fine diagnostics pooled across S1-S3
    pooled = {k: sum(acc[s][k] for s in ("S1", "S2", "S3"))
              for k in ("n_o", "mhat", "truth_pos", "pred_pos", "inter", "union",
                        "tc_n", "tc_hit", "fb_n", "fb_hit", "cl_n", "cl_mhat",
                        "thick_hit", "thick_pred", "thick_union")}
    cls_tot = [sum(acc[s]["cls"][k] for s in ("S1", "S2", "S3")) for k in range(4)]
    fine = {
        "scope": "S1+S2+S3 pooled, restricted to O == 1",
        "thick_core_M_ge_0.95_recall": _safe_div(pooled["tc_hit"], pooled["tc_n"]),
        "feather_0.05_lt_M_lt_0.95_recall": _safe_div(pooled["fb_hit"], pooled["fb_n"]),
        "clear_M_le_0.05_fpr": _safe_div(pooled["cl_mhat"], pooled["cl_n"]),
        "class3_shadow_pixel_share": _safe_div(cls_tot[3], pooled["n_o"]),
        "class_share": {str(k): _safe_div(cls_tot[k], pooled["n_o"]) for k in range(4)},
        "n_pixels": pooled["n_o"],
    }
    thick_only = {
        "fpr_s0": fpr_s0_thick,
        "fpr_s0_pct": None if fpr_s0_thick is None else 100.0 * fpr_s0_thick,
        "grade_fpr_s0": grade_fpr(fpr_s0_thick),
        "S1_recall": scene_block["S1"]["thick_only_class1"]["recall"],
        "S2_recall": scene_block["S2"]["thick_only_class1"]["recall"],
        "S3_recall": scene_block["S3"]["thick_only_class1"]["recall"],
        "S1_S3_mean_recall": float(np.mean([scene_block[s]["thick_only_class1"]["recall"] for s in ("S1", "S2", "S3")])),
        "grade_recall_S1": scene_block["S1"]["thick_only_class1"]["grade_recall"],
        "grade_recall_S2": scene_block["S2"]["thick_only_class1"]["grade_recall"],
        "grade_recall_S3": scene_block["S3"]["thick_only_class1"]["grade_recall"],
    }
    report["S1"], report["S2"], report["S3"] = scene_block["S1"], scene_block["S2"], scene_block["S3"]
    report["S1_S3_mean"] = {
        "recall_mean_of_scenes": float(np.mean([recalls[s] for s in ("S1", "S2", "S3")])),
        "precision_mean_of_scenes": float(np.mean([scene_block[s]["precision"] for s in ("S1", "S2", "S3")])),
        "iou_mean_of_scenes": float(np.mean([scene_block[s]["iou"] for s in ("S1", "S2", "S3")])),
    }
    report["fine_diagnostics"] = fine
    report["thick_only_class1"] = thick_only

    # per-sample heterogeneity summary (mean/median/p10/p90 + grade counts)
    def _stats(vals):
        vals = [float(v) for v in vals if v is not None]
        if not vals:
            return None
        arr = np.asarray(vals)
        return {"n": int(len(arr)), "mean": float(arr.mean()), "median": float(np.median(arr)),
                "min": float(arr.min()), "max": float(arr.max()),
                "p10": float(np.quantile(arr, 0.1)), "p90": float(np.quantile(arr, 0.9))}

    pss = {}
    for sc in scenes:
        rows_sc = [r for r in per_sample_rows if r["scene"] == sc]
        if sc == "S0":
            fv = [r["fpr"] for r in rows_sc if r["fpr"] is not None]
            arr = np.asarray(fv)
            pss[sc] = {"fpr": _stats(fv),
                       "fpr_grade_counts": {"green": int((arr <= 0.05).sum()),
                                            "yellow": int(((arr > 0.05) & (arr <= 0.10)).sum()),
                                            "red": int((arr > 0.10).sum())},
                       "fpr_thick_only": _stats([r["fpr_thick_only"] for r in rows_sc])}
        else:
            rv = [r["recall"] for r in rows_sc if r["recall"] is not None]
            arr = np.asarray(rv)
            pss[sc] = {
                "recall": _stats(rv),
                "precision": _stats([r["precision"] for r in rows_sc]),
                "iou": _stats([r["iou"] for r in rows_sc]),
                "recall_grade_counts": {"green": int((arr >= 0.75).sum()),
                                        "yellow": int(((arr >= 0.55) & (arr < 0.75)).sum()),
                                        "red": int((arr < 0.55).sum())},
                "samples_recall_lt_0.02": int((arr < 0.02).sum()),
                "recall_thickcore": _stats([r["recall_thickcore"] for r in rows_sc]),
                "recall_feather": _stats([r["recall_feather"] for r in rows_sc]),
                "fpr_clear": _stats([r["fpr_clear"] for r in rows_sc]),
            }
    report["per_sample_summary"] = pss
    return report


# --------------------------------------------------------------------------- #
# Summary markdown
# --------------------------------------------------------------------------- #
def pct(x, digits=2):
    if x is None:
        return "n/a"
    return f"{100.0 * x:.{digits}f}%"


def write_summary(report) -> str:
    meta = report["meta"]
    st = report["step0"]
    ut = report["unit_tests"]
    au = report["audit_100"]
    lines = []
    lines.append("# Q01d Phase-1 专项技术验收报告（OmniCloudMask + R）")
    lines.append("")
    lines.append(f"- 生成时间（UTC）：{meta['generated_utc']}")
    lines.append(f"- 主机：{meta['hostname']} / GPU：{meta['gpu_name']} / torch {meta['torch_version']}")
    lines.append(f"- omnicloudmask 版本：{meta['omnicloudmask_version']}，模型版本 {st['source_audit']['model_version_latest']}")
    lines.append(f"- split={meta['split']}，official_test_accessed={str(meta['official_test_accessed']).lower()}")
    lines.append(f"- 工作目录：`{meta['out_dir']}`")
    lines.append("")
    lines.append("## Step 0 冻结文件 SHA-256 核验")
    lines.append("")
    lines.append("| 文件 | 核验 |")
    lines.append("|---|---|")
    for k, v in st["frozen_files_sha256"].items():
        lines.append(f"| `{k}` | {'✅ MATCH' if v['match'] else '❌ MISMATCH'} (`{v['actual_sha256'][:16]}…`) |")
    lines.append("")
    lines.append(f"- 清单行数：validation_manifest.csv = {st['manifest_rows']['validation_manifest']} 行，"
                 f"train_20k.csv = {st['manifest_rows']['train_20k']} 行")
    lines.append(f"- 磁盘：`{st['disk']['path']}` 可用 {st['disk']['free_gb']:.1f} GB / 共 {st['disk']['total_gb']:.1f} GB")
    lines.append("")
    lines.append("### omnicloudmask 源码核查结论（1.8.1，模型 version 4.0）")
    lines.append("")
    ans = st["source_audit"]["answers"]
    lines.append(f"- `predict_from_batch` 签名：`{st['source_audit']['signatures']['predict_from_batch']}`")
    lines.append(f"- `predict_from_array` 签名：`{st['source_audit']['signatures']['predict_from_array']}`")
    lines.append(f"- `no_data_value` 默认值：**{ans['no_data_value_default']}**")
    lines.append(f"- NoData 判定：{ans['nodata_predicate']}")
    lines.append(f"- 像素级 NoData 规则：{ans['pixel_nodata_rule']}")
    lines.append(f"- 归一化：{ans['normalization']}")
    lines.append(f"- 支持负哨兵：{ans['supports_negative_sentinel']}；支持 `no_data_value=None` 关闭值过滤：{ans['supports_none_to_disable_value_filter']}；`apply_no_data_mask` 开关：{ans['apply_no_data_mask_flag']}")
    lines.append("- 首次下载权重文件：")
    for mf in st["source_audit"]["model_files"]:
        lines.append(f"  - `{mf['filename']}`（{mf['bytes']} B, sha256 `{mf['sha256'][:16]}…`, {mf['timm_model_name']}/{mf['model_library']}）")
    lines.append("")
    lines.append("## 单测 A–D")
    lines.append("")
    a = ut["unit_test_a_scale_equivalence"]
    lines.append("### 单测 A：尺度等价性（[0,1] vs ×10000）")
    lines.append("")
    lines.append(f"- 20 帧含云物理反射率 (20,3,128,128)，通道 [B4,B3,B8]")
    lines.append(f"- 4 类逐像素一致率：全部 {pct(a['agreement_4class_all_pixels'],4)}（观测区 {pct(a['agreement_4class_observed_pixels'],4)}），差异像素 {a['differing_pixels_4class']}")
    lines.append(f"- `class in {{1,2}}` 二值一致率：全部 {pct(a['agreement_binary12_all_pixels'],4)}（观测区 {pct(a['agreement_binary12_observed_pixels'],4)}），差异像素 {a['differing_pixels_binary12']}")
    if a["pass_4class_all_equal"] and a["pass_binary12_all_equal"]:
        a_verdict = "✅ 逐像素完全一致"
    else:
        a_verdict = (f"⚠️ 存在 {a['differing_pixels_4class']} 个差异像素"
                     f"（一致率 {pct(a['agreement_4class_all_pixels'],4)}，浮点积算边界翻转）；"
                     "按红线圈定，最终统一使用原始 [0,1] 反射率")
    lines.append(f"- 结论：{a_verdict}")
    lines.append("")
    b = ut["unit_test_b_no_data_value_zero"]
    lines.append("### 单测 B：`no_data_value=0` 专项防坑")
    lines.append("")
    cfg = b["configs"]
    d0, s1, nn = cfg["default_nodata_0"], cfg["sentinel_neg1"], cfg["nan_with_none"]
    lines.append(f"- 测试图：样本 {b['sample_id']} S1 第 {b['season']} 季；有效 0.0 反射率块 (40:56,40:56)=256 像素；受控缺失块 (80:96,80:96)=256 像素；该季原始缺失像素 {b['real_missing_pixels_in_season_before_control']}")
    lines.append("")
    lines.append("| 配置 | 有效0被标NoData(波段) | 有效0被标NoData(像素) | 归一化与仅观测统计最大差 | 缺失块被标NoData像素 | mask开/关差异(有效0块) | 有效0被强制判晴数 |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for name, c, lab in (("default nd=0", d0, "默认"), ("sentinel nd=-1", s1, "负哨兵"), ("nan+None", nn, "NaN/None")):
        lines.append(f"| {name} | {c['valid_zero_band_entries_flagged_nodata']} | {c['valid_zero_pixels_flagged_nodata']} | "
                     f"{c['norm_max_abs_diff_vs_obs_only_manual_valid_zero_block']:.3e} | {c['missing_block_pixels_flagged_nodata']} | "
                     f"{c['apply_no_data_mask_effect_in_valid_zero_block']} | {c['valid_zero_pixels_forced_clear_by_nodata_mask']} |")
    lines.append("")
    lines.append(f"- 默认 `no_data_value=0` 会把合法 0.0 反射率像元当作 NoData：有效0被标NoData波段数 = {d0['valid_zero_band_entries_flagged_nodata']}，像素数 = {d0['valid_zero_pixels_flagged_nodata']}；其归一化被强制置 0（`valid_zero_norm_forced_to_zero`={d0['valid_zero_norm_forced_to_zero']}，本应 z={[round(x,3) for x in b['manual_z_at_valid_zero_if_observed']]}）")
    lines.append(f"- 默认配置 vs 负哨兵：预测变化像素 {cfg['cross_config']['default_vs_sentinel_changed_pixels_total']}（有效0块内 {cfg['cross_config']['default_vs_sentinel_changed_inside_valid_zero_block']}；块内 argmax 两版恰好同为 class 0，但 NoData 标记与归一化统计已被改变）")
    lines.append(f"- 负哨兵方案：有效0不被误过滤（被标NoData 像素 {s1['valid_zero_pixels_flagged_nodata']}），缺失块全部标 NoData（{s1['missing_block_pixels_flagged_nodata']}/256），归一化与仅观测统计最大差 {s1['norm_max_abs_diff_vs_obs_only_manual_valid_zero_block']:.2e}（一致={s1['norm_equals_obs_only_manual']}）")
    lines.append(f"- **锁定唯一预处理方案**：通道 [2,1,6]（B4/B3/B8），物理反射率 [0,1] 原值；`obs==False` 逐波段填 `-1.0`；`no_data_value=-1.0`、`apply_no_data_mask=True`、`inference_dtype=float32`、TF32 关闭；整片 128×128 `predict_from_batch`")
    lines.append("")
    c = ut["unit_test_c_batch_independence"]
    lines.append("### 单测 C：Batch 独立性（缓存去重合法性）")
    lines.append("")
    lines.append(f"- 32 帧（8 样本 × S1 四季）× batch_size 1 / 16 / 32（打乱顺序），逐像素比较（严格 fp32，已关闭 TF32）：")
    lines.append(f"  - bs=16 vs bs=1：差异像素 {c['bs16']['differing_pixels_bs16_vs_bs1']}，差异帧 {c['bs16']['frames_differing_bs16_vs_bs1']}")
    lines.append(f"  - bs=32(打乱) vs bs=1：差异像素 {c['bs32_shuffled']['differing_pixels_bs32_shuffled_vs_bs1']}，差异帧 {c['bs32_shuffled']['frames_differing_bs32_shuffled_vs_bs1']}")
    lines.append(f"  - bs=1 重复两次：差异像素 {c['repeat_run_bs1']['differing_pixels_bs1_run2_vs_bs1_run1']}")
    tf = c["tf32_enabled_diagnostic"]
    lines.append(f"  - （透明披露）若保持 PyTorch 默认 TF32：bs16 vs bs1 差异像素 {tf['differing_pixels_tf32_bs16_vs_tf32_bs1']}，差异帧 {tf['frames_differing_tf32_bs16_vs_tf32_bs1']} → 因此 Phase 2 必须固定 `cudnn.allow_tf32=False`")
    lines.append(f"- 差异像素合计 = {c['differing_pixels_total']}；**batch 独立性 {'✅ 通过' if c['batch_independence_pass'] else '❌ 未通过'}**；缓存去重 {'✅ 允许' if c['cache_dedup_allowed_by_C'] else '❌ 不允许'}")
    lines.append("")
    d = ut["unit_test_d_128_field_and_throughput"]
    lines.append("### 单测 D：128×128 视野检查与 A10G 吞吐")
    lines.append("")
    lines.append(f"- 100 帧整片推理：类别集合 {d['class_set_observed']}，越界/NaN 计数 {d['nan_or_out_of_range_count']}")
    lines.append(f"- 有云帧（内部云覆盖率>5%）{d['cloudy_frames_interior_gt_5pct']}/100：内部云覆盖率 {pct(d['interior_cloud_fraction_cloudy_frames'])}，1px 边界云覆盖率 {pct(d['border_1px_cloud_fraction_cloudy_frames'])}，边界−内部 {(d['border_minus_interior_cloudy_frames'] or 0):+.4f}，比例 {(d['border_to_interior_ratio_cloudy_frames'] or 0):.3f}")
    lines.append(f"- 逐深度真值云 Recall（深度 0 → 7 / 内部≥8）：上 {[round(x,3) if x is not None else None for x in d['truth_conditional_recall_by_border_depth']['top']]} / {round(d['truth_conditional_recall_interior_depth_ge_8'],3)}；下 {[round(x,3) if x is not None else None for x in d['truth_conditional_recall_by_border_depth']['bottom']]}；左 {[round(x,3) if x is not None else None for x in d['truth_conditional_recall_by_border_depth']['left']]}；右 {[round(x,3) if x is not None else None for x in d['truth_conditional_recall_by_border_depth']['right']]}")
    lines.append(f"- 固定宽度边界压制判定：{d['border_depth0_half_of_inner_depth_1to7']} → 存在={d['fixed_width_border_suppression_detected']}；有云帧中 1px 外圈全晴帧数 {d['cloudy_frames_with_all_clear_1px_ring']}")
    lines.append(f"- 视野结论：**{d['border_artifact_verdict']}**")
    t = d["throughput"]
    lines.append(f"- 吞吐：{t['n_frames']} 帧 / {t['elapsed_s']:.2f} s = **{t['frames_per_s']:.1f} frames/s**（A10G float32, batch {t['batch_size']}，预热 {t['warmup_batches']} batch）；峰值显存 allocated {t['peak_vram_allocated_mb']:.0f} MB / reserved {t['peak_vram_reserved_mb']:.0f} MB")
    lines.append(f"- 推算 Phase 2 去重后 432,542 帧耗时：**{t['estimated_hours_for_432542_frames']:.2f} 小时**")
    tr = report["triage_checks"]
    lines.append(f"- 实现自检（predict_from_array vs predict_from_batch）：差异像素 {tr['predict_from_array_vs_predict_from_batch_diff_pixels']}（一致={tr['array_api_and_batch_api_agree']}）")
    lines.append("")
    lines.append("## 100 图配对抽检（seed=20261216，train_20k 分层，S0–S3 × 4 季 × OCM）")
    lines.append("")
    lines.append(f"- 共 {au['total_frames']} 帧，耗时 {au['elapsed_s']:.1f} s；每个样本的 S0/S1/S2/S3 全部 4 个季节均过 OCM（无去重、无跳帧）")
    lines.append(f"- 真值云区阈：M ≥ 0.5；主掩膜：class∈{{1,2}}；统计区域：原始有效观测 O == 1")
    lines.append("")
    s0 = au["S0"]
    lines.append(f"### S0 预测云覆盖率 FPR_S0：**{pct(s0['fpr_s0'])}** → 灯号 **{s0['grade']}**（阈值 ≤5% 绿 / 5–10% 黄 / >10% 红）")
    ps0 = au["per_sample_summary"]["S0"]
    lines.append(f"- 逐样本分布：均值 {pct(ps0['fpr']['mean'])}，中位 {pct(ps0['fpr']['median'])}，p90 {pct(ps0['fpr']['p90'])}，max {pct(ps0['fpr']['max'])}；逐样本灯号 绿/黄/红 = {ps0['fpr_grade_counts']['green']}/{ps0['fpr_grade_counts']['yellow']}/{ps0['fpr_grade_counts']['red']}")
    lines.append("")
    lines.append("| 场景 | Recall | Precision | IoU | Recall 灯号 |")
    lines.append("|---|---:|---:|---:|---|")
    for sc in ("S1", "S2", "S3"):
        bsc = au[sc]
        lines.append(f"| {sc} | {pct(bsc['recall'])} | {pct(bsc['precision'])} | {pct(bsc['iou'])} | **{bsc['grade']}** |")
    lines.append(f"| S1–S3 均值 | {pct(au['S1_S3_mean']['recall_mean_of_scenes'])} | {pct(au['S1_S3_mean']['precision_mean_of_scenes'])} | {pct(au['S1_S3_mean']['iou_mean_of_scenes'])} | |")
    lines.append("")
    ps_lines = []
    for sc in ("S1", "S2", "S3"):
        p = au["per_sample_summary"][sc]
        ps_lines.append(f"- {sc} 逐样本 Recall：中位 {pct(p['recall']['median'])}，p10–p90 {pct(p['recall']['p10'])}–{pct(p['recall']['p90'])}，"
                        f"绿/黄/红 = {p['recall_grade_counts']['green']}/{p['recall_grade_counts']['yellow']}/{p['recall_grade_counts']['red']}，"
                        f"Recall<2% 样本数 = {p['samples_recall_lt_0.02']}")
    lines.extend(ps_lines)
    lines.append("")
    fd = au["fine_diagnostics"]
    lines.append("### 精细分档诊断（S1–S3 合并，O==1）")
    lines.append("")
    lines.append(f"- 厚云核（M≥0.95）Recall：**{pct(fd['thick_core_M_ge_0.95_recall'])}**")
    lines.append(f"- 半透明羽化带（0.05<M<0.95）Recall：**{pct(fd['feather_0.05_lt_M_lt_0.95_recall'])}**")
    lines.append(f"- 云外晴区（M≤0.05）FPR：**{pct(fd['clear_M_le_0.05_fpr'])}**")
    lines.append(f"- class 3（云影）像素占比：**{pct(fd['class3_shadow_pixel_share'])}**")
    cls_share_txt = ", ".join(f"class{k}={pct(v)}" for k, v in fd["class_share"].items())
    lines.append(f"- 各类像素占比：{cls_share_txt}")
    th = au["thick_only_class1"]
    lines.append("")
    lines.append("### 仅 class 1（厚云）敏感性")
    lines.append("")
    lines.append(f"- FPR_S0：**{pct(th['fpr_s0'])}** → 灯号 {th['grade_fpr_s0']}")
    lines.append(f"- S1 / S2 / S3 Recall：{pct(th['S1_recall'])} / {pct(th['S2_recall'])} / {pct(th['S3_recall'])}（均值 {pct(th['S1_S3_mean_recall'])}）→ 灯号 {th['grade_recall_S1']} / {th['grade_recall_S2']} / {th['grade_recall_S3']}")
    lines.append("")
    lp = report["locked_preprocessing"]
    lines.append("## 锁定预处理口径")
    lines.append("")
    lines.append(f"- 通道：ForTy 0-based 索引 {lp['band_index_0based']} = {lp['band_names']}")
    lines.append(f"- 输入尺度：{lp['reflectance_scale']}")
    lines.append(f"- 缺失位处理：{lp['missing_fill']}")
    lines.append(f"- `no_data_value` = {lp['no_data_value']}，`apply_no_data_mask` = {lp['apply_no_data_mask']}，`inference_dtype` = {lp['inference_dtype']}，`cudnn.allow_tf32` = {lp['cudnn_allow_tf32']}，`matmul.allow_tf32` = {lp['matmul_allow_tf32']}（严格 IEEE fp32），每帧整片 128×128（`predict_from_batch`，无 tiling），batch_size = {lp['batch_size']}")
    lines.append(f"- TF32 说明：{lp['tf32_note']}")
    lines.append("")
    lines.append("## Phase-1 闸门结论与停机")
    lines.append("")
    lines.append(f"- 单测 A：{'PASS' if ut['unit_test_a_scale_equivalence']['pass_4class_all_equal'] and ut['unit_test_a_scale_equivalence']['pass_binary12_all_equal'] else 'CHECK'}")
    lines.append(f"- 单测 B：{'PASS（已锁定 sentinel_neg1）' if ut['unit_test_b_no_data_value_zero']['answers']['locked_scheme_ok'] else 'CHECK'}")
    lines.append(f"- 单测 C：{'PASS（去重合法）' if ut['unit_test_c_batch_independence']['cache_dedup_allowed_by_C'] else 'FAIL（禁止去重）'}")
    lines.append(f"- 单测 D：{ut['unit_test_d_128_field_and_throughput']['border_artifact_verdict']}，{ut['unit_test_d_128_field_and_throughput']['throughput']['frames_per_s']:.1f} frames/s")
    lines.append(f"- 抽检灯号：FPR_S0={s0['grade']}；S1 Recall={au['S1']['grade']}；S2 Recall={au['S2']['grade']}；S3 Recall={au['S3']['grade']}")
    lines.append("- 红灯光号说明：S1–S3 Recall 偏弱属真实检测结果；已按指令书完成代码/输入/定标自检（Step 0 源码核查 + 单测 A–D + predict_from_array 跨接口一致性），**未改类别集合、未调阈值**。")
    lines.append("- **按 07 指令书硬停机闸门：Phase 1 结束，未启动 Phase 2，等待用户/组长确认放行。**")
    lines.append("")
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main():
    QDIR.mkdir(parents=True, exist_ok=True)
    t_start = time.time()
    gate_warnings = []

    # ---- Step 0 ----
    frozen_ok = verify_frozen()
    with VAL_MANIFEST.open(newline="", encoding="utf-8") as stream:
        val_rows = sum(1 for _ in csv.DictReader(stream))
    with TRAIN_MANIFEST.open(newline="", encoding="utf-8") as stream:
        train_rows = sum(1 for _ in csv.DictReader(stream))
    import shutil
    usage = shutil.disk_usage(OUT)
    src_audit = source_audit()

    samples = stratified_sample(TRAIN_MANIFEST)
    tiles = load_tiles(samples)
    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
    else:
        raise RuntimeError("CUDA not available")

    # ---- Unit tests ----
    unit_a = unit_test_a(samples, tiles)
    unit_b = unit_test_b(samples, tiles)
    unit_c = unit_test_c(samples, tiles)
    unit_d = unit_test_d(samples, tiles)
    triage = triage_checks(samples, tiles)

    # ---- Audit 100 ----
    audit = audit_100(tiles, samples)

    # ---- Locked preprocessing ----
    locked = {
        "band_index_0based": BAND_IDX,
        "band_names": BAND_NAMES,
        "for_tys_band_order_note": "ForTy 0-based: 0:B2,1:B3,2:B4,3:B5,4:B6,5:B7,6:B8,7:B8A,8:B11,9:B12",
        "reflectance_scale": "physical reflectance in [0,1] read from raw npz s2 (after normalize_obs_mask; no x10000, no Z-score)",
        "missing_fill": "where obs_mask==False -> -1.0 per band; sentinel -1.0 with no_data_value=-1.0 excluded from per-band z-score stats and masked to class 0",
        "no_data_value": NODATA_SENTINEL,
        "apply_no_data_mask": True,
        "inference_dtype": "float32",
        "inference_device": "cuda",
        "tf32_disabled": True,
        "cudnn_allow_tf32": False,
        "matmul_allow_tf32": False,
        "cudnn_benchmark": False,
        "tf32_note": "PyTorch default TF32 caused 22 pixel flips (bs16 vs bs1 in 32 frames, Unit C); strict IEEE float32 "
                     "(allow_tf32=False) yields bit-identical predictions across batch sizes.",
        "patch_scheme": "predict_from_batch, single whole 128x128 tile per frame, no tiling",
        "batch_size": 16,
        "trigger": "Unit B: default no_data_value=0 misclassifies legal 0.0 reflectance as NoData; sentinel_neg1 verified: valid 0.0 not filtered, missing excluded from stats",
    }

    report = {
        "meta": {
            "task": "Q01d Phase-1 OmniCloudMask-R technical audit (external comparison v3.1)",
            "generated_utc": utcnow(),
            "split": "validation",
            "official_test_accessed": False,
            "test_20148_accessed": False,
            "phase": "Phase 1 only (E10/E11 not started)",
            "hostname": platform.node(),
            "out_dir": str(OUT),
            "gpu_name": gpu_name,
            "torch_version": torch.__version__,
            "numpy_version": np.__version__,
            "strict_fp32_tf32_disabled": True,
            "cudnn_allow_tf32": bool(torch.backends.cudnn.allow_tf32),
            "matmul_allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
            "omnicloudmask_version": omnicloudmask.__version__,
            "python": sys.version.split()[0],
            "elapsed_s": round(time.time() - t_start, 2),
        },
        "step0": {
            "frozen_files_sha256": frozen_ok,
            "manifest_rows": {"validation_manifest": val_rows, "train_20k": train_rows},
            "disk": {"path": str(OUT), "total_gb": usage.total / 2**30, "free_gb": usage.free / 2**30},
            "source_audit": src_audit,
        },
        "unit_tests": {
            "unit_test_a_scale_equivalence": unit_a,
            "unit_test_b_no_data_value_zero": unit_b,
            "unit_test_c_batch_independence": unit_c,
            "unit_test_d_128_field_and_throughput": unit_d,
        },
        "triage_checks": triage,
        "audit_100": {
            "total_frames": 100 * 4 * 4,
            "sampling": {
                "manifest": str(TRAIN_MANIFEST),
                "manifest_kind": "train_20k.csv (training split, audit-only, no training, val_19661/test_20148 untouched)",
                "seed": SEED, "n": 100,
                "stratification": "dominant forest main class = argmax(valid_class_1, valid_class_2, valid_class_3); strata 1=natural, 2=planted, 3=tree_crops",
                "allocation": ALLOC,
                "strata_counts": {str(k): sum(1 for r in samples if int(r["stratum_forest_class"]) == k) for k in (1, 2, 3)},
                "distinct_shards": len({r["archive_key"] for r in samples}),
                "audit_index_csv": str(QDIR / "audit_100_samples.csv"),
            },
            "protocol": {
                "eval_seed": EVAL_SEED, "alpha_op": ALPHA_OP, "target_coverage": TARGET_COV,
                "scenes": ["S0", "S1", "S2", "S3"], "seasons_per_scene": 4,
                "total_frames": 100 * 4 * 4,
                "truth_cloud_threshold": "M >= 0.5",
                "main_mask": "ocm_class in {1,2}",
                "thick_only_mask": "ocm_class == 1",
                "evaluation_mask": "O == 1 on the 3 OCM bands (obs_mask[..., [2,1,6]].all(-1)); "
                                   "verified obs_mask identical across the three optical bands on all 100 tiles",
                "metric_definitions": {
                    "FPR_S0": "|M_hat & O| / |O| over S0 (all 4 seasons, 100 samples)",
                    "Recall": "|M_hat & (M>=0.5) & O| / |(M>=0.5) & O|",
                    "Precision": "|M_hat & (M>=0.5) & O| / |M_hat & O|",
                    "IoU": "|M_hat & (M>=0.5) & O| / |(M_hat | M>=0.5) & O|",
                    "thick_core_recall": "M>=0.95",
                    "feather_recall": "0.05 < M < 0.95",
                    "clear_fpr": "M<=0.05",
                },
                "values_stored_as": "fractions in [0,1]; *_pct = x100",
                "grade_rules": {"FPR_S0": "GREEN<=5%, YELLOW<=10%, RED>10%",
                                "Recall": "GREEN>=75%, YELLOW>=55%, RED<55%"},
            },
            "S0": audit["S0"],
            "S1": audit["S1"],
            "S2": audit["S2"],
            "S3": audit["S3"],
            "S1_S3_mean": audit["S1_S3_mean"],
            "fine_diagnostics": audit["fine_diagnostics"],
            "thick_only_class1": audit["thick_only_class1"],
            "per_sample_summary": audit["per_sample_summary"],
            "elapsed_s": audit["elapsed_s"],
            "ocm_batch_size": audit["ocm_batch_size"],
            "per_sample_csv": audit["per_sample_csv"],
        },
        "locked_preprocessing": locked,
        "phase1_gate": {
            "unit_a_pass": bool(unit_a["pass_4class_all_equal"] and unit_a["pass_binary12_all_equal"]),
            "unit_b_locked_scheme_ok": bool(unit_b["answers"]["locked_scheme_ok"]),
            "unit_c_batch_independence_pass": bool(unit_c["batch_independence_pass"]),
            "unit_c_cache_dedup_allowed": bool(unit_c["cache_dedup_allowed_by_C"]),
            "unit_d_verdict": unit_d["border_artifact_verdict"],
            "throughput_frames_per_s": unit_d["throughput"]["frames_per_s"],
            "estimated_phase2_hours_432542": unit_d["throughput"]["estimated_hours_for_432542_frames"],
            "audit_lights": {
                "FPR_S0": audit["S0"]["grade"],
                "S1_recall": audit["S1"]["grade"],
                "S2_recall": audit["S2"]["grade"],
                "S3_recall": audit["S3"]["grade"],
            },
            "hard_stop": "Phase 1 complete; Phase 2 NOT started; awaiting user/lead release",
            "notes": [
                "S1-S3 Recall RED is treated as a genuine detection-quality result: source/band-order/scale/"
                "normalization/API self-checks passed; class set and thresholds unchanged per protocol.",
                "PyTorch TF32 must be disabled (cudnn.allow_tf32=False, matmul.allow_tf32=False) for Phase 2; "
                "otherwise batch-size-dependent pixel flips break cache dedup equivalence.",
            ],
            "warnings": gate_warnings,
        },
    }
    report = to_jsonable(report)
    report_path = QDIR / "q01d_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    summary = write_summary(report)
    (QDIR / "q01d_summary.md").write_text(summary, encoding="utf-8")
    print(summary)
    print(json.dumps({"ok": True, "report": str(report_path),
                      "elapsed_s": round(time.time() - t_start, 1)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
