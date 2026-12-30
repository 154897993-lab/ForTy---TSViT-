#!/usr/bin/env python3
"""Stage B-3200 remote runner (isolated under /opt/dlami/nvme/p012_stageB_3200).

Read-only reuse of frozen B0-1/B0-2/STAC/weights/OCM and A2 helper modules.
Writes only under ROOT. No AWS credentials. Raw imagery is held in memory and
released per batch; only lightweight metrics/logs and integer confusions are written.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import gzip
import hashlib
import io
import json
import os
import re
import struct
import sys
import tarfile
import threading
import time
import traceback
from collections import defaultdict, Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import requests

CODE = Path(__file__).resolve().parent
ROOT = Path("/opt/dlami/nvme/p012_stageB_3200")
PREP = Path("/opt/dlami/nvme/p012_stageB_prep")
PILOT = Path("/opt/dlami/nvme/p012_00109")
WEIGHTS_DIR = PILOT / "weights"
OCM_DIR = PILOT / "models/ocm"
STAC_DIR = PREP / "stac"
INPUTS = ROOT / "inputs"
STATE = ROOT / "state"
BATCH_DIR = ROOT / "batches"
DEBUG_DIR = ROOT / "debug"
sys.path.insert(0, str(CODE))

import a16_io as aio
import a16_grid_h4 as gh
import stageb_policy as policy
import a2_core as ac
import a2_windows as w
import record_io

# ---- constants / frozen paths -------------------------------------------------
NORM_SHA = "bbe9370b99efc208be45b0b609eacc99093e1a6d633f2d8caeeb7e158023d6a0"
CLOUD_SHA = "19b34161d244cd5c29e669d09a9b7f1e434d1cd7355f6edcad882312cccb81da"
MANIFEST_SHA = "fa1129cc501c6f4927ef4669fab09294ed9dbc9c4ff2c5ffd210017d4191ddb0"
META_SHA = "a6ca96168078302ce8c1ff4ac65f9942fbe4f09e47b61cfcb143df7cf87d930c"
GCS_BASE = "https://storage.googleapis.com/forest_typology/forty_v1/1.0.0"
SEAS = ac.SEAS
YEARS = ac.YEARS
MODEL_NAMES = list(ac.MODELS)
METHOD = list(ac.METHOD)
TEN = tuple(aio.TEN)
BAND_COLS = ["B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B11", "B12"]
SLOT_FIELDS = [
    "slot", "patch_id", "season", "shard", "stratum", "is_00109", "is_iv100",
    "design_weight", "block_1deg", "status", "no_candidate", "error",
    "calibration_status", "dx1", "dy1", "control_first_date", "control_first_item",
    "control_trials", "excluded_control_dates", "year", "fallback", "date",
    "item_id", "item_ids", "scl_num", "scl_den", "q_scl", "scl_bin",
    "ocm_cloud_frac", "ocm_bin", "ocm_cloud_count", "valid_intersection",
    "early_n", "worker_s", "bytes", "donor_changed_S", "donor_changed_C",
]
CROSS_FIELDS = ["slot", "patch_id", "season", "year", "fallback", "arm",
                "n_clear_pixels"] + [f"mae_{b}" for b in BAND_COLS] + [f"bias_{b}" for b in BAND_COLS]
DOMAINS_S = ["all_S_valid", "all_S_cloud", "all_S_clear_in_cloudy", "all_S_ocm_cloud"]
DOMAINS_PAIRED = ["common", "fixed_S_cloud", "cloud_intersection", "fixed_S_ocm", "ocm_intersection"]
ALL_DOMAINS = DOMAINS_S + DOMAINS_PAIRED
S0S = ("A13", "A14", "A15", "DualSup13", "DualSup14", "DualSup15",
       "CACstar13", "CACstar14", "CACstar15")

GRIDS = {}
EVENTS = []
EVENT_LOCK = threading.Lock()
GCS_STATS = {"requests": 0, "bytes": 0, "retries": 0, "errors": 0}
GCS_LOCK = threading.Lock()
ES_SEM = threading.Semaphore(8)
TLS = threading.local()


def utcnow():
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def check(cond, msg):
    if not cond:
        raise ValueError(msg)


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def enc(x):
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, (dt.date, dt.datetime)):
        return x.isoformat()
    raise TypeError(type(x))


def dump_json_obj(obj):
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, allow_nan=False, default=enc, separators=(",", ":")).encode("utf8")


def atomic_write(path: Path, data: bytes):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.part")
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def read_json(p: Path):
    return json.loads(Path(p).read_bytes())


# ---- patch a16_io globals (never edit frozen modules) -------------------------
def _grid(c):
    return GRIDS[str(c["patch_id"])]


def _guard():
    if (ROOT / "STOP").exists():
        raise RuntimeError("STOP requested")
    hb = STATE / "heartbeat.json"
    if not hb.exists() or time.time() - hb.stat().st_mtime > 180:
        raise RuntimeError("stale heartbeat")


def _event(meta):
    rec = dict(meta)
    rec["utc"] = utcnow()
    with EVENT_LOCK:
        EVENTS.append(rec)


aio.grid = _grid
aio.grids = lambda: GRIDS
aio.active = lambda: None
aio.guard = _guard
aio.event = _event

# Retry transient GDAL/HTTP tile read failures (observed as zero-byte tile read).
_ORIG_SOURCE = aio.source


def _safe_source(meter, c, band, size, step, label, pad=16):
    last = None
    for attempt in range(1, 11):
        try:
            return _ORIG_SOURCE(meter, c, band, size, step, label, pad)
        except Exception as ex:
            msg = str(ex)
            if "STOP requested" in msg or "stale heartbeat" in msg:
                raise
            last = ex
            if attempt == 10:
                raise
            time.sleep(min(15.0, 1.5 * attempt))
    raise last


aio.source = _safe_source


# ---- Enricher: lazy Earth Search product_uri lookup, memory + disk cache ------
class Enricher:
    def __init__(self):
        STATE.mkdir(parents=True, exist_ok=True)
        self.path = STATE / "product_uri_cache.json"
        self.seed = INPUTS / "a2_product_uri_cache_seed.json"
        self.cache = {}
        for p in (self.seed, self.path):
            if p.exists():
                try:
                    d = json.loads(p.read_bytes())
                    if isinstance(d, dict):
                        self.cache.update({str(k): str(v) for k, v in d.items()})
                except Exception:
                    pass
        self.lock = threading.Lock()
        self.last_save = 0.0

    def _save_locked(self):
        data = dump_json_obj(self.cache)
        atomic_write(self.path, data)
        self.last_save = time.time()

    def save(self):
        with self.lock:
            self._save_locked()

    def get(self, ids):
        ids = list(dict.fromkeys(str(i) for i in ids))
        with self.lock:
            missing = [i for i in ids if i not in self.cache]
        if missing:
            session = _session()
            if True:
                for j in range(0, len(missing), 50):
                    chunk = missing[j:j + 50]
                    got = {}
                    for attempt in range(5):
                        try:
                            with ES_SEM:
                                res = session.post(
                                    "https://earth-search.aws.element84.com/v1/search",
                                    json=dict(collections=["sentinel-2-c1-l2a"], ids=chunk, limit=len(chunk)),
                                    timeout=(8, 45))
                            res.raise_for_status()
                            feats = res.json().get("features", [])
                            for f in feats:
                                p = f.get("properties", {})
                                if f.get("id") in chunk:
                                    if p.get("earthsearch:boa_offset_applied") is True:
                                        raise ValueError("unexpected boa offset")
                                    got[f["id"]] = str(p["s2:product_uri"])
                            break
                        except (requests.RequestException, KeyError, ValueError):
                            if attempt == 4:
                                raise
                            time.sleep(2 ** attempt)
                    lost = [i for i in chunk if i not in got]
                    for i in lost:
                        for attempt in range(5):
                            try:
                                with ES_SEM:
                                    res = session.post(
                                        "https://earth-search.aws.element84.com/v1/search",
                                        json=dict(collections=["sentinel-2-c1-l2a"], ids=[i], limit=1),
                                        timeout=(8, 45))
                                res.raise_for_status()
                                fs = res.json().get("features", [])
                                if fs:
                                    p = fs[0]["properties"]
                                    if p.get("earthsearch:boa_offset_applied") is True:
                                        raise ValueError("unexpected boa offset")
                                    got[fs[0]["id"]] = str(p["s2:product_uri"])
                                    break
                            except (requests.RequestException, KeyError, ValueError):
                                if attempt == 4:
                                    raise
                                time.sleep(2 ** attempt)
                        if i not in got:
                            raise RuntimeError("no authoritative product URI " + i)
                    with self.lock:
                        self.cache.update(got)
                        if time.time() - self.last_save > 30:
                            self._save_locked()
        with self.lock:
            out = {i: self.cache[i] for i in ids}
        return out


ENRICHER = None


# ---- normalization / models ---------------------------------------------------
def load_norm():
    p = INPUTS / "norm_stats.json"
    check(sha256_file(p) == NORM_SHA, "norm_stats sha")
    raw = json.loads(p.read_bytes())
    check(raw.get("split", "train") == "train", "norm split")
    mean = np.asarray(raw["mean"], dtype=np.float32).reshape(4, 1, 1, 10)
    std = np.asarray(raw["std"], dtype=np.float32).reshape(4, 1, 1, 10)
    return mean, std


def standardize(x, obs, mean, std):
    x = np.asarray(x, dtype=np.float32)
    o = np.broadcast_to(np.asarray(obs, dtype=bool), x.shape)
    z = (x - mean) / std
    z = np.where(o, z, np.float32(0.0)).astype(np.float32)
    check(bool(np.isfinite(z).all()), "non-finite z")
    return z


def load_models(device="cuda"):
    import torch
    import forest_unet
    import cloud_haze_v2
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    cloud_sha = cloud_haze_v2.source_sha256()
    check(cloud_sha == CLOUD_SHA, "cloud source sha mismatch")
    models = {}
    for name in MODEL_NAMES:
        p = WEIGHTS_DIR / f"{name}.pt"
        ck = torch.load(p, map_location="cpu", weights_only=True)
        check(ck.get("format_version") == "v7.2" and ck.get("model_version") == forest_unet.MODEL_VERSION,
              f"bad checkpoint format {name}")
        prov = ck["provenance"]
        check(prov.get("cloud_haze_v2_sha256") == CLOUD_SHA, f"cloud prov {name}")
        check(prov.get("norm_stats_sha256") == NORM_SHA, f"norm prov {name}")
        cfg = ck["model_config"]
        model = forest_unet.ForestUNet(in_channels=40, num_classes=8,
                                       base_channels=cfg["base_channels"], use_edge=False)
        check(model.config() == cfg, f"model config {name}")
        model.load_state_dict(ck["state_dict"], strict=True)
        model.eval().to(device)
        models[name] = model
    return models


def predict_models(models, z_list, batch=16, device="cuda"):
    import torch
    import forty_adapter
    n = len(z_list)
    out = {name: np.empty((n, 128, 128), dtype=np.uint8) for name in models}
    for start in range(0, n, batch):
        end = min(n, start + batch)
        arr = torch.from_numpy(np.stack(z_list[start:end], axis=0))
        optical = forty_adapter.flatten_s2(arr).to(device, non_blocking=False)
        with torch.inference_mode(), torch.autocast(device_type="cuda", enabled=False):
            for name in models:
                logits = models[name](optical)
                check(bool(torch.isfinite(logits).all()), f"non-finite logits {name}")
                pred = (logits.argmax(dim=1) + 1).detach().cpu().numpy().astype(np.uint8)
                check(pred.min() >= 1 and pred.max() <= 8, "pred id range")
                out[name][start:end] = pred
    return out


def base_prediction_from_models(preds):
    n = preds["A13"].shape[0]
    base = np.empty((n, 4, 3, 128, 128), dtype=np.uint8)
    base[:, 0, 0] = preds["A13"]
    base[:, 0, 1] = preds["A14"]
    base[:, 0, 2] = preds["A15"]
    base[:, 1] = base[:, 0]
    base[:, 2, 0] = preds["DualSup13"]
    base[:, 2, 1] = preds["DualSup14"]
    base[:, 2, 2] = preds["DualSup15"]
    base[:, 3, 0] = preds["CACstar13"]
    base[:, 3, 1] = preds["CACstar14"]
    base[:, 3, 2] = preds["CACstar15"]
    return base


def ocm_predict(frames, bs):
    import torch
    import omnicloudmask as ocm
    x = np.ascontiguousarray(frames, dtype=np.float32)
    check(x.ndim == 4 and x.shape[1:] == (3, 256, 256), f"bad OCM frame {x.shape}")
    check(bool(np.isfinite(x).all()), "non-finite OCM input")
    check(float(x.min()) >= -1.0 - 1e-6, "OCM input below -1")
    with torch.inference_mode(), torch.autocast(device_type="cuda", enabled=False):
        out = np.asarray(ocm.predict_from_batch(
            x, batch_size=bs, inference_device="cuda", inference_dtype=torch.float32,
            no_data_value=-1.0, apply_no_data_mask=True,
            destination_model_dir=str(OCM_DIR), model_download_source="hugging_face"))
    check(out.shape == (len(x), 1, 256, 256) and np.isin(out, [0, 1, 2, 3]).all(), f"OCM output bad {out.shape}")
    return out[:, 0].astype(np.uint8)



def verify_locks():
    wm = INPUTS / "weights_verified.json"
    check(wm.exists(), "missing weights_verified.json")
    by = {x["model"]: x for x in read_json(wm)["weights"]}
    for name in MODEL_NAMES:
        fp = WEIGHTS_DIR / f"{name}.pt"
        check(fp.is_file(), f"missing weight {name}")
        hh = sha256_file(fp)
        info = by[name]
        check(hh == info["sha256"], f"weight sha mismatch {name}")
        if "expected_sha256" in info:
            check(hh == info["expected_sha256"], f"expected sha mismatch {name}")
        if "frozen_sha256" in info:
            check(hh == info["frozen_sha256"], f"frozen sha mismatch {name}")
        check(fp.stat().st_size == int(info["bytes"]), f"weight bytes mismatch {name}")
    om = INPUTS / "ocm_manifest.json"
    check(om.exists(), "missing ocm_manifest.json")
    exp = {f["name"]: f for f in read_json(om)["files"]}
    actual = {pp.name: pp for pp in sorted(OCM_DIR.rglob("*.safetensors"))}
    check(set(actual) == set(exp), "OCM files set mismatch")
    for name, info in exp.items():
        hh = sha256_file(actual[name])
        check(hh == info["sha256"] and actual[name].stat().st_size == int(info["bytes"]), f"OCM lock mismatch {name}")
    import torch, omnicloudmask as ocm
    check(ocm.__version__ == "1.8.1", f"OCM version {ocm.__version__}")
    check(torch.cuda.is_available(), "CUDA unavailable")
    return {"weights": len(MODEL_NAMES), "ocm_files": len(exp), "ocm_version": ocm.__version__,
            "torch": torch.__version__, "device": torch.cuda.get_device_name(0),
            "tf32_matmul": False, "tf32_cudnn": False, "amp": False}

def restore_cloudy_ref(x_cloudy_ref, cloud_binary_mask, obs_mask):
    if (x_cloudy_ref.ndim != 4 or obs_mask.shape != x_cloudy_ref.shape
            or cloud_binary_mask.shape != x_cloudy_ref.shape[:-1]
            or obs_mask.dtype != np.bool_ or cloud_binary_mask.dtype != np.bool_):
        raise ValueError("Expected reflectance/O [T,H,W,B] and a binary cloud mask [T,H,W]")
    cloudy = cloud_binary_mask[..., None]
    use_donor = (~cloudy) & obs_mask
    count = use_donor.sum(axis=0, keepdims=True)
    ordered = np.sort(np.where(use_donor, x_cloudy_ref, np.inf), axis=0)
    lo = np.take_along_axis(ordered, np.maximum(count - 1, 0) // 2, axis=0)
    hi = np.take_along_axis(ordered, count // 2, axis=0)
    median = (lo + hi) * 0.5
    return np.where(cloudy & obs_mask & (count > 0), median, x_cloudy_ref)


def build_arm_inputs(s0_rho, s0_O, z_s0, arm, season, mean, std):
    i = SEAS.index(season)
    valid = arm["valid"].astype(bool)
    x = s0_rho.copy()
    obs = s0_O.copy()
    x[i] = arm["rho"].astype(np.float32)
    obs[i] = valid[:, :, None]
    z = standardize(x, obs, mean, std)
    for j in range(4):
        if j != i:
            check(np.array_equal(z[j], z_s0[j]), f"other season z changed {j}")
    cloud = np.zeros((4, 128, 128), dtype=bool)
    cloud[i] = valid & np.isin(arm["scl"].astype(np.int32), [3, 8, 9, 10])
    restored = restore_cloudy_ref(x, cloud, obs)
    z_ar = standardize(restored, obs, mean, std)
    for j in range(4):
        if j != i:
            check(np.array_equal(z_ar[j], z_s0[j]), f"other season A+R z changed {j}")
    cloudy = cloud[..., None]
    target = cloudy & obs
    donor_mask = (~cloudy) & obs
    donor_count = donor_mask.sum(axis=0, keepdims=True)
    restored_target = target & (donor_count > 0)
    changed = restored_target & (restored != x)
    stats = {
        "cloudy_cells": int(target.sum()),
        "restored_cells": int(restored_target.sum()),
        "changed_cells": int(changed.sum()),
        "no_donor_cells": int((target & (donor_count == 0)).sum()),
        "max_abs_delta": float(np.max(np.abs(restored - x)[target])) if bool(target.any()) else 0.0,
        "donor_seasons_s0_present": ";".join(SEAS[j] for j in range(4) if j != i and bool(s0_O[j].any())),
    }
    return z, z_ar, stats


# ---- GCS S0 Range decode ------------------------------------------------------
def _scalar_from_feature(ft, name):
    kind = ft.WhichOneof("kind")
    if kind == "int64_list":
        vals = ft.int64_list.value
    elif kind == "float_list":
        vals = ft.float_list.value
    else:
        raise ValueError(f"unsupported scalar feature {name}: {kind}")
    if len(vals) != 1:
        raise ValueError(f"expected scalar {name}, got {len(vals)}")
    return float(vals[0]) if kind == "float_list" else int(vals[0])


def parse_record(payload):
    msg = record_io.example_type()()
    msg.ParseFromString(payload)
    feats = msg.features.feature

    def req(name, kind):
        if name not in feats or feats[name].WhichOneof("kind") != kind:
            raise ValueError(f"missing/wrong feature {name} expected {kind}")
        return feats[name]

    id_ft = req("id", "int64_list")
    if len(id_ft.int64_list.value) != 1:
        raise ValueError("id not scalar")
    patch_id = int(id_ft.int64_list.value[0])
    lat = float(_scalar_from_feature(req("lat", feats["lat"].WhichOneof("kind")), "lat"))
    lon = float(_scalar_from_feature(req("lon", feats["lon"].WhichOneof("kind")), "lon"))
    s2 = np.asarray(req("s2", "float_list").float_list.value, dtype=np.float32).reshape(4, 128, 128, 10)
    s2_mask = np.asarray(req("s2_mask", "int64_list").int64_list.value, dtype=np.int64).reshape(4, 128, 128, 10)
    lab = np.asarray(req("segmentation_labels", "int64_list").int64_list.value, dtype=np.int64).reshape(128, 128)
    if lab.min() < 0 or lab.max() > 8:
        raise ValueError(f"label out of range {lab.min()}..{lab.max()}")
    return patch_id, lat, lon, s2, s2_mask, lab


def prepare_s0(s2, s2_mask, lab, mean, std):
    O = (s2_mask != 0) & np.isfinite(s2)
    raw_obs = s2[O]
    if raw_obs.size == 0:
        rho = np.zeros(s2.shape, dtype=np.float32)
        scale_mode = "no_observed_s2_all_masked"
    else:
        raw_max = float(raw_obs.max())
        raw_min = float(raw_obs.min())
        if raw_max > 1.5:
            if raw_min < 0:
                raise ValueError(f"negative DN values {raw_min}")
            rho = np.clip(s2 / np.float32(10000.0), 0.0, 1.0).astype(np.float32)
            scale_mode = "dn_single_divide_10000_clip01"
        elif raw_max <= 1.5 and raw_min >= 0:
            rho = np.clip(s2, 0.0, 1.0).astype(np.float32)
            scale_mode = "already_reflectance"
        else:
            raise ValueError(f"unexpected reflectance range {raw_min}..{raw_max}")
    rho = np.where(O, rho, np.float32(0.0)).astype(np.float32)
    V = (lab != 0) & O.any(axis=(0, 3))
    z = standardize(rho, O, mean, std)
    counts = [int((lab == cc).sum()) for cc in range(9)]
    season_valid = [int(O[i].sum()) for i in range(4)]
    return O, rho, V, z, lab.astype(np.uint8), counts, season_valid, scale_mode


def _session():
    if not hasattr(TLS, "session"):
        s = requests.Session()
        s.trust_env = False
        TLS.session = s
    return TLS.session


def decode_s0_row(row, offsets, meta_row, mean, std):
    pid = str(row["patch_id"])
    shard = int(row["shard"])
    off = offsets[pid]
    check(int(off["shard"]) == shard and int(off["record_idx"]) == int(row["record_idx"]), "offset metadata mismatch")
    url = f"{GCS_BASE}/forty_v1-test.tfrecord-{shard:05d}-of-01024"
    session = _session()
    t0 = time.monotonic()
    last = None
    for attempt in range(1, 8):
        bytes_this = 0
        retries_this = 0
        try:
            h0 = {"Range": f"bytes={int(off['byte_offset'])}-{int(off['byte_offset']) + 11}",
                  "Accept-Encoding": "identity"}
            r1 = session.get(url, headers=h0, timeout=(10, 60))
            with GCS_LOCK:
                GCS_STATS["requests"] += 1
            check(r1.status_code == 206 and len(r1.content) == 12, f"GCS hdr status {r1.status_code}")
            bytes_this += len(r1.content)
            hdr = r1.content
            check(record_io.masked_crc(hdr[:8]) == struct.unpack("<I", hdr[8:])[0], "GCS hdr crc")
            length = struct.unpack("<Q", hdr[:8])[0]
            check(0 < length <= 64 * 1024 * 1024, f"bad record length {length}")
            r2 = session.get(url, headers={
                "Range": f"bytes={int(off['byte_offset']) + 12}-{int(off['byte_offset']) + 12 + length + 3}",
                "Accept-Encoding": "identity"}, timeout=(10, 60))
            with GCS_LOCK:
                GCS_STATS["requests"] += 1
            check(r2.status_code == 206 and len(r2.content) == length + 4, f"GCS payload status {r2.status_code}/{len(r2.content)}")
            bytes_this += len(r2.content)
            payload = r2.content[:length]
            check(record_io.masked_crc(payload) == struct.unpack("<I", r2.content[length:length + 4])[0], "GCS payload crc")
            patch_id, lat, lon, s2, s2_mask, lab = parse_record(payload)
            check(patch_id == int(pid), f"GCS patch_id {patch_id} != {pid}")
            O, rho, V, z, y, counts, season_valid, scale_mode = prepare_s0(s2, s2_mask, lab, mean, std)
            # exact metadata reconciliation against B0-1 consolidated metadata
            errs = []
            if int(meta_row["valid_pixels"]) != int(V.sum()):
                errs.append(f"valid_pixels {int(V.sum())} != {meta_row['valid_pixels']}")
            for cc in range(9):
                if int(meta_row[f"class{cc}_counts"]) != counts[cc]:
                    errs.append(f"class{cc} {counts[cc]} != {meta_row[f'class{cc}_counts']}")
            for nm, val in zip(("djf", "mam", "jja", "son"), season_valid):
                if int(meta_row[f"season_valid_{nm}"]) != val:
                    errs.append(f"season_{nm} {val} != {meta_row[f'season_valid_{nm}']}")
            if abs(float(meta_row["lat"]) - lat) > 1e-5 or abs(float(meta_row["lon"]) - lon) > 1e-5:
                errs.append(f"latlon {lat},{lon} != {meta_row['lat']},{meta_row['lon']}")
            zone = max(1, min(60, int(np.floor((lon + 180.0) / 6.0)) + 1))
            epsg = (32600 if lat >= 0 else 32700) + zone
            if int(meta_row["utm_epsg"]) != epsg:
                errs.append(f"epsg {epsg} != {meta_row['utm_epsg']}")
            if str(meta_row["shard"]) != str(shard) or str(meta_row["record_idx"]) != str(off["record_idx"]):
                errs.append("shard/record_idx mismatch")
            if errs:
                raise ValueError("metadata mismatch: " + "; ".join(errs))
            with GCS_LOCK:
                GCS_STATS["bytes"] += bytes_this
                GCS_STATS["retries"] += retries_this
            return dict(pid=pid, rho=rho, O=O, y=y, V=V, z_s0=z, counts=counts,
                        season_valid=season_valid, scale_mode=scale_mode,
                        metadata_exact=True, lat=lat, lon=lon, utm_epsg=int(meta_row["utm_epsg"]),
                        decode_s=time.monotonic() - t0, decode_bytes=bytes_this)
        except Exception as ex:
            last = ex
            retries_this += 1
            with GCS_LOCK:
                GCS_STATS["bytes"] += bytes_this
                GCS_STATS["retries"] += 1
                GCS_STATS["errors"] += 1
            if attempt == 7:
                break
            time.sleep(min(8, 1.5 * attempt))
    raise RuntimeError(f"GCS decode failed {pid}: {last}")


def make_grid(row):
    from pyproj import Transformer
    pid = str(row["patch_id"])
    lat = float(row["lat"])
    lon = float(row["lon"])
    epsg = int(row["utm_epsg"])
    e, n = Transformer.from_crs(4326, epsg, always_xy=True).transform(lon, lat, errcheck=True)
    g = dict(patch_id=int(pid), lat=lat, lon=lon, crs=f"EPSG:{epsg}", zone=epsg % 100,
             center_easting=float(e), center_northing=float(n), width=128, height=128,
             pixel_size_m=10.0)
    g["affine"] = aio.affine(g, 128)
    return g


# ---- control calibration ------------------------------------------------------
def season_of_date(d):
    return SEAS[d.month % 12 // 3]


def ordered_days(items):
    days = defaultdict(list)
    for r in items:
        d = dt.date.fromisoformat(r["datetime"][:10])
        days[d].append(r)

    def sort(t):
        return abs((t - dt.date(2020 + (t.month == 12), 1 + 3 * SEAS.index(season_of_date(t)), 15)).days), t

    ds = sorted(days, key=sort)
    groups = {s: [t for t in ds if season_of_date(t) == s] for s in SEAS}
    for j in range(max(map(len, groups.values()), default=0)):
        for t in sorted([v[j] for v in groups.values() if len(v) > j], key=sort):
            yield t, days[t]


def _clean_float(v):
    if v is None:
        return None
    try:
        f = float(v)
        return f if np.isfinite(f) else None
    except Exception:
        return None


def calibrate_point(pid, g, raw_items, s0, meter, enricher):
    t0 = time.monotonic()
    trs = gh.transforms(g)
    primary = "H4b" if float(g["lat"]) >= 0 else "H1_round"
    trS = trs[primary]
    label = f"control_{pid}"
    items2020 = [r for r in raw_items if str(r.get("datetime", "")).startswith("2020-")]
    excluded = set()
    trials = []
    result = None
    for day, raw_day in ordered_days(items2020):
        if len(trials) >= 6:
            break
        try:
            uris = enricher.get([r["item_id"] for r in raw_day])
            adapts = [w.adapt(r, uris[r["item_id"]]) for r in raw_day]
        except Exception:
            continue
        by = defaultdict(list)
        for cc in adapts:
            by[(cc["platform"], cc["orbit"])].append(cc)
        options = []
        for key in sorted(by, key=str):
            vv = by[key]
            pb = max(x["processing_baseline"] for x in vv)
            group = sorted([x for x in vv if x["processing_baseline"] == pb], key=lambda x: (x["tile"], x["item_id"]))
            candidates = []
            for cc in group:
                try:
                    src = aio.source(meter, cc, "SCL", 128, "control_scl", label, 24)
                except Exception:
                    continue
                if src is None:
                    continue
                scl, valid = aio.warp(src, g, trs["H0"])
                valid = valid & (scl >= 2) & (scl <= 11)
                candidates.append((cc, src, scl, valid))
                if valid.all():
                    break
            if not candidates:
                continue
            best = min(candidates, key=lambda z: (-int(z[3].sum()), z[0]["tile"], z[0]["item_id"]))
            options.append(best)
        if not options:
            continue
        cc, src, scl, valid = min(options, key=lambda z: (-int(z[3].sum()), z[0]["date"], z[0]["item_id"]))
        den = int(valid.sum())
        num = int(np.isin(scl, [3, 8, 9, 10]).sum())
        if den * 100 < 95 * 16384 or num * 100 >= 5 * den:
            continue
        # low-cloud 2020 control candidate: excluded from scored candidates
        excluded.add(day.isoformat())
        trial = dict(day=day.isoformat(), item_id=cc["item_id"], num=num, den=den,
                     q=float(num / den) if den else None, reliable=False)
        sources = {"SCL": src}
        ok_bands = True
        for k in gh.CH:
            try:
                sk = aio.source(meter, cc, k, 128, "control_opt", label, 24)
            except Exception:
                trial["reason"] = "control_band_read_error"
                ok_bands = False
                break
            if sk is None:
                ok_bands = False
                break
            sources[k] = sk
        if ok_bands:
            try:
                i = SEAS.index(season_of_date(day))
                bands = [aio.warp(sources[k], g, trS) for k in gh.CH]
                scl2, valid2 = aio.warp(src, g, trS)
                clear = valid2 & np.isin(scl2, [4, 5, 6]) & np.logical_and.reduce([z[1] for z in bands])
                y = np.clip(np.stack([z[0] for z in bands], axis=2), 0, 1)
                x = s0["rho"][i][..., [0, 1, 2, 6]]
                o = s0["O"][i][..., [0, 1, 2, 6]]
                m = gh.measure(x, y, o, clear)
                trial.update(dx=_clean_float(m.get("dx")), dy=_clean_float(m.get("dy")),
                             n5=m.get("n5"), psr=_clean_float(m.get("psr")),
                             other_psr_max=_clean_float(m.get("other_psr_max")),
                             reliable=bool(m.get("reliable")), passes=bool(m.get("passes")),
                             reason=m.get("reason"))
            except Exception as ex:
                trial.update(reliable=False, reason=type(ex).__name__ + ":" + str(ex)[:80])
        else:
            trial.update(reliable=False, reason="missing_band")
        trials.append(trial)
        if trial.get("reliable"):
            e1 = [float(trial["dx"]), float(trial["dy"])]
            result = dict(status="calibrated", e1=e1, first_date=day.isoformat(),
                          first_item=cc["item_id"], C=ac.shifted(trS, *e1))
            break
    if result is None:
        result = dict(status="missing_calibration", e1=None, first_date=None, first_item=None, C=None)
    result.update(primary=primary, S=trS, excluded=sorted(excluded), trials=trials,
                  worker_s=time.monotonic() - t0)
    return result


# ---- lazy distance-layer target selection -------------------------------------
def select_slot_lazy(pid, season_name, raw_items, g, lock, meter, enricher):
    t0 = time.monotonic()
    slot = ac.label(pid, season_name)
    tr = {k: lock[k] for k in ("S", "C") if lock[k] is not None}
    excluded = set(lock["excluded"])
    layers_by_year = defaultdict(lambda: defaultdict(list))
    for r in raw_items:
        try:
            d = dt.date.fromisoformat(r["datetime"][:10])
        except Exception:
            continue
        if ac.season(d) != season_name or d.year not in YEARS:
            continue
        if d.isoformat() in excluded:
            continue
        layers_by_year[d.year][abs(ac.gap(d))].append(r)
    logs = []
    visited = 0
    selected_sig = None
    arms = None
    sel_rec = None
    meta_trace = None
    for year in YEARS:
        if selected_sig is not None:
            break
        layers = layers_by_year.get(year, {})
        for k in sorted(layers):
            raw_layer = layers[k]
            uris = enricher.get([r["item_id"] for r in raw_layer])
            grouped = defaultdict(list)
            for r in raw_layer:
                cc = w.adapt(r, uris[r["item_id"]])
                grouped[(cc["platform"], cc["orbit"], cc["sensing"])].append(cc)
            layer_recs = []
            for key, group in grouped.items():
                rec = w.classify(meter, group, g, tr, slot)
                check(rec["date"] not in excluded and rec["year"] == year, "control leak")
                layer_recs.append((rec, {x["item_id"]: x for x in group}))
            visited += len(layer_recs)
            reps = {}
            cmap = {}
            for rec, cands in layer_recs:
                logs.append(rec)
                if rec["date"] not in reps or ac.order(rec) < ac.order(reps[rec["date"]]):
                    reps[rec["date"]] = rec
                    cmap[rec["date"]] = cands
            for rec in sorted(reps.values(), key=ac.order):
                if not rec["eligible"]:
                    continue
                donors = [cmap[rec["date"]][i] for i in rec["items"]]
                arms_try, trace = w.optical(meter, donors, g, tr, slot)
                a = arms_try["S"]
                check(ac.digest(a["scl"].tobytes()) == rec["scl_sha"], "SCL changed")
                inter = int((a["valid"] & np.isin(a["scl"], range(2, 12))).sum())
                rec["intersection"] = inter
                if inter * 100 < 95 * 16384:
                    rec["optical"] = "reject"
                    continue
                policy.check_selection(a["scl"], a["valid"], rec["num"], rec["den"])
                rec["optical"] = "pass"
                selected_sig = ac.signature(rec)
                arms = arms_try
                sel_rec = rec
                meta_trace = trace
                break
            if selected_sig is not None:
                break
    if selected_sig is None:
        selected_sig = ac.signature(None)
        status = "no_candidate"
    else:
        status = "selected"
    return dict(slot=slot, pid=str(pid), season=season_name, selected=selected_sig,
                early_n=visited, full_n=None, records=logs, arms=arms or {},
                worker_s=time.monotonic() - t0, status=status, selected_rec=sel_rec,
                source_trace=meta_trace, control_status=lock["status"],
                dx1=lock["e1"][0] if lock["e1"] else None,
                dy1=lock["e1"][1] if lock["e1"] else None,
                control_first_date=lock.get("first_date"),
                control_first_item=lock.get("first_item"),
                control_trials=len(lock.get("trials", [])),
                excluded_control_dates=list(lock.get("excluded", [])))


def point_io_task(pid, g, raw_items, s0, enricher):
    with aio.Meter() as meter:
        lock = calibrate_point(pid, g, raw_items, s0, meter, enricher)
        slots = []
        for s in SEAS:
            slots.append(select_slot_lazy(pid, s, raw_items, g, lock, meter, enricher))
    return dict(pid=str(pid), lock=lock, slots=slots)


# ---- batch IO helpers ---------------------------------------------------------
def load_raw_for_rows(batch_rows):
    by_shard = defaultdict(set)
    for r in batch_rows:
        by_shard[int(r["shard"])].add(str(r["patch_id"]))
    raw = {str(r["patch_id"]): [] for r in batch_rows}
    for shard in sorted(by_shard):
        p = STAC_DIR / f"shard_{shard:05d}.jsonl.gz"
        check(p.exists(), f"missing STAC shard {p}")
        pids = by_shard[shard]
        with gzip.open(p, "rt", encoding="utf8") as f:
            for line in f:
                rr = json.loads(line)
                pid = str(rr.get("patch_id"))
                if pid in pids:
                    raw[pid].append(rr)
    for pid, items in raw.items():
        check(len(items) > 0, f"no STAC candidates for {pid}")
    return raw


def event_bytes(events):
    out = defaultdict(int)
    stats = dict(requests=0, bytes=0, retries=0, failures=0, status429=0,
                 by_step=defaultdict(lambda: dict(requests=0, bytes=0)),
                 by_status=Counter())
    for ev in events:
        label = str(ev.get("slot_or_control", ""))
        b = int(ev.get("bytes_sent") or 0)
        out[label] += b
        stats["requests"] += 1
        stats["bytes"] += b
        stats["retries"] += int(ev.get("retry_count") or 0)
        if ev.get("final_error"):
            stats["failures"] += 1
        if int(ev.get("status") or 0) == 429:
            stats["status429"] += 1
        step = str(ev.get("step", ""))
        stats["by_step"][step]["requests"] += 1
        stats["by_step"][step]["bytes"] += b
        stats["by_status"][str(ev.get("status"))] += 1
    stats["by_step"] = dict(stats["by_step"])
    stats["by_status"] = dict(stats["by_status"])
    return out, stats


def build_masks(V, s, c):
    m = ac.masks(V, s, c)
    out = {
        "all_S_valid": m["all_S_valid"],
        "all_S_cloud": m["all_S_cloud"],
        "all_S_clear_in_cloudy": m["all_S_valid"] & np.isin(s["scl"], [4, 5, 6]) & (s["ocm"] == 0),
        "all_S_ocm_cloud": m["all_S_valid"] & (s["ocm"] > 0),
    }
    if c is not None:
        for d in DOMAINS_PAIRED:
            out[d] = m[d]
    return out


def clean_float(v):
    if v is None:
        return None
    try:
        f = float(v)
        return f if np.isfinite(f) else None
    except Exception:
        return None


def process_rows(rows, batch_rows, batch_label, out_stem, models, mean, std, enricher,
                 ref_base=None, ref_meta=None):
    global EVENTS, GRIDS
    t_batch = time.monotonic()
    pids = [str(r["patch_id"]) for r in batch_rows]
    with EVENT_LOCK:
        EVENTS = []
    with GCS_LOCK:
        for k in GCS_STATS:
            GCS_STATS[k] = 0
    # grids
    GRIDS = {str(r["patch_id"]): make_grid(r) for r in batch_rows}
    # metadata rows
    meta_rows = {str(r["patch_id"]): r for r in rows}
    offsets = read_json(INPUTS / "offsets.json")
    # load raw STAC
    t0 = time.monotonic()
    raw_by_pid = load_raw_for_rows(batch_rows)
    t_stac = time.monotonic() - t0
    # decode S0 concurrently
    t0 = time.monotonic()
    s0_by_pid = {}
    decode_stats_rows = []

    def dec(row):
        res = decode_s0_row(row, offsets, meta_rows[str(row["patch_id"])], mean, std)
        return res

    with ThreadPoolExecutor(max_workers=16) as ex:
        futs = {ex.submit(dec, r): str(r["patch_id"]) for r in batch_rows}
        for fut in as_completed(futs):
            res = fut.result()
            s0_by_pid[res["pid"]] = res
            decode_stats_rows.append({k: res[k] for k in ("pid", "metadata_exact", "scale_mode", "decode_s", "decode_bytes")})
    t_decode = time.monotonic() - t0
    # GPU S0 predictions
    t0 = time.monotonic()
    zs = [s0_by_pid[p]["z_s0"] for p in pids]
    s0_preds = predict_models(models, zs, 16, "cuda")
    base_preds = base_prediction_from_models(s0_preds)
    base_by_pid = {pids[i]: base_preds[i] for i in range(len(pids))}
    # S0 confusion per model
    s0_cm = {}
    valid_s0_total = 0
    for bi, pid in enumerate(pids):
        y = s0_by_pid[pid]["y"]
        V = s0_by_pid[pid]["V"]
        valid_s0_total += int(V.sum())
        for name in MODEL_NAMES:
            arr = s0_preds[name][bi]
            idx = 9 * y[V].astype(np.int64) + arr[V].astype(np.int64)
            cm = np.bincount(idx, minlength=81).reshape(9, 9)
            s0_cm.setdefault(name, np.zeros((9, 9), dtype=np.int64))
            s0_cm[name] += cm
    # optional A2 00109 base-pred reference check (only overlapping sampled 00109 points)
    ref_checked = 0
    ref_all_equal = True
    ref_details = []
    if ref_base is not None and ref_meta is not None:
        ref_pids = [str(x) for x in ref_meta.get("patch_ids", [])]
        ref_map = {pid: ref_base[i] for i, pid in enumerate(ref_pids)}
        for bi, pid in enumerate(pids):
            if pid in ref_map and int(meta_rows[pid].get("is_00109", 0)) == 1:
                eq = bool(np.array_equal(base_by_pid[pid], ref_map[pid]))
                ref_checked += 1
                ref_all_equal = ref_all_equal and eq
                ref_details.append(dict(pid=pid, equal=eq))
    t_s0_infer = time.monotonic() - t0
    # IO phase: control + 4-season lazy selection, concurrency 16
    t0 = time.monotonic()
    io_results = {}
    errors = []

    def run_point(pid):
        last = None
        for attempt in range(1, 4):
            try:
                return point_io_task(pid, GRIDS[pid], raw_by_pid[pid], s0_by_pid[pid], enricher)
            except Exception as ex:
                last = ex
                if attempt == 3:
                    raise
                time.sleep(10.0 * attempt)

    with ThreadPoolExecutor(max_workers=16) as ex:
        futs = {}
        for r in batch_rows:
            pid = str(r["patch_id"])
            futs[ex.submit(run_point, pid)] = pid
        for fut in as_completed(futs):
            pid = futs[fut]
            try:
                io_results[pid] = fut.result()
            except Exception as ex2:
                errors.append((pid, traceback.format_exc()))
    t_io = time.monotonic() - t0
    if errors:
        raise RuntimeError("IO worker failed: " + errors[0][0] + "\n" + errors[0][1])
    results = [io_results[p] for p in pids]
    # OCM raw256 single-frame for every arm
    t0 = time.monotonic()
    for res in results:
        for slot_res in res["slots"]:
            for arm_name, armd in slot_res["arms"].items():
                pred = ocm_predict(armd["frame"][None], 1)[0]
                armd["ocm_center"] = policy.center(pred).astype(np.uint8)
                armd["ocm_cloud_count"] = int((armd["ocm_center"] > 0).sum())
    t_ocm = time.monotonic() - t0
    enricher.save()
    # Inference on replacement arms (9 models + A+R subset)
    t0 = time.monotonic()
    arm_entries = []
    for res in results:
        for slot_res in res["slots"]:
            if slot_res["status"] != "selected":
                continue
            for arm_name in ("S", "C"):
                if arm_name in slot_res["arms"]:
                    arm_entries.append((slot_res["slot"], res["pid"], slot_res["season"], arm_name))
    arm_preds = {}
    donor_by_key = {}
    donor_rows = []
    CHUNK = 32
    for start in range(0, len(arm_entries), CHUNK):
        chunk = arm_entries[start:start + CHUNK]
        z_arm_list = []
        z_ar_list = []
        for slot_name, pid, season, arm_name in chunk:
            sc = s0_by_pid[pid]
            slot_res = next(s for s in io_results[pid]["slots"] if s["slot"] == slot_name)
            armd = slot_res["arms"][arm_name]
            z, z_ar, st = build_arm_inputs(sc["rho"], sc["O"], sc["z_s0"], armd, season, mean, std)
            z_arm_list.append(z)
            z_ar_list.append(z_ar)
            donor_by_key[(slot_name, arm_name)] = st
            donor_rows.append(dict(slot=slot_name, pid=pid, season=season, arm=arm_name, **st))
        preds_main = predict_models(models, z_arm_list, 16, "cuda")
        preds_ar = predict_models({k: models[k] for k in ("A13", "A14", "A15")}, z_ar_list, 16, "cuda")
        for j, (slot_name, pid, season, arm_name) in enumerate(chunk):
            arr = np.empty((4, 3, 128, 128), dtype=np.uint8)
            arr[0, 0] = preds_main["A13"][j]
            arr[0, 1] = preds_main["A14"][j]
            arr[0, 2] = preds_main["A15"][j]
            arr[1, 0] = preds_ar["A13"][j]
            arr[1, 1] = preds_ar["A14"][j]
            arr[1, 2] = preds_ar["A15"][j]
            arr[2, 0] = preds_main["DualSup13"][j]
            arr[2, 1] = preds_main["DualSup14"][j]
            arr[2, 2] = preds_main["DualSup15"][j]
            arr[3, 0] = preds_main["CACstar13"][j]
            arr[3, 1] = preds_main["CACstar14"][j]
            arr[3, 2] = preds_main["CACstar15"][j]
            arm_preds[(slot_name, arm_name)] = arr
    t_infer = time.monotonic() - t0
    # Evaluation outputs
    t0 = time.monotonic()
    ev_bytes, ev_stats = event_bytes(EVENTS)
    slot_rows = []
    cross_rows = []
    cm_arrays = {}
    slot_status_counts = Counter()
    calib_counts = Counter()
    early_ns = []
    support_domains = Counter()
    changes_sum = defaultdict(lambda: np.zeros((3, 4, 3), dtype=np.int64))
    for res in results:
        pid = res["pid"]
        lock = res["lock"]
        calib_counts[lock["status"]] += 1
        sc = s0_by_pid[pid]
        y = sc["y"]
        V = sc["V"]
        base = base_by_pid[pid]
        meta_r = meta_rows[pid]
        for slot_res in res["slots"]:
            slot_name = slot_res["slot"]
            season = slot_res["season"]
            sel = slot_res["selected"]
            status = slot_res["status"]
            slot_status_counts[status] += 1
            row = {
                "slot": slot_name, "patch_id": pid, "season": season,
                "shard": meta_r["shard"], "stratum": meta_r.get("stratum", ""),
                "is_00109": meta_r.get("is_00109", 0), "is_iv100": meta_r.get("is_iv100", 0),
                "design_weight": meta_r.get("design_weight", ""), "block_1deg": meta_r.get("block_1deg", ""),
                "status": status, "no_candidate": int(status == "no_candidate"), "error": "",
                "calibration_status": lock["status"],
                "dx1": lock["e1"][0] if lock["e1"] else "",
                "dy1": lock["e1"][1] if lock["e1"] else "",
                "control_first_date": lock.get("first_date") or "",
                "control_first_item": lock.get("first_item") or "",
                "control_trials": len(lock.get("trials", [])),
                "excluded_control_dates": ";".join(lock.get("excluded", [])),
                "year": "", "fallback": "", "date": "", "item_id": "", "item_ids": "",
                "scl_num": "", "scl_den": "", "q_scl": "", "scl_bin": "",
                "ocm_cloud_frac": "", "ocm_bin": "", "ocm_cloud_count": "",
                "valid_intersection": "", "early_n": slot_res["early_n"],
                "worker_s": float(slot_res["worker_s"]),
                "bytes": int(ev_bytes.get(slot_name, 0)),
                "donor_changed_S": "", "donor_changed_C": "",
            }
            if status == "selected":
                selr = slot_res["selected_rec"]
                row.update({
                    "year": sel["date"][:4] if sel["date"] else "",
                    "fallback": sel["fallback"],
                    "date": sel["date"],
                    "item_id": sel["items"][0] if sel["items"] else "",
                    "item_ids": ";".join(sel["items"]),
                    "scl_num": sel["num"], "scl_den": sel["den"],
                    "q_scl": (float(sel["num"]) / float(sel["den"])) if sel["den"] else "",
                    "scl_bin": sel["bin"],
                    "valid_intersection": selr.get("intersection") if selr else "",
                })
                early_ns.append(int(slot_res["early_n"]))
                armS = slot_res["arms"]["S"]
                s_mask = {"valid": armS["valid"].astype(bool), "scl": armS["scl"].astype(np.uint8),
                          "ocm": armS["ocm_center"]}
                ocm_cloud = int((s_mask["ocm"] > 0).sum())
                row["ocm_cloud_frac"] = float(ocm_cloud / 16384.0)
                row["ocm_cloud_count"] = ocm_cloud
                row["ocm_bin"] = ac.binof(ocm_cloud, 16384)
                row["donor_changed_S"] = donor_by_key.get((slot_name, "S"), {}).get("changed_cells", "")
                sp = arm_preds[(slot_name, "S")]
                if "C" in slot_res["arms"]:
                    armC = slot_res["arms"]["C"]
                    c_mask = {"valid": armC["valid"].astype(bool), "scl": armC["scl"].astype(np.uint8),
                              "ocm": armC["ocm_center"]}
                    cp = arm_preds[(slot_name, "C")]
                    row["donor_changed_C"] = donor_by_key.get((slot_name, "C"), {}).get("changed_cells", "")
                else:
                    c_mask = None
                    cp = None
                masks = build_masks(V, s_mask, c_mask)
                s_domains = DOMAINS_S
                p_domains = DOMAINS_PAIRED if c_mask is not None else []
                for dom in s_domains:
                    m = masks[dom]
                    support_domains[dom] += int(m.sum())
                    cm = ac.confusion(y, np.stack([base, sp]), m).astype(np.int32)
                    cm_arrays[f"{slot_name}::{dom}"] = cm
                for dom in p_domains:
                    m = masks[dom]
                    support_domains[dom] += int(m.sum())
                    cm = ac.confusion(y, np.stack([base, sp, cp]), m).astype(np.int32)
                    cm_arrays[f"{slot_name}::{dom}"] = cm
                # cross-year reflectance sanity vs seasonal S0 on strict clear pixels
                i = SEAS.index(season)
                s0_rho = sc["rho"][i]
                s0_O = sc["O"][i]
                for arm_name in ("S", "C"):
                    if arm_name not in slot_res["arms"]:
                        continue
                    armd = slot_res["arms"][arm_name]
                    scl_a = armd["scl"].astype(np.int32)
                    ocma = armd["ocm_center"]
                    strict = (armd["valid"].astype(bool) & s0_O.all(axis=2)
                              & np.isin(scl_a, [4, 5, 6]) & (ocma == 0))
                    npx = int(strict.sum())
                    crow = {"slot": slot_name, "patch_id": pid, "season": season,
                            "year": sel["date"][:4] if sel["date"] else "",
                            "fallback": sel["fallback"], "arm": arm_name,
                            "n_clear_pixels": npx}
                    if npx > 0:
                        diff = armd["rho"][strict] - s0_rho[strict]
                        for bi, bcol in enumerate(BAND_COLS):
                            crow[f"mae_{bcol}"] = float(np.mean(np.abs(diff[:, bi])))
                            crow[f"bias_{bcol}"] = float(np.mean(diff[:, bi]))
                    else:
                        for bcol in BAND_COLS:
                            crow[f"mae_{bcol}"] = ""
                            crow[f"bias_{bcol}"] = ""
                    cross_rows.append(crow)
            slot_rows.append(row)
    # donor aggregate
    donor_summary = {
        "n_arm_samples": len(donor_rows),
        "total_cloudy_cells": sum(r["cloudy_cells"] for r in donor_rows),
        "total_restored_cells": sum(r["restored_cells"] for r in donor_rows),
        "total_changed_cells": sum(r["changed_cells"] for r in donor_rows),
        "total_no_donor_cells": sum(r["no_donor_cells"] for r in donor_rows),
        "max_abs_delta": max((r["max_abs_delta"] for r in donor_rows), default=0.0),
        "by_arm": {},
    }
    for arm_name in ("S", "C"):
        rr = [r for r in donor_rows if r["arm"] == arm_name]
        donor_summary["by_arm"][arm_name] = {
            "n": len(rr),
            "cloudy_cells": sum(r["cloudy_cells"] for r in rr),
            "restored_cells": sum(r["restored_cells"] for r in rr),
            "changed_cells": sum(r["changed_cells"] for r in rr),
            "no_donor_cells": sum(r["no_donor_cells"] for r in rr),
        }
    # write lightweight files to temp dir then tar
    outdir = ROOT / "state" / f"tmp_{batch_label}"
    if outdir.exists():
        for p in sorted(outdir.iterdir()):
            p.unlink()
    outdir.mkdir(parents=True, exist_ok=True)
    with open(outdir / "slot_records.csv", "w", encoding="utf8", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=SLOT_FIELDS, extrasaction="ignore")
        wr.writeheader()
        for r in slot_rows:
            wr.writerow({k: (json.dumps(v) if isinstance(v, (list, dict, tuple)) else v) for k, v in r.items()})
    with open(outdir / "crossyear_sanity.csv", "w", encoding="utf8", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=CROSS_FIELDS)
        wr.writeheader()
        wr.writerows(cross_rows)
    np.savez_compressed(outdir / "confusions.npz", **cm_arrays)
    t_eval = time.monotonic() - t0
    elapsed = time.monotonic() - t_batch
    stats = {
        "generated_utc": utcnow(),
        "batch_label": batch_label,
        "n_patches": len(batch_rows), "n_slots": len(batch_rows) * 4,
        "manifest_row_pids": pids,
        "timing_s": {"total": elapsed, "stac_load": t_stac, "s0_decode": t_decode,
                     "s0_infer": t_s0_infer, "io_control_select": t_io, "ocm_single": t_ocm,
                     "replacement_infer": t_infer, "eval_write": t_eval},
        "s0_check": {
            "metadata_checked": len(batch_rows), "metadata_all_exact": True,
            "valid_pixels_batch": valid_s0_total,
            "a2_00109_ref_checked": ref_checked,
            "a2_00109_ref_all_equal": ref_all_equal,
            "a2_00109_ref_details": ref_details,
            "b0_1_note": "B0-1 per-shard confusion aggregate cannot be intersected for an arbitrary stratified subsample; per-patch metadata/counts are verified exactly against B0-1 test_20148_metadata.csv and S0 inference uses the identical strict-FP32 path verified zero-diff in A2 for overlapping 00109 points.",
            "s0_confusion_models": {k: v.tolist() for k, v in s0_cm.items()},
            "decode_rows": decode_stats_rows,
        },
        "requests": {"meter": ev_stats, "gcs": dict(GCS_STATS),
                     "total_requests": ev_stats["requests"] + int(GCS_STATS["requests"]),
                     "total_bytes": ev_stats["bytes"] + int(GCS_STATS["bytes"])},
        "retries_failures": {"meter_retries": ev_stats["retries"], "meter_failures": ev_stats["failures"],
                             "meter_status429": ev_stats["status429"],
                             "gcs_retries": int(GCS_STATS["retries"]), "gcs_errors": int(GCS_STATS["errors"])},
        "slot_status_counts": dict(slot_status_counts),
        "calibration_counts": dict(calib_counts),
        "early_n": {"n": len(early_ns),
                    "p50": float(np.percentile(early_ns, 50)) if early_ns else None,
                    "p95": float(np.percentile(early_ns, 95)) if early_ns else None,
                    "max": int(max(early_ns)) if early_ns else None},
        "support_domains": dict(support_domains),
        "donor_summary": donor_summary,
        "confusion_keys": len(cm_arrays),
        "enrich_cache_entries": len(enricher.cache),
    }
    with open(outdir / "batch_stats.json", "w", encoding="utf8") as f:
        json.dump(stats, f, sort_keys=True, ensure_ascii=False, indent=2)
    # tar + sha atomically
    BATCH_DIR.mkdir(parents=True, exist_ok=True)
    tar_path = BATCH_DIR / f"{out_stem}.tar.gz"
    tar_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_tar = BATCH_DIR / (out_stem + ".tar.gz.part")
    tmp_tar.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tmp_tar, "w:gz") as tf:
        for fn in ("slot_records.csv", "confusions.npz", "crossyear_sanity.csv", "batch_stats.json"):
            tf.add(outdir / fn, arcname=fn)
    os.replace(tmp_tar, tar_path)
    digest = sha256_file(tar_path)
    atomic_write(BATCH_DIR / f"{out_stem}.sha256", f"{digest}  {out_stem}.tar.gz\n".encode())
    stats["tar_sha256"] = digest
    stats["tar_bytes"] = tar_path.stat().st_size
    with open(outdir / "batch_stats.json", "w", encoding="utf8") as f:
        json.dump(stats, f, sort_keys=True, ensure_ascii=False, indent=2)
    # clean temp raw lightweight files (tar already stored)
    for p in sorted(outdir.iterdir()):
        p.unlink()
    outdir.rmdir()
    return stats


# ---- heartbeat / main ---------------------------------------------------------
def heartbeat_thread(stop_event):
    while not stop_event.is_set():
        try:
            atomic_write(STATE / "heartbeat.json", dump_json_obj({"utc": utcnow(), "pid": os.getpid()}))
        except Exception:
            pass
        stop_event.wait(5.0)


def load_batch_rows():
    p = INPUTS / "b3200_manifest.csv"
    check(sha256_file(p) == MANIFEST_SHA, "manifest sha mismatch")
    rows = list(csv.DictReader(open(p, encoding="utf-8")))
    # attach design metadata fields expected by slot rows
    for r in rows:
        r["design_weight"] = r.get("design_weight", "")
    return rows


def load_meta_rows():
    p = INPUTS / "test_20148_metadata.csv"
    check(sha256_file(p) == META_SHA, "metadata sha mismatch")
    return {str(r["patch_id"]): r for r in csv.DictReader(open(p, encoding="utf-8-sig"))}


def main_smoke(args):
    global ENRICHER
    STATE.mkdir(parents=True, exist_ok=True)
    stop_ev = threading.Event()
    hb = threading.Thread(target=heartbeat_thread, args=(stop_ev,), daemon=True)
    hb.start()
    atomic_write(STATE / "heartbeat.json", dump_json_obj({"utc": utcnow(), "pid": os.getpid()}))
    manifest = load_batch_rows()
    meta = load_meta_rows()
    rows = []
    for r0 in manifest:
        mr = meta[str(r0["patch_id"])]
        rr = dict(mr)
        for k in ("lat", "lon", "utm_epsg", "shard", "record_idx", "stratum", "is_00109", "is_iv100", "design_weight", "block_1deg", "N_h", "n_h"):
            if k in r0:
                rr[k] = r0[k]
        rows.append(rr)
    if args.smoke:
        target = str(args.smoke)
        matches = [r for r in rows if str(r["patch_id"]) == target]
        check(len(matches) == 1, "smoke patch not in manifest")
        batch_rows = [dict(r) for r in matches]
    else:
        batch_rows = [dict(r) for r in rows[:1]]
    lock_info = verify_locks()
    mean, std = load_norm()
    models = load_models("cuda")
    ENRICHER = Enricher()
    ref_base = ref_meta = None
    rp = INPUTS / "ref_a2_base_preds.npz"
    rm = INPUTS / "ref_a2_base_preds_meta.json"
    if rp.exists() and rm.exists():
        ref_base = np.load(rp)["preds"].astype(np.uint8)
        ref_meta = read_json(rm)
    stats = process_rows(rows, batch_rows, "smoke", "debug/smoke", models, mean, std, ENRICHER,
                         ref_base, ref_meta)
    stop_ev.set()
    hb.join(timeout=2)
    print(json.dumps({"status": "SMOKE_OK", "stats": stats}, default=enc)[:4000])


def main_run(args):
    global ENRICHER
    STATE.mkdir(parents=True, exist_ok=True)
    BATCH_DIR.mkdir(parents=True, exist_ok=True)
    manifest = load_batch_rows()
    meta = load_meta_rows()
    rows = []
    for r0 in manifest:
        mr = meta[str(r0["patch_id"])]
        rr = dict(mr)
        for k in ("lat", "lon", "utm_epsg", "shard", "record_idx", "stratum", "is_00109", "is_iv100", "design_weight", "block_1deg", "N_h", "n_h", "batch_id"):
            if k in r0:
                rr[k] = r0[k]
        for k in ("lat", "lon"):
            check(abs(float(rr[k]) - float(r0[k])) < 1e-4, f"manifest/meta {k} {r0['patch_id']}")
        check(str(rr["shard"]) == str(r0["shard"]) and str(rr["record_idx"]) == str(r0["record_idx"]) and str(rr["utm_epsg"]) == str(r0["utm_epsg"]), f"manifest/meta ids {r0['patch_id']}")
        rows.append(rr)
    all_batch_rows = defaultdict(list)
    for r in rows:
        all_batch_rows[int(r["batch_id"])].append(r)
    for b in range(50):
        check(len(all_batch_rows[b]) == 64, f"batch {b} size")
    lock_info = verify_locks()
    mean, std = load_norm()
    check(sha256_file(INPUTS / "norm_stats.json") == NORM_SHA, "norm sha")
    models = load_models("cuda")
    ENRICHER = Enricher()
    ref_base = ref_meta = None
    rp = INPUTS / "ref_a2_base_preds.npz"
    rm = INPUTS / "ref_a2_base_preds_meta.json"
    if rp.exists() and rm.exists():
        ref_base = np.load(rp)["preds"].astype(np.uint8)
        ref_meta = read_json(rm)
    stop_ev = threading.Event()
    hb = threading.Thread(target=heartbeat_thread, args=(stop_ev,), daemon=True)
    hb.start()
    atomic_write(STATE / "heartbeat.json", dump_json_obj({"utc": utcnow(), "pid": os.getpid()}))
    start = args.start if args.start is not None else 0
    end = args.end if args.end is not None else 50
    for b in range(start, end):
        stem = f"batch_{b:03d}"
        tar_path = BATCH_DIR / f"{stem}.tar.gz"
        sha_path = BATCH_DIR / f"{stem}.sha256"
        if tar_path.exists() and sha_path.exists():
            try:
                got = sha_path.read_text().split()[0]
                if sha256_file(tar_path) == got:
                    print(f"SKIP {stem} verified", flush=True)
                    continue
            except Exception:
                pass
        batch_rows = [dict(r) for r in all_batch_rows[b]]
        print(f"START {stem} at {utcnow()}", flush=True)
        stats = process_rows(rows, batch_rows, stem, stem, models, mean, std, ENRICHER,
                             ref_base, ref_meta)
        atomic_write(ROOT / "logs" / f"{stem}.json", dump_json_obj(stats))
        progress = {"utc": utcnow(), "completed_batch": b, "tar_sha256": stats["tar_sha256"],
                    "elapsed_s": stats["timing_s"]["total"], "tar_bytes": stats["tar_bytes"],
                    "requests": stats["requests"]["total_requests"],
                    "bytes": stats["requests"]["total_bytes"]}
        atomic_write(STATE / "progress.json", dump_json_obj(progress))
        print(f"DONE {stem} {stats['timing_s']['total']:.1f}s sha={stats['tar_sha256'][:16]} at {utcnow()}", flush=True)
    stop_ev.set()
    hb.join(timeout=2)
    print("ALL_DONE", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=int, default=None)
    ap.add_argument("--end", type=int, default=None)
    ap.add_argument("--smoke", type=str, default=None)
    args = ap.parse_args()
    if args.smoke:
        main_smoke(args)
    else:
        main_run(args)


if __name__ == "__main__":
    main()
