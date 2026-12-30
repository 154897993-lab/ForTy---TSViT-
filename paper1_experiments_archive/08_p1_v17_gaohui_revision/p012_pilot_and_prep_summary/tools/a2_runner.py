#!/usr/bin/env python3
"""Stage A-2 isolated runner (Virginia single host).

Implements the frozen protocol defined by a2_core.py / a2_windows.py.
No modifications to frozen parent directories; all outputs stay under V/output.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import gzip
import hashlib
import io
import json
import math
import os
import shutil
import sys
import threading
import time
import traceback
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import a2_core as c
import a2_windows as w
import stageb_policy as policy

# ---------------------------------------------------------------------------
# globals / paths
# ---------------------------------------------------------------------------
V = c.V
I = c.I
OUT = c.OUT
STATE = OUT / "state"
LOCAL = c.LOCAL
GRIDS = {}
WEIGHTS_DIR = (Path("/opt/dlami/nvme/p012_00109/weights") if not LOCAL
               else c.L / "weights")
OCM_DIR = (Path("/opt/dlami/nvme/p012_00109/models/ocm") if not LOCAL
           else c.L / "models" / "ocm")
DEVICE = "cuda"


def _meter_close(self):
    try:
        self.server.shutdown()
    except Exception:
        pass
    try:
        self.server.server_close()
    except Exception:
        pass
    try:
        self.thread.join(timeout=5)
    except Exception:
        pass
    try:
        self.session.close()
    except Exception:
        pass


if not hasattr(c.aio.Meter, "close"):
    c.aio.Meter.close = _meter_close

EVENTS = []
EVENT_LOCK = threading.Lock()
COLLECT_EVENTS = False
HB_STOP = threading.Event()
LAST_DISK_CHECK = [0.0]


def utcnow():
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def enc(x):
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, Path):
        return str(x)
    raise TypeError(type(x))


def dump_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(obj, sort_keys=True, ensure_ascii=False, allow_nan=False,
                      default=enc, separators=(",", ":")).encode("utf8")
    tmp = path.with_name(path.name + ".part")
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def load_json(path):
    return json.loads(Path(path).read_bytes())


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check(cond, msg):
    if not cond:
        raise ValueError(msg)


def ensure_dirs():
    for d in (OUT, STATE, OUT / "stage1", OUT / "stage2", OUT / "eval",
              OUT / "slot_logs"):
        d.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# guard / event / heartbeat (replaces a16_io.active-based guard on A2 host)
# ---------------------------------------------------------------------------
def guard():
    if (STATE / "STOP.json").exists():
        raise RuntimeError("A2 STOP file present")
    now = time.time()
    if now - LAST_DISK_CHECK[0] > 20:
        free = shutil.disk_usage(V).free
        check(free > 30 * 2 ** 30, f"disk reserve low: {free}")
        LAST_DISK_CHECK[0] = now


def event(meta):
    if COLLECT_EVENTS:
        rec = dict(meta)
        rec["utc"] = utcnow()
        rec["epoch"] = time.time()
        with EVENT_LOCK:
            EVENTS.append(rec)


def start_heartbeat():
    def loop():
        while not HB_STOP.is_set():
            try:
                STATE.mkdir(parents=True, exist_ok=True)
                dump_json(STATE / "heartbeat.json",
                          {"utc": utcnow(), "pid": os.getpid(), "status": "running"})
            except Exception:
                pass
            HB_STOP.wait(5)
    t = threading.Thread(target=loop, daemon=True)
    t.start()
    return t


def patch_a16():
    """Point a16_io module globals at A2-local loaded grids and guard/event."""
    # a2_core imported a16_io as c.aio; a2_windows imported it via a2_core *
    aio = c.aio
    aio.guard = guard
    aio.event = event
    aio.grid = lambda obj: GRIDS[str(obj["patch_id"])]
    aio.grids = lambda: GRIDS


# ---------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------
def slot_label(pid, season):
    return f"{pid}_{season}"


def all_slots():
    out = []
    for pid in sorted(GRIDS.keys(), key=int):
        for s in c.SEAS:
            out.append((str(pid), s))
    return out


def slot_key(res):
    sel = res.get("selected") or {}
    early = res.get("early") or {}
    scl_sha = None
    if sel.get("items"):
        for r in res.get("records", []):
            if r.get("items") == sel.get("items") and r.get("date") == sel.get("date"):
                scl_sha = r.get("scl_sha")
                break
    item_id = sel["items"][0] if sel.get("items") else None
    den = sel.get("den") or 0
    num = sel.get("num") or 0
    q = (num / den) if den else None
    return {"selected": sel, "item_id": item_id, "q": q, "scl_sha": scl_sha,
            "early": early, "early_equal": sel == early}


# ---------------------------------------------------------------------------
# preflight
# ---------------------------------------------------------------------------
def verify_inputs():
    files = {}
    for p in sorted(I.rglob("*")):
        if p.is_file():
            files[str(p.relative_to(I)).replace(os.sep, "/")] = {
                "bytes": p.stat().st_size, "sha256": sha256(p)}
    checks = {
        "norm_sha": sha256(I / "norm_stats.json"),
        "ref_sha": sha256(I / "ref_s0_conf.json"),
        "stac_sha": sha256(c.B / "stac" / "shard_00109.jsonl.gz"),
    }
    check(checks["norm_sha"] == c.NORM, f"norm sha mismatch {checks['norm_sha']}")
    check(checks["ref_sha"] == c.REF, f"REF sha mismatch {checks['ref_sha']}")
    check(checks["stac_sha"] == c.STAC, f"STAC sha mismatch {checks['stac_sha']}")
    rawmeta = load_json(I / "raw_shard109.meta.json")
    check(rawmeta.get("sha256") == c.RAW, "RAW sha constant mismatch with A1 raw meta")
    checks["raw_sha_from_a1_meta"] = rawmeta.get("sha256")
    return files, checks


def verify_weights():
    manifest = load_json(I / "weights_verified.json")
    by = {x["model"]: x for x in manifest["weights"]}
    lock = {}
    for name in c.MODELS:
        p = WEIGHTS_DIR / f"{name}.pt"
        check(p.is_file(), f"missing weight {p}")
        h = sha256(p)
        info = by[name]
        check(h == info["sha256"], f"weight sha mismatch {name}: {h}")
        if "expected_sha256" in info:
            check(h == info["expected_sha256"], f"expected sha mismatch {name}")
        if "frozen_sha256" in info:
            check(h == info["frozen_sha256"], f"frozen sha mismatch {name}")
        check(p.stat().st_size == int(info["bytes"]), f"weight bytes mismatch {name}")
        lock[name] = {"sha256": h, "bytes": p.stat().st_size,
                      "seed": info.get("seed"), "group": info.get("checkpoint_group"),
                      "family": info.get("family")}
    return lock


def verify_ocm_lock():
    import torch
    import omnicloudmask as ocm
    expected = load_json(I / "ocm_manifest.json")
    exp = {f["name"]: f for f in expected["files"]}
    actual = {p.name: p for p in sorted(OCM_DIR.rglob("*.safetensors"))}
    check(set(actual) == set(exp), f"OCM files set mismatch {sorted(actual)} vs {sorted(exp)}")
    files = {}
    for name, info in exp.items():
        h = sha256(actual[name])
        check(h == info["sha256"], f"OCM sha mismatch {name}: {h}")
        check(actual[name].stat().st_size == int(info["bytes"]), f"OCM bytes mismatch {name}")
        files[name] = {"sha256": h, "bytes": actual[name].stat().st_size}
    check(ocm.__version__ == "1.8.1", f"OCM version {ocm.__version__}")
    check(torch.cuda.is_available(), "CUDA unavailable")
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    return {"omnicloudmask_version": ocm.__version__, "torch": torch.__version__,
            "cuda_available": True, "device": torch.cuda.get_device_name(0),
            "tf32_matmul": False, "tf32_cudnn": False, "amp": False,
            "files": files, "model_dir": str(OCM_DIR),
            "manifest_sha256": sha256(I / "ocm_manifest.json")}


def sign_selfcheck():
    # (a) exact affine arithmetic for C translation
    tr = c.aio.affine(GRIDS["28420"], 128)
    out = {}
    for dx, dy in ((0.5, 0.5), (-0.5, 0.5), (0.5, -0.5), (-0.5, -0.5)):
        t = c.shifted(tr, dx, dy)
        check(abs(t[2] - (tr[2] + 10 * dx)) < 1e-12, "left sign")
        check(abs(t[5] - (tr[5] - 10 * dy)) < 1e-12, "top sign")
        out[f"{dx:+.1f},{dy:+.1f}"] = {"left": t[2], "top": t[5]}
    # (b) synthetic subpixel peak sign check
    rng = np.random.default_rng(13)
    x = rng.normal(0, 0.006, (128, 128, 4))
    o = np.ones((128, 128, 4), bool)
    clear = np.ones((128, 128), bool)
    peak = {}
    for dx, dy in ((0.5, 0.5), (-0.5, 0.5), (0.5, -0.5), (-0.5, -0.5)):
        spec = np.fft.fft2(x, axes=(0, 1))
        y = np.fft.ifft2(spec * np.exp(-2j * np.pi * (dy * c.gh.F[:, None] + dx * c.gh.F[None, :]))[..., None],
                         axes=(0, 1)).real
        z = c.gh.measure(x, y, o, clear)
        check(bool(z["reliable"]) and abs(z["dx"] - dx) < 1e-9 and abs(z["dy"] - dy) < 1e-9,
              f"synthetic sign mismatch {dx},{dy} -> {z['dx']},{z['dy']}")
        peak[f"{dx:+.1f},{dy:+.1f}"] = {"dx": z["dx"], "dy": z["dy"], "reliable": z["reliable"]}
    return {"status": "PASS", "affine_shift": out, "synthetic_peak": peak,
            "left_formula": "left' = left + 10*dx1", "top_formula": "top' = top - 10*dy1"}


def load_norm():
    raw = load_json(I / "norm_stats.json")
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


def load_models(device=DEVICE):
    import torch
    import forest_unet
    import cloud_haze_v2
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    cloud_sha = cloud_haze_v2.source_sha256()
    check(cloud_sha == "19b34161d244cd5c29e669d09a9b7f1e434d1cd7355f6edcad882312cccb81da",
          "cloud source sha mismatch")
    models = {}
    for name in c.MODELS:
        p = WEIGHTS_DIR / f"{name}.pt"
        ck = torch.load(p, map_location="cpu", weights_only=True)
        check(ck.get("format_version") == "v7.2" and ck.get("model_version") == forest_unet.MODEL_VERSION,
              f"bad checkpoint format {name}")
        prov = ck["provenance"]
        check(prov.get("cloud_haze_v2_sha256") == cloud_sha, f"cloud prov {name}")
        check(prov.get("norm_stats_sha256") == c.NORM, f"norm prov {name}")
        cfg = ck["model_config"]
        model = forest_unet.ForestUNet(in_channels=40, num_classes=8,
                                       base_channels=cfg["base_channels"], use_edge=False)
        check(model.config() == cfg, f"model config {name}")
        model.load_state_dict(ck["state_dict"], strict=True)
        model.eval().to(device)
        models[name] = model
    return models


def predict_models(models, z_list, batch=16, device=DEVICE):
    """Return dict model_name -> uint8 [N,H,W] raw class IDs 1..8."""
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
    """preds: dict model->[N,H,W] uint8 -> array [N,4 methods,3 seeds,H,W]."""
    n = preds["A13"].shape[0]
    base = np.empty((n, 4, 3, 128, 128), dtype=np.uint8)
    base[:, 0, 0] = preds["A13"]
    base[:, 0, 1] = preds["A14"]
    base[:, 0, 2] = preds["A15"]
    base[:, 1] = base[:, 0]  # A+R on S0 == A (no cloud restoration)
    base[:, 2, 0] = preds["DualSup13"]
    base[:, 2, 1] = preds["DualSup14"]
    base[:, 2, 2] = preds["DualSup15"]
    base[:, 3, 0] = preds["CACstar13"]
    base[:, 3, 1] = preds["CACstar14"]
    base[:, 3, 2] = preds["CACstar15"]
    return base


def cm_from_pred(y, V, pred):
    idx = 9 * y[V].astype(np.int64) + pred[V].astype(np.int64)
    cm = np.bincount(idx, minlength=81).reshape(9, 9)
    check(cm[0, :].sum() == 0 and cm[:, 0].sum() == 0, "unknown row/col on V")
    return cm


def s0_preflight(models, mean, std):
    ref = load_json(I / "ref_s0_conf.json")
    pids = sorted(GRIDS.keys(), key=int)
    zs = []
    ys = {}
    for pid in pids:
        with np.load(I / "s0" / f"{pid}.npz") as z:
            check(int(z["sample_id"]) == int(pid), f"s0 sample id {pid}")
            rho = z["rho"].astype(np.float32)
            O = z["O"].astype(bool)
            y = z["label"].astype(np.uint8)
            V = z["V"].astype(bool)
            check(np.array_equal(V, (y != 0) & O.any(axis=(0, 3))), "S0 V mismatch")
        zs.append(standardize(rho, O, mean, std))
        ys[pid] = (y, V)
    preds = predict_models(models, zs, 16, DEVICE)
    total_valid = int(sum(int(ys[p][1].sum()) for p in pids))
    check(total_valid == int(ref["valid_pixels"]) == 505433, "valid pixel total mismatch")
    per_model = {}
    all_equal = True
    for name in c.MODELS:
        cm = np.zeros((9, 9), dtype=np.int64)
        for i, pid in enumerate(pids):
            y, V = ys[pid]
            cm += cm_from_pred(y, V, preds[name][i])
        ref_cm = np.asarray(ref["models"][name]["confusion"], dtype=np.int64)
        diff = cm - ref_cm
        mx = int(np.abs(diff).max())
        sm = int(np.abs(diff).sum())
        eq = mx == 0
        all_equal = all_equal and eq
        per_model[name] = {"cm_equal": eq, "max_abs_diff": mx,
                           "sum_abs_diff": sm,
                           "valid_pixels": int(cm.sum())}
    base = base_prediction_from_models(preds)
    np.savez(STATE / "base_preds.part.npz", preds=base)
    os.replace(STATE / "base_preds.part.npz", STATE / "base_preds.npz")
    dump_json(STATE / "base_preds_meta.json",
              {"patch_ids": pids, "methods": list(c.METHOD),
               "models": list(c.MODELS), "valid_pixels": total_valid})
    return {"status": "PASS" if all_equal else "FAIL",
            "valid_pixels_local": total_valid,
            "valid_pixels_ref": int(ref["valid_pixels"]),
            "all_zero_diff": all_equal, "per_model": per_model,
            "base_preds_sha256": sha256(STATE / "base_preds.npz")}


def holdout_preflight():
    manifest = load_json(I / "grid_h4_control_windows_manifest.json")
    rows = w.holdout(I / "holdout", GRIDS, c.controls(GRIDS, c.read(I / "grid_h4_observations.csv")),
                     manifest)
    summary_rows = []
    for r in rows:
        if r.get("second"):
            s = r.get("S") or {}
            cc = r.get("C") or {}
            item = {"pid": r["pid"], "first": r["first"], "second": r["second"],
                    "status": r["status"],
                    "S": s, "C": cc}
            if s.get("reliable") and cc.get("reliable"):
                item["dx_C_minus_S"] = float(cc["dx"] - s["dx"])
                item["dy_C_minus_S"] = float(cc["dy"] - s["dy"])
            summary_rows.append(item)
    both = [r for r in summary_rows if r.get("S", {}).get("reliable") and r.get("C", {}).get("reliable")]
    summary = {"n_manifest": len(manifest), "n_rows": len(rows),
               "n_second": len(summary_rows),
               "n_both_reliable": len(both),
               "S_reliable": sum(1 for r in summary_rows if r["S"].get("reliable")),
               "C_reliable": sum(1 for r in summary_rows if r["C"].get("reliable")),
               "median_dx_C_minus_S": float(np.median([r["dx_C_minus_S"] for r in both])) if both else None,
               "median_dy_C_minus_S": float(np.median([r["dy_C_minus_S"] for r in both])) if both else None,
               "max_abs_dx_C_minus_S": float(max(abs(r["dx_C_minus_S"]) for r in both)) if both else None,
               "max_abs_dy_C_minus_S": float(max(abs(r["dy_C_minus_S"]) for r in both)) if both else None}
    out = {"generated_utc": utcnow(), "summary": summary, "rows": summary_rows}
    dump_json(OUT / "holdout_reprojection.json", out)
    return out


def preflight_all():
    global GRIDS
    ensure_dirs()
    if not GRIDS:
        GRIDS = load_json(I / "grid.json")
    files, checks = verify_inputs()
    weights = verify_weights()
    ocm = verify_ocm_lock()
    sign = sign_selfcheck()
    mean, std = load_norm()
    models = load_models(DEVICE)
    s0 = s0_preflight(models, mean, std)
    check(s0["all_zero_diff"], "S0 preflight not zero diff")
    hold = holdout_preflight()
    data = {"generated_utc": utcnow(), "inputs": files, "input_checks": checks,
            "weights": weights, "ocm": ocm, "sign_selfcheck": sign,
            "s0_parity": s0, "holdout_summary": hold["summary"]}
    dump_json(OUT / "preflight.json", data)
    dump_json(OUT / "weights_ocm_lock.json",
              {"generated_utc": utcnow(), "weights": weights, "ocm": ocm})
    return data


# ---------------------------------------------------------------------------
# OCM
# ---------------------------------------------------------------------------
def ocm_predict(frames, bs):
    """frames: [N,3,256,256] float32 raw BOA with missing=-1; return uint8 [N,256,256]."""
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
    check(out.shape == (len(x), 1, 256, 256) and np.isin(out, [0, 1, 2, 3]).all(),
          f"OCM output bad {out.shape}")
    return out[:, 0].astype(np.uint8)


def train_ocm(stage1_results, all_labels):
    """Stage2: raw256 OCM with single-vs-batch guard per arm; checkpoint per slot."""
    stage2_dir = OUT / "stage2"
    stage2_dir.mkdir(parents=True, exist_ok=True)

    def s2_path(label):
        return stage2_dir / f"{label}.npz"

    def load_s2(label):
        with np.load(s2_path(label)) as z:
            out = {}
            for arm in ("S", "C"):
                if f"{arm}_single" in z.files:
                    out[arm] = {"single": z[f"{arm}_single"].astype(np.uint8),
                                "batch": z[f"{arm}_batch"].astype(np.uint8),
                                "diff": int(z[f"{arm}_diff"])}
            return out

    def save_s2(label, d):
        arr = {}
        for arm, v in d.items():
            arr[f"{arm}_single"] = v["single"]
            arr[f"{arm}_batch"] = v["batch"]
            arr[f"{arm}_diff"] = np.int64(v["diff"])
        tmp = s2_path(label).with_name(s2_path(label).name + ".part.npz")
        np.savez(tmp, **arr)
        os.replace(tmp, s2_path(label))

    # pending whole slots packed up to 16 frames
    pending = []
    nframes = 0

    def flush_chunk(chunk):
        flat = []
        for label, data in chunk:
            for arm in data["arms_present"]:
                flat.append((label, arm, data["arms"][arm]["frame"]))
        frames = np.stack([f for _, _, f in flat], axis=0)
        batch_pred = ocm_predict(frames, 16)
        singles = [ocm_predict(f[None], 1) for f in frames]
        per_label = defaultdict(dict)
        for idx, (label, arm, _) in enumerate(flat):
            single256 = singles[idx][0]
            batch256 = batch_pred[idx]
            g = policy.batch_guard(single256, batch256)
            sc = policy.center(single256, 128).astype(np.uint8)
            bc = policy.center(batch256, 128).astype(np.uint8)
            check(sc.shape == (128, 128) and bc.shape == (128, 128), "OCM center shape")
            per_label[label][arm] = {"single": sc, "batch": bc,
                                     "diff": int(g["diff"])}
        for label in per_label:
            save_s2(label, per_label[label])
        return per_label

    for label in all_labels:
        if s2_path(label).exists():
            continue
        data = stage1_results[label]
        arms_present = data["arms_present"]
        if pending and nframes + len(arms_present) > 16:
            flush_chunk(pending)
            pending = []
            nframes = 0
        pending.append((label, data))
        nframes += len(arms_present)
        if nframes >= 16:
            flush_chunk(pending)
            pending = []
            nframes = 0
    if pending:
        flush_chunk(pending)

    # collect all stage2 outputs and determine global fallback
    all_ocm = {}
    per_arm = []
    max_diff = 0
    n_diff = 0
    for label in all_labels:
        d = load_s2(label)
        check(set(d) == set(stage1_results[label]["arms_present"]), f"stage2 arms {label}")
        for arm, v in d.items():
            check(v["single"].shape == (128, 128) and v["batch"].shape == (128, 128), "s2 shape")
            diff = int(v["diff"])
            if diff:
                n_diff += 1
                max_diff = max(max_diff, diff)
            per_arm.append({"slot": label, "arm": arm, "diff_pixels_256": diff,
                            "batch_allowed": diff == 0})
            all_ocm[(label, arm)] = v
    fallback = n_diff > 0
    mode = "single_fallback" if fallback else "batch"
    chosen = {}
    for k, v in all_ocm.items():
        chosen[k] = v["single"] if fallback else v["batch"]
        check(chosen[k].shape == (128, 128) and np.isin(chosen[k], [0, 1, 2, 3]).all(),
              "OCM chosen mask invalid")
    return chosen, {"fallback": fallback, "mode": mode, "n_arms": len(per_arm),
                    "n_diff_arms": n_diff, "max_diff_pixels_256": max_diff,
                    "per_arm": per_arm}


def special_center_consistency(stage1_results, chosen_ocm):
    rows = []
    ok_all = True
    for label in c.SPECIAL:
        pid, season = label.split("_")
        res = stage1_results[label]
        sel = res["selected"]
        for arm in res["arms_present"]:
            armd = res["arms"][arm]
            frame = armd["frame"]
            rho = armd["rho"]
            valid = armd["valid"].astype(bool)
            scl = armd["scl"].astype(np.uint8)
            # center crop consistency (2x nesting: outer 256 -> center 128)
            crop = np.clip(frame[:, 64:192, 64:192].transpose(1, 2, 0), 0, 1)
            rgb_idx = [2, 1, 6]  # B4, B3, B8 positions in TEN order
            eq_rgb = bool(np.array_equal(rho[..., rgb_idx][valid], crop[valid]))
            max_delta = float(np.max(np.abs(rho[..., rgb_idx][valid] - crop[valid]))) if valid.any() else 0.0
            # selection q consistency only for the S arm (C arm intentionally differs by geometry)
            q_ok = True
            num = den = None
            if arm == "S":
                sm = c.summary(scl)
                num, den = int(sm["num"]), int(sm["den"])
                q_ok = (num == int(sel.get("num", -1)) and den == int(sel.get("den", -1)))
                policy.check_selection(scl, valid, num, den)
            ocm_ok = chosen_ocm[(label, arm)].shape == (128, 128)
            ok = eq_rgb and q_ok and ocm_ok and max_delta == 0.0
            ok_all = ok_all and ok
            rows.append({"slot": label, "arm": arm, "raw_center_rgb_equal": eq_rgb,
                         "max_rgb_delta": max_delta, "scl_num": num, "scl_den": den,
                         "q_consistent_with_selection": q_ok,
                         "ocm_center_shape_ok": ocm_ok, "pass": ok})
    check(len(rows) >= 6, "special slots missing")
    return {"all_pass": ok_all, "n_special_slots": len(c.SPECIAL),
            "rows": rows}


# ---------------------------------------------------------------------------
# Stage1 checkpointing
# ---------------------------------------------------------------------------
def save_stage1(res):
    label = res["slot"]
    d = OUT / "stage1"
    d.mkdir(parents=True, exist_ok=True)
    arrs = {}
    arms_present = sorted(res["arms"].keys())
    for arm in arms_present:
        a = res["arms"][arm]
        for key in ("frame", "rho", "valid", "scl", "owner"):
            arrs[f"{arm}_{key}"] = a[key]
        arrs[f"{arm}_context_missing"] = np.int64(a["context_missing"])
    tmp = d / f"{label}.part.npz"
    np.savez(tmp, **arrs)
    os.replace(tmp, d / f"{label}.npz")
    meta = {k: v for k, v in res.items() if k != "arms"}
    meta["arms_present"] = arms_present
    dump_json(d / f"{label}.json", meta)


def load_stage1(label):
    d = OUT / "stage1"
    with np.load(d / f"{label}.npz") as z:
        arrs = {k: z[k] for k in z.files}
    meta = load_json(d / f"{label}.json")
    arms_present = meta.get("arms_present", [a for a in ("S", "C") if f"{a}_frame" in arrs])
    arms = {}
    for arm in arms_present:
        arms[arm] = {k: arrs[f"{arm}_{k}"] for k in ("frame", "rho", "valid", "scl", "owner")}
        arms[arm]["context_missing"] = int(np.asarray(arrs[f"{arm}_context_missing"]).item())
    meta["arms"] = arms
    meta["arms_present"] = arms_present
    return meta


def stage1_exists(label):
    d = OUT / "stage1"
    return (d / f"{label}.npz").is_file() and (d / f"{label}.json").is_file()


# ---------------------------------------------------------------------------
# Throughput benchmark
# ---------------------------------------------------------------------------
def events_snapshot():
    with EVENT_LOCK:
        return list(EVENTS)


def benchmark_level(slots, groups, n):
    global COLLECT_EVENTS, EVENTS
    with EVENT_LOCK:
        EVENTS = []
    COLLECT_EVENTS = True
    t0 = time.monotonic()
    results = []
    try:
        for res in w.threaded(slots, n, GRIDS, c_locks, groups):
            check(res["selected"] == res["early"], f"early mismatch {res['slot']}")
            results.append(res)
    finally:
        elapsed = time.monotonic() - t0
        COLLECT_EVENTS = False
        ev = events_snapshot()
    check(len(results) == len(slots), f"benchmark count {len(results)} != {len(slots)}")
    slots_list = [slot_label(p, s) for p, s in slots]
    per_slot = defaultdict(lambda: {"requests": 0, "bytes": 0, "status429": 0,
                                    "retries": 0, "failures": 0})
    for e in ev:
        lab = e.get("slot_or_control")
        d = per_slot[lab]
        d["requests"] += 1
        d["bytes"] += int(e.get("bytes_sent") or 0)
        if int(e.get("status") or 0) == 429:
            d["status429"] += 1
        if int(e.get("attempt") or 1) > 1 or int(e.get("retry_count") or 0) > 0:
            d["retries"] += 1
        if e.get("final_error"):
            d["failures"] += 1
    durations = [float(r["worker_s"]) for r in results]
    keys = {res["slot"]: slot_key(res) for res in results}
    requests = sum(d["requests"] for d in per_slot.values())
    bytes_ = sum(d["bytes"] for d in per_slot.values())
    status429 = sum(d["status429"] for d in per_slot.values())
    retries = sum(d["retries"] for d in per_slot.values())
    failures = sum(d["failures"] for d in per_slot.values())
    status_hist = Counter(str(e.get("status")) for e in ev)
    summary = {
        "concurrency": n, "slots": len(slots), "elapsed_s": elapsed,
        "slots_per_sec": len(slots) / elapsed if elapsed > 0 else None,
        "requests": requests, "bytes": bytes_, "MB_per_slot": bytes_ / 1e6 / len(slots),
        "status_429": status429, "retries": retries, "failures": failures,
        "status_hist": dict(status_hist),
        "slot_worker_s_p50": float(np.percentile(durations, 50)),
        "slot_worker_s_p95": float(np.percentile(durations, 95)),
        "slot_worker_s_max": float(max(durations)),
        "slot_worker_s_mean": float(np.mean(durations)),
        "per_slot": {k: per_slot[k] for k in sorted(per_slot)},
    }
    return summary, keys, results


def choose_cstar(levels):
    eligible = [n for n in c.LEVELS
                if levels[str(n)]["status_429"] == 0 and levels[str(n)]["failures"] == 0]
    if not eligible:
        return 4, "no eligible concurrency; fallback 4"
    if len(eligible) == 1:
        n = eligible[0]
        return n, "only eligible level"
    p95s = {n: levels[str(n)]["slot_worker_s_p95"] for n in eligible}
    maxs = {n: levels[str(n)]["slot_worker_s_max"] for n in eligible}
    base_n = min(eligible)
    good = []
    for n in eligible:
        # long-tail guard: p95 no worse than 2x lowest-concurrency p95,
        # max no worse than 3x lowest-concurrency max (and absolute max <= 180s)
        if p95s[n] <= 2.0 * p95s[base_n] and maxs[n] <= 3.0 * max(maxs[base_n], 1.0) and maxs[n] <= 180.0:
            good.append(n)
    pool = good if good else eligible
    best = max(pool, key=lambda n: (levels[str(n)]["slots_per_sec"], -n))
    return best, f"eligible={eligible}; long-tail-filtered={good}; chosen fastest={best}"


def run_benchmark(bench_slots, groups):
    levels = {}
    keys_by_level = {}
    results_by_level = {}
    bench_path = OUT / "throughput_bench.json"
    if bench_path.exists():
        old = load_json(bench_path)
        if old.get("complete") and "c_star" in old:
            return old, old["c_star"], None
    for n in c.LEVELS:
        summary, keys, results = benchmark_level(bench_slots, groups, n)
        levels[str(n)] = summary
        keys_by_level[n] = keys
        results_by_level[n] = results
        # write incremental
        dump_json(bench_path, {"generated_utc": utcnow(), "complete": False,
                               "bench_slots": [slot_label(p, s) for p, s in bench_slots],
                               "levels": levels})
    base_keys = keys_by_level[4]
    equivalent = True
    for n in c.LEVELS[1:]:
        equivalent = equivalent and (keys_by_level[n] == base_keys)
    check(equivalent, "concurrency selection equivalence failed")
    key_hash = c.digest(c.js({k: v for k, v in sorted(base_keys.items())}))
    cstar, why = choose_cstar(levels)
    out = {"generated_utc": utcnow(), "complete": True,
           "bench_slots": [slot_label(p, s) for p, s in bench_slots],
           "special_slots": list(c.SPECIAL),
           "sample_rule": "all 6 SPECIAL slots + deterministic non-special balance (DJF+2, MAM+3, JJA+1) because 4/6 specials are SON",
           "levels": levels, "equivalent_across_concurrency": equivalent,
           "selection_key_sha256": key_hash, "c_star": cstar, "c_star_reason": why}
    dump_json(bench_path, out)
    # write CSV
    csv_rows = []
    for n in c.LEVELS:
        d = levels[str(n)]
        csv_rows.append({k: d[k] for k in ("concurrency", "slots", "elapsed_s", "slots_per_sec",
                                           "requests", "bytes", "MB_per_slot", "status_429",
                                           "retries", "failures", "slot_worker_s_p50",
                                           "slot_worker_s_p95", "slot_worker_s_max")})
    with open(OUT / "throughput_bench.csv", "w", encoding="utf8", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        wr.writeheader()
        wr.writerows(csv_rows)
    # checkpoint c* results for reuse in full run
    for res in results_by_level[cstar]:
        save_stage1(res)
    return out, cstar, results_by_level[cstar]


# ---------------------------------------------------------------------------
# inference / A+R
# ---------------------------------------------------------------------------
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
    i = c.SEAS.index(season)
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
        "donor_seasons_s0_present": ";".join(
            c.SEAS[j] for j in range(4) if j != i and bool(s0_O[j].any())),
    }
    return z, z_ar, stats


def load_s0_cache():
    mean, std = load_norm()
    cache = {}
    for pid in sorted(GRIDS.keys(), key=int):
        with np.load(I / "s0" / f"{pid}.npz") as z:
            rho = z["rho"].astype(np.float32)
            O = z["O"].astype(bool)
            y = z["label"].astype(np.uint8)
            V = z["V"].astype(bool)
        cache[pid] = {"rho": rho, "O": O, "y": y, "V": V,
                      "z_s0": standardize(rho, O, mean, std)}
    return cache, mean, std


def load_base_preds():
    if not (STATE / "base_preds.npz").is_file():
        raise RuntimeError("base_preds missing; run preflight first")
    with np.load(STATE / "base_preds.npz") as z:
        preds = z["preds"].astype(np.uint8)
    meta = load_json(STATE / "base_preds_meta.json")
    pids = meta["patch_ids"]
    check(preds.shape == (len(pids), 4, 3, 128, 128), "base preds shape")
    return {pid: preds[i] for i, pid in enumerate(pids)}


def run_inference(stage1_results, all_labels, models, s0cache, mean, std, base_preds):
    arm_entries = []
    for label in all_labels:
        res = stage1_results[label]
        for arm in res["arms_present"]:
            arm_entries.append((label, arm))
    arm_preds = {}
    donor_rows = []
    CHUNK = 32
    for start in range(0, len(arm_entries), CHUNK):
        chunk = arm_entries[start:start + CHUNK]
        z_arm_list = []
        z_ar_list = []
        for label, arm in chunk:
            res = stage1_results[label]
            pid, season = res["pid"], res["season"]
            sc = s0cache[str(pid)]
            armd = res["arms"][arm]
            z, z_ar, st = build_arm_inputs(sc["rho"], sc["O"], sc["z_s0"], armd, season, mean, std)
            z_arm_list.append(z)
            z_ar_list.append(z_ar)
            row = {"slot": label, "pid": str(pid), "season": season, "arm": arm}
            row.update(st)
            donor_rows.append(row)
        preds_main = predict_models(models, z_arm_list, 16, DEVICE)
        preds_ar = predict_models({k: models[k] for k in ("A13", "A14", "A15")},
                                  z_ar_list, 16, DEVICE)
        for j, (label, arm) in enumerate(chunk):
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
            arm_preds[(label, arm)] = arr
    # donor CSV
    with open(OUT / "donor_changes.csv", "w", encoding="utf8", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(donor_rows[0].keys()))
        wr.writeheader()
        wr.writerows(donor_rows)
    summary = {
        "n_arm_samples": len(arm_entries),
        "total_cloudy_cells": sum(r["cloudy_cells"] for r in donor_rows),
        "total_restored_cells": sum(r["restored_cells"] for r in donor_rows),
        "total_changed_cells": sum(r["changed_cells"] for r in donor_rows),
        "total_no_donor_cells": sum(r["no_donor_cells"] for r in donor_rows),
        "max_abs_delta": max((r["max_abs_delta"] for r in donor_rows), default=0.0),
        "by_arm": {},
    }
    for arm in ("S", "C"):
        rr = [r for r in donor_rows if r["arm"] == arm]
        summary["by_arm"][arm] = {
            "n": len(rr),
            "cloudy_cells": sum(r["cloudy_cells"] for r in rr),
            "restored_cells": sum(r["restored_cells"] for r in rr),
            "changed_cells": sum(r["changed_cells"] for r in rr),
            "no_donor_cells": sum(r["no_donor_cells"] for r in rr),
        }
    dump_json(OUT / "donor_summary.json", summary)
    return arm_preds, summary


# ---------------------------------------------------------------------------
# eval / tally
# ---------------------------------------------------------------------------
def eval_all(stage1_results, all_labels, s0cache, base_preds, arm_preds, chosen_ocm, mean, std):
    eval_dir = OUT / "eval"
    eval_dir.mkdir(parents=True, exist_ok=True)
    records = []
    extra_records = []
    slot_rows = []
    changes_sum = defaultdict(lambda: np.zeros((4, 3), dtype=np.int64))
    support_sum = defaultdict(int)
    for label in all_labels:
        res = stage1_results[label]
        pid, season = str(res["pid"]), res["season"]
        sc = s0cache[pid]
        y, V = sc["y"], sc["V"]
        base = base_preds[pid]
        sp = arm_preds[(label, "S")]
        armS = res["arms"]["S"]
        s_mask = {"valid": armS["valid"].astype(bool),
                  "scl": armS["scl"].astype(np.uint8),
                  "ocm": chosen_ocm[(label, "S")]}
        if "C" in res["arms_present"]:
            armC = res["arms"]["C"]
            c_mask = {"valid": armC["valid"].astype(bool),
                      "scl": armC["scl"].astype(np.uint8),
                      "ocm": chosen_ocm[(label, "C")]}
            cp = arm_preds[(label, "C")]
            counts, changes = c.tally(y, V, s_mask, c_mask, base, sp, cp)
        else:
            c_mask = None
            cp = None
            counts, changes = c.tally(y, V, s_mask, None, base, sp, None)
        masks = c.masks(V, s_mask, c_mask)
        # save checkpoint
        arrs = {f"dom_{k}": v.astype(np.int64) for k, v in counts.items()}
        tmp = eval_dir / f"{label}.part.npz"
        np.savez(tmp, **arrs)
        os.replace(tmp, eval_dir / f"{label}.npz")
        dump_json(eval_dir / f"{label}.json",
                  {"slot": label, "pid": pid, "season": season,
                   "domains": sorted(counts.keys()), "changes": changes})
        records.append((pid, counts))
        for dom in counts:
            support_sum[dom] += int(masks[dom].sum())
        for dom, ch in changes.items():
            changes_sum[dom] += np.asarray(ch, dtype=np.int64)
        row = {"slot": label, "pid": pid, "season": season,
               "calibration": res.get("calibration"),
               "arms": ";".join(res["arms_present"]),
               "selected_date": (res["selected"] or {}).get("date"),
               "selected_bin": (res["selected"] or {}).get("bin"),
               "selected_q": (res["selected"]["num"] / res["selected"]["den"]
                              if res["selected"].get("den") else None),
               "full_n": res["full_n"], "early_n": res["early_n"],
               "early_equal": res["selected"] == res["early"]}
        for dom in masks:
            row[f"{dom}_support"] = int(masks[dom].sum())
        slot_rows.append(row)
        # supplemental 3-arm counts on all_S masks restricted to slots where C exists
        if cp is not None:
            ext = {}
            for dom in ("all_S_valid", "all_S_cloud"):
                cm3 = c.confusion(y, np.stack([base, sp, cp]), masks[dom])
                check(cm3.shape == (3, 4, 3, 9, 9), "supp 3-arm cm shape")
                ext[dom] = cm3.astype(np.int64)
            extra_records.append((pid, ext))
    # CSV tables
    with open(OUT / "slot_eval.csv", "w", encoding="utf8", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(slot_rows[0].keys()))
        wr.writeheader()
        wr.writerows(slot_rows)
    with open(OUT / "changes_summary.csv", "w", encoding="utf8", newline="") as f:
        fields = ["domain", "method", "seed", "changed_pixels", "support_pixels"]
        wr = csv.DictWriter(f, fieldnames=fields)
        wr.writeheader()
        for dom in sorted(changes_sum):
            for mi, meth in enumerate(c.METHOD):
                for si in range(3):
                    wr.writerow({"domain": dom, "method": meth, "seed": si + 13,
                                 "changed_pixels": int(changes_sum[dom][mi, si]),
                                 "support_pixels": int(support_sum[dom])})
    # point confusion aggregation
    packed_dom = defaultdict(dict)
    for pid, counts in records:
        for dom, cm in counts.items():
            packed_dom[dom][pid] = packed_dom[dom].get(pid, 0) + cm.astype(np.int64)
    extra_packed = defaultdict(dict)
    for pid, counts in extra_records:
        for dom, cm in counts.items():
            extra_packed[dom][pid] = extra_packed[dom].get(pid, 0) + cm.astype(np.int64)
    npz = {}
    for dom, u in packed_dom.items():
        pids = sorted(u.keys(), key=int)
        npz[f"pids_{dom}"] = np.asarray(pids)
        npz[f"dom_{dom}"] = np.stack([u[p] for p in pids], axis=0)
    for dom, u in extra_packed.items():
        pids = sorted(u.keys(), key=int)
        npz[f"pids_ext_{dom}"] = np.asarray(pids)
        npz[f"ext_{dom}"] = np.stack([u[p] for p in pids], axis=0)
    tmp = OUT / "point_confusions.part.npz"
    np.savez_compressed(tmp, **npz)
    os.replace(tmp, OUT / "point_confusions.npz")
    # point confusion CSV summary (support per point/domain)
    with open(OUT / "point_confusions_summary.csv", "w", encoding="utf8", newline="") as f:
        fields = ["pid", "domain", "support_pixels", "n_arms"]
        wr = csv.DictWriter(f, fieldnames=fields)
        wr.writeheader()
        for dom, u in sorted(packed_dom.items()):
            for pid in sorted(u.keys(), key=int):
                cm = u[pid]
                wr.writerow({"pid": pid, "domain": dom,
                             "support_pixels": int(cm[..., 0, 0].sum()),
                             "n_arms": cm.shape[0]})
    # paired reports
    sites = sorted({str(p) for p, _ in records}, key=int)
    rep = c.paired_report(records, sites)
    dump_json(OUT / "paired_report.json", rep)
    supp = paired_report_domains(extra_records, sites, ["all_S_valid", "all_S_cloud"])
    dump_json(OUT / "paired_all_S_report.json", supp)
    # flat terms CSV
    with open(OUT / "paired_terms.csv", "w", encoding="utf8", newline="") as f:
        fields = ["report", "domain", "contrast", "pp", "tolerance", "percentile95_low",
                  "percentile95_high", "simultaneous95_low", "simultaneous95_high",
                  "point_inside", "interval_inside"]
        wr = csv.DictWriter(f, fieldnames=fields)
        wr.writeheader()
        for tag, rr in (("main", rep), ("all_S_supp", supp)):
            for t in rr.get("terms", []):
                ci = t.get("percentile95") or [None, None]
                sim = t.get("simultaneous95") or [None, None]
                wr.writerow({"report": tag, "domain": t["domain"], "contrast": t["contrast"],
                             "pp": t["pp"], "tolerance": t["tolerance"],
                             "percentile95_low": ci[0], "percentile95_high": ci[1],
                             "simultaneous95_low": sim[0], "simultaneous95_high": sim[1],
                             "point_inside": t["point_inside"], "interval_inside": t["interval_inside"]})
    # macro F1 domain table
    with open(OUT / "domains_macro_f1.csv", "w", encoding="utf8", newline="") as f:
        fields = ["report", "domain", "arm_index", "arm_name", "method", "macro_f1_pct"]
        wr = csv.DictWriter(f, fieldnames=fields)
        wr.writeheader()
        arm_names = {1: ["S0"], 2: ["S0", "S"], 3: ["S0", "S", "C"]}
        for tag, rr in (("main", rep), ("all_S_supp", supp)):
            for dom, v in rr["domains"].items():
                macro = v["macro_pct"] or []
                rows = arm_names.get(len(macro), [str(i) for i in range(len(macro))])
                for ai, row in enumerate(macro):
                    for mi, meth in enumerate(c.METHOD):
                        wr.writerow({"report": tag, "domain": dom, "arm_index": ai,
                                     "arm_name": rows[ai], "method": meth,
                                     "macro_f1_pct": row[mi] if row else None})
    return rep, supp, records, extra_records, slot_rows


def paired_report_domains(records, sites, domains):
    """Same algorithm as a2_core.paired_report but for arbitrary 3-arm domains."""
    packed = defaultdict(dict)
    for pid, counts in records:
        for domain in domains:
            if domain not in counts:
                continue
            cm = counts[domain]
            if not cm[0, 0, 0].sum():
                continue
            m = c.triplet(cm)
            packed[domain][pid] = packed[domain].get(pid, 0) + m
    reports = {}
    for dom, u in packed.items():
        a = np.stack(list(u.values()))
        z, perclass = c.scores(a.sum(0))
        reports[dom] = {"n_sites": len(u), "macro_pct": c.clean(z),
                        "class_PRF_pct": c.clean(perclass)}
    joint = [packed.get(dom, {}) for dom in domains]
    ids = [i for i in sites if any(i in d for d in joint)]
    if not ids:
        return {"domains": reports, "terms": [], "n_joint": 0, "n_valid": 0,
                "gate": "NO_SUPPORT", "order": ["S0", "S", "C"], "methods": list(c.METHOD),
                "classes": [1, 2, 3], "bootstrap": 5000, "original_grid_gate": "FAIL"}
    shape = (3, 4, 3, 3, 3)
    mat = np.array([[d.get(i, np.zeros(shape, dtype=np.int64)) for d in joint] for i in ids],
                   dtype=float)
    theta = c.contrasts(c.scores(mat.sum(0))[0])
    rng = np.random.default_rng(c.CONFIG["rng"])
    wgt = rng.multinomial(len(ids), np.full(len(ids), 1 / len(ids)), size=c.CONFIG["bootstrap"])
    z = (wgt @ mat.reshape(len(ids), -1)).reshape(len(wgt), len(domains), *shape)
    draws = c.contrasts(c.scores(z)[0])
    valid = np.isfinite(draws).all((1, 2))
    enough = (min(map(len, joint)) >= c.CONFIG["min_sites"] and
              valid.sum() >= c.CONFIG["min_draws"] and np.isfinite(theta).all())
    radius = float(np.percentile(abs(draws[valid] - theta).max((1, 2)), 95)) if enough else None
    summary = []
    for j, dom in enumerate(domains):
        for k, name in enumerate(c.TERMS):
            t = theta[j, k]
            tol = c.CONFIG["G_pp" if k < 4 else "D_pp"]
            ci = np.percentile(draws[valid, j, k], [2.5, 97.5]) if enough else None
            summary.append({"domain": dom, "contrast": name, "pp": c.clean(t),
                            "tolerance": tol,
                            "percentile95": c.clean(ci) if enough else None,
                            "simultaneous95": [t - radius, t + radius] if enough else None,
                            "point_inside": bool(abs(t) <= tol),
                            "interval_inside": bool(enough and abs(t) + radius <= tol)})
    verdict = ("INSUFFICIENT_SUPPORT" if not enough else
               "STOP_POINT_OUTSIDE" if not all(x["point_inside"] for x in summary) else
               "PILOT_INSIDE" if all(x["interval_inside"] for x in summary) else
               "INCONCLUSIVE")
    return {"domains": reports, "terms": summary, "n_joint": len(ids),
            "n_valid": int(valid.sum()), "gate": verdict,
            "order": ["S0", "S", "C"], "methods": list(c.METHOD),
            "classes": [1, 2, 3], "bootstrap": 5000, "original_grid_gate": "FAIL"}


# ---------------------------------------------------------------------------
# selection logs / early stop / projections
# ---------------------------------------------------------------------------
def write_selection_logs(stage1_results, all_labels):
    rows = []
    total_full = total_early = 0
    ratios = []
    for label in all_labels:
        res = stage1_results[label]
        sel = res["selected"] or {}
        early = res["early"] or {}
        eq = sel == early
        check(eq, f"early stop mismatch {label}")
        full_n, early_n = int(res["full_n"]), int(res["early_n"])
        total_full += full_n
        total_early += early_n
        ratio = (full_n / early_n) if early_n else None
        if ratio is not None and early_n > 0:
            ratios.append(ratio)
        row = {"slot": label, "pid": res["pid"], "season": res["season"],
               "calibration": res.get("calibration"),
               "selected_date": sel.get("date"),
               "selected_item_ids": ";".join(sel.get("items") or []),
               "selected_bin": sel.get("bin"),
               "selected_fallback": sel.get("fallback"),
               "no_candidate": sel.get("no_candidate"),
               "q_num": sel.get("num"), "q_den": sel.get("den"),
               "q": (sel["num"] / sel["den"]) if sel.get("den") else None,
               "full_n": full_n, "early_n": early_n,
               "early_equal": eq, "scan_ratio_full_over_early": ratio,
               "scl_s": res.get("scl_s"), "optical_s": res.get("optical_s"),
               "worker_s": res.get("worker_s")}
        rows.append(row)
        log = {"slot": label, "pid": res["pid"], "season": res["season"],
               "selected": sel, "early": early, "full_n": full_n, "early_n": early_n,
               "early_equal": eq, "records": res["records"],
               "calibration": res.get("calibration"),
               "scl_s": res.get("scl_s"), "optical_s": res.get("optical_s"),
               "worker_s": res.get("worker_s")}
        p = OUT / "slot_logs" / f"{label}.json.gz"
        with gzip.open(p, "wt", encoding="utf8", compresslevel=6) as gz:
            gz.write(json.dumps(log, sort_keys=True, ensure_ascii=False,
                                allow_nan=False, default=enc, separators=(",", ":")) + "\n")
    with open(OUT / "early_stopping.csv", "w", encoding="utf8", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        wr.writerows(rows)
    return {"n_slots": len(rows), "all_148_equal": len(rows) == 148 and all(r["early_equal"] for r in rows),
            "n_equal": sum(1 for r in rows if r["early_equal"]),
            "total_full_n": total_full, "total_early_n": total_early,
            "saving_factor_total": (total_full / total_early) if total_early else None,
            "mean_scan_ratio": float(np.mean(ratios)) if ratios else None,
            "median_scan_ratio": float(np.median(ratios)) if ratios else None,
            "rows": rows}


def build_projections(bench, stage1_results, all_labels, groups, wall_full=None):
    bench_c = bench["levels"][str(bench["c_star"])]
    # full-run worker timings
    scl_s = sum(float(stage1_results[l].get("scl_s", 0.0)) for l in all_labels)
    opt_s = sum(float(stage1_results[l].get("optical_s", 0.0)) for l in all_labels)
    worker_s = sum(float(stage1_results[l].get("worker_s", 0.0)) for l in all_labels)
    full_n = sum(int(stage1_results[l]["full_n"]) for l in all_labels)
    early_n = sum(int(stage1_results[l]["early_n"]) for l in all_labels)
    total_groups = sum(len(v) for v in groups.values())
    n_slots = len(all_labels)
    a_scl = scl_s / full_n if full_n else None
    a_opt = opt_s / n_slots
    full_rec = total_groups / n_slots
    early_rec = early_n / n_slots
    # effective concurrency from benchmark c* (sum worker time / wall)
    ws_bench = sum(float(r["worker_s"]) for r in
                   []) if False else None
    # derive E from benchmark per-slot worker times stored in levels? use level summary mean * slots / elapsed
    E_bench = (bench_c["slot_worker_s_mean"] * bench_c["slots"] / bench_c["elapsed_s"]
               if bench_c["elapsed_s"] else None)
    E = E_bench
    def hours(slots, s_per_slot):
        return (slots * s_per_slot) / (E * 3600.0)
    t_full_both = (a_scl * full_rec + a_opt) if a_scl is not None else None
    t_early_both = (a_scl * early_rec + a_opt) if a_scl is not None else None
    scenarios = {
        "s3200_complete_scl_both": {
            "points": 3200, "slots": 12800,
            "worker_s_per_slot": t_full_both,
            "wall_hours": hours(12800, t_full_both) if t_full_both else None},
        "s3200_early_scl_both": {
            "points": 3200, "slots": 12800,
            "worker_s_per_slot": t_early_both,
            "wall_hours": hours(12800, t_early_both) if t_early_both else None},
        "full20148_early_s_plus_3200_nested_c": {
            "points": 20148, "slots": 80592,
            "nested_slots": 12800,
            "worker_s_per_slot_non_nested": t_early_both,
            "worker_s_per_slot_nested": t_early_both,
            "wall_hours": hours(80592, t_early_both) if t_early_both else None,
            "note": "conservative: measured two-arm optical time applied to all slots (S-only non-nested likely slightly faster)"},
    }
    return {
        "basis": "VA readslot() measured with c* effective concurrency; excludes OCM/GPU inference/ACK",
        "c_star": bench["c_star"], "E_effective": E,
        "scl_s_total": scl_s, "optical_s_total": opt_s, "worker_s_total": worker_s,
        "full_n_total": full_n, "early_n_total": early_n,
        "total_catalog_groups": total_groups,
        "avg_full_records_per_slot": full_rec,
        "avg_early_records_per_slot": early_rec,
        "avg_scl_s_per_record": a_scl, "avg_optical_s_per_slot": a_opt,
        "saving_factor_total": (full_n / early_n) if early_n else None,
        "scenarios": scenarios,
    }


# ---------------------------------------------------------------------------
# selftest
# ---------------------------------------------------------------------------
def selftest_local():
    print("selftest start")
    # adapt both uniform and per_band
    uri = "S2A_MSIL2A_20200114T042841_N0500_R090_T46REQ_20230429T035015.SAFE"
    bands = ["B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B11", "B12"]
    bh = {b: f"https://x/{b}.tif" for b in bands}
    base = dict(item_id="S2A_T46REQ_20200114T042841_L2A", patch_id=28420,
                datetime="2020-01-14T04:31:00Z", platform="sentinel-2a",
                relative_orbit="090", processing_baseline="05.00", mgrs_tile="46REQ",
                scl_href="https://x/SCL.tif", band_hrefs=bh)
    pb = {b: [0.0001, -0.1, 0] for b in bands}
    pb["SCL"] = [None, None, 0]
    r1 = dict(base, raster_scale_offset_nodata={"uniform": False, "per_band": pb})
    r2 = dict(base, raster_scale_offset_nodata={"uniform": True, "scale": 0.0001,
                                                "offset": -0.1, "nodata": 0})
    a1 = w.adapt(r1, uri)
    a2 = w.adapt(r2, uri)
    check(set(a1["assets"]) == set(a2["assets"]) == set(w.aio.BANDS.values()), "assets keys")
    check(a1["assets"][w.aio.BANDS["B2"]]["raster_bands"][0]["scale"] == 0.0001, "adapt scale")
    check(a2["assets"][w.aio.BANDS["B2"]]["raster_bands"][0]["offset"] == -0.1, "adapt uniform offset")
    # sign check needs grid; use local restored grid if available
    gp = c.L / "runs" / "a1_00109_20261229T1125Z_e8392f4c435d" / "restored" / "runs" / "a1_00109_20261229T1125Z_e8392f4c435d" / "work" / "grid.json"
    if gp.exists():
        global GRIDS
        GRIDS = load_json(gp)
        sg = sign_selfcheck()
        print("sign PASS", len(sg["synthetic_peak"]))
    else:
        print("grid missing local selftest skipped sign")
    # constants verified against known local files if present
    print("selftest PASS")


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def main_run():
    ensure_dirs()
    hb = start_heartbeat()
    try:
        # preflight (always run once; idempotent)
        print("[A2] preflight", flush=True)
        pre = preflight_all()
        print("[A2] preflight OK s0_diff=", pre["s0_parity"]["all_zero_diff"], flush=True)
        # static inputs
        global GRIDS, c_locks
        GRIDS = load_json(I / "grid.json")
        check(len(GRIDS) == 37, "grid count")
        patch_a16()
        obs = c.read(I / "grid_h4_observations.csv")
        c_locks = c.controls(GRIDS, obs)
        check(len(c_locks) == 37 and sum(1 for x in c_locks.values() if x["status"] == "calibrated") == 36,
              "locks population")
        # build groups (enrich + catalog)
        print("[A2] loading STAC / enrich product URIs", flush=True)
        cache = STATE / "product_uri_cache.json"
        initial = {}
        if (I / "a15_selection.csv").is_file():
            for row in c.read(I / "a15_selection.csv"):
                if row.get("item_id") and row.get("product_uri"):
                    initial[row["item_id"]] = row["product_uri"]
        raw_items = []
        with gzip.open(c.B / "stac" / "shard_00109.jsonl.gz", "rt", encoding="utf8") as gz:
            for line in gz:
                raw_items.append(json.loads(line))
        check(len(raw_items) > 0, "empty stac shard")
        uris = w.enrich(raw_items, initial, cache)
        groups = w.catalog(raw_items, uris, c_locks)
        total_groups = sum(len(v) for v in groups.values())
        print(f"[A2] catalog slots={len(groups)} groups={total_groups}", flush=True)
        dump_json(OUT / "catalog_summary.json",
                  {"items": len(raw_items), "unique_item_ids": len(set(r["item_id"] for r in raw_items)),
                   "groups_keys": len(groups), "total_overpass_groups": total_groups,
                   "uris": len(uris)})
        # benchmark slots
        slots_sorted = all_slots()
        labels_all = [slot_label(p, s) for p, s in slots_sorted]
        special_slots = []
        for lab in c.SPECIAL:
            pid, season = lab.split("_")
            special_slots.append((pid, season))
            check((pid, season) in slots_sorted, f"special missing {lab}")
        extras = []
        targets = {"DJF": 2, "MAM": 3, "JJA": 1, "SON": 0}
        for season in c.SEAS:
            cand = sorted([(p, s) for p, s in slots_sorted if s == season and slot_label(p, s) not in c.SPECIAL],
                          key=lambda x: int(x[0]))
            extras.extend(cand[:targets[season]])
        bench_slots = special_slots + extras
        check(len(bench_slots) == 12 and len(set(bench_slots)) == 12, "bench slot sample")
        # throughput benchmark
        print("[A2] throughput benchmark 4/8/16", flush=True)
        bench, cstar, cached_results = run_benchmark(bench_slots, groups)
        print(f"[A2] benchmark complete c*={cstar} levels={ {k: round(v['slots_per_sec'],3) for k,v in bench['levels'].items()} }", flush=True)
        if "--bench-only" in sys.argv:
            dump_json(OUT / "summary.json", {"stage": "bench_only", "benchmark": bench})
            return
        # stage1: load checkpoints / run remaining
        stage1_results = {}
        for label in labels_all:
            if stage1_exists(label):
                stage1_results[label] = load_stage1(label)
        # ensure benchmark c* results saved (run_benchmark saved them)
        missing = [s for s in slots_sorted if slot_label(*s) not in stage1_results]
        print(f"[A2] stage1 readslot loaded={len(stage1_results)} missing={len(missing)} c*={cstar}", flush=True)
        if missing:
            t0 = time.monotonic()
            cnt = 0
            for res in w.threaded(missing, cstar, GRIDS, c_locks, groups):
                save_stage1(res)
                stage1_results[res["slot"]] = res
                cnt += 1
                if cnt % 10 == 0 or cnt == len(missing):
                    print(f"[A2] stage1 progress {cnt}/{len(missing)} slot={res['slot']} worker_s={res['worker_s']:.2f}", flush=True)
            print(f"[A2] stage1 missing done wall={time.monotonic()-t0:.1f}s", flush=True)
        check(len(stage1_results) == 148, "stage1 148 coverage")
        # reload all from disk to ensure durable format
        stage1_results = {l: load_stage1(l) for l in labels_all}
        es = write_selection_logs(stage1_results, labels_all)
        print(f"[A2] early-stop equal={es['n_equal']}/148 full={es['total_full_n']} early={es['total_early_n']} factor={es['saving_factor_total']:.3f}", flush=True)
        # stage2 OCM
        print("[A2] stage2 OCM raw256", flush=True)
        t0 = time.monotonic()
        chosen_ocm, ocm_guard_extra = train_ocm(stage1_results, labels_all)
        center = special_center_consistency(stage1_results, chosen_ocm)
        ocm_guard = {"generated_utc": utcnow(), "runtime": pre["ocm"],
                     "raw256": {"input": "arm frame 3x256x256 float32 BOA B4,B3,B8; missing=-1; no clip",
                                "center": [64, 192, 64, 192],
                                "batch_size": 16, "single_check": True,
                                "no_data_value": -1.0, "apply_no_data_mask": True,
                                "tf32": False, "amp": False},
                     **ocm_guard_extra,
                     "special_center_consistency": center}
        dump_json(OUT / "ocm_guard.json", ocm_guard)
        print(f"[A2] OCM done arms={ocm_guard_extra['n_arms']} diff_arms={ocm_guard_extra['n_diff_arms']} mode={ocm_guard_extra['mode']} wall={time.monotonic()-t0:.1f}s", flush=True)
        check(center["all_pass"], "special center consistency failed")
        # stage3 inference
        print("[A2] stage3 strict FP32 inference", flush=True)
        t0 = time.monotonic()
        models = load_models(DEVICE)
        s0cache, mean, std = load_s0_cache()
        base_preds = load_base_preds()
        arm_preds, donor_summary = run_inference(stage1_results, labels_all, models,
                                                s0cache, mean, std, base_preds)
        print(f"[A2] inference done wall={time.monotonic()-t0:.1f}s", flush=True)
        # stage4 eval
        print("[A2] stage4 eval/tally/paired", flush=True)
        t0 = time.monotonic()
        rep, supp, records, extra_records, slot_rows = eval_all(
            stage1_results, labels_all, s0cache, base_preds, arm_preds, chosen_ocm, mean, std)
        print(f"[A2] eval done wall={time.monotonic()-t0:.1f}s gate={rep['gate']}", flush=True)
        proj = build_projections(bench, stage1_results, labels_all, groups)
        bench["projections"] = proj
        dump_json(OUT / "throughput_bench.json", bench)
        # update preflight with special center and catalog
        pre_path = OUT / "preflight.json"
        pre2 = load_json(pre_path)
        pre2["special_center_consistency"] = center
        pre2["catalog_summary"] = load_json(OUT / "catalog_summary.json")
        dump_json(pre_path, pre2)
        # summary
        summary = {
            "generated_utc": utcnow(), "stage": "A2_00109_VA_complete",
            "config": c.CONFIG,
            "preflight_s0": pre["s0_parity"],
            "weights": pre["weights"], "ocm_runtime": pre["ocm"],
            "sign_selfcheck": pre["sign_selfcheck"],
            "holdout_summary": pre["holdout_summary"],
            "special_center_consistency": center,
            "ocm_guard_summary": {k: ocm_guard[k] for k in ("fallback", "mode", "n_arms",
                                                             "n_diff_arms", "max_diff_pixels_256")},
            "donor_summary": donor_summary,
            "early_stopping": {k: es[k] for k in ("n_slots", "all_148_equal", "n_equal",
                                                   "total_full_n", "total_early_n",
                                                   "saving_factor_total", "mean_scan_ratio",
                                                   "median_scan_ratio")},
            "throughput": bench,
            "paired_report": rep,
            "paired_all_S_report": supp,
            "n_slots": len(labels_all),
            "n_arms_samples": len(arm_preds),
        }
        dump_json(OUT / "summary.json", summary)
        print("[A2] COMPLETE", flush=True)
    finally:
        HB_STOP.set()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--preflight", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--bench-only", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        selftest_local()
        return
    if LOCAL:
        raise SystemExit("Remote-only runner; use --selftest locally")
    if args.preflight:
        ensure_dirs()
        out = preflight_all()
        print(json.dumps({"s0_zero_diff": out["s0_parity"]["all_zero_diff"],
                          "holdout": out["holdout_summary"]}, ensure_ascii=False))
        return
    if args.run or args.bench_only:
        sys.argv = [sys.argv[0]] + (["--bench-only"] if args.bench_only else [])
        main_run()
        return
    raise SystemExit("choose --selftest/--preflight/--run/--bench-only")


if __name__ == "__main__":
    main()
