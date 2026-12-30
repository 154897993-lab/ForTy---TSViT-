#!/usr/bin/env python3
"""Stage B0-1: streaming GCS test-shard decode + 9-weight S0 inference.

Strict isolation: writes only under --prep (default /opt/dlami/nvme/p012_stageB_prep).
No COG reads, no OCM, no cloud replacement inference.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import shutil
import struct
import sys
import tarfile
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import requests
import torch
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

PREP = Path("/opt/dlami/nvme/p012_stageB_prep")
SRC = PREP / "src"
sys.path.insert(0, str(SRC))

import forest_unet
import forty_adapter
import record_io
import metrics_reference
import cloud_haze_v2

GCS_BASE = "https://storage.googleapis.com/forest_typology/forty_v1/1.0.0"
GCS_OBJECT = "forty_v1-test.tfrecord-{shard:05d}-of-01024"
WEIGHTS_DIR = Path("/opt/dlami/nvme/p012_00109/weights")
NORM_SHA256 = "bbe9370b99efc208be45b0b609eacc99093e1a6d633f2d8caeeb7e158023d6a0"
CLOUD_SHA256 = "19b34161d244cd5c29e669d09a9b7f1e434d1cd7355f6edcad882312cccb81da"
MODELS = ["A13", "A14", "A15", "DualSup13", "DualSup14", "DualSup15",
          "CACstar13", "CACstar14", "CACstar15"]
META_FIELDS = (["patch_id", "shard", "record_idx", "lat", "lon", "utm_epsg", "valid_pixels"]
               + [f"class{c}_counts" for c in range(9)]
               + ["season_valid_djf", "season_valid_mam", "season_valid_jja", "season_valid_son"])


def utcnow():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_norm():
    p = SRC / "norm_stats.json"
    got = sha256_file(p)
    if got != NORM_SHA256:
        raise RuntimeError(f"norm_stats sha mismatch {got}")
    d = json.loads(p.read_text())
    mean = np.asarray(d["mean"], dtype=np.float32).reshape(4, 1, 1, 10)
    std = np.asarray(d["std"], dtype=np.float32).reshape(4, 1, 1, 10)
    return mean, std


def load_models(device):
    manifest = json.loads((WEIGHTS_DIR / "weights_verified.json").read_text())
    by_model = {w["model"]: w for w in manifest["weights"]}
    cloud_sha = cloud_haze_v2.source_sha256()
    if cloud_sha != CLOUD_SHA256:
        raise RuntimeError(f"cloud_haze_v2 sha mismatch {cloud_sha}")
    models = {}
    for name in MODELS:
        info = by_model[name]
        p = WEIGHTS_DIR / f"{name}.pt"
        got = sha256_file(p)
        if got != info["sha256"]:
            raise RuntimeError(f"weight sha mismatch {name}: {got} != {info['sha256']}")
        ck = torch.load(p, map_location="cpu", weights_only=True)
        if ck.get("format_version") != "v7.2" or ck.get("model_version") != forest_unet.MODEL_VERSION:
            raise RuntimeError(f"bad checkpoint format {name}")
        prov = ck["provenance"]
        if prov.get("cloud_haze_v2_sha256") != CLOUD_SHA256 or prov.get("norm_stats_sha256") != NORM_SHA256:
            raise RuntimeError(f"bad provenance {name}")
        cfg = ck["model_config"]
        model = forest_unet.ForestUNet(in_channels=40, num_classes=8,
                                       base_channels=cfg["base_channels"], use_edge=False)
        if model.config() != cfg:
            raise RuntimeError(f"model config mismatch {name}")
        model.load_state_dict(ck["state_dict"], strict=True)
        model.eval().to(device)
        models[name] = {"model": model, "sha256": got, "seed": ck.get("seed"),
                        "group": ck.get("group"), "checkpoint": ck}
    return models


def set_precision(mode):
    if mode == "strict_fp32":
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
    elif mode == "archive_default_tf32":
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cuda.matmul.allow_tf32 = False
    else:
        raise ValueError(mode)


def make_session():
    s = requests.Session()
    retry = Retry(total=0, connect=0, read=0, redirect=3)
    s.mount("https://", HTTPAdapter(max_retries=retry, pool_connections=4, pool_maxsize=4))
    return s


def download_shard(session, shard, tmp_dir):
    url = f"{GCS_BASE}/{GCS_OBJECT.format(shard=shard)}"
    dst = tmp_dir / f"shard_{shard:05d}.tfrecord"
    part = tmp_dir / f"shard_{shard:05d}.tfrecord.part"
    last = None
    for attempt in range(1, 13):
        try:
            if dst.exists() and dst.stat().st_size > 0:
                return dst
            with session.get(url, stream=True, timeout=(20, 120)) as r:
                if r.status_code != 200:
                    raise RuntimeError(f"HTTP {r.status_code}")
                total = int(r.headers.get("Content-Length", "-1"))
                n = 0
                with open(part, "wb") as f:
                    for chunk in r.iter_content(chunk_size=1 << 20):
                        if chunk:
                            f.write(chunk)
                            n += len(chunk)
                if total >= 0 and n != total:
                    raise RuntimeError(f"short read {n}/{total}")
                os.replace(part, dst)
                return dst
        except Exception as e:
            last = e
            try:
                if part.exists():
                    part.unlink()
            except Exception:
                pass
            time.sleep(min(30, 2 ** min(attempt, 5)) + 0.2 * (attempt % 3))
    raise RuntimeError(f"download failed shard {shard}: {last}")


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


def prepare_patch(s2, s2_mask, lab, mean, std):
    O = (s2_mask != 0) & np.isfinite(s2)
    raw_obs = s2[O]
    raw_max = float(raw_obs.max()) if raw_obs.size else None
    raw_min = float(raw_obs.min()) if raw_obs.size else None
    if raw_obs.size == 0:
        # All s2_mask==0 / non-finite: no observed pixels.  z is all zero either way;
        # V is empty, so this patch contributes zero valid pixels to confusion.
        rho = np.zeros(s2.shape, dtype=np.float32)
        scale_mode = "no_observed_s2_all_masked"
    elif raw_max > 1.5:
        if raw_min < 0:
            raise ValueError(f"negative DN values {raw_min}")
        rho = np.clip(s2 / np.float32(10000.0), 0.0, 1.0).astype(np.float32)
        scale_mode = "dn_single_divide_10000_clip01"
    elif raw_max <= 1.5 and raw_min >= 0:
        rho = np.clip(s2, 0.0, 1.0).astype(np.float32)
        scale_mode = "already_reflectance"
    else:
        raise ValueError(f"unexpected reflectance range min={raw_min} max={raw_max}")
    rho = np.where(O, rho, np.float32(0.0)).astype(np.float32)
    V = (lab != 0) & O.any(axis=(0, 3))
    z = ((rho - mean) / std).astype(np.float32)
    z = np.where(O, z, np.float32(0.0)).astype(np.float32)
    counts = [int((lab == c).sum()) for c in range(9)]
    season_valid = [int(O[i].sum()) for i in range(4)]
    return O, rho, V, z, counts, season_valid, scale_mode


def read_tfrecord(path):
    records = []
    with open(path, "rb") as f:
        while True:
            hdr = f.read(12)
            if not hdr:
                break
            if len(hdr) != 12:
                raise ValueError("truncated header")
            if record_io.masked_crc(hdr[:8]) != struct.unpack("<I", hdr[8:])[0]:
                raise ValueError("bad header crc")
            length = struct.unpack("<Q", hdr[:8])[0]
            if not 0 < length <= 64 * 1024 * 1024:
                raise ValueError(f"bad length {length}")
            payload = f.read(length)
            crc = f.read(4)
            if len(payload) != length or len(crc) != 4:
                raise ValueError("truncated payload")
            if record_io.masked_crc(payload) != struct.unpack("<I", crc)[0]:
                raise ValueError("bad payload crc")
            records.append(parse_record(payload))
    return records


def infer_all(models, z_list, batch_size, device):
    """Return logits dict model -> float32 array [N,8,128,128]."""
    n = len(z_list)
    out = {m: np.empty((n, 8, 128, 128), dtype=np.float32) for m in MODELS}
    for start in range(0, n, batch_size):
        end = min(n, start + batch_size)
        arr = torch.from_numpy(np.stack(z_list[start:end], axis=0))
        optical = forty_adapter.flatten_s2(arr).to(device, non_blocking=False)
        with torch.inference_mode():
            for m in MODELS:
                logits = models[m]["model"](optical)
                if not bool(torch.isfinite(logits).all()):
                    raise ValueError(f"non-finite logits {m}")
                out[m][start:end] = logits.detach().cpu().numpy().astype(np.float32)
    return out


def confusion_for_model(logits, labels, valids):
    cm = np.zeros((9, 9), dtype=np.int64)
    for i in range(logits.shape[0]):
        pred = logits[i].argmax(axis=0).astype(np.int64) + 1  # raw IDs 1..8
        lab = labels[i]
        V = valids[i]
        idx = 9 * lab[V] + pred[V]
        cm += np.bincount(idx, minlength=81).reshape(9, 9)
    if cm[0, :].sum() != 0 or cm[:, 0].sum() != 0:
        raise RuntimeError("confusion has unknown row/col on valid pixels")
    return cm


def summarize_model(cm):
    s = metrics_reference.summarize(cm)
    return s


def decode_shard(path, mean, std):
    recs = read_tfrecord(path)
    rows = []
    z_list = []
    labels = []
    valids = []
    for idx, (pid, lat, lon, s2, s2_mask, lab) in enumerate(recs):
        O, rho, V, z, counts, season_valid, scale_mode = prepare_patch(s2, s2_mask, lab, mean, std)
        zone = int(np.floor((lon + 180.0) / 6.0)) + 1
        zone = max(1, min(60, zone))
        epsg = (32600 if lat >= 0 else 32700) + zone
        row = {"patch_id": pid, "shard": None, "record_idx": idx, "lat": lat, "lon": lon,
               "utm_epsg": epsg, "valid_pixels": int(V.sum())}
        for c in range(9):
            row[f"class{c}_counts"] = counts[c]
        row.update({"season_valid_djf": season_valid[0], "season_valid_mam": season_valid[1],
                    "season_valid_jja": season_valid[2], "season_valid_son": season_valid[3]})
        rows.append(row)
        z_list.append(z)
        labels.append(lab)
        valids.append(V)
    return recs, rows, z_list, labels, valids


def atomic_write_text(path, text):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf8")
    os.replace(tmp, path)


def make_bundle(prep, prefix, kind, shards, files_list):
    """kind in {meta_conf, stac} -> arcnames already relative to prep."""
    if not shards:
        return None
    outbox = prep / "outbox"
    outbox.mkdir(parents=True, exist_ok=True)
    first, last = min(shards), max(shards)
    name = f"{prefix}_{first:05d}_{last:05d}.tar.gz"
    dst = outbox / name
    tmp = outbox / (name + ".part")
    with tarfile.open(tmp, "w:gz", compresslevel=6) as tf:
        for rel in files_list:
            tf.add(prep / rel, arcname=rel)
    os.replace(tmp, dst)
    sha = sha256_file(dst)
    (outbox / (name + ".sha256")).write_text(f"{sha}  {name}\n", encoding="utf8")
    manifest = {"prefix": prefix, "kind": kind, "created_utc": utcnow(),
                "shards": sorted(int(s) for s in shards), "archive": name, "sha256": sha,
                "bytes": dst.stat().st_size, "files": len(files_list)}
    atomic_write_text(outbox / f"{name}.json", json.dumps(manifest, ensure_ascii=False) + "\n")
    return manifest


def load_existing_bundles(prep, prefix):
    bundled = set()
    max_seq = 0
    outbox = prep / "outbox"
    if outbox.exists():
        for p in sorted(outbox.glob(f"{prefix}_*.json")):
            try:
                d = json.loads(p.read_text())
                bundled.update(int(x) for x in d.get("shards", []))
                parts = p.stem.split("_")
                if len(parts) >= 3 and parts[-2].isdigit():
                    max_seq = max(max_seq, int(parts[-2]))
            except Exception:
                continue
    return bundled, max_seq


def bundle_meta_conf(prep, shards):
    files = []
    for s in sorted(shards):
        files.append(f"meta/shard_{s:05d}.csv")
        files.append(f"s0_conf/shard_{s:05d}.json")
    return make_bundle(prep, "b0_stream_meta_conf", "meta_conf", shards, files)


def run_tf32(prep, shard=109, batch_size=16):
    device = torch.device("cuda")
    mean, std = load_norm()
    models = load_models(device)
    tmp = prep / "tmp"
    tmp.mkdir(parents=True, exist_ok=True)
    session = make_session()
    t0 = time.time()
    path = download_shard(session, shard, tmp)
    dl = time.time() - t0
    t1 = time.time()
    recs, rows, z_list, labels, valids = decode_shard(path, mean, std)
    dec = time.time() - t1
    try:
        os.remove(path)
    except FileNotFoundError:
        pass
    total_valid = sum(int(v.sum()) for v in valids)
    result = {"generated_utc": utcnow(), "shard": shard, "n_records": len(recs),
              "total_valid_pixels": total_valid, "download_seconds": round(dl, 3),
              "decode_seconds": round(dec, 3), "batch_size": batch_size,
              "device": torch.cuda.get_device_name(0),
              "torch": torch.__version__, "modes": {}, "per_model": {}}
    logits_by_mode = {}
    for mode in ("strict_fp32", "archive_default_tf32"):
        set_precision(mode)
        torch.cuda.synchronize()
        t2 = time.time()
        lg = infer_all(models, z_list, batch_size, device)
        torch.cuda.synchronize()
        dt = time.time() - t2
        result["modes"][mode] = {
            "cudnn_allow_tf32": bool(torch.backends.cudnn.allow_tf32),
            "matmul_allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
            "infer_seconds": round(dt, 3),
        }
        logits_by_mode[mode] = lg
    worst_logit = 0.0
    worst_argmax = 0
    worst_conf = 0
    for m in MODELS:
        a = logits_by_mode["strict_fp32"][m]
        b = logits_by_mode["archive_default_tf32"][m]
        diff = np.abs(a - b)
        amax = float(diff.max())
        pa = a.argmax(axis=1) + 1
        pb = b.argmax(axis=1) + 1
        argdiff = int((pa != pb).sum())
        argdiff_valid = 0
        for i in range(len(valids)):
            argdiff_valid += int(((pa[i] != pb[i]) & valids[i]).sum())
        cma = confusion_for_model(a, labels, valids)
        cmb = confusion_for_model(b, labels, valids)
        cdiff = np.abs(cma - cmb)
        sa = summarize_model(cma)
        sb = summarize_model(cmb)
        result["per_model"][m] = {
            "sha256": models[m]["sha256"],
            "logits_max_abs_diff": amax,
            "argmax_diff_pixels_all": argdiff,
            "argmax_diff_pixels_valid": argdiff_valid,
            "confusion_max_abs_diff": int(cdiff.max()),
            "confusion_diff_cells": int((cdiff != 0).sum()),
            "confusion_diff_total_abs": int(cdiff.sum()),
            "forest_macro_f1_diff": abs(sa["forest_macro_f1"] - sb["forest_macro_f1"]),
            "miou_diff": abs(sa["miou"] - sb["miou"]),
            "strict": {"confusion": cma.tolist(), "forest_macro_f1": sa["forest_macro_f1"], "miou": sa["miou"]},
            "archive_default": {"confusion": cmb.tolist(), "forest_macro_f1": sb["forest_macro_f1"], "miou": sb["miou"]},
        }
        worst_logit = max(worst_logit, amax)
        worst_argmax = max(worst_argmax, argdiff)
        worst_conf = max(worst_conf, int(cdiff.max()))
    result["summary"] = {"max_logits_abs_diff": worst_logit,
                         "max_argmax_diff_pixels_all": worst_argmax,
                         "max_confusion_abs_diff": worst_conf}
    out = prep / "tf32_vs_fp32_shard00109.json"
    atomic_write_text(out, json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(f"[tf32] shard={shard} n={len(recs)} valid={total_valid} dl={dl:.2f}s dec={dec:.2f}s "
          f"strict_infer={result['modes']['strict_fp32']['infer_seconds']}s "
          f"tf32_infer={result['modes']['archive_default_tf32']['infer_seconds']}s "
          f"max_logit_diff={worst_logit:.3e} max_argmax_diff={worst_argmax} max_cm_diff={worst_conf}", flush=True)
    return result


def run_stream(prep, start, end, batch_size=16, bundle_every=32):
    device = torch.device("cuda")
    set_precision("strict_fp32")
    mean, std = load_norm()
    models = load_models(device)
    for sub in ("meta", "s0_conf", "tmp", "outbox", "state", "logs"):
        (prep / sub).mkdir(parents=True, exist_ok=True)
    # clean stale temp files from prior crashes
    for p in (prep / "tmp").glob("*"):
        try:
            p.unlink()
        except Exception:
            pass
    session = make_session()
    bundled, _ = load_existing_bundles(prep, "b0_stream_meta_conf")
    completed = set()
    for s in range(start, end + 1):
        if (prep / "meta" / f"shard_{s:05d}.csv").exists() and (prep / "s0_conf" / f"shard_{s:05d}.json").exists():
            completed.add(s)
    pending_bundle = sorted(s for s in completed if s not in bundled)
    last_bundle_t = time.time()
    print(f"[start] range={start:05d}-{end:05d} already_done={len(completed)} pending_bundle={len(pending_bundle)} "
          f"device={torch.cuda.get_device_name(0)} precision=strict_fp32", flush=True)
    run_t0 = time.time()
    for shard in range(start, end + 1):
        if shard in completed:
            continue
        st = time.time()
        shard_ok = False
        for attempt in range(1, 6):
            raw_path = None
            try:
                tdl = time.time()
                raw_path = download_shard(session, shard, prep / "tmp")
                dl_s = time.time() - tdl
                tde = time.time()
                recs, rows, z_list, labels, valids = decode_shard(raw_path, mean, std)
                de_s = time.time() - tde
                if not recs:
                    raise RuntimeError(f"empty shard {shard}")
                for r in rows:
                    r["shard"] = shard
                tinf = time.time()
                logits = infer_all(models, z_list, batch_size, device)
                inf_s = time.time() - tinf
                total_valid = sum(int(v.sum()) for v in valids)
                conf_models = {}
                for m in MODELS:
                    cm = confusion_for_model(logits[m], labels, valids)
                    s = summarize_model(cm)
                    conf_models[m] = {
                        "sha256": models[m]["sha256"],
                        "seed": models[m]["seed"],
                        "group": models[m]["group"],
                        "confusion": cm.tolist(),
                        "forest_macro_f1": s["forest_macro_f1"],
                        "miou": s["miou"],
                        "class_scores": {"iou": s["iou"], "f1": s["f1"], "support": s["support"]},
                        "valid_classes": s["valid_classes"],
                    }
                meta_tmp = prep / "meta" / f"shard_{shard:05d}.csv.tmp"
                with open(meta_tmp, "w", encoding="utf8", newline="") as f:
                    w = csv.DictWriter(f, fieldnames=META_FIELDS)
                    w.writeheader()
                    w.writerows(rows)
                os.replace(meta_tmp, prep / "meta" / f"shard_{shard:05d}.csv")
                conf = {"shard": shard, "n_patches": len(recs), "valid_pixels": total_valid,
                        "generated_utc": utcnow(), "precision": "strict_fp32",
                        "tf32": {"cudnn_allow_tf32": False, "matmul_allow_tf32": False},
                        "meta_csv_sha256": sha256_file(prep / "meta" / f"shard_{shard:05d}.csv"),
                        "models": conf_models}
                conf_tmp = prep / "s0_conf" / f"shard_{shard:05d}.json.tmp"
                conf_tmp.write_text(json.dumps(conf, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf8")
                os.replace(conf_tmp, prep / "s0_conf" / f"shard_{shard:05d}.json")
                # readback verify
                if len(rows) != len(recs):
                    raise RuntimeError("row count mismatch")
                if json.loads((prep / "s0_conf" / f"shard_{shard:05d}.json").read_text())["n_patches"] != len(recs):
                    raise RuntimeError("conf readback mismatch")
                shard_ok = True
                print(f"[shard] {shard:05d} ok n={len(recs)} valid={total_valid} dl={dl_s:.2f}s "
                      f"dec={de_s:.2f}s inf={inf_s:.2f}s total={time.time()-st:.2f}s", flush=True)
                break
            except Exception as e:
                print(f"[error] shard {shard:05d} attempt={attempt} {type(e).__name__}: {e}", flush=True)
                time.sleep(min(60, 5 * attempt))
            finally:
                try:
                    for p in (prep / "tmp").glob(f"shard_{shard:05d}*"):
                        p.unlink()
                except Exception:
                    pass
        if not shard_ok:
            raise RuntimeError(f"shard {shard} failed after retries")
        completed.add(shard)
        if shard not in bundled:
            pending_bundle.append(shard)
        now = time.time()
        if len(pending_bundle) >= bundle_every or (pending_bundle and now - last_bundle_t >= 300):
            b = bundle_meta_conf(prep, pending_bundle)
            if b:
                bundled.update(pending_bundle)
                print(f"[bundle] {b['archive']} shards={len(b['shards'])} bytes={b['bytes']} sha={b['sha256'][:16]}", flush=True)
            pending_bundle = []
            last_bundle_t = now
        progress = {"updated_utc": utcnow(), "range": [start, end], "done_in_range": len(completed),
                    "pending_bundle": len(pending_bundle), "elapsed_s": round(time.time() - run_t0, 1),
                    "last_shard": shard}
        atomic_write_text(prep / "state" / f"progress_{start:05d}_{end:05d}.json",
                          json.dumps(progress) + "\n")
    if pending_bundle:
        b = bundle_meta_conf(prep, pending_bundle)
        if b:
            bundled.update(pending_bundle)
            print(f"[bundle] final {b['archive']} shards={len(b['shards'])} bytes={b['bytes']} sha={b['sha256'][:16]}", flush=True)
    done = sum(1 for s in range(start, end + 1)
               if (prep / "meta" / f"shard_{s:05d}.csv").exists() and (prep / "s0_conf" / f"shard_{s:05d}.json").exists())
    all_bundled = all(s in bundled for s in range(start, end + 1))
    final = {"finished_utc": utcnow(), "range": [start, end], "done": done, "expected": end - start + 1,
             "all_outputs_bundled": all_bundled, "elapsed_s": round(time.time() - run_t0, 1)}
    atomic_write_text(prep / "state" / f"done_{start:05d}_{end:05d}.json", json.dumps(final) + "\n")
    print(f"[DONE] range={start:05d}-{end:05d} done={done}/{end-start+1} all_bundled={all_bundled} "
          f"elapsed={time.time()-run_t0:.1f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("tf32", "run"), required=True)
    ap.add_argument("--shard", type=int, default=109)
    ap.add_argument("--start", type=int)
    ap.add_argument("--end", type=int)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--bundle-every", type=int, default=32)
    ap.add_argument("--prep", type=Path, default=PREP)
    args = ap.parse_args()
    prep = args.prep
    prep.mkdir(parents=True, exist_ok=True)
    if args.mode == "tf32":
        run_tf32(prep, args.shard, args.batch_size)
    else:
        if args.start is None or args.end is None:
            raise SystemExit("--start/--end required")
        run_stream(prep, args.start, args.end, args.batch_size, args.bundle_every)


if __name__ == "__main__":
    main()
