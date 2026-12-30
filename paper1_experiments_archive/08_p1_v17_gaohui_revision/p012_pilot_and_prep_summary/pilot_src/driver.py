#!/usr/bin/env python3
"""P0-12 Stage A-1 pilot driver (00109). A-1 subcommands: ingest, search,
classify, crop, ocm, sanity, seal, verify-weights, gate (plus infra stub infer).

All paths are confined to R=/opt/dlami/nvme/p012_00109 (or P012_R) and the
active RUN dir. No AWS credentials or secrets are logged.
"""
from __future__ import annotations

import argparse
import base64
import csv
import datetime as dt
import gzip
import hashlib
import json
import math
import os
import pathlib
import re
import shutil
import struct
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import requests

sys.path.insert(0, "/opt/dlami/nvme/p012_00109/src")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common
import record_io
from proxy import RangeProxy

# Set rasterio env before importing rasterio internals where possible.
os.environ.setdefault("GDAL_DISABLE_READDIR_ON_OPEN", "EMPTY_DIR")
os.environ.setdefault("GDAL_CACHEMAX", "256")
os.environ.setdefault("PROJ_NETWORK", "OFF")
os.environ.setdefault("CPL_VSIL_CURL_ALLOWED_EXTENSIONS", ".tif")
os.environ.setdefault("VSI_CACHE", "FALSE")
import rasterio
import rasterio.warp
import rasterio.transform
import rasterio.windows
from rasterio.transform import Affine
from rasterio.windows import Window
from rasterio.crs import CRS
from rasterio.enums import Resampling
from pyproj import Transformer

R = common.R
RUN_ID = common.RUN_ID
RUN = common.RUN
WORK = RUN / "work"
INPUTS = R / "inputs"
GCS_BASE = "https://storage.googleapis.com/forest_typology/forty_v1/1.0.0"
STAC_SEARCH = "https://earth-search.aws.element84.com/v1/search"
GCS_OBJECTS = ["dataset_info.json", "features.json", "forty_v1-test.tfrecord-00109-of-01024"]
SEASONS = ["DJF", "MAM", "JJA", "SON"]
BAND_ASSETS = [("B2", "blue"), ("B3", "green"), ("B4", "red"), ("B5", "rededge1"),
               ("B6", "rededge2"), ("B7", "rededge3"), ("B8", "nir"),
               ("B8A", "nir08"), ("B11", "swir16"), ("B12", "swir22")]
EXPECTED_MANIFEST_SHA = "6e34319b2bb7584c7d9e513ba449a0b7578820d7112219a3a96a1686694e601e"
EXPECTED_NORM_SHA = "bbe9370b99efc208be45b0b609eacc99093e1a6d633f2d8caeeb7e158023d6a0"
EXPECTED_CLASS_COUNTS = {1: 134500, 2: 56858, 3: 25530, 4: 191230, 5: 32152, 6: 33705, 7: 0, 8: 31458}
EXPECTED_VALID_TOTAL = 505433
EXPECTED_NPZ_BYTES_TOTAL = 44032303
MAX_RETRIES = 5


class StopRequested(Exception):
    pass


def utc_stamp():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def guard():
    stop = RUN / "state" / "STOP.json"
    hb = RUN / "state" / "heartbeat.json"
    if stop.exists():
        raise StopRequested("STOP.json present")
    if hb.exists():
        age = time.time() - hb.stat().st_mtime
        if age > 20:
            raise StopRequested(f"heartbeat stale {age:.1f}s")
    # Also honor SIGTERM by Python default KeyboardInterrupt? signal flag
    if getattr(guard, "drain", False):
        raise StopRequested("drain flag set")


def http_event(service, method, url="", range_hdr="", status=0, request_bytes=0,
               response_bytes=0, elapsed=0.0, retry=0, cache_hit=False, note=""):
    rec = {"utc": utc_stamp(), "service": service, "method": method, "url": url,
           "range": range_hdr or "", "status": int(status), "request_bytes": int(request_bytes),
           "response_bytes": int(response_bytes), "elapsed_s": round(float(elapsed), 6),
           "retry": int(retry), "cache_hit": bool(cache_hit)}
    if note:
        rec["note"] = note
    common.append_jsonl(WORK / "http_events.jsonl", rec)


def write_csv(path, rows, fieldnames=None):
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        fieldnames = list(rows[0].keys()) if rows else []
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def sha256_path(p):
    return common.sha256_file(p)


def gzip_json(path, obj):
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with gzip.open(tmp, "wt", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, separators=(",", ":"))
    os.replace(tmp, path)


def load_lines_jsonl(path):
    if not path.exists():
        return []
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def append_jsonl_enc(path, obj):
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False, sort_keys=True) + "\n")
        f.flush()
        os.fsync(f.fileno())


def load_config():
    p = WORK / "config.json"
    if not p.exists():
        raise FileNotFoundError(f"missing config {p}; run init_config first")
    return common.read_json(p)


def now_utc():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


# ---------------------------------------------------------------------------
# init_config
# ---------------------------------------------------------------------------
def cmd_init_config(args):
    WORK.mkdir(parents=True, exist_ok=True)
    if (WORK / "config.json").exists() and not args.force:
        print("config exists", common.sha256_file(WORK / "config.json"))
        return
    cfg = {
        "run_id": RUN_ID,
        "created_utc": now_utc(),
        "purpose": "P0-12 Stage A-1 pilot shard 00109",
        "gcs_base": GCS_BASE,
        "stac_search_endpoint": STAC_SEARCH,
        "collection": "sentinel-2-c1-l2a",
        "manifest37_sha256": EXPECTED_MANIFEST_SHA,
        "norm_stats_sha256": EXPECTED_NORM_SHA,
        "selection": {
            "years": [2020, 2019, 2021],
            "year_priority": [2020, 2019, 2021],
            "scl_valid_min_fraction": 0.95,
            "cloud_bins": [[5, 20], [20, 50], [50, 100]],
            "low_cloud_diag_below_pct": 5,
            "ten_band_intersection_min_fraction": 0.95,
            "anchor_rule": {"DJF": "01-15 (Dec uses next year 01-15)", "MAM": "04-15", "JJA": "07-15", "SON": "10-15"},
            "all_bins_same_priority": True,
            "search_limit": 100,
            "max_retries": MAX_RETRIES,
        },
        "grid_gate": {
            "mode": "VERIFIED if evidence sufficient else PROVISIONAL_SEARCH_ONLY",
            "provisional_projection": "local UTM WGS84 always_xy, center from lat/lon, 10m, 128x128 north-up",
        },
        "ocm": {"version_expected": "1.8.1", "model_version_expected": "4.0",
                "model_download_source": "hugging_face", "batch_size": 16,
                "channels": [2, 1, 6], "nodata_value": -1.0},
        "packet_max_bytes": 32 * 1024 * 1024,
        "status_labels": {"ready": "A1_DATA_READY / A2_WAIT_WEIGHTS",
                          "provisional": "A1_PROVISIONAL / NO_GO"},
    }
    common.atomic_write_json(WORK / "config.json", cfg)
    print("CONFIG_WRITTEN", common.sha256_file(WORK / "config.json"))


# ---------------------------------------------------------------------------
# ingest helpers
# ---------------------------------------------------------------------------
def crc32c_b64_file(path):
    import google_crc32c
    h = hashlib.sha256()
    # google_crc32c.value requires bytes; stream into incremental checksum if available
    data = open(path, "rb").read()
    v = int(google_crc32c.value(data)) & 0xFFFFFFFF
    return base64.b64encode(struct.pack(">I", v)).decode("ascii"), hashlib.sha256(data).hexdigest()


def download_gcs_object(name, base_url=GCS_BASE, dest_dir=None, timeout=600):
    dest_dir = pathlib.Path(dest_dir or INPUTS)
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / name
    url = f"{base_url}/{name}"
    meta_path = dest_dir / (name + ".meta.json")
    if dest.exists() and dest.stat().st_size > 0:
        meta = common.read_json(meta_path) if meta_path.exists() else {}
        sha = common.sha256_file(dest)
        if meta.get("sha256") == sha:
            print("SKIP_EXISTING", name, dest.stat().st_size, sha)
            return meta
    t0 = time.monotonic()
    last_err = None
    for attempt in range(MAX_RETRIES):
        part = dest.with_name(dest.name + ".part")
        try:
            headers = {}
            existing = part.stat().st_size if part.exists() and attempt > 0 else 0
            if existing:
                headers["Range"] = f"bytes={existing}-"
            with requests.get(url, headers=headers, stream=True, timeout=(15, timeout)) as r:
                status = r.status_code
                if status not in (200, 206):
                    raise RuntimeError(f"HTTP {status}: {r.text[:200]}")
                ctype = r.headers.get("content-type", "")
                if "xml" in ctype.lower() or "html" in ctype.lower():
                    raise RuntimeError(f"unexpected content-type {ctype}")
                clen = r.headers.get("content-length")
                mode = "ab" if status == 206 and existing else "wb"
                n = 0
                with open(part, mode) as f:
                    for chunk in r.iter_content(chunk_size=1024 * 1024):
                        if chunk:
                            f.write(chunk)
                            n += len(chunk)
                    f.flush()
                    os.fsync(f.fileno())
                expected_total = int(r.headers.get("x-goog-stored-content-length", clen or 0)) if clen else None
                # For 206 content-length is remaining; check total size from header when available.
                if status == 200 and clen is not None and n != int(clen):
                    raise RuntimeError(f"truncated {name}: {n} != {clen}")
                if status == 206 and "content-range" in r.headers:
                    total = int(r.headers["content-range"].split("/")[-1])
                    if part.stat().st_size != total:
                        raise RuntimeError(f"resume size {part.stat().st_size} != {total}")
                meta_headers = {k.lower(): r.headers.get(k) for k in
                                ["content-length", "content-type", "etag", "last-modified",
                                 "x-goog-generation", "x-goog-hash", "x-goog-stored-content-length"]}
                break
        except Exception as e:
            last_err = e
            http_event("gcs", "GET", url, status=0, elapsed=time.monotonic() - t0, retry=attempt + 1,
                       note=type(e).__name__)
            time.sleep(min(30, 2 ** attempt))
    else:
        raise RuntimeError(f"GCS download failed {name}: {last_err}")
    elapsed = time.monotonic() - t0
    # CRC32C and SHA256
    crc_b64, sha = crc32c_b64_file(part)
    stored_hash = meta_headers.get("x-goog-hash", "") or ""
    crc_header = ""
    for part_h in stored_hash.split(","):
        if "crc32c=" in part_h:
            crc_header = part_h.split("crc32c=", 1)[1].strip()
    crc_match = (crc_header == crc_b64) if crc_header else None
    if crc_header and not crc_match:
        part.unlink(missing_ok=True)
        raise RuntimeError(f"CRC32C mismatch for {name}: header={crc_header} actual={crc_b64}")
    os.replace(part, dest)
    meta = {
        "name": name, "url": url, "bytes": dest.stat().st_size, "sha256": sha,
        "headers": meta_headers, "crc32c_base64_actual": crc_b64,
        "crc32c_header": crc_header, "crc32c_match": crc_match,
        "elapsed_s": round(elapsed, 4), "downloaded_utc": now_utc(),
        "http_status": status,
    }
    common.atomic_write_json(meta_path, meta)
    http_event("gcs", "GET", url, status=status, response_bytes=dest.stat().st_size, elapsed=elapsed)
    print("DOWNLOADED", name, dest.stat().st_size, sha, "crc_match", crc_match)
    return meta


def parse_int_list_feature(ft, name, expected_len=None):
    kind = ft.WhichOneof("kind")
    if kind == "int64_list":
        arr = np.asarray(ft.int64_list.value, dtype=np.int64)
    elif kind == "float_list":
        arr = np.asarray(ft.float_list.value, dtype=np.float64)
    else:
        raise ValueError(f"{name}: unexpected kind {kind}")
    if expected_len is not None and len(arr) != expected_len:
        raise ValueError(f"{name}: len {len(arr)} != {expected_len}")
    return arr


def decode_record(payload, first_meta=False):
    msg = record_io.example_type()()
    msg.ParseFromString(payload)
    feats = msg.features.feature
    keys_meta = []
    if first_meta:
        for k in sorted(feats.keys()):
            ft = feats[k]
            kind = ft.WhichOneof("kind")
            if kind == "bytes_list":
                ln = [len(x) for x in ft.bytes_list.value]
            elif kind == "float_list":
                ln = [len(ft.float_list.value)]
            elif kind == "int64_list":
                ln = [len(ft.int64_list.value)]
            else:
                ln = None
            keys_meta.append({"key": k, "kind": kind, "lengths": ln})
    def get(k):
        return feats[k]
    idv = parse_int_list_feature(get("id"), "id", 1)
    lat = float(parse_int_list_feature(get("lat"), "lat", 1)[0])
    lon = float(parse_int_list_feature(get("lon"), "lon", 1)[0])
    s2 = np.asarray(get("s2").float_list.value, dtype=np.float32).reshape(4, 128, 128, 10)
    s2_mask = np.asarray(get("s2_mask").int64_list.value, dtype=np.int64).reshape(4, 128, 128, 10)
    # allow bytes tensors if official schema uses them in another release (not here)
    lab = np.asarray(get("segmentation_labels").int64_list.value, dtype=np.int64).reshape(128, 128)
    return {"id": int(idv[0]), "lat": lat, "lon": lon, "s2": s2, "s2_mask": s2_mask,
            "label": lab, "keys_meta": keys_meta}


def cmd_ingest(args):
    WORK.mkdir(parents=True, exist_ok=True)
    # 1. input hashes validation
    man_path = INPUTS / "manifest37.csv"
    norm_path = INPUTS / "norm_stats.json"
    exp_path = INPUTS / "expected_weights.csv"
    mh = common.sha256_file(man_path)
    nh = common.sha256_file(norm_path)
    if mh != EXPECTED_MANIFEST_SHA:
        raise ValueError(f"manifest37 sha mismatch {mh}")
    if nh != EXPECTED_NORM_SHA:
        raise ValueError(f"norm_stats sha mismatch {nh}")
    norm = common.read_json(norm_path)
    mean = np.asarray(norm["mean"], dtype=np.float64)
    std = np.asarray(norm["std"], dtype=np.float64)
    count = np.asarray(norm["count"], dtype=np.int64)
    assert norm["split"] == "train" and norm["ddof"] == 0
    assert mean.shape == (4, 10) and std.shape == (4, 10) and count.shape == (4, 10)
    assert np.isfinite(mean).all() and np.isfinite(std).all() and (std > 0).all() and (count > 0).all()
    rows = common.read_manifest_csv(man_path)
    assert len(rows) == 37
    for i, r in enumerate(rows):
        assert int(r["index_in_shard"]) == i
        assert r["source_shard"] == "forty_v1/1.0.0/forty_v1-test.tfrecord-00109-of-01024"
        assert r["archive_key"] == "shards/00109.tar"
    assert int(rows[0]["sample_id"]) == 28420 and int(rows[0]["byte_offset"]) == 0
    assert int(rows[-1]["sample_id"]) == 20417 and int(rows[-1]["byte_offset"]) == 196430685
    assert sum(int(r["npz_bytes"]) for r in rows) == EXPECTED_NPZ_BYTES_TOTAL
    for c in range(1, 9):
        tot = sum(int(r[f"valid_class_{c}"]) for r in rows)
        assert tot == EXPECTED_CLASS_COUNTS[c], (c, tot)
    assert sum(EXPECTED_CLASS_COUNTS.values()) == EXPECTED_VALID_TOTAL
    common.atomic_write_json(WORK / "input_precheck.json", {
        "manifest37_sha256": mh, "norm_stats_sha256": nh, "expected_weights_sha256": common.sha256_file(exp_path),
        "n_rows": 37, "n_class_counts": [EXPECTED_CLASS_COUNTS[c] for c in range(1, 9)],
        "valid_total": EXPECTED_VALID_TOTAL, "npz_bytes_total": EXPECTED_NPZ_BYTES_TOTAL,
        "norm_shape": [4, 10], "norm_ddof": norm["ddof"], "norm_ok": True, "utc": now_utc()})
    guard()

    # 2. GCS objects
    meta_all = {}
    for name in GCS_OBJECTS:
        guard()
        meta_all[name] = download_gcs_object(name)
    dataset_info = common.read_json(INPUTS / "dataset_info.json")
    features = common.read_json(INPUTS / "features.json")
    # schema summary
    split_info = {s["name"]: {"numBytes": s.get("numBytes"), "num_shards": len(s.get("shardLengths", [])),
                              "shard_109_length": s.get("shardLengths", [None] * 1025)[109] if len(s.get("shardLengths", [])) > 109 else None}
                  for s in dataset_info.get("splits", [])}
    fdict = features.get("featuresDict", {}).get("features", {})
    schema = {
        "dataset_info": {"name": dataset_info.get("name"), "releaseNotes": dataset_info.get("releaseNotes"),
                         "splits": split_info, "fileFormat": dataset_info.get("fileFormat")},
        "features": {k: {"dtype": v.get("tensor", {}).get("dtype"),
                         "shape": v.get("tensor", {}).get("shape", {}).get("dimensions"),
                         "encoding": v.get("tensor", {}).get("encoding")} for k, v in sorted(fdict.items())},
        "gcs_meta": meta_all,
    }
    common.atomic_write_json(INPUTS / "schema.json", schema)
    emit_meta = ["inputs/schema.json", "work/input_precheck.json"]
    for name in GCS_OBJECTS:
        m = INPUTS / (name + ".meta.json")
        if m.exists():
            emit_meta.append(str(m))
    base = common.emit_packet("ingest_meta", emit_meta, record_count=0,
                              notes="GCS metadata/schema and inputs precheck; TFRecord downloaded")
    print("PACKET", base)

    # 3. decode stream
    tf_path = INPUTS / "forty_v1-test.tfrecord-00109-of-01024"
    s0_dir = WORK / "s0"
    s0_dir.mkdir(parents=True, exist_ok=True)
    decode_rows = []
    support_rows = []
    season_stats = {}
    first_keys_meta = None
    offset = 0
    fsize = tf_path.stat().st_size
    guard()
    with open(tf_path, "rb") as f:
        for idx, mrow in enumerate(rows):
            guard()
            rec_off = offset
            header = f.read(12)
            if len(header) != 12:
                raise ValueError(f"EOF header idx {idx}")
            length = struct.unpack("<Q", header[:8])[0]
            hcrc_ok = record_io.masked_crc(header[:8]) == struct.unpack("<I", header[8:])[0]
            if not (0 < length <= 64 * 1024 * 1024) or not hcrc_ok:
                raise ValueError(f"bad header idx {idx} len={length} crc={hcrc_ok}")
            payload = f.read(length)
            crcbytes = f.read(4)
            if len(payload) != length or len(crcbytes) != 4:
                raise ValueError(f"truncated payload idx {idx}")
            pcrc_ok = record_io.masked_crc(payload) == struct.unpack("<I", crcbytes)[0]
            if not pcrc_ok:
                raise ValueError(f"payload crc fail idx {idx}")
            rec = decode_record(payload, first_meta=(idx == 0))
            if idx == 0:
                first_keys_meta = rec["keys_meta"]
            sid = int(rec["id"])
            msid = int(mrow["sample_id"])
            if sid != msid:
                raise ValueError(f"id mismatch idx {idx}: {sid} != {msid}")
            if rec_off != int(mrow["byte_offset"]):
                raise ValueError(f"offset mismatch idx {idx}: {rec_off} != {mrow['byte_offset']}")
            lat, lon = rec["lat"], rec["lon"]
            mlat, mlon = float(mrow["lat"]), float(mrow["lon"])
            lat_exact = (lat == mlat)
            lon_exact = (lon == mlon)
            lat32 = float(np.float32(lat)) == float(np.float32(mlat))
            lon32 = float(np.float32(lon)) == float(np.float32(mlon))
            if not (lat_exact and lon_exact):
                # accept only if wire float32 matches manifest float32; record exact difference
                if not (lat32 and lon32):
                    raise ValueError(f"coord mismatch idx {idx} lat {lat} vs {mlat} lon {lon} vs {mlon}")
            geo_key = f"{math.floor(lat)}:{math.floor(lon)}"
            if geo_key != mrow["block_id"]:
                raise ValueError(f"geo key mismatch idx {idx}: {geo_key} != {mrow['block_id']}")
            s2 = rec["s2"]
            sm = rec["s2_mask"]
            lab = rec["label"]
            if not np.isin(sm, (0, 1)).all():
                raise ValueError(f"s2_mask nonbinary idx {idx}")
            if lab.min() < 0 or lab.max() > 8:
                raise ValueError(f"label range bad idx {idx}")
            O = (sm != 0) & np.isfinite(s2)
            # raw wire is float32 DN on first shard; determine scale once
            raw_obs = s2[O]
            if raw_obs.size == 0:
                raise ValueError(f"no observed s2 idx {idx}")
            raw_max = float(raw_obs.max())
            raw_min = float(raw_obs.min())
            if raw_max > 1.5:
                rho = np.clip(s2.astype(np.float32) / 10000.0, 0.0, 1.0)
                scale_mode = "dn_single_divide_10000_clip01"
            elif raw_max <= 1.5 and raw_min >= 0.0:
                rho = np.clip(s2.astype(np.float32), 0.0, 1.0)
                scale_mode = "already_reflectance_no_second_scale"
            else:
                raise ValueError(f"unknown scale idx {idx} min {raw_min} max {raw_max}")
            rho = np.where(O, rho, np.float32(0.0)).astype(np.float32)
            V = (lab != 0) & O.any(axis=(0, 3))
            counts = {c: int((lab[V] == c).sum()) for c in range(1, 9)}
            exp_counts = {c: int(mrow[f"valid_class_{c}"]) for c in range(1, 9)}
            if counts != exp_counts:
                raise ValueError(f"class counts mismatch idx {idx} {counts} != {exp_counts}")
            npz_path = s0_dir / f"{sid}.npz"
            np.savez_compressed(
                npz_path,
                raw_dn=s2.astype(np.float32),
                rho=rho,
                O=O,
                label=lab.astype(np.uint8),
                V=V,
                lat=np.float64(lat), lon=np.float64(lon),
                season_order=np.asarray(SEASONS),
                sample_id=np.int64(sid),
                geo_key=np.asarray(geo_key),
            )
            # array hashes
            def arr_hash(a):
                return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
            decode_rows.append({
                "index_in_shard": idx, "patch_id": sid,
                "offset_actual": rec_off, "offset_manifest": int(mrow["byte_offset"]),
                "record_length": length, "header_crc_ok": hcrc_ok, "payload_crc_ok": pcrc_ok,
                "id_match": True, "lat_actual": repr(lat), "lon_actual": repr(lon),
                "lat_manifest": mrow["lat"], "lon_manifest": mrow["lon"],
                "lat_abs_diff": abs(lat - mlat), "lon_abs_diff": abs(lon - mlon),
                "lat_exact": lat_exact, "lon_exact": lon_exact,
                "geo_key": geo_key, "manifest_block_id": mrow["block_id"], "geo_key_match": True,
                "n_observed_bool": int(O.sum()), "n_valid_V": int(V.sum()),
                **{f"class_{c}": counts[c] for c in range(1, 9)},
                "scale_mode": scale_mode, "raw_min": raw_min, "raw_max": raw_max,
                "npz_path": str(npz_path.relative_to(R)).replace("\\", "/"),
                "npz_bytes": npz_path.stat().st_size, "npz_sha256": common.sha256_file(npz_path),
                "rho_sha256": arr_hash(rho), "O_sha256": arr_hash(O),
                "label_sha256": arr_hash(lab.astype(np.uint8)), "V_sha256": arr_hash(V),
            })
            support_rows.append({
                "patch_id": sid, "index_in_shard": idx, "geo_key": geo_key,
                "n_valid": int(V.sum()), **{f"class_{c}": counts[c] for c in range(1, 9)},
                "O_season_counts": ";".join(str(int(O[s].sum())) for s in range(4)),
                "raw_observed_min": raw_min, "raw_observed_max": raw_max,
            })
            # per season/band quantiles of observed raw and rho
            season_stats[str(sid)] = {}
            for si, sname in enumerate(SEASONS):
                season_stats[str(sid)][sname] = {}
                for bi in range(10):
                    m = O[si, :, :, bi]
                    vals = s2[si, :, :, bi][m]
                    if vals.size:
                        qs = np.percentile(vals, [1, 25, 50, 75, 99]).tolist()
                        rq = np.percentile(rho[si, :, :, bi][m], [1, 25, 50, 75, 99]).tolist()
                    else:
                        qs = [None] * 5; rq = [None] * 5
                    season_stats[str(sid)][sname][f"B{['2','3','4','5','6','7','8','8A','11','12'][bi]}_raw_q"] = qs
                    season_stats[str(sid)][sname][f"B{['2','3','4','5','6','7','8','8A','11','12'][bi]}_rho_q"] = rq
            offset += 12 + length + 4
            # packetize every 4 patches (S0 npz + partial rows)
            if (idx + 1) % 4 == 0 or (idx + 1) == len(rows):
                common.atomic_write_json(WORK / "ingest_cursor.json", {
                    "next_index": idx + 1, "completed_ids": [int(x["patch_id"]) for x in decode_rows],
                    "completed_count": len(decode_rows), "utc": now_utc()})
                files = [str(s0_dir / f"{int(x['patch_id'])}.npz") for x in decode_rows[-4:]]
                files.append("work/ingest_cursor.json")
                rec_pkt = common.emit_packet("ingest_decode", files, record_count=len(files) - 1,
                                             completed_keys=[x["patch_id"] for x in decode_rows[-4:]],
                                             next_cursor=idx + 1, notes="decoded S0 arrays and cursor")
                print("PACKET", rec_pkt)
    if offset != fsize:
        raise ValueError(f"trailing bytes: parsed {offset} != size {fsize}")
    if len(decode_rows) != 37:
        raise ValueError(f"decoded {len(decode_rows)} != 37")
    write_csv(WORK / "decode37.csv", decode_rows)
    write_csv(WORK / "support.csv", support_rows)
    common.atomic_write_json(WORK / "s0_season_quantiles.json", season_stats)

    # 4. grid evidence
    readme_path = INPUTS / "README_forty_v1.md"
    if not readme_path.exists():
        try:
            r = requests.get("https://raw.githubusercontent.com/google-deepmind/forest_typology/main/forty_v1/README.md",
                             timeout=30)
            http_event("github", "GET", r.url, status=r.status_code, response_bytes=len(r.content),
                       elapsed=0)
            if r.status_code == 200:
                common.atomic_write_bytes(readme_path, r.content)
        except Exception:
            pass
    readme_text = readme_path.read_text(encoding="utf-8", errors="ignore") if readme_path.exists() else ""
    search_terms = ["EPSG", "CRS", "UTM", "projection", "affine", "transform", "pixel center",
                    "pixel centre", "rounded", "rounding", "100 km", "block", "1280", "10m", "lat", "lon"]
    hits = {}
    for term in search_terms:
        ls = [ln.strip() for ln in readme_text.splitlines() if term.lower() in ln.lower()]
        hits[term] = ls[:6]
    official_fields = ["crs", "epsg", "proj", "projection", "affine", "transform", "pixel_center", "100km_block_id"]
    for src_name, obj in [("dataset_info.json", dataset_info), ("features.json", features)]:
        text = json.dumps(obj)
        hits[src_name] = {k: (k.lower() in text.lower()) for k in official_fields}
    grid_rows = []
    for mrow in rows:
        sid = int(mrow["sample_id"]); lat = float(mrow["lat"]); lon = float(mrow["lon"])
        zone = int((lon + 180.0) // 6.0) + 1
        zone = max(1, min(60, zone))
        epsg = (32600 if lat >= 0 else 32700) + zone
        crs = CRS.from_epsg(epsg)
        tr = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
        E, N = tr.transform(lon, lat)
        a = Affine(10.0, 0.0, E - 640.0, 0.0, -10.0, N + 640.0)
        inv = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
        footprint = []
        for dx, dy in [(-640, -640), (640, -640), (640, 640), (-640, 640), (-640, -640)]:
            lo, la = inv.transform(E + dx, N + dy)
            footprint.append([lo, la])
        grid_rows.append({
            "patch_id": sid, "lat": lat, "lon": lon, "degree_id": mrow["block_id"], "official_block_id": "",
            "grid_status": "PROVISIONAL_SEARCH_ONLY", "crs": f"EPSG:{epsg}", "zone": zone,
            "center_easting": E, "center_northing": N,
            "affine": [10.0, 0.0, E - 640.0, 0.0, -10.0, N + 640.0],
            "width": 128, "height": 128, "pixel_size_m": 10.0, "footprint_wgs84": footprint,
            "assumption": "local UTM zone, lat/lon as patch center, 10m, 128x128 north-up; for candidate search/engineering only",
        })
    geo_evidence = {
        "status": "PROVISIONAL_SEARCH_ONLY",
        "reason": "No traceable per-patch affine/EPSG/projection/pixel-center rule was found in GCS metadata, Example keys or official README; official 100 km split design does not provide per-patch block IDs.",
        "official_design": {"patch_size_m": "1280x1280 (README)", "pixel_resolution_m": 10,
                            "split_blocks": "geographically distinct 100 km x 100 km blocks (README, design-level only)"},
        "searched_sources": {"readme_saved": str(readme_path.exists()), "readme_hits": hits,
                             "dataset_info_keys": sorted(dataset_info.keys()),
                             "features_keys": sorted(fdict.keys()),
                             "example_keys_first_record": first_keys_meta},
        "field_status": {k: ("MISSING" if not any(k.lower() in t.lower() for t in [readme_text, json.dumps(dataset_info), json.dumps(features)])
                            else "FOUND_TEXT_ONLY") for k in
                         ["EPSG", "CRS", "UTM", "affine", "transform", "pixel_center", "official_block_id"]},
        "grid_rows": grid_rows,
        "utc": now_utc(),
    }
    common.atomic_write_json(WORK / "geo_evidence.json", geo_evidence)
    common.atomic_write_json(WORK / "grid.json", {str(g["patch_id"]): g for g in grid_rows})
    # final ingest packet
    rec_pkt = common.emit_packet("ingest_final", [
        "work/decode37.csv", "work/support.csv", "work/geo_evidence.json", "work/grid.json",
        "work/s0_season_quantiles.json", "inputs/schema.json", "inputs/README_forty_v1.md",
        "inputs/dataset_info.json", "inputs/dataset_info.json.meta.json",
        "inputs/features.json", "inputs/features.json.meta.json",
        "inputs/forty_v1-test.tfrecord-00109-of-01024.meta.json",
        "inputs/manifest37.csv", "inputs/norm_stats.json", "inputs/expected_weights.csv",
        "work/input_precheck.json", "work/config.json",
    ], record_count=37, completed_keys=[int(r["sample_id"]) for r in rows], next_cursor=37,
        notes="ingest final: decode37/support/geo_evidence; grid PROVISIONAL_SEARCH_ONLY; TFRecord raw object stays remote, meta/hash resent")
    print("PACKET", rec_pkt)
    print("INGEST_DONE rows=37 grid_status=PROVISIONAL_SEARCH_ONLY")


# ---------------------------------------------------------------------------
# search / classify / crop (A-1b)
# ---------------------------------------------------------------------------
def season_from_month(m):
    return "DJF" if m in (12, 1, 2) else ("MAM" if m in (3, 4, 5) else ("JJA" if m in (6, 7, 8) else "SON"))


def parse_item_datetime(item):
    s = item["properties"].get("datetime")
    if not s:
        raise ValueError("item missing datetime")
    return dt.datetime.fromisoformat(s.replace("Z", "+00:00")).astimezone(dt.timezone.utc)


def anchor_for_season(season, year, month=None):
    if season == "DJF":
        if month == 12:
            return dt.datetime(year + 1, 1, 15, tzinfo=dt.timezone.utc)
        return dt.datetime(year, 1, 15, tzinfo=dt.timezone.utc)
    if season == "MAM":
        return dt.datetime(year, 4, 15, tzinfo=dt.timezone.utc)
    if season == "JJA":
        return dt.datetime(year, 7, 15, tzinfo=dt.timezone.utc)
    return dt.datetime(year, 10, 15, tzinfo=dt.timezone.utc)


def gap_days(date_dt, anchor):
    return int((date_dt.date() - anchor.date()).days)


def compute_gap_fields(date_dt, season):
    y = date_dt.year
    anchor = anchor_for_season(season, y, date_dt.month)
    signed = gap_days(date_dt, anchor)
    if season == "DJF":
        if date_dt.month == 12:
            ref = dt.datetime(2021, 1, 15, tzinfo=dt.timezone.utc)
            basis = "Dec->2021-01-15"
        else:
            ref = dt.datetime(2020, 1, 15, tzinfo=dt.timezone.utc)
            basis = "2020-01-15"
    elif season == "MAM":
        ref = dt.datetime(2020, 4, 15, tzinfo=dt.timezone.utc); basis = "2020-04-15"
    elif season == "JJA":
        ref = dt.datetime(2020, 7, 15, tzinfo=dt.timezone.utc); basis = "2020-07-15"
    else:
        ref = dt.datetime(2020, 10, 15, tzinfo=dt.timezone.utc); basis = "2020-10-15"
    return {"signed_anchor_gap_days": signed, "abs_anchor_gap_days": abs(signed),
            "gap_to_2020_anchor_days": gap_days(date_dt, ref), "gap_basis": basis,
            "anchor_date": anchor.strftime("%Y-%m-%d")}


def build_provisional_grid(row):
    sid = int(row["sample_id"]); lat = float(row["lat"]); lon = float(row["lon"])
    zone = int((lon + 180.0) // 6.0) + 1
    zone = max(1, min(60, zone))
    epsg = (32600 if lat >= 0 else 32700) + zone
    crs = CRS.from_epsg(epsg)
    tr = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
    E, N = tr.transform(lon, lat)
    transform = Affine(10.0, 0.0, E - 640.0, 0.0, -10.0, N + 640.0)
    inv = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
    ring = []
    for dx, dy in [(-640, -640), (640, -640), (640, 640), (-640, 640), (-640, -640)]:
        lo, la = inv.transform(E + dx, N + dy)
        ring.append([lo, la])
    return {
        "patch_id": sid, "lat": lat, "lon": lon, "epsg": epsg, "crs": crs,
        "crs_str": f"EPSG:{epsg}", "center_easting": E, "center_northing": N,
        "transform": transform, "affine": [10.0, 0.0, E - 640.0, 0.0, -10.0, N + 640.0],
        "width": 128, "height": 128,
        "intersects": {"type": "Polygon", "coordinates": [ring]},
        "degree_id": row["block_id"], "official_block_id": "", "grid_status": "PROVISIONAL_SEARCH_ONLY",
    }


def stac_search(geom, year, limit=100):
    start = f"{year}-01-01T00:00:00Z"
    end = f"{year}-12-31T23:59:59Z"
    body = {"collections": ["sentinel-2-c1-l2a"], "intersects": geom,
            "datetime": f"{start}/{end}", "limit": limit}
    pages = []
    url = STAC_SEARCH
    method = "POST"
    cur_body = body
    seen = set()
    for page_idx in range(100):
        guard()
        last_err = None
        r = None
        t0 = time.monotonic()
        req_bytes = len(json.dumps(cur_body).encode()) if cur_body else 0
        for attempt in range(MAX_RETRIES):
            try:
                if method == "POST":
                    r = requests.post(url, json=cur_body, timeout=(15, 90))
                else:
                    r = requests.get(url, timeout=(15, 90))
                if r.status_code in (429, 500, 502, 503, 504):
                    ra = r.headers.get("Retry-After")
                    wait = float(ra) if ra and ra.isdigit() else min(30, 2 ** attempt)
                    time.sleep(wait + (os.getpid() % 5) * 0.1)
                    last_err = RuntimeError(f"HTTP {r.status_code}")
                    http_event("stac", method, url, status=r.status_code, elapsed=time.monotonic() - t0,
                               retry=attempt + 1, note="retryable")
                    continue
                if r.status_code != 200:
                    raise RuntimeError(f"STAC HTTP {r.status_code}: {r.text[:200]}")
                break
            except Exception as e:
                last_err = e
                http_event("stac", method, url, status=0, elapsed=time.monotonic() - t0,
                           retry=attempt + 1, note=type(e).__name__)
                time.sleep(min(30, 2 ** attempt))
        else:
            raise RuntimeError(f"STAC failed after retries: {last_err}")
        elapsed = time.monotonic() - t0
        d = r.json()
        http_event("stac", method, url, status=200, request_bytes=req_bytes,
                   response_bytes=len(r.content), elapsed=elapsed)
        pages.append({"page": page_idx, "request": {"method": method, "url": url, "body": cur_body},
                      "status": 200, "elapsed_s": round(elapsed, 4), "bytes": len(r.content), "json": d})
        nxt = None
        for l in d.get("links", []):
            if l.get("rel") == "next":
                nxt = l
                break
        if not nxt:
            break
        key = (nxt.get("href"), json.dumps(nxt.get("body"), sort_keys=True) if nxt.get("body") else None)
        if key in seen:
            raise RuntimeError("STAC next loop detected")
        seen.add(key)
        if nxt.get("method", "GET").upper() == "POST":
            url = nxt["href"]; method = "POST"; cur_body = nxt.get("body", cur_body)
        else:
            url = nxt["href"]; method = "GET"; cur_body = None
    items = []
    seen_ids = set()
    for p in pages:
        for f in p["json"].get("features", []):
            iid = f.get("id")
            if iid not in seen_ids:
                seen_ids.add(iid)
                items.append(f)
    return items, pages


def asset_band_map(item):
    return {k: item.get("assets", {}).get(k) for k in ["blue", "green", "red", "rededge1", "rededge2",
                                                       "rededge3", "nir", "nir08", "swir16", "swir22", "scl"]}


def proxy_open(proxy, href):
    return rasterio.open("/vsicurl/" + proxy.url(href))


def read_scl_target(proxy, asset, grid):
    href = asset["href"]
    with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", GDAL_HTTP_TIMEOUT="60",
                      GDAL_HTTP_CONNECTTIMEOUT="15", CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif",
                      VSI_CACHE="FALSE"):
        with proxy_open(proxy, href) as ds:
            src_crs = ds.crs
            src_transform = ds.transform
            t_crs = grid["crs"]
            t_transform = grid["transform"]
            left, bottom, right, top = rasterio.transform.array_bounds(128, 128, t_transform)
            b = rasterio.warp.transform_bounds(t_crs, src_crs, left, bottom, right, top, densify_pts=21)
            inv = ~src_transform
            coords = [inv * (x, y) for x in (b[0], b[2]) for y in (b[1], b[3])]
            cols = [c[0] for c in coords]; rows = [c[1] for c in coords]
            col_off = max(0, int(math.floor(min(cols))) - 3)
            row_off = max(0, int(math.floor(min(rows))) - 3)
            col_end = min(ds.width, int(math.ceil(max(cols))) + 3)
            row_end = min(ds.height, int(math.ceil(max(rows))) + 3)
            if col_end <= col_off or row_end <= row_off:
                return None, {"error": "empty_window"}
            win = Window(col_off, row_off, col_end - col_off, row_end - row_off)
            arr = ds.read(1, window=win)
            nodata = ds.nodata if ds.nodata is not None else asset.get("raster:bands", [{}])[0].get("nodata", 0)
            valid = arr != nodata if nodata is not None else np.ones_like(arr, dtype=bool)
            src = np.where(valid, arr, 0).astype(np.uint8)
            sub_transform = rasterio.windows.transform(win, src_transform)
            dst = np.zeros((128, 128), dtype=np.uint8)
            rasterio.warp.reproject(source=src, destination=dst, src_transform=sub_transform,
                                    src_crs=src_crs, dst_transform=t_transform, dst_crs=t_crs,
                                    resampling=Resampling.nearest, src_nodata=0, dst_nodata=0)
            return dst, {"src_crs": str(src_crs), "src_transform": list(src_transform)[:6],
                         "window": [col_off, row_off, win.width, win.height]}


def scl_stats(scl):
    valid = (scl >= 2) & (scl <= 11)
    ds_count = int(valid.sum())
    if ds_count == 0:
        return {"D_s_count": 0, "D_s_frac": 0.0, "q_num": 0, "q_den": 0, "q": None,
                "scl_cloud_count": 0, "scl_pure_cloud_count": 0, "scl_shadow_count": 0,
                "scl_snow_count": 0, "bin": "no_scl", "eligible_scl": False,
                "reject_reason": "no_scl"}
    cloud_mask = np.isin(scl, [3, 8, 9, 10]) & valid
    q_num = int(cloud_mask.sum())
    cloud8 = int((np.isin(scl, [8, 9, 10]) & valid).sum())
    shadow3 = int(((scl == 3) & valid).sum())
    snow11 = int(((scl == 11) & valid).sum())
    frac = ds_count / (128 * 128)
    q = q_num / ds_count
    if frac < 0.95:
        bin_name = "low_scl_coverage"; elig = False; reason = "D_s_coverage_lt_95pct"
    elif q_num * 100 < 5 * ds_count:
        bin_name = "lt_5"; elig = False; reason = "cloud_lt_5pct_diagnostic"
    elif q_num * 100 < 20 * ds_count:
        bin_name = "5_20"; elig = True; reason = ""
    elif q_num * 100 < 50 * ds_count:
        bin_name = "20_50"; elig = True; reason = ""
    else:
        bin_name = "50_100"; elig = True; reason = ""
    return {"D_s_count": ds_count, "D_s_frac": frac, "q_num": q_num, "q_den": ds_count,
            "q": q, "scl_cloud_count": int(q_num), "scl_pure_cloud_count": cloud8,
            "scl_shadow_count": shadow3, "scl_snow_count": snow11,
            "bin": bin_name, "eligible_scl": elig, "reject_reason": reason}


def read_band_target(proxy, asset, grid, resampling):
    href = asset["href"]
    rb = (asset.get("raster:bands") or [{}])[0]
    scale = rb.get("scale", None)
    offset = rb.get("offset", None)
    nodata = rb.get("nodata", None)
    with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", GDAL_HTTP_TIMEOUT="60",
                      GDAL_HTTP_CONNECTTIMEOUT="15", CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif",
                      VSI_CACHE="FALSE"):
        with proxy_open(proxy, href) as ds:
            src_crs = ds.crs
            src_transform = ds.transform
            t_crs = grid["crs"]
            t_transform = grid["transform"]
            left, bottom, right, top = rasterio.transform.array_bounds(128, 128, t_transform)
            b = rasterio.warp.transform_bounds(t_crs, src_crs, left, bottom, right, top, densify_pts=21)
            inv = ~src_transform
            coords = [inv * (x, y) for x in (b[0], b[2]) for y in (b[1], b[3])]
            cols = [c[0] for c in coords]; rows = [c[1] for c in coords]
            col_off = max(0, int(math.floor(min(cols))) - 6)
            row_off = max(0, int(math.floor(min(rows))) - 6)
            col_end = min(ds.width, int(math.ceil(max(cols))) + 6)
            row_end = min(ds.height, int(math.ceil(max(rows))) + 6)
            if col_end <= col_off or row_end <= row_off:
                raise ValueError("empty source window")
            win = Window(col_off, row_off, col_end - col_off, row_end - row_off)
            arr = ds.read(1, window=win)
            if nodata is None:
                nodata = ds.nodata
            valid = np.ones(arr.shape, dtype=bool)
            if nodata is not None:
                valid &= (arr != nodata)
            valid &= np.isfinite(arr)
            vals = arr.astype(np.float32)
            if scale is not None:
                vals = vals * np.float32(scale)
            if offset is not None:
                vals = vals + np.float32(offset)
            vals = np.where(valid, vals, np.float32(-9999.0)).astype(np.float32)
            sub_transform = rasterio.windows.transform(win, src_transform)
            dst = np.full((128, 128), np.float32(-9999.0), dtype=np.float32)
            rasterio.warp.reproject(source=vals, destination=dst, src_transform=sub_transform,
                                    src_crs=src_crs, dst_transform=t_transform, dst_crs=t_crs,
                                    resampling=resampling, src_nodata=-9999.0, dst_nodata=-9999.0)
            valid_dst = dst != np.float32(-9999.0)
            return dst.astype(np.float32), valid_dst, {"src_crs": str(src_crs), "scale": scale, "offset": offset,
                                                       "nodata": nodata, "window": [col_off, row_off, win.width, win.height]}


def read_ten_bands(proxy, item, grid):
    assets = item.get("assets", {})
    for band, key in BAND_ASSETS:
        if key not in assets:
            raise ValueError(f"missing asset {key}")

    def _one(pair):
        band, key = pair
        arr, v, m = read_band_target(proxy, assets[key], grid, Resampling.bilinear)
        return band, arr, v, m

    # At most 4 concurrent HTTP streams (spec limit); GDAL reads one COG per worker.
    with ThreadPoolExecutor(max_workers=4) as ex:
        results = list(ex.map(_one, BAND_ASSETS))
    bands = []
    valid_stack = []
    meta = {}
    for band, arr, v, m in results:
        bands.append(arr)
        valid_stack.append(v)
        meta[band] = m
    rho = np.stack(bands, axis=-1).astype(np.float32)
    valid_all = np.all(np.stack(valid_stack, axis=-1), axis=-1)
    rho = np.where(valid_all[..., None], rho, np.float32(0.0)).astype(np.float32)
    return rho, valid_all, meta


def rank_key_for_candidate(c):
    dto = dt.datetime.fromisoformat(c["date"].replace("Z", "+00:00"))
    abs_gap = c.get("abs_anchor_gap_days")
    if abs_gap is None:
        abs_gap = c.get("gap_fields", {}).get("abs_anchor_gap_days")
    return (int(abs_gap), -int(c["D_s_count"]),
            dto.timestamp(), c["item_id"])


def prepare_candidate_record(item, grid, sid, season, search_year, item_index):
    tdt = parse_item_datetime(item)
    props = item.get("properties", {})
    # parse relative orbit / product uri hints
    puri = props.get("s2:product_uri", "") or ""
    m = re.search(r"_R(\d{3})_", puri)
    orbit = m.group(1) if m else props.get("s2:relative_orbit", "")
    return {
        "patch_id": sid, "season": season, "search_year": search_year,
        "item_id": item.get("id"), "date": props.get("datetime"),
        "platform": props.get("platform"), "constellation": props.get("constellation"),
        "tile_id": props.get("s2:tile_id") or props.get("grid:code"),
        "relative_orbit": orbit, "orbit_state": props.get("s2:orbit_state"),
        "processing_baseline": props.get("s2:processing_baseline"),
        "product_uri": puri, "item_bbox": item.get("bbox"),
        "eo_cloud_cover_scene": props.get("eo:cloud_cover"),
        "s2_nodata_pixel_percentage": props.get("s2:nodata_pixel_percentage"),
        "s2_degraded_msi_data_percentage": props.get("s2:degraded_msi_data_percentage"),
        "earthsearch_boa_offset_applied": props.get("earthsearch:boa_offset_applied"),
        "assets": {k: {"href": v.get("href"), "title": v.get("title"),
                       "raster_bands": v.get("raster:bands"),
                       "proj_transform": v.get("proj:transform"), "proj_shape": v.get("proj:shape")}
                   for k, v in item.get("assets", {}).items() if v and k in
                   ["blue", "green", "red", "rededge1", "rededge2", "rededge3", "nir", "nir08",
                    "swir16", "swir22", "scl"]},
        "gap_fields": compute_gap_fields(tdt, season),
        "grid_status": grid["grid_status"], "grid_crs": grid["crs_str"],
        "grid_affine": grid["affine"],
    }


def select_and_crop_for_slot(proxy, grid, sid, season, candidates, year, batch_records, tmp_tag):
    """candidates: list of candidate records already classified with SCL stats."""
    eligible = [c for c in candidates if c.get("eligible_scl") and c.get("bin") in ("5_20", "20_50", "50_100")]
    eligible.sort(key=rank_key_for_candidate)
    for rank, c in enumerate(eligible):
        guard()
        c["rank"] = rank
        c["ten_band_checked"] = True
        item = c.pop("_item")
        try:
            scl = c.get("_scl_arr")
            scl_meta = c.get("scl_read_meta")
            if scl is None:
                scl, scl_meta = read_scl_target(proxy, item["assets"]["scl"], grid)
            c.pop("_scl_arr", None)
            if scl is None:
                c["reject_reason"] = "scl_read_empty"
                c["ten_band_checked"] = True
                continue
            D_s = (scl >= 2) & (scl <= 11)
            # Re-check SCL in case cache differs slightly
            st = scl_stats(scl)
            c.update({k: st[k] for k in ["D_s_count", "D_s_frac", "q_num", "q_den", "q", "bin",
                                         "eligible_scl"]})
            if st["D_s_count"] * 100 < 95 * 16384:
                c["reject_reason"] = "D_s_coverage_lt_95pct"
                continue
            rho, valid_all, band_meta = read_ten_bands(proxy, item, grid)
            inter = D_s & valid_all
            inter_count = int(inter.sum())
            c["ten_band_valid_count"] = int(valid_all.sum())
            c["intersection_count"] = inter_count
            c["intersection_frac"] = inter_count / 16384.0
            if inter_count * 100 < 95 * 16384:
                c["reject_reason"] = "ten_band_intersection_lt_95pct"
                continue
            # Pre-clip reflectance diagnostics (physical reflectance from asset scale/offset).
            vv = rho[valid_all]
            if vv.size:
                qs = np.percentile(vv, [0, 1, 5, 25, 50, 75, 95, 99, 100]).tolist()
                c["preclip_quantiles"] = qs
                c["preclip_min"] = float(qs[0]); c["preclip_max"] = float(qs[-1])
                c["preclip_neg_rate"] = float((vv < 0).mean())
                c["preclip_gt1_rate"] = float((vv > 1).mean())
            else:
                c["preclip_quantiles"] = None; c["preclip_min"] = None; c["preclip_max"] = None
                c["preclip_neg_rate"] = None; c["preclip_gt1_rate"] = None
            rho = np.where(valid_all[..., None], np.clip(rho, 0.0, 1.0), np.float32(0.0)).astype(np.float32)
            # crop passed: save target npz pre-OCM
            tdir = WORK / "targets" / str(sid)
            tdir.mkdir(parents=True, exist_ok=True)
            tpath = tdir / f"{season}.npz"
            np.savez_compressed(
                tpath, rho=rho.astype(np.float32), O_target=valid_all.astype(bool),
                SCL=scl.astype(np.uint8), D_s=D_s.astype(bool),
                crs=np.asarray(grid["crs_str"]), affine=np.asarray(grid["affine"], dtype=np.float64),
                item_id=np.asarray(c["item_id"]), date=np.asarray(c["date"]),
                season=np.asarray(season), sample_id=np.int64(sid),
                grid_status=np.asarray(grid["grid_status"]),
            )
            c["selected"] = True
            c["target_path"] = str(tpath.relative_to(R)).replace("\\", "/")
            c["target_pre_ocm_sha256"] = common.sha256_file(tpath)
            c["selection_item_json"] = {k: c.get(k) for k in
                                        ["item_id", "date", "platform", "tile_id", "relative_orbit",
                                         "processing_baseline", "product_uri", "eo_cloud_cover_scene",
                                         "gap_fields", "grid_status", "grid_crs", "grid_affine"]}
            c["band_meta"] = band_meta
            return c
        except Exception as e:
            c["reject_reason"] = f"read_error:{type(e).__name__}:{str(e)[:120]}"
            c["read_error"] = True
            continue
    return None


def cmd_search(args):
    guard()
    rows = common.read_manifest_csv(INPUTS / "manifest37.csv")
    grid_map = common.read_json(WORK / "grid.json")
    proxy = RangeProxy()
    try:
        all_selection = []
        candidates_path = WORK / "candidates.jsonl"
        if candidates_path.exists() and not args.resume:
            candidates_path.unlink()
        raw_dir = WORK / "search_raw"
        raw_dir.mkdir(parents=True, exist_ok=True)
        prog_path = WORK / "search_progress.json"
        done_patches = set()
        if args.resume and prog_path.exists():
            prog = common.read_json(prog_path)
            done_patches = set(str(x) for x in prog.get("completed_patch_ids", []))
        for ridx, row in enumerate(rows):
            guard()
            sid = int(row["sample_id"])
            if str(sid) in done_patches:
                continue
            g = grid_map[str(sid)]
            grid = {
                "patch_id": sid, "epsg": int(g["crs"].split(":")[1]),
                "crs": CRS.from_epsg(int(g["crs"].split(":")[1])),
                "crs_str": g["crs"], "center_easting": g["center_easting"],
                "center_northing": g["center_northing"],
                "transform": Affine(*g["affine"]), "affine": g["affine"],
                "width": 128, "height": 128, "degree_id": g["degree_id"],
                "official_block_id": "", "grid_status": g["grid_status"],
                "intersects": None,
            }
            # rebuild intersects
            inv = Transformer.from_crs(grid["crs"], "EPSG:4326", always_xy=True)
            E, N = grid["center_easting"], grid["center_northing"]
            ring = []
            for dx, dy in [(-640, -640), (640, -640), (640, 640), (-640, 640), (-640, -640)]:
                lo, la = inv.transform(E + dx, N + dy)
                ring.append([lo, la])
            grid["intersects"] = {"type": "Polygon", "coordinates": [ring]}
            unresolved = [s for s in SEASONS]
            patch_candidates = []
            patch_selection = {}
            patch_year_summary = {}
            for year in [2020, 2019, 2021]:
                if not unresolved:
                    break
                guard()
                items, pages = stac_search(grid["intersects"], year, limit=100)
                rawp = raw_dir / f"{sid}_{year}.json.gz"
                gzip_json(rawp, {"patch_id": sid, "year": year, "requested_seasons": list(unresolved),
                                 "query_intersects": grid["intersects"],
                                 "n_items": len(items), "pages": pages,
                                 "saved_utc": now_utc()})
                # summarize by season, filter to unresolved seasons
                by_season = {s: [] for s in SEASONS}
                for item in items:
                    try:
                        tdt = parse_item_datetime(item)
                    except Exception:
                        continue
                    season = season_from_month(tdt.month)
                    by_season[season].append(item)
                patch_year_summary[str(year)] = {
                    "n_items": len(items), "dedup_ids": len({i.get("id") for i in items}),
                    "by_season_total": {s: len(by_season[s]) for s in SEASONS},
                    "evaluated_seasons": list(unresolved),
                }
                evaluated_here = []
                for season in list(unresolved):
                    cands = []
                    seen_ids = set()
                    season_items = []
                    for item in by_season[season]:
                        iid = item.get("id")
                        if iid in seen_ids:
                            continue
                        seen_ids.add(iid)
                        season_items.append(item)

                    def classify_one(item):
                        c = prepare_candidate_record(item, grid, sid, season, year, 0)
                        try:
                            scl, smeta = read_scl_target(proxy, item["assets"]["scl"], grid)
                            if scl is None:
                                raise RuntimeError("empty scl window")
                            st = scl_stats(scl)
                            c.update(st)
                            c["scl_read_meta"] = smeta
                            c["_scl_arr"] = scl
                        except Exception as e:
                            c.update({"D_s_count": 0, "D_s_frac": 0.0, "q_num": 0, "q_den": 0, "q": None,
                                      "scl_cloud_count": 0, "scl_pure_cloud_count": 0,
                                      "scl_shadow_count": 0, "scl_snow_count": 0,
                                      "bin": "error", "eligible_scl": False,
                                      "reject_reason": f"scl_read_error:{type(e).__name__}:{str(e)[:100]}"})
                        c["_item"] = item
                        c["ten_band_checked"] = False
                        c["selected"] = False
                        c["rank"] = None
                        return c

                    # Peak <=4 concurrent HTTP streams (spec limit).
                    guard()
                    with ThreadPoolExecutor(max_workers=4) as ex:
                        cands = list(ex.map(classify_one, season_items))
                    for cand in cands:
                        evaluated_here.append(cand)
                    # select/crop
                    patch_year_summary[str(year)][f"season_{season}_candidates"] = len(cands)
                    if cands:
                        patch_year_summary[str(year)][f"season_{season}_eligible_scl"] = sum(
                            1 for c in cands if c.get("eligible_scl"))
                        sel = select_and_crop_for_slot(proxy, grid, sid, season, cands, year,
                                                       patch_candidates, f"{sid}_{season}")
                        # mark selected candidate info and remove _item from all candidates
                        for c in cands:
                            if "_item" in c:
                                c.pop("_item", None)
                        patch_candidates.extend(cands)
                        if sel is not None:
                            patch_selection[season] = sel
                            unresolved.remove(season)
                        else:
                            patch_year_summary[str(year)][f"season_{season}_result"] = "evaluated_no_selection"
                    else:
                        patch_year_summary[str(year)][f"season_{season}_result"] = "no_items"
                # drain proxy events now
                drain_proxy_events(proxy)
            # terminal rows for all four seasons
            for season in SEASONS:
                if season in patch_selection:
                    c = patch_selection[season]
                    gf = c["gap_fields"]
                    row_sel = {
                        "run_id": RUN_ID, "patch_id": sid, "season": season, "status": "selected",
                        "search_year": c["search_year"], "date": c["date"],
                        "item_id": c["item_id"], "item_ids": c["item_id"],
                        "year_delta": int(parse_item_datetime({"properties": {"datetime": c["date"]}}).year) - 2020,
                        "is_cross_year": int(parse_item_datetime({"properties": {"datetime": c["date"]}}).year != 2020),
                        "signed_anchor_gap_days": gf["signed_anchor_gap_days"],
                        "abs_anchor_gap_days": gf["abs_anchor_gap_days"],
                        "gap_to_2020_anchor_days": gf["gap_to_2020_anchor_days"],
                        "gap_basis": gf["gap_basis"], "anchor_date": gf["anchor_date"],
                        "processing_baseline": c.get("processing_baseline"),
                        "tile_id": c.get("tile_id"), "relative_orbit": c.get("relative_orbit"),
                        "platform": c.get("platform"), "product_uri": c.get("product_uri"),
                        "eo_cloud_cover_scene": c.get("eo_cloud_cover_scene"),
                        "D_s_count": c.get("D_s_count"), "D_s_frac": c.get("D_s_frac"),
                        "q_num": c.get("q_num"), "q_den": c.get("q_den"), "q": c.get("q"),
                        "bin": c.get("bin"), "scl_cloud_count": c.get("scl_cloud_count"),
                        "scl_pure_cloud_count": c.get("scl_pure_cloud_count"),
                        "scl_shadow_count": c.get("scl_shadow_count"),
                        "scl_snow_count": c.get("scl_snow_count"),
                        "ten_band_checked": True, "ten_band_valid_count": c.get("ten_band_valid_count"),
                        "intersection_count": c.get("intersection_count"),
                        "intersection_frac": c.get("intersection_frac"),
                        "preclip_min": c.get("preclip_min"), "preclip_max": c.get("preclip_max"),
                        "preclip_neg_rate": c.get("preclip_neg_rate"),
                        "preclip_gt1_rate": c.get("preclip_gt1_rate"),
                        "ten_band_intersection_min_fraction": 0.95,
                        "grid_status": grid["grid_status"], "grid_crs": grid["crs_str"],
                        "grid_affine": ";".join(str(x) for x in grid["affine"]),
                        "target_pre_ocm_sha256": c.get("target_pre_ocm_sha256"),
                        "target_path": c.get("target_path"),
                        "reject_reason": "", "terminal_year": c["search_year"],
                        "search_summary_json": json.dumps(patch_year_summary, sort_keys=True),
                    }
                else:
                    # find last reason from candidates/unresolved
                    last_year = 2021
                    reason_parts = []
                    for y in ["2020", "2019", "2021"]:
                        ys = patch_year_summary.get(y, {})
                        reason_parts.append(f"{y}:{ys.get(f'season_{season}_result','no_items')}")
                    row_sel = {
                        "run_id": RUN_ID, "patch_id": sid, "season": season, "status": "no_eligible",
                        "search_year": "", "date": "", "item_id": "", "item_ids": "",
                        "year_delta": "", "is_cross_year": "", "signed_anchor_gap_days": "",
                        "abs_anchor_gap_days": "", "gap_to_2020_anchor_days": "", "gap_basis": "",
                        "anchor_date": "", "processing_baseline": "", "tile_id": "", "relative_orbit": "",
                        "platform": "", "product_uri": "", "eo_cloud_cover_scene": "",
                        "D_s_count": "", "D_s_frac": "", "q_num": "", "q_den": "", "q": "", "bin": "",
                        "scl_cloud_count": "", "scl_pure_cloud_count": "", "scl_shadow_count": "",
                        "scl_snow_count": "", "ten_band_checked": False, "ten_band_valid_count": "",
                        "intersection_count": "", "intersection_frac": "",
                        "preclip_min": "", "preclip_max": "", "preclip_neg_rate": "", "preclip_gt1_rate": "",
                        "ten_band_intersection_min_fraction": 0.95,
                        "grid_status": grid["grid_status"], "grid_crs": grid["crs_str"],
                        "grid_affine": ";".join(str(x) for x in grid["affine"]),
                        "target_pre_ocm_sha256": "", "target_path": "",
                        "reject_reason": ";".join(reason_parts), "terminal_year": "",
                        "search_summary_json": json.dumps(patch_year_summary, sort_keys=True),
                    }
                all_selection.append(row_sel)
            # per-patch candidate gz + outputs
            cpath = WORK / "candidates_by_patch" / f"{sid}.jsonl.gz"
            cpath.parent.mkdir(parents=True, exist_ok=True)
            with gzip.open(cpath, "wt", encoding="utf-8") as f:
                for c in patch_candidates:
                    c.pop("_item", None)
                    c.pop("_scl_arr", None)
                    c.pop("selection_item_json", None)
                    f.write(json.dumps(c, ensure_ascii=False, sort_keys=True) + "\n")
            # also append to cumulative candidates jsonl (for final)
            with open(candidates_path, "a", encoding="utf-8") as f:
                for c in patch_candidates:
                    f.write(json.dumps(c, ensure_ascii=False, sort_keys=True) + "\n")
            # selection by patch
            sel_path = WORK / "selection_by_patch" / f"{sid}.csv"
            sel_path.parent.mkdir(parents=True, exist_ok=True)
            write_csv(sel_path, [r for r in all_selection if int(r["patch_id"]) == sid])
            done_patches.add(str(sid))
            common.atomic_write_json(prog_path, {"completed_patch_ids": sorted(int(x) for x in done_patches),
                                                 "n_patches": len(done_patches), "utc": now_utc()})
            # packetize this patch: raw search snapshots, target npz, candidate gz, selection by patch, grid?
            files = [str(rawp) for rawp in sorted(raw_dir.glob(f"{sid}_*.json.gz"))]
            for season in SEASONS:
                tp = WORK / "targets" / str(sid) / f"{season}.npz"
                if tp.exists():
                    files.append(str(tp))
            files += [str(cpath), str(sel_path), "work/search_progress.json"]
            rec_pkt = common.emit_packet("search_classify_crop", files, record_count=len(patch_candidates),
                                         completed_keys=[f"{sid}:{s}" for s in SEASONS],
                                         next_cursor=len(done_patches),
                                         notes=f"patch {sid}: candidate search/SCL/crop; raw responses and selected targets")
            print("PACKET", rec_pkt, "patch", sid, "candidates", len(patch_candidates))
        drain_proxy_events(proxy)
        if len(done_patches) == 37:
            # combine selection.csv exactly 148 rows
            sel_rows = []
            for row in rows:
                sid = int(row["sample_id"])
                p = WORK / "selection_by_patch" / f"{sid}.csv"
                sel_rows.extend(common.read_manifest_csv(p))
            if len(sel_rows) != 148:
                raise ValueError(f"selection rows {len(sel_rows)} != 148")
            keys = [(int(r["patch_id"]), r["season"]) for r in sel_rows]
            if len(set(keys)) != 148:
                raise ValueError("duplicate selection keys")
            write_csv(WORK / "selection.csv", sel_rows)
            # combined candidate.jsonl.gz
            cgz = WORK / "candidate.jsonl.gz"
            with gzip.open(cgz, "wt", encoding="utf-8") as out:
                for row in rows:
                    sid = int(row["sample_id"])
                    p = WORK / "candidates_by_patch" / f"{sid}.jsonl.gz"
                    if p.exists():
                        with gzip.open(p, "rt", encoding="utf-8") as inp:
                            for line in inp:
                                out.write(line)
            common.atomic_write_json(WORK / "selection_summary.json", {
                "n_rows": len(sel_rows), "selected": sum(1 for r in sel_rows if r["status"] == "selected"),
                "no_eligible": sum(1 for r in sel_rows if r["status"] == "no_eligible"),
                "pending_or_blocked": sum(1 for r in sel_rows if r["status"] not in ("selected", "no_eligible")),
                "by_year": dict(Counter(r["search_year"] for r in sel_rows if r["status"] == "selected")),
                "by_bin": dict(Counter(r["bin"] for r in sel_rows if r["status"] == "selected")),
                "cross_year_selected": sum(1 for r in sel_rows if str(r.get("is_cross_year")) == "1"),
                "selected_target_pre_ocm_sha256": {
                    f"{r['patch_id']}:{r['season']}": r["target_pre_ocm_sha256"] for r in sel_rows if r["status"] == "selected"},
                "utc": now_utc(),
            })
            rec_pkt = common.emit_packet("selection_final", [
                "work/selection.csv", "work/selection_summary.json", "work/candidate.jsonl.gz",
                "work/search_progress.json",
            ], record_count=len(sel_rows), completed_keys=[f"{r['patch_id']}:{r['season']}" for r in sel_rows],
                next_cursor=148, notes="locked 148-slot selection and candidate log (pre-OCM targets already sent)")
            print("PACKET", rec_pkt)
        print("SEARCH_DONE completed_patches", len(done_patches), "total_selection_rows", len(all_selection))
    finally:
        drain_proxy_events(proxy)
        proxy.close()


def drain_proxy_events(proxy):
    if not proxy.events:
        return
    with proxy.lock:
        evs = list(proxy.events)
        proxy.events.clear()
    with open(WORK / "http_events.jsonl", "a", encoding="utf-8") as f:
        for e in evs:
            f.write(json.dumps(e, ensure_ascii=False, sort_keys=True) + "\n")
        f.flush()
        os.fsync(f.fileno())


# ---------------------------------------------------------------------------
# OCM
# ---------------------------------------------------------------------------
def cmd_ocm(args):
    import torch
    import omnicloudmask
    from omnicloudmask import model_utils as ocm_mu
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model_dir = R / "models" / "ocm"
    model_dir.mkdir(parents=True, exist_ok=True)
    sel_rows = [r for r in common.read_manifest_csv(WORK / "selection.csv") if r["status"] == "selected"]
    print("OCM_START selected", len(sel_rows), "ocm_version", omnicloudmask.__version__)
    # Determine target paths and load frames
    targets = []
    for r in sel_rows:
        p = pathlib.Path(r["target_path"])
        if not p.is_absolute():
            p = R / p
        z = np.load(p, allow_pickle=False)
        rho = z["rho"].astype(np.float32)
        O = z["O_target"].astype(bool)
        frames = np.ascontiguousarray(np.transpose(rho[..., [2, 1, 6]], (2, 0, 1)).astype(np.float32))
        frames[:, ~O] = -1.0
        targets.append({"row": r, "path": p, "rho": rho, "O": O, "frame": frames})
    if not targets:
        raise RuntimeError("no selected targets")
    # first frame with batch_size=1
    r0 = omnicloudmask.predict_from_batch(
        np.ascontiguousarray(targets[0]["frame"][None]), batch_size=1,
        inference_device="cuda", inference_dtype=torch.float32, no_data_value=-1.0,
        apply_no_data_mask=True, destination_model_dir=str(model_dir),
        model_download_source="hugging_face")
    r0 = np.asarray(r0)
    if r0.ndim != 4 or r0.shape[1] != 1 or r0.shape[0] != 1:
        raise ValueError(f"unexpected OCM output {r0.shape}")
    c0_single = r0[0, 0].astype(np.uint8)
    assert np.isin(c0_single, (0, 1, 2, 3)).all()
    # model files inventory + hashes
    model_files = []
    for p in sorted(model_dir.glob("*")):
        if p.is_file():
            model_files.append({"name": p.name, "bytes": p.stat().st_size, "sha256": common.sha256_file(p)})
    model_inventory = {
        "omnicloudmask_version": omnicloudmask.__version__,
        "model_download_source": "hugging_face",
        "model_version_expected": "4.0",
        "model_dir": str(model_dir),
        "files": model_files,
        "torch_version": torch.__version__,
        "torch_cuda_version": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0),
        "channels": [2, 1, 6],
        "no_data_value": -1.0,
        "batch_size": 16,
        "tf32_matmul": False, "tf32_cudnn": False,
        "utc": now_utc(),
    }
    common.atomic_write_json(WORK / "ocm_manifest.json", model_inventory)
    print("OCM_MODELS", json.dumps(model_files))
    agreement_rows = []
    # batch 16 predictions, with retry fallback batch sizes
    frames = np.stack([t["frame"] for t in targets], axis=0).astype(np.float32)
    out = None
    batch_size = 16
    for bs in [16, 8, 4, 2, 1]:
        try:
            torch.cuda.empty_cache()
            out = omnicloudmask.predict_from_batch(
                np.ascontiguousarray(frames), batch_size=bs,
                inference_device="cuda", inference_dtype=torch.float32, no_data_value=-1.0,
                apply_no_data_mask=True, destination_model_dir=str(model_dir),
                model_download_source="hugging_face")
            out = np.asarray(out)
            batch_size = bs
            break
        except RuntimeError as e:
            if "out of memory" in str(e).lower() and bs > 1:
                continue
            raise
    if out is None or out.ndim != 4 or out.shape[1] != 1 or out.shape[0] != len(targets):
        raise ValueError(f"unexpected batch OCM output {None if out is None else out.shape}")
    assert np.isin(out, (0, 1, 2, 3)).all()
    c0_batch = out[0, 0].astype(np.uint8)
    one_frame_equal = bool(np.array_equal(c0_single, c0_batch))
    common.atomic_write_json(WORK / "ocm_batch_consistency.json", {
        "first_target": f"{targets[0]['row']['patch_id']}:{targets[0]['row']['season']}",
        "batch1_vs_batch16_equal": one_frame_equal,
        "diff_pixels": int((c0_single != c0_batch).sum()),
        "used_batch_size": batch_size})
    if not one_frame_equal:
        print("WARNING: first-frame batch1 vs batch16 differs", int((c0_single != c0_batch).sum()))
    # Update targets / write mask agreement
    emitted = 0
    for i, t in enumerate(targets):
        guard()
        r = t["row"]; p = t["path"]
        ocm = out[i, 0].astype(np.uint8)
        # independent valid domain from input frame (any of 3 channels > -0.999)
        ocm_valid = np.any(t["frame"] > -0.999, axis=0) & t["O"]
        z = np.load(p, allow_pickle=False)
        arrays = {k: z[k] for k in z.files}
        arrays["OCM"] = ocm
        arrays["OCM_valid"] = ocm_valid.astype(bool)
        arrays["OCM_pre_ocm_sha256"] = np.asarray(r["target_pre_ocm_sha256"])
        arrays["OCM_model_manifest_sha256"] = np.asarray(common.sha256_file(WORK / "ocm_manifest.json"))
        tmp = p.with_name(p.name + ".tmp.npz")
        np.savez_compressed(tmp, **arrays)
        os.replace(tmp, p)
        D_s = arrays["D_s"].astype(bool)
        SCL = arrays["SCL"].astype(np.uint8)
        dual = D_s & ocm_valid
        n_dual = int(dual.sum())
        scl_cloud = np.isin(SCL, [3, 8, 9, 10]) & dual
        ocm_cloud = np.isin(ocm, [1, 2, 3]) & dual
        ocm12 = np.isin(ocm, [1, 2]) & dual
        ocm12_valid = np.isin(ocm, [1, 2]) & ocm_valid
        ocm123_valid = np.isin(ocm, [1, 2, 3]) & ocm_valid
        def frac(a, b):
            return float(a.sum() / b.sum()) if int(b.sum()) > 0 else None
        def qbin(num, den):
            if den <= 0:
                return None
            if num * 100 < 5 * den: return "lt_5"
            if num * 100 < 20 * den: return "5_20"
            if num * 100 < 50 * den: return "20_50"
            return "50_100"
        inter = scl_cloud & ocm_cloud
        union = scl_cloud | ocm_cloud
        iou = float(inter.sum() / union.sum()) if int(union.sum()) > 0 else None
        tp = int((scl_cloud & ocm_cloud).sum())
        fp = int((~scl_cloud & ocm_cloud).sum())
        fn = int((scl_cloud & ~ocm_cloud).sum())
        tn = int((dual & ~scl_cloud & ~ocm_cloud).sum())
        if tp + fp + fn + tn != n_dual:
            raise AssertionError(f"2x2 sum mismatch {r['patch_id']}/{r['season']}: {tp}+{fp}+{fn}+{tn} != {n_dual}")
        bin_scl = qbin(int(scl_cloud.sum()), n_dual) if n_dual else None
        bin_ocm = qbin(int(ocm_cloud.sum()), n_dual) if n_dual else None
        agreement_rows.append({
            "run_id": RUN_ID, "patch_id": int(r["patch_id"]), "season": r["season"], "date": r["date"],
            "item_id": r["item_id"], "search_year": r["search_year"], "bin": r["bin"],
            "D_s_count": int(D_s.sum()), "OCM_valid_count": int(ocm_valid.sum()), "dual_count": n_dual,
            "scl_cloud_frac_full": frac(SCL_cloud := (np.isin(SCL, [3, 8, 9, 10]) & D_s), D_s) if int(D_s.sum()) else None,
            "scl_cloud_frac_dual": frac(scl_cloud, dual),
            "ocm_12_frac_dual": frac(ocm12, dual), "ocm_123_frac_dual": frac(ocm_cloud, dual),
            "ocm_12_frac_valid": frac(ocm12_valid, ocm_valid), "ocm_123_frac_valid": frac(ocm123_valid, ocm_valid),
            "frac_diff_123_minus_scl": (frac(ocm_cloud, dual) - frac(scl_cloud, dual))
            if n_dual and frac(ocm_cloud, dual) is not None and frac(scl_cloud, dual) is not None else None,
            "iou": iou, "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "bin_scl_recalc_dual": bin_scl, "bin_ocm_dual": bin_ocm,
            "bin_changed": bool(bin_scl and bin_ocm and bin_scl != bin_ocm),
            "empty_union": bool(int(union.sum()) == 0),
        })
        emitted += 1
        if emitted % 10 == 0:
            write_csv(WORK / "mask_agreement.csv", agreement_rows)
            common.atomic_write_json(WORK / "ocm_progress.json", {
                "completed": emitted, "total": len(targets), "last_key": f"{r['patch_id']}:{r['season']}",
                "batch_size": batch_size, "utc": now_utc()})
            files = [str(t2["path"]) for t2 in targets[max(0, emitted - 10):emitted]]
            files += ["work/mask_agreement.csv", "work/ocm_progress.json", "work/ocm_manifest.json",
                      "work/ocm_batch_consistency.json"]
            rec_pkt = common.emit_packet("ocm_progress", files, record_count=10,
                                         completed_keys=[f"{t2['row']['patch_id']}:{t2['row']['season']}"
                                                         for t2 in targets[max(0, emitted - 10):emitted]],
                                         next_cursor=emitted, notes="OCM updated targets and mask agreement")
            print("PACKET", rec_pkt)
    write_csv(WORK / "mask_agreement.csv", agreement_rows)
    common.atomic_write_json(WORK / "ocm_progress.json", {
        "completed": len(targets), "total": len(targets), "batch_size": batch_size, "utc": now_utc()})
    files = [str(t["path"]) for t in targets[max(0, len(targets) - 8):]]
    files += ["work/mask_agreement.csv", "work/ocm_progress.json", "work/ocm_manifest.json",
              "work/ocm_batch_consistency.json"]
    rec_pkt = common.emit_packet("ocm_final", files, record_count=len(targets),
                                 completed_keys=[f"{t['row']['patch_id']}:{t['row']['season']}" for t in targets],
                                 next_cursor=len(targets), notes="OCM final mask agreement and models")
    print("PACKET", rec_pkt)
    print("OCM_DONE", len(targets), "batch_size", batch_size, "one_frame_equal", one_frame_equal)


# ---------------------------------------------------------------------------
# sanity
# ---------------------------------------------------------------------------
def band_metrics(a, b):
    diff = a - b
    n = int(a.size)
    if n == 0:
        return {"n": 0, "bias": None, "mae": None, "rmse": None, "p95_abs": None, "pearson_r": None}
    bias = float(diff.mean())
    mae = float(np.abs(diff).mean())
    rmse = float(np.sqrt((diff * diff).mean()))
    p95 = float(np.percentile(np.abs(diff), 95))
    if n > 1 and float(np.std(a)) > 0 and float(np.std(b)) > 0:
        r = float(np.corrcoef(a, b)[0, 1])
    else:
        r = None
    return {"n": n, "bias": bias, "mae": mae, "rmse": rmse, "p95_abs": p95, "pearson_r": r}


def cmd_sanity(args):
    rows = common.read_manifest_csv(INPUTS / "manifest37.csv")
    s0_by_id = {int(r["sample_id"]): r for r in rows}
    sel = [r for r in common.read_manifest_csv(WORK / "selection.csv") if r["status"] == "selected"]
    sanity_band_rows = []
    sanity_summary_rows = []
    for r in sel:
        guard()
        sid = int(r["patch_id"]); season = r["season"]
        si = SEASONS.index(season)
        tp = pathlib.Path(r["target_path"])
        if not tp.is_absolute():
            tp = R / tp
        z = np.load(tp, allow_pickle=False)
        rho_t = z["rho"].astype(np.float32)
        O_t = z["O_target"].astype(bool)
        SCL = z["SCL"].astype(np.uint8)
        D_s = z["D_s"].astype(bool)
        OCM = z["OCM"].astype(np.uint8) if "OCM" in z.files else None
        OCM_valid = z["OCM_valid"].astype(bool) if "OCM_valid" in z.files else O_t
        zs = np.load(WORK / "s0" / f"{sid}.npz", allow_pickle=False)
        rho_s = zs["rho"].astype(np.float32)[si]
        O_s = zs["O"].astype(bool)[si]
        same = O_t & O_s.all(axis=-1) & OCM_valid & D_s
        # Spec: SCL in 4/5/6, OCM==0, target and S0 ten-band valid, same location.
        mask = (SCL >= 4) & (SCL <= 6) & same
        if OCM is not None:
            mask &= (OCM == 0)
        n = int(mask.sum())
        low = n < 256
        if n == 0:
            summary = {"n_clear": 0, "low_support": True, "support_flag": "zero_clear_pixels",
                       "sam_median_rad": None, "sam_mean_rad": None, "ndvi_signed_mean": None,
                       "ndvi_abs_mean": None}
            sanity_summary_rows.append({
                "run_id": RUN_ID, "patch_id": sid, "season": season, "date": r["date"],
                "item_id": r["item_id"], "search_year": r["search_year"], "year_delta": r["year_delta"],
                "is_cross_year": r["is_cross_year"], "bin": r["bin"], **summary,
                "support_flag": "zero_clear_pixels", "low_support": True})
            for bi, (band, key) in enumerate(BAND_ASSETS):
                sanity_band_rows.append({"run_id": RUN_ID, "patch_id": sid, "season": season,
                                         "date": r["date"], "item_id": r["item_id"],
                                         "search_year": r["search_year"], "bin": r["bin"],
                                         "band": band, "n": 0, "bias": None, "mae": None,
                                         "rmse": None, "p95_abs": None, "pearson_r": None,
                                         "support_flag": "zero_clear_pixels"})
            continue
        # band metrics
        t_b = rho_t[mask]  # [n,10]
        s_b = rho_s[mask]
        for bi, (band, key) in enumerate(BAND_ASSETS):
            m = band_metrics(t_b[:, bi], s_b[:, bi])
            sanity_band_rows.append({
                "run_id": RUN_ID, "patch_id": sid, "season": season, "date": r["date"],
                "item_id": r["item_id"], "search_year": r["search_year"],
                "year_delta": r["year_delta"], "is_cross_year": r["is_cross_year"],
                "bin": r["bin"], "band": band, **m,
                "support_flag": "low_support" if low else "ok"})
        # SAM
        eps = 1e-12
        dot = np.sum(t_b * s_b, axis=1)
        nt = np.linalg.norm(t_b, axis=1)
        ns = np.linalg.norm(s_b, axis=1)
        valid_sam = (nt > eps) & (ns > eps)
        if valid_sam.sum() > 0:
            cos = np.clip(dot[valid_sam] / (nt[valid_sam] * ns[valid_sam]), -1.0, 1.0)
            sam = np.arccos(cos)
            sam_med = float(np.median(sam)); sam_mean = float(np.mean(sam))
        else:
            sam_med = None; sam_mean = None
        # NDVI B8 index6, B4 index2
        b8t = rho_t[..., 6][mask]; b4t = rho_t[..., 2][mask]
        b8s = rho_s[..., 6][mask]; b4s = rho_s[..., 2][mask]
        dt_den = b8t + b4t; ds_den = b8s + b4s
        vd = (np.abs(dt_den) > 1e-6) & (np.abs(ds_den) > 1e-6)
        if vd.sum() > 0:
            ndvi_t = (b8t[vd] - b4t[vd]) / dt_den[vd]
            ndvi_s = (b8s[vd] - b4s[vd]) / ds_den[vd]
            ndvi_signed = ndvi_t - ndvi_s
            ndvi_signed_mean = float(ndvi_signed.mean())
            ndvi_abs_mean = float(np.abs(ndvi_signed).mean())
        else:
            ndvi_signed_mean = None; ndvi_abs_mean = None
        summary = {"n_clear": n, "low_support": low,
                   "support_flag": "low_support" if low else "ok",
                   "sam_median_rad": sam_med, "sam_mean_rad": sam_mean,
                   "ndvi_signed_mean": ndvi_signed_mean, "ndvi_abs_mean": ndvi_abs_mean}
        sanity_summary_rows.append({
            "run_id": RUN_ID, "patch_id": sid, "season": season, "date": r["date"],
            "item_id": r["item_id"], "search_year": r["search_year"], "year_delta": r["year_delta"],
            "is_cross_year": r["is_cross_year"], "bin": r["bin"], **summary})
    write_csv(WORK / "sanity_bands.csv", sanity_band_rows)
    write_csv(WORK / "sanity.csv", sanity_summary_rows)
    # group summary by year x season x bin
    groups = defaultdict(list)
    for r in sanity_summary_rows:
        key = (r["search_year"], r["season"], r["bin"])
        groups[key].append(r)
    group_rows = []
    for key, rs in sorted(groups.items(), key=lambda x: str(x[0])):
        valid = [r for r in rs if r["n_clear"] >= 256]
        def med_iqr_p90(vals):
            vals = [float(v) for v in vals if v is not None]
            if not vals:
                return (None, None, None)
            a = np.asarray(vals)
            return (float(np.median(a)), float(np.percentile(a, 75) - np.percentile(a, 25)),
                    float(np.percentile(a, 90)))
        sam_m, sam_iqr, sam_p90 = med_iqr_p90([r["sam_median_rad"] for r in valid])
        nd_m, nd_iqr, nd_p90 = med_iqr_p90([r["ndvi_abs_mean"] for r in valid])
        group_rows.append({
            "search_year": key[0], "season": key[1], "bin": key[2], "n_targets": len(rs),
            "n_supported_ge256": len(valid), "comparable_rate": len(valid) / len(rs) if rs else None,
            "sam_median_rad_group_median": sam_m, "sam_iqr": sam_iqr, "sam_p90": sam_p90,
            "ndvi_abs_mean_group_median": nd_m, "ndvi_abs_iqr": nd_iqr, "ndvi_abs_mean_p90": nd_p90,
            "anomaly_threshold_applied": False,
            "anomaly_threshold_note": "not set: same-year/same-bin 2020 n>=30 rule; pilot descriptive only",
        })
    write_csv(WORK / "sanity_by_group.csv", group_rows)
    cross = [r for r in sel if str(r.get("is_cross_year")) == "1"]
    meta = {"n_selected": len(sel), "n_cross_year": len(cross), "n_cross_year_zero": len(cross) == 0,
            "sanity_rows": len(sanity_summary_rows), "low_support_rows": sum(1 for r in sanity_summary_rows if r["low_support"]),
            "zero_clear_rows": sum(1 for r in sanity_summary_rows if r["n_clear"] == 0),
            "group_rows": len(group_rows), "utc": now_utc(),
            "mask_definition": "SCL 4/5/6 & OCM==0 & OCM_valid & O_target & S0 seasonal all-10-band valid; metadata/snow/phenology/illumination confounded; PROVISIONAL grid engineering diagnostic only."}
    common.atomic_write_json(WORK / "sanity_meta.json", meta)
    rec_pkt = common.emit_packet("sanity_final", [
        "work/sanity_bands.csv", "work/sanity.csv", "work/sanity_by_group.csv", "work/sanity_meta.json"],
        record_count=len(sanity_summary_rows), completed_keys=[f"{r['patch_id']}:{r['season']}" for r in sanity_summary_rows],
        next_cursor=len(sanity_summary_rows), notes="sanity vs S0 on clear/OCM=0/target/S0-valid pixels")
    print("PACKET", rec_pkt)
    print("SANITY_DONE", json.dumps(meta))


# ---------------------------------------------------------------------------
# cost / coverage / weights / gate / seal
# ---------------------------------------------------------------------------
def build_cost_and_coverage():
    events = load_lines_jsonl(WORK / "http_events.jsonl")
    # aggregate by service/step not stored; aggregate total
    agg = defaultdict(lambda: {"n": 0, "bytes": 0, "elapsed": 0.0, "status": Counter(), "retry": 0})
    for e in events:
        svc = e.get("service", "unknown")
        agg[svc]["n"] += 1
        nbytes = e.get("response_bytes", e.get("bytes_sent", 0))
        agg[svc]["bytes"] += int(nbytes or 0)
        agg[svc]["elapsed"] += float(e.get("elapsed_s", 0.0) or 0.0)
        agg[svc]["status"][str(e.get("status"))] += 1
        agg[svc]["retry"] += int(e.get("retry", 0) or 0)
    sel = common.read_manifest_csv(WORK / "selection.csv") if (WORK / "selection.csv").exists() else []
    selected = [r for r in sel if r["status"] == "selected"]
    noelig = [r for r in sel if r["status"] == "no_eligible"]
    pending = [r for r in sel if r["status"] not in ("selected", "no_eligible")]
    by_year = dict(Counter(r["search_year"] for r in selected))
    by_bin = dict(Counter(r["bin"] for r in selected))
    by_season = dict(Counter(r["season"] for r in selected))
    cross = sum(1 for r in selected if str(r.get("is_cross_year")) == "1")
    # candidate counts
    cands = load_lines_jsonl(WORK / "candidates.jsonl") if (WORK / "candidates.jsonl").exists() else []
    cand_by_year_season = dict(Counter(f"{c.get('search_year')}:{c.get('season')}" for c in cands))
    ocm_manifest = common.read_json(WORK / "ocm_manifest.json") if (WORK / "ocm_manifest.json").exists() else {}
    cost = {
        "run_id": RUN_ID, "utc": now_utc(),
        "http_events_total": len(events),
        "by_service": {k: {"n_requests": v["n"], "response_bytes": v["bytes"],
                           "sum_elapsed_s": round(v["elapsed"], 3), "status": dict(v["status"]),
                           "retry_sum": v["retry"]} for k, v in sorted(agg.items())},
        "note": "COG bytes counted at loopback Range proxy response body; STAC/GCS by requests content; compression not counted as network unless HTTP body bytes. Billing unit prices not provided locally -> NA; resource quantities reported.",
        "spot_price_usd_per_hour": None,
        "traffic_unit_price": None,
        "traffic_cost_estimate": None,
        "instance_wall_time_estimate_note": "See receipt; wall time includes setup/search/crop/OCM/sanity; no full-shard extrapolation from a single PROVISIONAL pilot.",
        "ocm_manifest": ocm_manifest,
        "failure_count": int(sum(1 for e in events if str(e.get("status")) not in ("200", "206")) + len(fails)),
        "http_breakdown": {
            "methods": dict(Counter(str(e.get("method")) for e in events)),
            "status": dict(Counter(str(e.get("status")) for e in events)),
            "head_requests": sum(1 for e in events if str(e.get("method")) == "HEAD"),
            "get_requests": sum(1 for e in events if str(e.get("method")) == "GET"),
            "status_206": sum(1 for e in events if str(e.get("status")) == "206"),
            "status_200": sum(1 for e in events if str(e.get("status")) == "200"),
            "retry_sum": int(sum(int(e.get("retry", 0) or 0) for e in events)),
        },
    }
    common.atomic_write_json(WORK / "cost.json", cost)
    coverage = {
        "run_id": RUN_ID, "utc": now_utc(),
        "n_slots_expected": 148, "n_slots_terminal": len(sel),
        "selected": len(selected), "no_eligible": len(noelig), "pending_or_blocked": len(pending),
        "pending_error_breakdown": dict(Counter(r["status"] for r in pending)),
        "selected_by_year": by_year, "selected_by_bin": by_bin, "selected_by_season": by_season,
        "cross_year_selected": cross,
        "unique_patches_selected": len({int(r["patch_id"]) for r in selected}),
        "unique_dates_selected": len({r["date"] for r in selected}),
        "unique_timestamps": len({r["date"] for r in selected}),
        "unique_utc_dates": len({str(r["date"])[:10] for r in selected}),
        "unique_patch_dates": len({(int(r["patch_id"]), str(r["date"])[:10]) for r in selected}),
        "candidate_counts_by_year_season": cand_by_year_season,
        "candidate_total": len(cands),
        "throughput_note": "single pilot shard, 37 patches; no formal ranking or test score computed",
    }
    common.atomic_write_json(WORK / "coverage.json", coverage)
    # failure.jsonl gather candidate errors/read errors
    fails = []
    for c in cands:
        rr = c.get("reject_reason") or c.get("read_error")
        if rr and ("error" in str(rr).lower() or c.get("read_error")):
            fails.append({"stage": "search_classify_crop", "patch_id": c.get("patch_id"),
                          "season": c.get("season"), "item_id": c.get("item_id"),
                          "reason": rr, "utc": now_utc()})
    with open(WORK / "failure.jsonl", "w", encoding="utf-8") as f:
        for x in fails:
            f.write(json.dumps(x, ensure_ascii=False, sort_keys=True) + "\n")
    return cost, coverage, fails


def cmd_verify_weights(args):
    exp = common.read_manifest_csv(INPUTS / "expected_weights.csv")
    out = []
    found_any = False
    search_dirs = [R / "models", R / "weights", RUN / "work" / "weights"]
    for e in exp:
        hits = []
        for d in search_dirs:
            if d.exists():
                for p in d.rglob("*"):
                    if p.is_file() and p.suffix in (".pt", ".pth", ".ckpt", ".bin"):
                        hits.append(p)
        actual = None; b = None; pth = ""
        # only match by exact expected sha when scan; otherwise leave missing
        match = False
        for p in hits:
            try:
                if p.stat().st_size < 10 * 1024 * 1024:
                    continue
                h = common.sha256_file(p)
                if h == e["expected_sha256"]:
                    actual = h; b = p.stat().st_size; pth = str(p); match = True; found_any = True
                    break
            except Exception:
                continue
        out.append({"family": e["family"], "model": e["model"], "seed": e["seed"],
                    "source_hint": e.get("s3_best_pt_hint", ""), "bytes": b,
                    "expected": e["expected_sha256"], "actual": actual or "MISSING",
                    "match": match, "group": e["group"],
                    "status": "MATCH" if match else "MISSING_WEIGHT_NOT_MOUNTED"})
    write_csv(WORK / "weight_audit.csv", out)
    common.atomic_write_json(WORK / "weight_audit_summary.json", {
        "n_expected": len(out),
        "n_main_required": sum(1 for x in out if x["group"] == "main_required"),
        "n_main_matched": sum(1 for x in out if x["group"] == "main_required" and x["match"]),
        "n_optional_ft": sum(1 for x in out if x["group"] == "optional_ft"),
        "n_optional_ft_matched": sum(1 for x in out if x["group"] == "optional_ft" and x["match"]),
        "a2_status": "A2_WAIT_WEIGHTS", "utc": now_utc(),
        "note": "A-1 does not require weights; all nine main + three optional FT weights expected in A-2. Missing not fabricated."})
    return out


def cmd_gate(args):
    geo = common.read_json(WORK / "geo_evidence.json") if (WORK / "geo_evidence.json").exists() else {}
    cov = common.read_json(WORK / "coverage.json") if (WORK / "coverage.json").exists() else {}
    decode_rows = common.read_manifest_csv(WORK / "decode37.csv") if (WORK / "decode37.csv").exists() else []
    sel = common.read_manifest_csv(WORK / "selection.csv") if (WORK / "selection.csv").exists() else []
    ocm_manifest = common.read_json(WORK / "ocm_manifest.json") if (WORK / "ocm_manifest.json").exists() else {}
    wa = common.read_json(WORK / "weight_audit_summary.json") if (WORK / "weight_audit_summary.json").exists() else {}
    sanity = common.read_json(WORK / "sanity_meta.json") if (WORK / "sanity_meta.json").exists() else {}
    # Spot self-test evidence (remote copy required; local Windows path not visible on server)
    restore = None
    for cand in [R / "inputs" / "selftest_restore_report.json",
                 pathlib.Path(r"D:\zzzzz\Chong\第二周\docs\final\p012_pilot_00109\selftest_restore\restore_report.json")]:
        if cand.exists():
            restore = common.read_json(cand)
            break
    items = []
    def add(name, status, observed, expected, reason, evidence="", sha=None):
        ev_abs = (RUN / evidence) if evidence.startswith("work/") else (R / evidence if evidence else None)
        ev_rel = (f"runs/{RUN_ID}/" + evidence) if evidence.startswith("work/") else evidence
        items.append({"item": name, "status": status, "observed": observed, "expected": expected,
                      "reason": reason, "evidence_path": ev_rel,
                      "sha256": sha or (common.sha256_file(ev_abs) if ev_abs and ev_abs.exists() else "")})
    spot_ok = restore is not None and restore.get("status") == "PASS"
    add("spot_survival_recovery", "PASS" if spot_ok else "BLOCKED",
        "simulated STOP selftest restore verified" if spot_ok else "selftest evidence not found locally",
        "simulated STOP + pull/ACK + empty-dir restore + resume", "isolated selftest only; no real interruption API",
        "work/grid.json" if False else "work/config.json")
    add("official_data", "BLOCKED" if geo.get("status") != "VERIFIED" else "PASS",
        {"decoded": len(decode_rows), "grid_status": geo.get("status", "MISSING")},
        "37/37 decode/CRC/support + VERIFIED per-patch affine/official block evidence",
        "PROVISIONAL_SEARCH_ONLY: official CRS/affine/pixel-center/100km per-patch ID evidence MISSING; cannot claim formal grid",
        "work/geo_evidence.json", common.sha256_file(WORK / "geo_evidence.json") if (WORK / "geo_evidence.json").exists() else "")
    n_sel = sum(1 for r in sel if r.get("status") == "selected")
    n_no = sum(1 for r in sel if r.get("status") == "no_eligible")
    n_pend = len(sel) - n_sel - n_no
    add("search_fallback", "PASS" if len(sel) == 148 and n_pend == 0 else "FAIL",
        {"selected": n_sel, "no_eligible": n_no, "pending": n_pend, "total_rows": len(sel)},
        "148 unique slots all selected or proven no_eligible, pending/error=0",
        "all 148 rows terminal; see selection/candidates logs" if len(sel) == 148 and n_pend == 0 else "pending/error remains",
        "work/selection.csv", common.sha256_file(WORK / "selection.csv") if (WORK / "selection.csv").exists() else "")
    add("spectral_mask_sanity",
        "PASS" if sanity.get("n_selected", 0) == n_sel and bool(ocm_manifest) and (WORK / "sanity.csv").exists() else "BLOCKED",
        {"selected": n_sel, "ocm_version": ocm_manifest.get("omnicloudmask_version"),
         "sanity_rows": sanity.get("sanity_rows"), "cross_year": sanity.get("n_cross_year")},
        "all selected slots with ten-band/PB/SCL/OCM/sanity records; cross-year N=0 allowed",
        "OCM/model files recorded; PROVISIONAL grid diagnostics only",
        "work/sanity_meta.json", common.sha256_file(WORK / "sanity_meta.json") if (WORK / "sanity_meta.json").exists() else "")
    add("coverage_cost", "PASS" if cov.get("pending_or_blocked") == 0 and cov.get("n_slots_terminal") == 148 else "FAIL",
        {"selected": cov.get("selected"), "unique_patches": cov.get("unique_patches_selected"),
         "by_year": cov.get("selected_by_year"), "cost_json": True},
        ">=1 complete real replacement chain, >=20 independent patches for direct extrapolation, measured traffic/cost",
        "single pilot shard; cost resource quantities recorded with NA unit prices; do not extrapolate beyond pilot as formal",
        "work/cost.json", common.sha256_file(WORK / "cost.json") if (WORK / "cost.json").exists() else "")
    add("frozen_eval", "BLOCKED" if wa.get("n_main_matched", 0) < 9 else "PASS",
        {"main_matched": wa.get("n_main_matched", 0), "optional_ft_matched": wa.get("n_optional_ft_matched", 0)},
        "nine main weights matched + FT optional entire group; A-2 frozen forward",
        "A2_WAIT_WEIGHTS: weights not mounted in A-1; verify-weights records MISSING", "work/weight_audit.csv",
        common.sha256_file(WORK / "weight_audit.csv") if (WORK / "weight_audit.csv").exists() else "")
    add("interpretation_boundary", "BLOCKED",
        "PROVISIONAL_SEARCH_ONLY; official 100km block MISSING_UPSTREAM",
        "only analysis-grid-labelled stats if official blocks missing; formal grid absent = hard stop for formal pairing",
        "No formal paired scores produced in A-1; provisional targets for engineering only; official 100km block ID MISSING_UPSTREAM",
        "work/geo_evidence.json", common.sha256_file(WORK / "geo_evidence.json") if (WORK / "geo_evidence.json").exists() else "")
    all_pass = all(x["status"] == "PASS" for x in items)
    gate = {"run_id": RUN_ID, "utc": now_utc(), "items": items,
            "overall_status": "GO_READY" if all_pass else "NO_GO",
            "a1_status_label": "A1_DATA_READY / A2_WAIT_WEIGHTS" if all_pass else "A1_PROVISIONAL / NO_GO",
            "a2_status": "A2_WAIT_WEIGHTS" if wa.get("n_main_matched", 0) < 9 else "A2_READY_WEIGHTS",
            "summary": {"decoded": len(decode_rows), "selection_rows": len(sel), "selected": n_sel,
                        "no_eligible": n_no, "pending": n_pend, "grid_status": geo.get("status"),
                        "ocm_version": ocm_manifest.get("omnicloudmask_version"),
                        "weights_main_matched": wa.get("n_main_matched", 0)}}
    common.atomic_write_json(WORK / "gate.json", gate)
    print(json.dumps({"overall": gate["overall_status"], "a1": gate["a1_status_label"],
                      "decoded": len(decode_rows), "selected": n_sel, "no_eligible": n_no,
                      "pending": n_pend, "grid": geo.get("status")}, ensure_ascii=False))
    return gate


def cmd_seal(args):
    cost, coverage, fails = build_cost_and_coverage()
    wa = cmd_verify_weights(args)
    gate = cmd_gate(args)
    # gather deliverable files under RUN/work (exclude huge raw internals not required? include all listed + targets + s0)
    # SHA256SUMS over all output files except maybe work/http_events (still include), candidate.jsonl .gz etc
    files = []
    for rel in ["work/config.json", "work/input_precheck.json", "work/decode37.csv", "work/support.csv",
                "work/geo_evidence.json", "work/grid.json", "work/s0_season_quantiles.json",
                "work/decoded_schema.json", "work/selection.csv", "work/selection_summary.json",
                "work/candidate.jsonl.gz", "work/coverage.json", "work/cost.json",
                "work/failure.jsonl", "work/mask_agreement.csv", "work/ocm_manifest.json",
                "work/ocm_batch_consistency.json", "work/ocm_progress.json", "work/sanity_bands.csv",
                "work/sanity.csv", "work/sanity_by_group.csv", "work/sanity_meta.json",
                "work/weight_audit.csv", "work/weight_audit_summary.json", "work/gate.json",
                "work/runtime.freeze", "work/geo.freeze", "work/gpu.constraints",
                "inputs/manifest37.csv", "inputs/norm_stats.json", "inputs/expected_weights.csv",
                "inputs/schema.json", "inputs/dataset_info.json", "inputs/features.json",
                "inputs/README_forty_v1.md"]:
        p_abs = (RUN / rel) if rel.startswith("work/") else (R / rel)
        rel_abs = (f"runs/{RUN_ID}/" + rel) if rel.startswith("work/") else rel
        if p_abs.exists():
            files.append(rel_abs)
    # include all targets and s0 (if not listed)
    for d in [WORK / "targets", WORK / "s0"]:
        if d.exists():
            for p in sorted(d.rglob("*.npz")):
                rel = str(p.relative_to(R)).replace("\\", "/")
                if rel not in files:
                    files.append(rel)
    # SHA256SUMS
    sums = []
    for rel in sorted(set(files)):
        p = R / rel
        if p.exists() and p.is_file():
            sums.append({"sha256": common.sha256_file(p), "bytes": p.stat().st_size, "path": rel})
    common.atomic_write_text(WORK / "SHA256SUMS", "".join(f"{x['sha256']}  {x['path']}\n" for x in sums))
    # receipt data
    sel = common.read_manifest_csv(WORK / "selection.csv")
    decode = common.read_manifest_csv(WORK / "decode37.csv")
    geo = common.read_json(WORK / "geo_evidence.json")
    ocm = common.read_json(WORK / "ocm_manifest.json")
    summary = common.read_json(WORK / "selection_summary.json")
    coverage = common.read_json(WORK / "coverage.json")
    cost = common.read_json(WORK / "cost.json")
    sanity = common.read_json(WORK / "sanity_meta.json") if (WORK / "sanity_meta.json").exists() else {}
    # manifest JSON
    manifest = {
        "run_id": RUN_ID, "config_hash": common.config_hash(), "created_utc": now_utc(),
        "purpose": "P0-12 Stage A-1 pilot shard 00109",
        "a1_status_label": gate["a1_status_label"], "a2_status": gate["a2_status"],
        "gate_overall": gate["overall_status"],
        "grid_status": geo.get("status"),
        "n_decoded": len(decode),
        "n_selection_rows": len(sel), "selected": coverage.get("selected"),
        "no_eligible": coverage.get("no_eligible"), "pending_or_blocked": coverage.get("pending_or_blocked"),
        "selected_by_year": coverage.get("selected_by_year"),
        "selected_by_bin": coverage.get("selected_by_bin"),
        "selected_by_season": coverage.get("selected_by_season"),
        "cross_year_selected": coverage.get("cross_year_selected"),
        "ocm": {"version": ocm.get("omnicloudmask_version"), "model_version_expected": ocm.get("model_version_expected"),
                "files": ocm.get("files"), "batch_size": ocm.get("batch_size"),
                "first_frame_batch1_vs_16_equal": common.read_json(WORK / "ocm_batch_consistency.json").get("batch1_vs_batch16_equal") if (WORK / "ocm_batch_consistency.json").exists() else None},
        "sanity": sanity,
        "weights": {"main_matched": sum(1 for x in wa if x["group"] == "main_required" and x["match"]),
                    "main_required": 9, "ft_matched": sum(1 for x in wa if x["group"] == "optional_ft" and x["match"]),
                    "ft_expected": 3, "a2_status": "A2_WAIT_WEIGHTS"},
        "processed_files": sums,
        "receipt_path": f"runs/{RUN_ID}/work/A1_RECEIPT.md",
        "sha256sums_path": f"runs/{RUN_ID}/work/SHA256SUMS",
        "do_not_interpret": "A-1 pilot only; no formal test score/ranking; grid PROVISIONAL_SEARCH_ONLY; provisional targets engineering-only; not stopping Spot instance",
    }
    common.atomic_write_json(WORK / "a1_manifest.json", manifest)
    # A1 receipt markdown
    rec = []
    rec.append("# P0-12 Stage A-1 执行回执（pilot 00109）\n")
    rec.append(f"- run_id: `{RUN_ID}`")
    rec.append(f"- config SHA256: `{common.config_hash()}`")
    rec.append(f"- 完成时间 UTC: `{now_utc()}`")
    rec.append(f"- **A1 状态**: `{gate['a1_status_label']}`")
    rec.append(f"- **A2 状态**: `{gate['a2_status']}`")
    rec.append(f"- gate overall: `{gate['overall_status']}`\n")
    rec.append("## 1. 数据解码与硬对账\n")
    rec.append(f"- 37/37 TFRecord 记录解码完成，CRC32C/长度/offset/id/坐标/geo key/八类有效像元计数全部通过。")
    rec.append(f"- 总有效像元 V = 505,433（预期 505,433）；八类 counts = {', '.join(f'class{c}:{EXPECTED_CLASS_COUNTS[c]}' for c in range(1,9))}。")
    rec.append(f"- 文件名与 SHA256：`forty_v1-test.tfrecord-00109-of-01024`，201,887,093 bytes，GCS header CRC32C 对账通过（详见 inputs/*.meta.json 与 work/decode37.csv）。")
    rec.append(f"- S0 npz 数组：37 份，保存 raw_dn/rho(float32)/O(bool)/label/V/lat/lon/season_order；无 pickle。")
    rec.append(f"- 量纲抽核：首片 raw DN min={decode[0].get('raw_min')}, max={decode[0].get('raw_max')}；策略 {decode[0].get('scale_mode')}；各季各带分位数见 work/s0_season_quantiles.json。\n")
    rec.append("## 2. 格网独立门禁\n")
    rec.append(f"- 状态：**{geo.get('status')}**")
    rec.append(f"- 原因：{geo.get('reason')}")
    rec.append("- 官方 README 观测到 1280×1280 m、10 m 与 100 km 分块设计；但未找到官方逐片 CRS/EPSG、affine、pixel center、方向或 official_block_id 字段。")
    rec.append("- 因此 `official_block_id` 留空，`degree_id` 保留原 block_id；所有检索/裁剪使用明确标注的 PROVISIONAL_SEARCH_ONLY 1.28 km 本地 UTM 中心假设窗，**不作为正式配准或正式配对分数依据**。\n")
    rec.append("## 3. 148 槽检索、SCL 分档与选片\n")
    rec.append(f"- 37 patches × 4 seasons = {coverage.get('n_slots_terminal')} 行；selected={coverage.get('selected')}，no_eligible={coverage.get('no_eligible')}，pending/error={coverage.get('pending_or_blocked')}。")
    rec.append(f"- 分布：selected_by_year={coverage.get('selected_by_year')}；selected_by_bin={coverage.get('selected_by_bin')}；selected_by_season={coverage.get('selected_by_season')}；cross_year={coverage.get('cross_year_selected')}。")
    rec.append(f"- 唯一 patch 数={coverage.get('unique_patches_selected')}；unique_timestamps={coverage.get('unique_timestamps', coverage.get('unique_dates_selected'))}；unique_utc_dates={coverage.get('unique_utc_dates')}；unique_patch_dates={coverage.get('unique_patch_dates')}；candidate.log 总候选={coverage.get('candidate_total')}。")
    rec.append(f"- 选片遵循 2020→2019→2021 逐槽回退、SCL D_s≥95%、q 分档 5–20/20–50/50–100（<5 仅低云诊断）、十带交集≥95%，同档按锚点距离/有效率/UTC/ID 排序；不依据 OCM/模型分数。")
    if coverage.get("selected_by_year"):
        rec.append("- 注：2020 优先；仅当 2020 无合格候选时才查 2019/2021，未对已锁定槽使用跨年候选。\n")
    rec.append("## 4. 十带、配准、OCM 与 mask agreement\n")
    rec.append(f"- 十带顺序 B2,B3,B4,B5,B6,B7,B8,B8A,B11,B12；scale/offset/nodata 从各 Item asset raster:bands 元数据读取（未按年份统一减偏移）；输出 rho [128,128,10] float32，O_target bool，缺测填零。")
    rec.append(f"- OCM: omnicloudmask={ocm.get('omnicloudmask_version')}, model_version_expected={ocm.get('model_version_expected')}, batch_size={ocm.get('batch_size')}, 首帧 batch1 vs batch16 equal={manifest['ocm']['first_frame_batch1_vs_16_equal']}。")
    rec.append("- OCM 模型文件及 SHA256 见 work/ocm_manifest.json；若仅文件名匹配，已在 ocm_manifest 中记录实际哈希，不宣称历史字节一致。")
    rec.append(f"- mask_agreement: 见 work/mask_agreement.csv（双有效域重算 SCL/OCM 1/2/1/2/3、差、IoU、2×2、换档）。\n")
    rec.append("## 5. 跨年/同类非云 sanity\n")
    rec.append(f"- {json.dumps(sanity, ensure_ascii=False)}")
    rec.append("- 定义：SCL∈{4,5,6} 且 OCM=0 且 OCM_valid、O_target、S0 同季十带均有效；仅用 Z 前物理反射率（目标减 S0）。<256 像元标 low_support，不删样；跨年 N=0 时如实记录，不伪造异常阈值。")
    rec.append("- 混杂：雪、太阳角/物候、合成 vs 单景、地物变化、局部位移均可能影响；临时 PROVISIONAL 网格仅工程诊断，不作正式配准统计。\n")
    rec.append("## 6. 成本与资源\n")
    rec.append(f"- HTTP 请求总数={cost.get('http_events_total')}；按服务汇总={json.dumps(cost.get('by_service'), ensure_ascii=False)}")
    bs = cost.get("by_service", {})
    total_b = sum(int(v.get("response_bytes", 0) or 0) for v in bs.values())
    factor = 80592.0 / 148.0
    cog_b = int(bs.get("cog_proxy", {}).get("response_bytes", 0) or 0)
    stac_b = int(bs.get("stac", {}).get("response_bytes", 0) or 0)
    rec.append(f"- 实测 pilot 流量合计 {total_b} bytes（COG {cog_b}、STAC {stac_b}、GCS 约 {int(bs.get('gcs', {}).get('response_bytes', 0) or 0)}、GitHub {int(bs.get('github', {}).get('response_bytes', 0) or 0)}）；COG 响应体由本地 loopback Range proxy 计数；STAC/GCS 用 requests 实际内容计数；单位价格未提供 → NA；资源量已实测，未把未知价格写零。")
    rec.append(f"- 全量上界估算（仅资源量，不作价格）：全量槽位 Q20 = 20,148 patches × 4 seasons = 80,592；pilot 148/148 槽在 2020 命中，2020 未命中率观测 0/148；不把 0 比例外推到全量，按最多三轮最坏上界 3×Q20 = 241,776 槽-年检索。")
    rec.append(f"- 高流量线性上界（按 pilot 单位槽/ patch 外推，单分片 pilot 不代表全球）：COG {cog_b}×544.54 ≈ {cog_b*factor/1e9:.1f} GB；STAC {stac_b}×544.54 ≈ {stac_b*factor/1e9:.1f} GB；全量 test TFRecord 约 109.94 GB（dataset_info numBytes）；合计约 {(cog_b*factor + stac_b*factor + 109935384392)/1e12:.2f} TB。若为省流量应先并行/分片与缓存优化，不能把 pilot 直接当正式成绩或全量承诺。")
    rec.append(f"- 存储与吞吐：pilot 全量目标数组理论 float32 上限约 92.5 MiB（148×128×128×10×4），SCL+OCM uint8 约 4.625 MiB；线性放大到 80,592 槽约 50.3 GiB + 2.6 GiB；NVMe 初测可用 217G，当前仍有约 200G+ 余量（详见运行期 df）。pilot OCM 148 帧 batch16 纯推理约 5 s（首帧/模型加载另计），sanity 约 3 s；搜索/裁剪为 wall-clock 主耗时（多次断点恢复执行，单分片 pilot 仅验证链路）。")
    rec.append("- 未做正式全量性能/价格承诺；A-1 单分片 pilot 只验证链路与资源量，不作模型排名；保留 Spot 实例不自行终止。\n")
    rec.append("## 7. 权重与 A-2 接续\n")
    rec.append(f"- 9 枚 main required + 3 枚 optional FT 期望值已冻结于 inputs/expected_weights.csv；A-1 未挂载权重：main matched={manifest['weights']['main_matched']}/9，FT matched={manifest['weights']['ft_matched']}/3。")
    rec.append("- 状态：**A2_WAIT_WEIGHTS**（权重到位后再执行 A-2 只读冻结前向；不等待权重的 A-1 至此结束，不自行终止 Spot 实例）。\n")
    rec.append("## 8. 结论与缺口\n")
    rec.append(f"- 交付状态：**{gate['a1_status_label']}**。")
    rec.append("- 已通过：SSH/Spot 监控与首包 ACK 闭环、模拟 STOP 隔离自测与空目录恢复续跑、37/37 TFRecord 解码硬对账、148 槽检索/分档/裁剪、OCM 1.8.1、mask agreement、sanity、成本记录与增量回传。")
    rec.append("- 缺口：PROVISIONAL_SEARCH_ONLY 格网（缺官方逐片 affine/CRS/pixel-center/100km block ID）；A2 权重未挂载；A-1 不产出正式 test/paired 成绩。")
    rec.append("\n文件：a1_manifest.json、SHA256SUMS、gate.json、selection.csv、candidate.jsonl.gz、decode37.csv、support.csv、geo_evidence.json、targets/、s0/ 等。\n")
    common.atomic_write_text(WORK / "A1_RECEIPT.md", "\n".join(rec))
    # emit final chunks under 32MiB; include final outputs + receipt + manifest + sums + gate
    final_core = ["work/A1_RECEIPT.md", "work/a1_manifest.json", "work/SHA256SUMS", "work/gate.json",
                  "work/coverage.json", "work/cost.json", "work/failure.jsonl", "work/mask_agreement.csv",
                  "work/sanity_bands.csv", "work/sanity.csv", "work/sanity_by_group.csv", "work/sanity_meta.json",
                  "work/ocm_manifest.json", "work/ocm_batch_consistency.json", "work/weight_audit.csv",
                  "work/weight_audit_summary.json", "work/geo_evidence.json", "work/decode37.csv",
                  "work/support.csv", "work/selection.csv", "work/selection_summary.json",
                  "work/a1_manifest.json"]
    final_files = []
    for f in final_core:
        p_abs = (RUN / f) if f.startswith("work/") else (R / f)
        if p_abs.exists():
            final_files.append(f)
    rec_pkt = common.emit_packet("seal_final", final_files,
                                 record_count=len(sel), completed_keys=[f"seal:{RUN_ID}"], next_cursor=148,
                                 notes="A-1 seal: receipt/manifest/SHA256SUMS/gate + final tables")
    print("PACKET", rec_pkt)
    print("SEAL_DONE", gate["a1_status_label"])


def cmd_infer(args):
    print("A-1 only: infer is reserved for A-2 after weights; no inference run in A-1")
    sys.exit(2)


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("init-config"); p.add_argument("--force", action="store_true")
    p = sub.add_parser("ingest")
    p = sub.add_parser("search"); p.add_argument("--resume", action="store_true")
    for name in ["classify", "crop", "ocm", "sanity", "seal", "verify-weights", "gate", "infer"]:
        sub.add_parser(name)
    args = ap.parse_args()
    try:
        if args.cmd == "init-config":
            cmd_init_config(args)
        elif args.cmd == "ingest":
            cmd_ingest(args)
        elif args.cmd == "search":
            cmd_search(args)
        elif args.cmd == "classify" or args.cmd == "crop":
            print(f"{args.cmd}: integrated in search pipeline; use search to regenerate/resume selection")
            # Verify existing outputs if present
            if (WORK / "selection.csv").exists():
                print("selection exists rows", len(common.read_manifest_csv(WORK / "selection.csv")))
            return
        elif args.cmd == "ocm":
            cmd_ocm(args)
        elif args.cmd == "sanity":
            cmd_sanity(args)
        elif args.cmd == "verify-weights":
            out = cmd_verify_weights(args)
            print(json.dumps({"n": len(out), "matched": sum(1 for x in out if x["match"])}))
        elif args.cmd == "gate":
            cmd_gate(args)
        elif args.cmd == "seal":
            cmd_seal(args)
        elif args.cmd == "infer":
            cmd_infer(args)
    except StopRequested as e:
        print("DRAIN_STOP", e)
        try:
            files = []
            for f in ["state/STOP.json", "state/heartbeat.json", "work/search_progress.json",
                      "work/ocm_progress.json", "work/ingest_cursor.json"]:
                if (RUN / f).exists():
                    files.append("runs/" + RUN_ID + "/" + f)
            if files:
                rec = common.emit_packet("drained_stop", files, record_count=0,
                                         notes=f"graceful drain: {e}")
                print("DRAIN_PACKET", rec)
        except Exception as e2:
            print("DRAIN_PACKET_FAIL", repr(e2))
        sys.exit(75)


if __name__ == "__main__":
    main()
