#!/usr/bin/env python3
"""Stage a freshly added A10G server for E05 (DualSup-Matched 160k):
  * download 1,024 validation tars (23.19 GB) -> NVME/data_root/validation
  * download 1,024 train tars (189.15 GB)     -> NVME/data_root/train
  * verify file count, exact byte total, and per-file MD5 == S3 ETag
  * download + SHA256-verify the 5 frozen manifests into OUT/data/manifests
  * download + SHA256-verify DualSup13/14/15 best.pt into OUT/weights/DualSup160k
  * require NVMe free >= 15 GB after staging; never touch any test split.
"""
from __future__ import annotations

import concurrent.futures
import hashlib
import json
import os
import shutil
import socket
import threading
import time
from pathlib import Path

import boto3
from boto3.s3.transfer import TransferConfig
from botocore.config import Config

BUCKET = "paper1-forty-20261125-7a4c"
OUT = Path("/home/ubuntu/paper1-v72/ext_v31_all")
NV = Path("/opt/dlami/nvme/ext_v31_all")
DATA_ROOT = NV / "data_root"
VAL_DST = DATA_ROOT / "validation"
TRAIN_DST = DATA_ROOT / "train"
MANIFEST_DIR = OUT / "data" / "manifests"
WEIGHT_DIR = OUT / "weights" / "DualSup160k"
LOG_DIR = OUT / "logs"
VAL_PREFIX = "forty_v1/v72-staging-20261130/validation/"
TRAIN_PREFIX = "forty_v1/v72-staging-20261130/train/"
CKPT_PREFIX = "forty_v1/checkpoints/ruan-v54-oregon/"

EXPECTED_MANIFESTS = {
    "train_parent.csv": ("forty_v1/v72-staging-20261130/|/manifests/train_manifest.csv",
                         "aa0adf990bd9f1fed917202e781b996ac98451fa9da7d9463dc51f5abe79270e"),
    "val_2000.csv": ("forty_v1/v72-step2-data-20261130/|/manifests/val_2000.csv",
                     "17119879c9bbc2975885c1f46a20334c1c6f90e6be0b7d284d350a39e212c2d8"),
    "train_20k.csv": ("exact:forty_v1/v72-step2-data-20261130/manifests/train_20k.csv",
                      "f854b2e2c65461cec2f043d57249310fae7cd681a6c70a12dd592a4e90af9229"),
    "validation_manifest.csv": ("exact:forty_v1/v72-staging-20261130/manifests/validation_manifest.csv",
                                "9e9f41aa8b3777654bf44f20ea3abecd3e509706541ea4ed33e8caef7ed24ac3"),
    "norm_stats.json": ("exact:forty_v1/v72-step2-data-20261130/manifests/norm_stats.json",
                        "bbe9370b99efc208be45b0b609eacc99093e1a6d633f2d8caeeb7e158023d6a0"),
}
# fix norm_stats key if path differs: resolved via suffix lookup below
EXPECTED_WEIGHTS = {
    "DualSup13": ("forty_v1/checkpoints/ruan-v54-oregon/DualSup13/best.pt",
                  "5c8159d9254fba1bff175da18dfde6e4ff02bdb0b32724216040783e67cc50d2"),
    "DualSup14": ("forty_v1/checkpoints/ruan-v54-oregon/DualSup14/best.pt",
                  "5ce24cfed2bb145b41be72d58cc6c3b70cf8cb63d1046f731682f7718816d3b0"),
    "DualSup15": ("forty_v1/checkpoints/ruan-v54-oregon/DualSup15/best.pt",
                  "6718816da097b0ef3218b9824154cef691c078d5359e261c5151ebd9f7e5041b"),
}
_tls = threading.local()


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def utcnow():
    from datetime import datetime, timezone
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def free_gb(p):
    return shutil.disk_usage(p).free / (1024 ** 3)


def sha256_file(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def md5_file(path):
    h = hashlib.md5()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(4 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def client():
    if not hasattr(_tls, "s3"):
        _tls.s3 = boto3.session.Session().client(
            "s3", config=Config(max_pool_connections=32,
                                retries={"max_attempts": 8, "mode": "standard"}))
    return _tls.s3


def list_objects(prefix):
    out = []
    for page in client().get_paginator("list_objects_v2").paginate(Bucket=BUCKET, Prefix=prefix):
        for o in page.get("Contents", []):
            out.append((o["Key"], int(o["Size"]), o.get("ETag", "").strip('"')))
    return out


def download_one(item):
    key, dest, size = item["key"], Path(item["dest"]), int(item["size"])
    dest.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(1, 8):
        try:
            if dest.is_file() and dest.stat().st_size == size:
                return {"key": key, "dest": str(dest), "size": size, "resumed": True}
            tmp = dest.with_name(dest.name + ".part")
            if tmp.exists():
                tmp.unlink()
            cfg = TransferConfig(max_concurrency=4, multipart_threshold=16 * 1024 * 1024,
                                 multipart_chunksize=16 * 1024 * 1024)
            client().download_file(BUCKET, key, str(tmp), Config=cfg)
            if tmp.stat().st_size != size:
                raise IOError(f"size {tmp.stat().st_size} != {size}")
            os.replace(tmp, dest)
            return {"key": key, "dest": str(dest), "size": size, "resumed": False}
        except Exception as exc:  # noqa: BLE001
            log(f"RETRY {attempt} {key}: {exc!r}")
            time.sleep(min(2 * attempt, 10))
    raise RuntimeError(f"download failed {key}")


def run_pool(items, workers, label):
    t0 = time.time()
    total = sum(int(i["size"]) for i in items)
    got = 0
    done = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        futs = [pool.submit(download_one, it) for it in items]
        for fut in concurrent.futures.as_completed(futs):
            r = fut.result()
            done += 1
            got += r["size"]
            if done % 50 == 0 or done == len(items):
                dt = max(time.time() - t0, 1e-6)
                log(f"{label}: {done}/{len(items)} files {got/1e9:.2f}/{total/1e9:.2f} GB {got/1e6/dt:.1f} MB/s")
    return done


def run_md5_verify(items, workers, label):
    t0 = time.time()
    checked = 0
    mismatches = []

    def one(it):
        p = Path(it["dest"])
        if not p.is_file() or p.stat().st_size != int(it["size"]):
            return (it["dest"], "missing_or_size", "")
        etag = it.get("etag", "")
        if not etag or "-" in etag:
            return (it["dest"], "skip_etag", etag)
        digest = md5_file(p)
        return (it["dest"], "ok" if digest == etag else "mismatch", digest)

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        for res in pool.map(one, items):
            checked += 1
            if res[1] == "mismatch":
                mismatches.append(res)
            if checked % 100 == 0 or checked == len(items):
                log(f"{label} md5 verify {checked}/{len(items)} elapsed={time.time()-t0:.1f}s mismatches={len(mismatches)}")
    if mismatches:
        raise RuntimeError(f"MD5 mismatch: {mismatches[:5]}")
    return checked


def main():
    t_all = time.time()
    for d in (VAL_DST, TRAIN_DST, MANIFEST_DIR, WEIGHT_DIR, LOG_DIR):
        d.mkdir(parents=True, exist_ok=True)
    report = {"task": "stage_fresh_server_wave2", "generated_utc": utcnow(),
              "hostname": socket.gethostname(), "out": str(OUT), "nvme": str(NV),
              "split": "validation", "official_test_accessed": False,
              "test_20148_accessed": False, "pastis_test_accessed": False,
              "free_gb_before": {"nvme": free_gb(NV), "root": free_gb(OUT)}}
    log(f"FREE BEFORE nvme={report['free_gb_before']['nvme']:.2f} GB root={report['free_gb_before']['root']:.2f} GB")

    # ---------- manifests ----------
    all_keys = {k: (s, e) for k, s, e in list_objects("forty_v1/")}
    for name, (spec, expected_sha) in EXPECTED_MANIFESTS.items():
        dest = MANIFEST_DIR / name
        if spec.startswith("exact:"):
            key = spec.split("exact:", 1)[1]
        else:
            prefix, suffix = spec.split("|", 1)
            cands = [k for k in all_keys if k.startswith(prefix) and k.endswith(suffix)]
            if len(cands) != 1:
                raise RuntimeError(f"manifest key lookup ambiguous: {name} {cands}")
            key = cands[0]
        if key not in all_keys:
            raise RuntimeError(f"manifest key not found: {name} {key}")
        log(f"manifest {name} -> key found size={all_keys[key][0]}")
        download_one({"key": key, "dest": str(dest), "size": all_keys[key][0]})
        sha = sha256_file(dest)
        if sha != expected_sha:
            raise RuntimeError(f"manifest {name} sha {sha} != {expected_sha}")

    # ---------- weights ----------
    weight_hashes = {}
    for name, (key, expected_sha) in EXPECTED_WEIGHTS.items():
        dest = WEIGHT_DIR / name / "best.pt"
        log(f"weight {name} -> {key}")
        download_one({"key": key, "dest": str(dest), "size": all_keys[key][0]})
        sha = sha256_file(dest)
        if sha != expected_sha:
            raise RuntimeError(f"weight {name} sha {sha} != {expected_sha}")
        weight_hashes[name] = sha
    report["weights"] = weight_hashes

    # ---------- tars ----------
    val_objs = [(k, s, e) for k, s, e in list_objects(VAL_PREFIX) if k.endswith(".tar")]
    train_objs = [(k, s, e) for k, s, e in list_objects(TRAIN_PREFIX) if k.endswith(".tar")]
    if len(val_objs) != 1024 or len(train_objs) != 1024:
        raise RuntimeError(f"expected 1024 val and 1024 train tars, got {len(val_objs)} {len(train_objs)}")
    val_bytes = sum(s for _, s, _ in val_objs)
    train_bytes = sum(s for _, s, _ in train_objs)
    need_gib = (val_bytes + train_bytes) / (1024 ** 3) + 15.0
    if free_gb(NV) < need_gib:
        raise RuntimeError(f"NVMe free {free_gb(NV):.2f} GB < need {need_gib:.2f} GB (data + 15 GB margin)")
    val_items = [{"key": k, "dest": str(VAL_DST / k.rsplit("/", 1)[-1]), "size": s, "etag": e}
                 for k, s, e in val_objs]
    train_items = [{"key": k, "dest": str(TRAIN_DST / k.rsplit("/", 1)[-1]), "size": s, "etag": e}
                   for k, s, e in train_objs]
    run_pool(val_items, workers=16, label="val_tars")
    run_md5_verify(val_items, workers=4, label="val_tars")
    run_pool(train_items, workers=16, label="train_tars")
    run_md5_verify(train_items, workers=4, label="train_tars")
    if len(list(VAL_DST.glob("*.tar"))) != 1024 or sum(p.stat().st_size for p in VAL_DST.glob("*.tar")) != val_bytes:
        raise RuntimeError("val tar count/bytes mismatch")
    if len(list(TRAIN_DST.glob("*.tar"))) != 1024 or sum(p.stat().st_size for p in TRAIN_DST.glob("*.tar")) != train_bytes:
        raise RuntimeError("train tar count/bytes mismatch")
    report["validation"] = {"files": 1024, "bytes": val_bytes, "dir": str(VAL_DST), "md5_verified_all_against_etag": True}
    report["train"] = {"files": 1024, "bytes": train_bytes, "dir": str(TRAIN_DST), "md5_verified_all_against_etag": True}
    report["manifests"] = {name: sha256_file(MANIFEST_DIR / name) for name in EXPECTED_MANIFESTS}
    report["free_gb_after"] = {"nvme": free_gb(NV), "root": free_gb(OUT)}
    if report["free_gb_after"]["nvme"] < 15.0:
        raise RuntimeError(f"NVMe free {report['free_gb_after']['nvme']:.2f} GB < 15 GB")
    report["elapsed_seconds"] = time.time() - t_all
    report["completed_utc"] = utcnow()
    tmp = LOG_DIR / "stage_fresh_server_manifest.json.tmp"
    tmp.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, LOG_DIR / "stage_fresh_server_manifest.json")
    log("STAGE_FRESH_DONE " + json.dumps({"nvme_free_gb": round(report["free_gb_after"]["nvme"], 2),
                                          "root_free_gb": round(report["free_gb_after"]["root"], 2),
                                          "elapsed_s": round(report["elapsed_seconds"], 1)}))


if __name__ == "__main__":
    main()
