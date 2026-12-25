#!/usr/bin/env python3
"""Wave 2 disk switch (run only after Wave 1 local sync + df report + user approval):
 1) delete PASTIS 7 GB cache on NVMe (keep tiny metadata);
 2) copy 23.19 GB validation tars NVMe -> root, verify 1024 files by size+SHA256,
    then delete NVMe copies and symlink NVMe data_root/validation -> root copy;
 3) confirm NVMe free >= 200 GB; download 189.2 GB train tars (1024) to NVMe data_root/train;
 4) download/copy manifests (train_parent.csv SHA aa0adf..., val_2000.csv SHA 17119879...,
    train_20k.csv, validation_manifest.csv, norm_stats.json) to OUT/data/manifests.
Strict checks; never touches any test split.
"""
from __future__ import annotations

import concurrent.futures
import hashlib
import json
import os
import shutil
import sys
import threading
import time
from pathlib import Path

import boto3
from boto3.s3.transfer import TransferConfig
from botocore.config import Config

BUCKET = "paper1-forty-20261125-7a4c"
OUT = Path("/home/ubuntu/paper1-v72/ext_v31_all")
OLD = Path("/home/ubuntu/paper1-v72/ext_v31_ocm_r")
NV = Path("/opt/dlami/nvme/ext_v31_all")
DATA_ROOT = NV / "data_root"
VAL_SRC = DATA_ROOT / "validation"
VAL_DST = OUT / "data" / "validation"
TRAIN_DST = DATA_ROOT / "train"
PASTIS_CACHE = NV / "pastis_stage0" / "cache"
MANIFEST_DIR = OUT / "data" / "manifests"
TRAIN_PREFIX = "forty_v1/v72-staging-20261130/train/"
TRAIN_PARENT_SUFFIX = "/manifests/train_manifest.csv"
VAL2000_SUFFIX = "/manifests/val_2000.csv"
EXPECTED = {
    "train_parent.csv": "aa0adf990bd9f1fed917202e781b996ac98451fa9da7d9463dc51f5abe79270e",
    "val_2000.csv": "17119879c9bbc2975885c1f46a20334c1c6f90e6be0b7d284d350a39e212c2d8",
    "train_20k.csv": "f854b2e2c65461cec2f043d57249310fae7cd681a6c70a12dd592a4e90af9229",
    "validation_manifest.csv": "9e9f41aa8b3777654bf44f20ea3abecd3e509706541ea4ed33e8caef7ed24ac3",
    "norm_stats.json": "bbe9370b99efc208be45b0b609eacc99093e1a6d633f2d8caeeb7e158023d6a0",
}
_tls = threading.local()


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def free_gb(p):
    return shutil.disk_usage(p).free / (1024 ** 3)


def sha256_file(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def client():
    if not hasattr(_tls, "s3"):
        _tls.s3 = boto3.session.Session().client(
            "s3", config=Config(max_pool_connections=32, retries={"max_attempts": 8, "mode": "standard"}))
    return _tls.s3


def list_objects(prefix):
    out = []
    for page in client().get_paginator("list_objects_v2").paginate(Bucket=BUCKET, Prefix=prefix):
        for o in page.get("Contents", []):
            out.append((o["Key"], int(o["Size"])))
    return out


def download_one(item):
    key, dest, size = item["key"], Path(item["dest"]), int(item["size"])
    dest.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(1, 7):
        try:
            if dest.is_file() and dest.stat().st_size == size:
                return {"key": key, "dest": str(dest), "size": size, "resumed": True}
            tmp = dest.with_suffix(dest.suffix + ".part")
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


def main():
    t_all = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    MANIFEST_DIR.mkdir(parents=True, exist_ok=True)
    report = {"start_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
              "split": "validation", "official_test_accessed": False, "test_20148_accessed": False,
              "free_gb_before": {"nvme": free_gb(NV), "root": free_gb(OUT)}}
    log(f"FREE BEFORE: nvme={report['free_gb_before']['nvme']:.2f} GB root={report['free_gb_before']['root']:.2f} GB")

    # ---------- 1) delete PASTIS cache ----------
    if PASTIS_CACHE.exists():
        cache_size = sum(p.stat().st_size for p in PASTIS_CACHE.rglob("*") if p.is_file())
        shutil.rmtree(PASTIS_CACHE)
        report["pastis_cache_deleted_bytes"] = cache_size
        log(f"deleted PASTIS cache {cache_size/1e9:.2f} GB")
    else:
        report["pastis_cache_deleted_bytes"] = 0
        log("PASTIS cache already absent")

    # ---------- 2) move validation tars to root with verification ----------
    root_free = free_gb(OUT)
    if root_free < 35.0:
        raise RuntimeError(f"root free {root_free:.2f} GB < 35 GB threshold; stop and report")
    if VAL_SRC.exists() and not VAL_SRC.is_symlink():
        src_files = sorted(VAL_SRC.glob("*.tar"))
        if len(src_files) != 1024:
            raise RuntimeError(f"expected 1024 val tars in {VAL_SRC}, found {len(src_files)}")
        src_bytes = sum(p.stat().st_size for p in src_files)
        need_root = src_bytes / (1024 ** 3) + 3.0
        if root_free < need_root:
            raise RuntimeError(f"root free {root_free:.2f} GB < val bytes {src_bytes/1e9:.2f}+3 GB")
        VAL_DST.mkdir(parents=True, exist_ok=True)
        for i, p in enumerate(src_files):
            d = VAL_DST / p.name
            if not d.is_file() or d.stat().st_size != p.stat().st_size:
                shutil.copy2(p, d)
            if (i + 1) % 200 == 0 or i + 1 == len(src_files):
                log(f"copied val tar {i+1}/1024")
        # full sha256 verification before deleting source
        for i, p in enumerate(src_files):
            d = VAL_DST / p.name
            if sha256_file(p) != sha256_file(d):
                raise RuntimeError(f"val tar sha mismatch after copy: {p.name}")
            if (i + 1) % 200 == 0 or i + 1 == len(src_files):
                log(f"verified val tar sha {i+1}/1024")
        shutil.rmtree(VAL_SRC)
        os.symlink(str(VAL_DST), str(VAL_SRC))
        log(f"moved validation tars to {VAL_DST}; symlink {VAL_SRC} -> {VAL_DST}")
        report["val_move"] = {"files": 1024, "bytes": src_bytes, "dest": str(VAL_DST), "symlink": str(VAL_SRC),
                              "sha256_verified_all": True}
    else:
        # already moved/symlink present; verify destination
        if len(list(VAL_DST.glob("*.tar"))) != 1024:
            raise RuntimeError(f"validation destination {VAL_DST} missing tars and source not usable")
        if not VAL_SRC.is_symlink():
            os.symlink(str(VAL_DST), str(VAL_SRC))
        report["val_move"] = {"skipped_already_done": True, "dest": str(VAL_DST)}
        log("validation tars already moved")

    nvme_free = free_gb(NV)
    log(f"NVMe free after PASTIS delete + val move: {nvme_free:.2f} GB")
    if nvme_free < 200.0:
        raise RuntimeError(f"NVMe free {nvme_free:.2f} GB < 200 GB requirement before train download; stop and report")

    # ---------- 3) download 189.2 GB train tars ----------
    train_objs = [(k, s) for k, s in list_objects(TRAIN_PREFIX) if k.endswith(".tar")]
    if len(train_objs) != 1024:
        raise RuntimeError(f"expected 1024 train tars, got {len(train_objs)}")
    train_bytes = sum(s for _, s in train_objs)
    if nvme_free < train_bytes / (1024 ** 3) + 15.0:
        raise RuntimeError(f"NVMe free {nvme_free:.2f} + insufficient for train {train_bytes/1e9:.2f} GB + 15 GB margin")
    train_items = [{"key": k, "dest": str(TRAIN_DST / k.rsplit("/", 1)[-1]), "size": s} for k, s in train_objs]
    run_pool(train_items, workers=16, label="train_tars")
    got_files = list(TRAIN_DST.glob("*.tar"))
    if len(got_files) != 1024 or sum(p.stat().st_size for p in got_files) != train_bytes:
        raise RuntimeError("train tar count/bytes mismatch after download")
    report["train_download"] = {"files": 1024, "bytes": train_bytes, "dir": str(TRAIN_DST)}

    # ---------- 4) manifests ----------
    man_objs = dict(list_objects("forty_v1/"))
    train_parent_keys = [k for k in man_objs if k.startswith("forty_v1/v72-staging-20261130/")
                         and k.endswith(TRAIN_PARENT_SUFFIX)]
    val2000_keys = [k for k in man_objs if k.startswith("forty_v1/v72-step2-data-20261130/")
                    and k.endswith(VAL2000_SUFFIX)]
    if len(train_parent_keys) != 1 or len(val2000_keys) != 1:
        raise RuntimeError(f"manifest key lookup ambiguous: {train_parent_keys} {val2000_keys}")
    dl_manifest_items = [
        {"key": train_parent_keys[0], "dest": str(MANIFEST_DIR / "train_parent.csv"), "size": man_objs[train_parent_keys[0]]},
        {"key": val2000_keys[0], "dest": str(MANIFEST_DIR / "val_2000.csv"), "size": man_objs[val2000_keys[0]]},
    ]
    log(f"manifest keys: {train_parent_keys[0]} -> train_parent.csv ; {val2000_keys[0]} -> val_2000.csv")
    run_pool(dl_manifest_items, workers=2, label="manifests")
    for name in ("train_20k.csv", "validation_manifest.csv", "norm_stats.json"):
        src = OLD / "data" / "manifests" / name
        dst = MANIFEST_DIR / name
        if not dst.is_file() or sha256_file(dst) != sha256_file(src):
            shutil.copy2(src, dst)
    hashes = {name: sha256_file(MANIFEST_DIR / name) for name in EXPECTED}
    bad = {k: (hashes[k], v) for k, v in EXPECTED.items() if hashes[k] != v}
    if bad:
        raise RuntimeError(f"manifest SHA mismatch: {bad}")
    report["manifests"] = hashes
    report["free_gb_after"] = {"nvme": free_gb(NV), "root": free_gb(OUT)}
    report["elapsed_seconds"] = time.time() - t_all
    report["completed_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    if report["free_gb_after"]["nvme"] < 15.0:
        raise RuntimeError(f"NVMe free after train {report['free_gb_after']['nvme']:.2f} GB < 15 GB margin")
    tmp = OUT / "logs" / "stage_train_wave2_manifest.json.tmp"
    tmp.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, OUT / "logs" / "stage_train_wave2_manifest.json")
    log("STAGE_WAVE2_DONE " + json.dumps({"nvme_free_gb": round(report["free_gb_after"]["nvme"], 2),
                                          "root_free_gb": round(report["free_gb_after"]["root"], 2),
                                          "elapsed_s": round(report["elapsed_seconds"], 1)}))


if __name__ == "__main__":
    main()
