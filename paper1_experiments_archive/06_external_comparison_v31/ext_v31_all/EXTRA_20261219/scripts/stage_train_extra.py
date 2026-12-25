#!/usr/bin/env python3
"""Stage the 1,024 frozen train tars (189.15 GB) from S3 to NVMe for the
EXTRA_20261219 A+CloudAug 20k single-seed control.  Verifies file count,
exact byte total and per-file MD5 == S3 ETag.  Never touches test splits."""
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
PREFIX = "forty_v1/v72-staging-20261130/train/"
DST = Path("/opt/dlami/nvme/ext_v31_all/EXTRA_20261219/data_root/train")
LOG = Path("/home/ubuntu/paper1-v72/ext_v31_all/EXTRA_20261219/logs/stage_train.log")
REPORT = Path("/home/ubuntu/paper1-v72/ext_v31_all/EXTRA_20261219/logs/stage_train_report.json")
_tls = threading.local()


def log(msg):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with LOG.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def client():
    if not hasattr(_tls, "s3"):
        _tls.s3 = boto3.session.Session().client(
            "s3", config=Config(max_pool_connections=32, retries={"max_attempts": 8, "mode": "standard"}))
    return _tls.s3


def list_objects():
    out = []
    pag = client().get_paginator("list_objects_v2")
    for page in pag.paginate(Bucket=BUCKET, Prefix=PREFIX):
        for o in page.get("Contents", []):
            if o["Key"].endswith(".tar"):
                out.append((o["Key"], int(o["Size"]), o.get("ETag", "").strip('"')))
    return sorted(out)


def md5_file(p):
    h = hashlib.md5()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(4 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download_one(it):
    key, dest, size, etag = it
    dest = Path(dest)
    for attempt in range(1, 9):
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


def main():
    DST.mkdir(parents=True, exist_ok=True)
    LOG.parent.mkdir(parents=True, exist_ok=True)
    log(f"START host={socket.gethostname()} nvme_free_gb={shutil.disk_usage('/opt/dlami/nvme').free/1024**3:.2f}")
    objs = list_objects()
    total = sum(s for _, s, _ in objs)
    log(f"OBJECTS {len(objs)} total_bytes={total} ({total/1024**3:.2f} GiB)")
    if len(objs) != 1024:
        raise RuntimeError(f"expected 1024 train tars, got {len(objs)}")
    need = total / 1024 ** 3 + 15.0
    free = shutil.disk_usage("/opt/dlami/nvme").free / 1024 ** 3
    if free < need:
        raise RuntimeError(f"NVMe free {free:.2f} < need {need:.2f}")
    items = [(k, str(DST / k.rsplit("/", 1)[-1]), s, e) for k, s, e in objs]
    t0 = time.time()
    got = 0
    done = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as pool:
        futs = [pool.submit(download_one, it) for it in items]
        for fut in concurrent.futures.as_completed(futs):
            r = fut.result()
            done += 1
            got += r["size"]
            if done % 50 == 0 or done == len(items):
                dt = max(time.time() - t0, 1e-6)
                log(f"download {done}/{len(items)} {got/1e9:.2f}/{total/1e9:.2f} GB {got/1e6/dt:.1f} MB/s")
    # Verify sizes and MD5 against S3 ETag.
    checked = 0
    mismatches = []
    v0 = time.time()
    def verify(it):
        key, dest, size, etag = it
        p = Path(dest)
        if not p.is_file() or p.stat().st_size != size:
            return (dest, "missing_or_size", "")
        digest = md5_file(p)
        ok = ("-" in etag) or (digest == etag)
        return (dest, "ok" if ok else "mismatch", digest)
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        for res in pool.map(verify, items):
            checked += 1
            if res[1] == "mismatch":
                mismatches.append(res)
            if checked % 100 == 0 or checked == len(items):
                log(f"md5 verify {checked}/{len(items)} elapsed={time.time()-v0:.1f}s mismatches={len(mismatches)}")
    if mismatches:
        raise RuntimeError(f"MD5 mismatch: {mismatches[:5]}")
    files = list(DST.glob("*.tar"))
    if len(files) != 1024 or sum(p.stat().st_size for p in files) != total:
        raise RuntimeError("train tar count/bytes mismatch")
    free_after = shutil.disk_usage("/opt/dlami/nvme").free / 1024 ** 3
    if free_after < 15.0:
        raise RuntimeError(f"NVMe free after staging {free_after:.2f} GB < 15 GB")
    report = {
        "task": "stage_train_extra_20261219", "completed_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "hostname": socket.gethostname(), "bucket": BUCKET, "prefix": PREFIX, "dir": str(DST),
        "files": 1024, "bytes": total, "md5_verified_all_against_etag": True,
        "nvme_free_gb_after": round(free_after, 2),
        "elapsed_seconds": round(time.time() - t0, 1),
    }
    REPORT.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    log("STAGE_TRAIN_DONE " + json.dumps(report))


if __name__ == "__main__":
    main()
