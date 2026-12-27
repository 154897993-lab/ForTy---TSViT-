"""Stage and verify only the frozen train and validation caches for one fold."""

import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


fold, storage, existing = sys.argv[1:]
root = Path.cwd()
cache = Path(storage).expanduser()
cache.mkdir(parents=True, exist_ok=True)
if not (root / "cache").is_symlink():
    (root / "cache").symlink_to(cache, target_is_directory=True)
metadata = root / "metadata"
ids = set()
for split in ("train", "val"):
    with (metadata / f"fold{fold}_{split}.csv").open(encoding="utf-8-sig") as source:
        ids.update(str(int(row["patch_id"])) for row in csv.DictReader(source))
with (metadata / "cache_sha256.csv").open(encoding="utf-8-sig") as source:
    hashes = {row["patch_id"]: row["sha256"] for row in csv.DictReader(source)}
plan = root / "download_urls.json"
urls = json.loads(plan.read_text()) if plan.is_file() else {}
s3 = None
if not urls:
    try:
        import boto3
        from botocore.config import Config

        s3 = boto3.client("s3", config=Config(max_pool_connections=12, retries={"max_attempts": 4}))
    except ImportError:
        pass


def sha(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def stage(patch_id):
    name = f"{patch_id}.npz"
    target = cache / name
    prior = Path(existing).expanduser() / name
    digest = hashes[patch_id]
    if target.is_file() and sha(target) == digest:
        return
    if prior.is_file() and sha(prior) == digest:
        if target != prior:
            target.unlink(missing_ok=True)
            target.symlink_to(prior)
        return
    tmp = target.with_suffix(f".npz.part-{os.getpid()}")
    for attempt in range(3):
        try:
            if urls:
                with urllib.request.urlopen(urls[patch_id], timeout=45) as stream, tmp.open("wb") as sink:
                    shutil.copyfileobj(stream, sink)
            elif s3 is not None:
                with s3.get_object(Bucket="paper1-forty-20261125-7a4c", Key=f"pastis/v72-stage0-proxy-20261213/cache/{name}")["Body"] as stream, tmp.open("wb") as sink:
                    shutil.copyfileobj(stream, sink)
            else:
                key = f"s3://paper1-forty-20261125-7a4c/pastis/v72-stage0-proxy-20261213/cache/{name}"
                subprocess.run(["aws", "s3", "cp", key, str(tmp), "--only-show-errors"], check=True)
            if sha(tmp) != digest:
                raise ValueError(f"Cache SHA mismatch: {name}")
            os.replace(tmp, target)
            return
        except (OSError, ValueError, subprocess.CalledProcessError) as error:
            if attempt == 2:
                raise RuntimeError(f"Cache staging failed: {name}, {type(error).__name__}") from None
            time.sleep(2**attempt)


with ThreadPoolExecutor(max_workers=12) as pool:
    for index, _ in enumerate(pool.map(stage, sorted(ids)), 1):
        if index % 200 == 0 or index == len(ids):
            print(f"FOLD{fold}_CACHE_VERIFIED {index}/{len(ids)}", flush=True)
