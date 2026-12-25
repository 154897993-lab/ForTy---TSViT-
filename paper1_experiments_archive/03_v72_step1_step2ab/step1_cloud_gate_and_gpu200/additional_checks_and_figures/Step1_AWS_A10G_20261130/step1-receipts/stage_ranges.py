"""Stage exact TAR member ranges with the frozen NPZ verifier."""
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import sys
import tarfile
import tempfile
import threading
import time

import boto3
from botocore.config import Config
import stage_v72_subset_s3 as stage

work, dest = map(Path, sys.argv[1:])
plan = json.loads((work / "staging_ranges.json").read_text())
expected = {
    "train": (3000, "9437e1beb63c43dfca599f990c7ddb2e6552e862bf96cbba77ddf463668513b1"),
    "validation": (2000, "17119879c9bbc2975885c1f46a20334c1c6f90e6be0b7d284d350a39e212c2d8"),
}
assert {m["split"]: (m["rows"], m["pilot_manifest_sha256"]) for m in plan["manifests"]} == expected
assert len(plan["ranges"]) == 5000
client = boto3.client("s3", region_name="us-west-2", config=Config(max_pool_connections=32))
bucket = "paper1-forty-20261125-7a4c"
lock = threading.Lock()
total = {
    "sha256_calls": 0, "sha256_bytes": 0, "sha256_worker_seconds": 0.0,
    "s3_response_body_bytes": 0, "s3_get_and_read_worker_seconds": 0.0,
    "published": 0, "already_present_verified": 0, "won_by_tar_worker": 0, "failures": 0,
}
failure_examples = []


class TimedHash:
    def sha256(self, data):
        start = time.perf_counter()
        digest = hashlib.sha256(data)
        elapsed = time.perf_counter() - start
        with lock:
            total["sha256_calls"] += 1
            total["sha256_bytes"] += len(data)
            total["sha256_worker_seconds"] += elapsed
        return digest


hashes = TimedHash()
stage.hashlib = hashes
start = time.perf_counter()
with tempfile.TemporaryDirectory(prefix="step1-range-", dir=dest.parent) as scratch:
    temp = Path(scratch)

    def transfer(row):
        sid, split, member = (row[k] for k in ("sample_id", "split", "archive_member"))
        try:
            assert split in expected and member == f"{sid}.npz"
            assert row["archive_key"].startswith(f"forty_v1/v72-staging-20261130/{split}/")
            dst = dest / split / member
            size = int(row["npz_bytes"])
            if dst.is_file():
                raw = dst.read_bytes()
                if len(raw) == size and hashes.sha256(raw).hexdigest() == row["npz_sha256"]:
                    return "already_present_verified"

            off = row["expected_tar_header_offset"]
            before = time.perf_counter()
            response = client.get_object(Bucket=bucket, Key=row["archive_key"],
                                         Range=f"bytes={off}-{off+511+size}")
            with response["Body"] as body:
                data = body.read()
            elapsed = time.perf_counter() - before
            with lock:
                total["s3_response_body_bytes"] += len(data)
                total["s3_get_and_read_worker_seconds"] += elapsed
            assert response["ResponseMetadata"]["HTTPStatusCode"] == 206
            entry = tarfile.TarInfo.frombuf(data[:512], "utf8", "strict")
            assert entry.isfile() and entry.name == member and entry.size == size
            stage._verify_and_write(data[512:], row, temp)
            dst.parent.mkdir(parents=True, exist_ok=True)
            partial = temp / split / member
            try:
                os.link(partial, dst)
            except FileExistsError:
                return "won_by_tar_worker"
            finally:
                partial.unlink()
            return "published"
        except Exception as e:
            with lock:
                if len(failure_examples) < 8:
                    failure_examples.append({"split": split, "sample_id": sid, "reason": repr(e)})
            return "failures"

    with concurrent.futures.ThreadPoolExecutor(max_workers=32) as pool:
        futures = [pool.submit(transfer, row) for row in plan["ranges"]]
        for i, f in enumerate(concurrent.futures.as_completed(futures), start=1):
            with lock:
                total[f.result()] += 1
            if i % 500 == 0 or i == len(futures):
                print(f"{i}/5000 checked | range-published={total['published']} | fallback={total['failures']}", flush=True)

total["wall_seconds"] = time.perf_counter() - start
total["failure_examples"] = failure_examples
total["workers"] = 32
total["plan_source_sha256"] = hashlib.sha256((work / "staging_ranges.json").read_bytes()).hexdigest()
(work / "stage_range_timing.json").write_text(json.dumps(total, indent=2) + "\n")
print(json.dumps(total), flush=True)
