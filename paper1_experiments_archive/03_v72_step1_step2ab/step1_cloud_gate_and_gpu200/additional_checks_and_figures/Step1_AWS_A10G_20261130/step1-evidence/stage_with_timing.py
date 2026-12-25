"""Measure the frozen staging entry point without changing its verification."""
import hashlib
import json
import sys
import threading
import time
from pathlib import Path

import boto3
from botocore.config import Config
import stage_v72_subset_s3 as stage

timing_path = Path(sys.argv.pop(1))
totals = {
    "sha256_calls": 0, "sha256_bytes": 0, "sha256_worker_seconds": 0.0,
    "s3_response_body_bytes": 0, "s3_get_headers_worker_seconds": 0.0, "s3_read_worker_seconds": 0.0,
}
lock = threading.Lock()


class TimedHash:
    def sha256(self, data):
        start = time.perf_counter()
        digest = hashlib.sha256(data)
        elapsed = time.perf_counter() - start
        with lock:
            totals["sha256_calls"] += 1
            totals["sha256_bytes"] += len(data)
            totals["sha256_worker_seconds"] += elapsed
        return digest


class TimedBody:
    def __init__(self, body):
        self.body = body

    def read(self, size=None):
        start = time.perf_counter()
        data = self.body.read(size)
        elapsed = time.perf_counter() - start
        with lock:
            totals["s3_response_body_bytes"] += len(data)
            totals["s3_read_worker_seconds"] += elapsed
        return data

    def close(self):
        self.body.close()


make_client = boto3.client
s3 = make_client("s3", region_name="us-west-2", config=Config(max_pool_connections=32))
get_object = s3.get_object


def measured_get_object(*args, **kwargs):
    start = time.perf_counter()
    response = get_object(*args, **kwargs)
    elapsed = time.perf_counter() - start
    response["Body"] = TimedBody(response["Body"])
    with lock:
        totals["s3_get_headers_worker_seconds"] += elapsed
    return response


s3.get_object = measured_get_object
boto3.client = lambda name, *args, **kwargs: s3 if name == "s3" else make_client(name, *args, **kwargs)
stage.hashlib = TimedHash()
start = time.perf_counter()
ok = False
try:
    stage.main()
    ok = True
finally:
    totals["stage_wall_seconds"] = time.perf_counter() - start
    totals["succeeded"] = ok
    totals["workers"] = 16
    totals["repository_entry_point"] = "stage_v72_subset_s3.py"
    totals["timing_note"] = "Stage wall time includes transfer, tar extraction, SHA256 and writes. Worker seconds sum parallel operations."
    timing_path.write_text(json.dumps(totals, indent=2) + "\n")
    print(json.dumps(totals), flush=True)
