"""Bounded ForTy CPU sizing pilot. Writes only to a fresh S3 pilot prefix."""
import argparse
import base64
import csv
import hashlib
import json
from pathlib import Path
import re
import shutil
import struct
import subprocess
import tempfile
import time
from urllib.parse import quote, urlencode
from urllib.request import urlopen

import google_crc32c
import numpy as np

from record_io import example_type, masked_crc

SHARDS = {"train": (136, 812), "validation": (4, 812)}
GCS = "https://storage.googleapis.com/storage/v1/b/forest_typology/o/"
S2_SHAPE = (4, 128, 128, 10)
LABEL_SHAPE = (128, 128)


def s3_target(uri):
    pattern = r"s3://([a-z0-9][a-z0-9.-]{1,61}[a-z0-9])/([a-zA-Z0-9_./-]+)/?"
    match = re.fullmatch(pattern, uri)
    if not match:
        raise ValueError("Use a bucket and distinct folder ending in pilot-<name>")
    bucket, prefix = match.groups()
    prefix = prefix.rstrip("/")
    parts = prefix.split("/")
    if (not re.fullmatch(r"pilot-[a-zA-Z0-9_-]+", parts[-1])
            or any(p in {"", ".", ".."} or "test" in p.lower() for p in parts)):
        raise ValueError("Use a fresh pilot prefix, for example forty_v1/pilot-20261124a")
    return bucket, prefix + "/"


def download(split, shard, raw):
    if shard not in SHARDS.get(split, ()):
        raise ValueError("Non-pilot shard refused")
    key = f"forty_v1/1.0.0/forty_v1-{split}.tfrecord-{shard:05d}-of-01024"
    url = GCS + quote(key, safe="")
    with urlopen(url + "?fields=name,size,generation,crc32c", timeout=60) as response:
        meta = json.load(response)
    size = int(meta["size"])
    if meta["name"] != key or not 0 < size < 2_000_000_000 or not meta.get("crc32c"):
        raise ValueError(f"Unexpected source metadata: {key}")
    crc = google_crc32c.Checksum()
    query = urlencode({"alt": "media", "generation": meta["generation"]})
    with urlopen(url + "?" + query, timeout=90) as source, raw.open("xb") as dest:
        while block := source.read(4 * 1024 * 1024):
            dest.write(block)
            crc.update(block)
    if raw.stat().st_size != size or base64.b64encode(crc.digest()).decode() != meta["crc32c"]:
        raise ValueError(f"Whole-shard size/CRC mismatch: {key}")
    return meta


def convert(raw, split, source, publish, seen):
    rows = []
    with raw.open("rb") as stream:
        while header := stream.read(12):
            offset = stream.tell() - len(header)
            length, header_crc = struct.unpack("<QI", header)
            if not 0 < length <= 64 * 1024 * 1024 or masked_crc(header[:8]) != header_crc:
                raise ValueError(f"Bad TFRecord header at byte {offset}")
            payload = stream.read(length)
            tail = stream.read(4)
            if len(payload) != length or len(tail) != 4 or masked_crc(payload) != struct.unpack("<I", tail)[0]:
                raise ValueError(f"Bad TFRecord body at byte {offset}")
            example = example_type()()
            example.ParseFromString(payload)
            f = example.features.feature
            sid, = f["id"].int64_list.value
            lat, = f["lat"].float_list.value
            lon, = f["lon"].float_list.value
            if sid in seen or sid < 0 or not (-90 <= lat <= 90 and -180 <= lon <= 180):
                raise ValueError(f"Duplicate/invalid ID or coordinate: {sid}")
            seen.add(sid)
            x = np.asarray(f["s2"].float_list.value, dtype=np.float32).reshape(S2_SHAPE) / np.float32(10000)
            m = np.asarray(f["s2_mask"].int64_list.value, dtype=np.int64).reshape(S2_SHAPE)
            y = np.asarray(f["segmentation_labels"].int64_list.value, dtype=np.int64).reshape(LABEL_SHAPE)
            if not np.isfinite(x).all() or np.max(np.abs(x)) > 20 or np.any((m < 0) | (m > 1)) or np.any((y < 0) | (y > 8)):
                raise ValueError(f"Invalid values: {sid}")
            rel = f"{split}/{sid}.npz"
            path = publish / rel
            np.savez_compressed(path, s2=x, valid_mask=m.astype(np.uint8), labels=y.astype(np.uint8),
                                sample_id=np.int64(sid), split=split, unit="reflectance",
                                scale_applied=np.int64(10000))
            with np.load(path, allow_pickle=False) as item:
                assert int(item["sample_id"]) == sid and str(item["split"]) == split
                assert item["s2"].dtype == np.float32 and np.array_equal(item["s2"], x)
                assert np.array_equal(item["valid_mask"], m) and np.array_equal(item["labels"], y)
            content = path.read_bytes()
            rows.append(dict(sample_id=sid, split=split, npz_path=rel, sha256=hashlib.sha256(content).hexdigest(),
                             bytes=len(content), shard=source, byte_offset=offset, lat=lat, lon=lon))
    if not rows:
        raise ValueError(f"Empty shard: {source}")
    return rows


def aws_json(*args):
    return json.loads(subprocess.check_output(["aws", *args, "--output", "json", "--no-cli-pager"], text=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mount", required=True, type=Path)
    parser.add_argument("--s3-uri", required=True)
    args = parser.parse_args()
    bucket, prefix = s3_target(args.s3_uri)
    uri = f"s3://{bucket}/{prefix}"
    mount = args.mount.resolve(strict=True)
    if mount == Path("/") or not mount.is_mount():
        parser.error("--mount must be the mounted data volume; refusing to write to root")
    if shutil.disk_usage(mount).free < 10 * 1024**3:
        parser.error("Keep at least 10 GiB free for the pilot")
    if aws_json("s3api", "list-objects-v2", "--bucket", bucket, "--prefix", prefix,
                "--max-keys", "1", "--no-paginate").get("Contents"):
        parser.error("S3 pilot folder is not empty")
    out = Path(tempfile.mkdtemp(prefix="forty-cpu-pilot-", dir=mount))
    print(f"Local logs and output: {out}", flush=True)
    publish = out / "publish"
    for split in SHARDS:
        (publish / split).mkdir(parents=True)
    records, seen, stages = [], set(), []
    started = time.monotonic()
    for split, shards in SHARDS.items():
        for shard in shards:
            raw = out / f"{split}-{shard:05d}.tfrecord"
            t0 = time.monotonic()
            source = download(split, shard, raw)
            t1 = time.monotonic()
            rows = convert(raw, split, source["name"], publish, seen)
            row = dict(split=split, shard=shard, source=source, samples=len(rows),
                       output_bytes=sum(r["bytes"] for r in rows), download_seconds=t1-t0,
                       convert_and_verify_seconds=time.monotonic()-t1)
            print(json.dumps(row), flush=True)
            stages.append(row)
            records.extend(rows)
    with (publish / "index.csv").open("x", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    t2 = time.monotonic()
    subprocess.run(["aws", "s3", "sync", str(publish), uri, "--only-show-errors", "--no-cli-pager"], check=True)
    t3 = time.monotonic()
    expected = {prefix + r["npz_path"]: r["bytes"] for r in records}
    expected[prefix + "index.csv"] = (publish / "index.csv").stat().st_size
    listed = aws_json("s3api", "list-objects-v2", "--bucket", bucket, "--prefix", prefix)
    if {item["Key"]: item["Size"] for item in listed.get("Contents", [])} != expected:
        raise ValueError("S3 key/size inventory does not match local output")
    for split in SHARDS:
        row = next(item for item in records if item["split"] == split)
        target = out / f"roundtrip_{split}.npz"
        subprocess.run(["aws", "s3", "cp", uri + row["npz_path"], str(target),
                        "--only-show-errors", "--no-cli-pager"], check=True)
        if hashlib.sha256(target.read_bytes()).hexdigest() != row["sha256"]:
            raise ValueError(f"S3 round-trip SHA256 mismatch: {split}")
    report = {"pilot_only": True, "official_test_accessed": False, "s3_uri": uri, "shards": stages,
              "raw_bytes": sum(int(r["source"]["size"]) for r in stages),
              "converted_bytes": sum(r["bytes"] for r in records), "s3_objects_before_report": len(expected),
              "upload_seconds": t3-t2, "remote_verify_seconds": time.monotonic()-t3,
              "total_seconds_through_verification": time.monotonic()-started}
    path = out / "pilot_report.json"
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    subprocess.run(["aws", "s3", "cp", str(path), uri + path.name, "--only-show-errors", "--no-cli-pager"],
                   check=True)
    head = aws_json("s3api", "head-object", "--bucket", bucket, "--key", prefix + path.name)
    if head["ContentLength"] != path.stat().st_size:
        raise ValueError("S3 report size mismatch")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()

