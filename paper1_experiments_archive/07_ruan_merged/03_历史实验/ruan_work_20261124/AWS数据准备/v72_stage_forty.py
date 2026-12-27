"""Build a resumable, per-shard S3 staging dataset from official ForTy train/validation."""

import argparse
import base64
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import shutil
import struct
import subprocess
import tarfile
import tempfile
import time
from urllib.parse import quote, urlencode
from urllib.request import urlopen
import zipfile

import google_crc32c
import numpy as np

from record_io import example_type, masked_crc


BUCKET = "paper1-forty-20261125-7a4c"
PREFIX = "forty_v1/v72-staging-20261130/"
AWS = str(Path.home() / ".local/bin/aws")
GCS = "https://storage.googleapis.com/storage/v1/b/forest_typology/o/"
SHAPE = (4, 128, 128, 10)
TOTALS = {"train": 160191, "validation": 19661}


def aws(*args):
    return subprocess.check_output([AWS, *args, "--no-cli-pager"], text=True)


def done_keys():
    response = json.loads(aws("s3api", "list-objects-v2", "--bucket", BUCKET,
                              "--prefix", PREFIX, "--output", "json"))
    return {item["Key"] for item in response.get("Contents", []) if item["Key"].endswith(".done.json")}


def fetch(split, number, target):
    key = f"forty_v1/1.0.0/forty_v1-{split}.tfrecord-{number:05d}-of-01024"
    url = GCS + quote(key, safe="")
    with urlopen(url + "?fields=name,size,generation,crc32c", timeout=45) as response:
        info = json.load(response)
    size = int(info["size"])
    if info["name"] != key or not 0 < size < 2_000_000_000:
        raise ValueError(f"Unexpected source object: {key}")
    query = urlencode(dict(alt="media", generation=info["generation"]))
    checksum = google_crc32c.Checksum()
    with urlopen(url + "?" + query, timeout=60) as response, target.open("xb") as handle:
        while chunk := response.read(4 * 1024**2):
            handle.write(chunk)
            checksum.update(chunk)
    if target.stat().st_size != size or base64.b64encode(checksum.digest()).decode() != info["crc32c"]:
        raise ValueError(f"Source CRC32C or size mismatch: {key}")
    return info


def iter_records(raw):
    message = example_type()()
    with raw.open("rb") as handle:
        while header := handle.read(12):
            offset = handle.tell() - 12
            length, crc = struct.unpack("<QI", header)
            if not 0 < length <= 64 * 1024**2 or masked_crc(header[:8]) != crc:
                raise ValueError(f"TFRecord header failure at {offset}")
            payload, tail = handle.read(length), handle.read(4)
            if len(payload) != length or len(tail) != 4 or masked_crc(payload) != struct.unpack("<I", tail)[0]:
                raise ValueError(f"TFRecord payload failure at {offset}")
            message.ParseFromString(payload)
            yield offset, message.features.feature


def make_npz(arrays):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED, compresslevel=1) as z:
        for name, value in arrays.items():
            npy = io.BytesIO()
            np.save(npy, value, allow_pickle=False)
            z.writestr(name + ".npy", npy.getbuffer())
    return buffer.getvalue()


def convert(raw, archive, split, source, expected_samples):
    rows, ids = [], set()
    counts = np.zeros((4, 10), np.int64)
    sums = np.zeros((4, 10), np.float64)
    squares = np.zeros_like(sums)
    clip_count = 0
    has_dn = False
    with tarfile.open(archive, "w") as tar:
        for offset, f in iter_records(raw):
            sid, = f["id"].int64_list.value
            lat, = f["lat"].float_list.value
            lon, = f["lon"].float_list.value
            if sid < 0 or sid in ids or not (-90 <= lat <= 90 and -180 <= lon <= 180):
                raise ValueError(f"Invalid ID or coordinates at {offset}")
            ids.add(sid)
            o_raw = np.asarray(f["s2_mask"].int64_list.value).reshape(SHAPE)
            labels = np.asarray(f["segmentation_labels"].int64_list.value).reshape(128, 128)
            if ((o_raw != 0) & (o_raw != 1)).any() or ((labels < 0) | (labels > 8)).any():
                raise ValueError(f"Invalid mask or labels at {offset}")
            o = o_raw.astype(bool)
            v = (labels != 0) & o.any(axis=(0, 3))
            x = np.asarray(f["s2"].float_list.value, dtype=np.float32).reshape(SHAPE)
            observed = x[o]
            if not np.isfinite(observed).all():
                raise ValueError(f"Nonfinite observed values at {offset}")
            has_dn |= bool((observed > 1).any())
            clip_count += int(((observed < 0) | (observed > 10000)).sum())
            x = np.clip(x / np.float32(10000), 0, 1)
            x[~o] = 0
            if split == "train":
                counts += o.sum(axis=(1, 2))
                sums += x.sum(axis=(1, 2), dtype=np.float64)
                squares += np.square(x, dtype=np.float64).sum(axis=(1, 2))
            content = make_npz(dict(s2=x, observation_mask=o, valid_pixel_mask=v,
                                    labels=labels.astype(np.uint8), sample_id=np.int64(sid)))
            member = tarfile.TarInfo(f"{sid}.npz")
            member.size = len(content)
            tar.addfile(member, io.BytesIO(content))
            support = np.bincount(labels[v], minlength=9)
            rows.append(dict(sample_id=sid, split=split, source_shard=source, index_in_shard=len(rows),
                             byte_offset=offset, lat=lat, lon=lon,
                             block_id=f"{math.floor(lat)}:{math.floor(lon)}",
                             archive_member=member.name, npz_bytes=len(content),
                             npz_sha256=hashlib.sha256(content).hexdigest(),
                             **{f"valid_class_{i}": int(support[i]) for i in range(1, 9)}))
    if len(rows) != expected_samples:
        raise ValueError(f"Expected {expected_samples} records, got {len(rows)}")
    if not has_dn:
        raise ValueError(f"Shard did not show evidence of the verified DN scale: {source}")
    return rows, dict(count=counts.tolist(), sum=sums.tolist(), sum_squares=squares.tolist(),
                      clip_count=clip_count)


def publish(path, key):
    with path.open("rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").digest()
    checksum = base64.b64encode(digest).decode()
    result = json.loads(aws("s3api", "put-object", "--bucket", BUCKET, "--key", key,
                            "--body", str(path), "--checksum-sha256", checksum, "--output", "json"))
    if result.get("ChecksumSHA256") != checksum:
        raise ValueError(f"S3 did not acknowledge checksum: {key}")
    return dict(key=key, bytes=path.stat().st_size, sha256=digest.hex())


def process(root, split, shard, samples):
    prefix = f"{PREFIX}{split}/{shard:05d}"
    for attempt in range(1, 4):
        try:
            with tempfile.TemporaryDirectory(prefix=f"{split}-{shard:05d}-", dir=root) as folder:
                work = Path(folder)
                raw, tar, index = work / "source.tfrecord", work / "data.tar", work / "index.csv"
                start = time.monotonic()
                source = fetch(split, shard, raw)
                rows, moments = convert(raw, tar, split, source["name"], samples)
                with index.open("w", encoding="utf8", newline="") as handle:
                    writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
                    writer.writeheader()
                    writer.writerows(rows)
                receipt = dict(split=split, shard=shard, samples=samples, source=source, moments=moments,
                               archive=publish(tar, prefix + ".tar"),
                               index=publish(index, prefix + ".csv"),
                               seconds=round(time.monotonic() - start, 2))
                marker = work / "done.json"
                marker.write_text(json.dumps(receipt) + "\n", encoding="utf8")
                publish(marker, prefix + ".done.json")
                return receipt
        except (OSError, ValueError, subprocess.CalledProcessError) as error:
            if attempt == 3:
                raise
            print(f"RETRY {split}/{shard:05d} attempt={attempt} {error}", flush=True)
            time.sleep(attempt * 3)


def main(args):
    if not args.mount.is_mount() or shutil.disk_usage(args.mount).free < 25 * 1024**3:
        raise ValueError("Mount unavailable or less than 25 GiB free")
    metadata = json.loads(args.dataset_info.read_text(encoding="utf-8-sig"))
    splits = {r["name"]: tuple(map(int, r["shardLengths"])) for r in metadata["splits"] if r["name"] in TOTALS}
    if {name: sum(lengths) for name, lengths in splits.items()} != TOTALS:
        raise ValueError("Unexpected official roster")
    if any(len(lengths) != 1024 or min(lengths) <= 0 for lengths in splits.values()):
        raise ValueError("Unexpected shard counts")
    completed = done_keys()
    jobs = [(split, shard, splits[split][shard])
            for shard in range(1024) for split in ("train", "validation")
            if f"{PREFIX}{split}/{shard:05d}.done.json" not in completed]
    workspace = args.mount / "forty-v72-full-staging"
    workspace.mkdir(exist_ok=True)
    print(json.dumps(dict(stage="started", available_shards=len(completed), remaining=len(jobs),
                          workers=args.workers, s3=f"s3://{BUCKET}/{PREFIX}")), flush=True)
    failed = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(process, workspace, *job): job for job in jobs}
        for future in as_completed(futures):
            split, shard, _ = futures[future]
            try:
                result = future.result()
            except Exception as error:
                failed.append([split, shard])
                print(f"FAILED {split}/{shard:05d} {error}", flush=True)
            else:
                print(json.dumps({key: result[key] for key in ("split", "shard", "samples", "seconds")}), flush=True)
    print(json.dumps(dict(stage="finished", failed=failed, official_test_accessed=False)), flush=True)
    return int(bool(failed))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mount", type=Path)
    parser.add_argument("dataset_info", type=Path)
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=6)
    raise SystemExit(main(parser.parse_args()))
