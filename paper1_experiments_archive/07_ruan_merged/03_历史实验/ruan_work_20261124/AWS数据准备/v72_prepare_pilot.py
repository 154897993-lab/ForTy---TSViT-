"""Rebuild the four ForTy pilot shards with the v7.2 reflectance range and masks."""

import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tempfile

import numpy as np


BUCKET = "paper1-forty-20261125-7a4c"
PREFIX = "forty_v1/v72-preflight-20261130/"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def main(old):
    aws = str(Path.home() / ".local/bin/aws")
    uri = f"s3://{BUCKET}/{PREFIX}"
    mount = old.parent
    if not mount.is_mount() or shutil.disk_usage(mount).free < 10 * 1024**3:
        raise ValueError("Expected mounted ForTy EBS with at least 10 GiB available")

    def s3_list():
        cmd = [aws, "s3api", "list-objects-v2", "--bucket", BUCKET, "--prefix", PREFIX, "--output", "json"]
        return json.loads(subprocess.check_output(cmd)).get("Contents", [])

    if s3_list():
        raise FileExistsError(f"Prefix already exists: {uri}")
    with (old / "publish/index.csv").open(newline="", encoding="utf8") as source:
        rows = list(csv.DictReader(source))
    if Counter(row["split"] for row in rows) != {"train": 317, "validation": 37}:
        raise ValueError("Unexpected pilot roster")
    working = Path(tempfile.mkdtemp(prefix="forty-v72-preflight-", dir=mount))
    for split in ("train", "validation"):
        (working / split).mkdir()
    expected, clips, samples = {}, Counter(), {}
    for row in rows:
        split, sid = row["split"], int(row["sample_id"])
        rel = f"{split}/{sid}.npz"
        if row["npz_path"] != rel or rel in expected:
            raise ValueError(f"Unexpected source path or duplicate: {rel}")
        src = old / "publish" / rel
        if digest(src.read_bytes()) != row["sha256"]:
            raise ValueError(f"Source hash mismatch: {rel}")
        with np.load(src, allow_pickle=False) as data:
            if int(data["scale_applied"]) != 10000 or int(data["sample_id"]) != sid:
                raise ValueError(f"Unexpected source scale or identity: {rel}")
            reflectance, observed, labels = data["s2"], data["valid_mask"], data["labels"]
        valid = (labels != 0) & observed.astype(bool).any(axis=(0, 3))
        clips[split] += int((((reflectance < 0) | (reflectance > 1)) & observed.astype(bool)).sum())
        target = working / rel
        np.savez_compressed(target, s2=np.clip(reflectance, 0, 1), observation_mask=observed,
                            valid_pixel_mask=valid, labels=labels, sample_id=np.int64(sid))
        row["bytes"] = target.stat().st_size
        row["sha256"] = digest(target.read_bytes())
        expected[rel] = row["bytes"]
        samples.setdefault(split, row)

    index = working / "index.csv"
    with index.open("x", newline="", encoding="utf8") as target:
        writer = csv.DictWriter(target, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    expected[index.name] = index.stat().st_size
    report = dict(status="v72_preflight_only", s3_uri=uri, local_path=str(working),
                  official_test_accessed=False, samples=dict(Counter(row["split"] for row in rows)),
                  clipped_observed_values=dict(clips), data_bytes=sum(row["bytes"] for row in rows),
                  index_sha256=digest(index.read_bytes()),
                  scope="Clipped reflectance and separate O/V masks; v7.2 trainer interface pending.")
    marker = working / "report.json"
    marker.write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
    subprocess.run([aws, "s3", "sync", str(working), uri, "--exclude", "report.json", "--only-show-errors"], check=True)
    if {obj["Key"][len(PREFIX):]: obj["Size"] for obj in s3_list()} != expected:
        raise ValueError("S3 index/object inventory mismatch")
    for rel, sha in [(index.name, report["index_sha256"])] + [
        (row["npz_path"], row["sha256"]) for row in samples.values()
    ]:
        result = subprocess.check_output([aws, "s3", "cp", uri + rel, "-", "--only-show-errors"])
        if digest(result) != sha:
            raise ValueError(f"S3 round-trip hash mismatch: {rel}")
    subprocess.run([aws, "s3", "cp", str(marker), uri + marker.name, "--only-show-errors"], check=True)
    uploaded_report = subprocess.check_output([aws, "s3", "cp", uri + marker.name, "-", "--only-show-errors"])
    if uploaded_report != marker.read_bytes():
        raise ValueError("S3 report round-trip mismatch")
    expected[marker.name] = marker.stat().st_size
    print(json.dumps(dict(report, s3_objects=len(expected), s3_bytes=sum(expected.values()),
                          roundtrip_verified=["index.csv", "train", "validation", "report.json"])))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pilot_root", type=Path)
    args = parser.parse_args()
    main(args.pilot_root.resolve(strict=True))
