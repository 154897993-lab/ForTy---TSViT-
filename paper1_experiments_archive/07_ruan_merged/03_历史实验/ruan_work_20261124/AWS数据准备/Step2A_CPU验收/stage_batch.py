"""Stage the first shuffled training batch by verified S3 TAR ranges."""

from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import json
from pathlib import Path
import re
import subprocess
import tarfile
from urllib.request import Request, urlopen

import torch


HERE = Path(__file__).resolve().parent
AWS_ROOT = HERE.parent
OLD = AWS_ROOT / "Step1收尾_20261130"
MANIFEST = OLD / "交付" / "train_20k.csv"
DATA = HERE / "_data"
BUCKET = "s3://paper1-forty-20261125-7a4c/"
SSH = ["ssh", "-F", "C:/Users/86187/.ssh/config", "-o", "HostName=35.86.179.58",
       "-o", "HostKeyAlias=ec2-35-85-227-32.us-west-2.compute.amazonaws.com",
       "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes", "-o", "ConnectTimeout=8",
       "paper1-forty-cpu-pilot"]


def download(plan):
    row, start = plan
    key = row["archive_key"]
    assert re.fullmatch(r"forty_v1/v72-staging-20261130/train/\d{5}\.tar", key)
    size = int(row["npz_bytes"])
    file = DATA / "train" / row["archive_member"]
    if file.is_file() and hashlib.sha256(file.read_bytes()).hexdigest() == row["npz_sha256"]:
        return
    url = subprocess.check_output(SSH + [f"$HOME/.local/bin/aws s3 presign {BUCKET}{key} "
                                         "--region us-west-2 --expires-in 300"], timeout=28).decode().strip()
    end = start + 512 + size - 1
    req = Request(url, headers={"Range": f"bytes={start}-{end}"})
    try:
        with urlopen(req, timeout=30) as response:
            if response.status != 206 or not response.headers["Content-Range"].startswith(f"bytes {start}-{end}/"):
                raise RuntimeError("Unexpected range response")
            buffer = response.read(512 + size)
    except OSError as exc:
        raise RuntimeError(f"Could not fetch sample {row['sample_id']}: {type(exc).__name__}") from None
    header = tarfile.TarInfo.frombuf(buffer[:512], "utf8", "strict")
    assert header.name == row["archive_member"] and header.size == size
    payload = buffer[512:]
    assert len(payload) == size and hashlib.sha256(payload).hexdigest() == row["npz_sha256"]
    file.write_bytes(payload)


def main():
    with MANIFEST.open(encoding="utf-8", newline="") as input_file:
        rows = list(csv.DictReader(input_file))
    assert len(rows) == 20000
    generator = torch.Generator().manual_seed(20261114)
    loader = torch.utils.data.DataLoader(range(len(rows)), shuffle=True, batch_size=32, generator=generator)
    batch = [rows[index] for index in next(iter(loader)).tolist()]
    expected = {row["sample_id"]: row for row in batch}
    plans = {}
    with tarfile.open(OLD / "_source" / "cpu-evidence-from-s3.tgz") as archive:
        offset_by_key = {}
        with archive.extractfile("train_manifest.csv") as input_file:
            for row in csv.DictReader(line.decode() for line in input_file):
                key = row["archive_key"]
                index, offset = offset_by_key.get(key, (0, 0))
                assert int(row["index_in_shard"]) == index
                if row["sample_id"] in expected:
                    assert row == expected[row["sample_id"]]
                    plans[row["sample_id"]] = row, offset
                offset_by_key[key] = index + 1, offset + 512 + (int(row["npz_bytes"]) + 511) // 512 * 512
        (DATA / "validation_manifest.csv").write_bytes(archive.extractfile("validation_manifest.csv").read())
    assert set(plans) == set(expected)
    (DATA / "train").mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(download, plans.values()))
    (HERE / "首批真实样本校验.json").write_text(json.dumps({
        "sample_ids": [int(row["sample_id"]) for row in batch],
        "count": len(batch),
        "npz_sha256_verified": True,
    }, indent=2) + "\n", encoding="utf-8")
    print(f"Verified {len(batch)} selected NPZ files", flush=True)


if __name__ == "__main__":
    main()
