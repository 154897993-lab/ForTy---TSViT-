"""Check staged ForTy manifests and exercise the v7.2 data contract on AWS CPU."""

import base64
from collections import Counter
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import subprocess
import tarfile
import tempfile

import numpy as np


ROOT = Path("/mnt/forty-data/v72-forty-finalize")
BUCKET = "paper1-forty-20261125-7a4c"
PREFIX = "forty_v1/v72-staging-20261130/"


def aws(*args):
    return subprocess.check_output([str(Path.home() / ".local/bin/aws"), *args, "--no-cli-pager"])


def audit_csv(path, split, count, parent=None):
    rows = {}
    shards = Counter()
    with path.open(newline="", encoding="utf8") as source:
        for row in csv.DictReader(source):
            sid = int(row["sample_id"])
            assert sid not in rows and row["split"] == split
            assert row["archive_key"].startswith(f"{PREFIX}{split}/")
            assert row["block_id"] == f"{math.floor(float(row['lat']))}:{math.floor(float(row['lon']))}"
            assert int(row["index_in_shard"]) >= 0 and int(row["byte_offset"]) >= 0
            if parent is not None:
                assert parent.get(sid) == row, f"Candidate membership mismatch: {sid}"
            rows[sid] = row
            shards[row["archive_key"]] += 1
    assert len(rows) == count
    if parent is None:
        assert len(shards) == 1024
    return rows


def audit_archive_sample(row, mean, std):
    with tempfile.TemporaryDirectory(dir=ROOT.parent) as tmp:
        path = Path(tmp) / "header.tar"
        aws("s3api", "get-object", "--bucket", BUCKET, "--key", row["archive_key"],
            "--range", "bytes=0-4194303", str(path))
        with tarfile.open(path, "r|") as tar:
            member = tar.next()
            assert member.name == row["archive_member"] and member.size == int(row["npz_bytes"])
            data = tar.extractfile(member).read()
    assert hashlib.sha256(data).hexdigest() == row["npz_sha256"]
    with np.load(io.BytesIO(data), allow_pickle=False) as npz:
        x, o, v, y = [npz[k] for k in ("s2", "observation_mask", "valid_pixel_mask", "labels")]
        assert int(npz["sample_id"]) == int(row["sample_id"])
    assert x.shape == o.shape == (4, 128, 128, 10) and x.dtype == np.float32 and o.dtype == bool
    assert v.shape == y.shape == (128, 128) and v.dtype == bool
    assert np.isin(y, range(9)).all() and np.array_equal(v, (y != 0) & o.any(axis=(0, 3)))
    assert np.isfinite(x[o]).all() and ((0 <= x[o]) & (x[o] <= 1)).all()
    normalized = np.where(o, (x - mean[:, None, None, :]) / std[:, None, None, :], 0)
    assert np.isfinite(normalized).all() and (normalized[~o] == 0).all()
    assert all(int((v & (y == c)).sum()) == int(row[f"valid_class_{c}"]) for c in range(1, 9))
    return dict(sample_id=int(row["sample_id"]), archive_key=row["archive_key"], usable_pixels=int(v.sum()))


def main():
    file = ROOT / "staging_acceptance.json"
    acceptance = json.loads(file.read_bytes())
    assert acceptance["official_test_accessed"] is False
    assert acceptance["samples"] == {"train": 160191, "validation": 19661}
    for item in acceptance["index_and_stats"]:
        assert item["key"].startswith(PREFIX + "manifests/")
        path = ROOT / Path(item["key"]).name
        with path.open("rb") as stream:
            sha = hashlib.file_digest(stream, "sha256").hexdigest()
        heard = json.loads(aws("s3api", "head-object", "--bucket", BUCKET, "--key", item["key"],
                               "--checksum-mode", "ENABLED", "--output", "json"))
        assert item["bytes"] == path.stat().st_size == heard["ContentLength"]
        assert sha == item["sha256"] == base64.b64decode(heard["ChecksumSHA256"]).hex()
    marker = aws("s3", "cp", f"s3://{BUCKET}/{PREFIX}manifests/{file.name}", "-", "--only-show-errors")
    assert marker == file.read_bytes()
    train = audit_csv(ROOT / "train_manifest.csv", "train", 160191)
    validation = audit_csv(ROOT / "validation_manifest.csv", "validation", 19661)
    assert train.keys().isdisjoint(validation)
    train20k = audit_csv(ROOT / "train_20k_DRAFT.csv", "train", 20000, train)
    audit_csv(ROOT / "train_3k_DRAFT.csv", "train", 3000, train20k)
    audit_csv(ROOT / "val_2000_DRAFT.csv", "validation", 2000, validation)
    norm = json.loads((ROOT / "norm_stats_train160k_staging.json").read_bytes())
    mean, std = np.array(norm["mean"]), np.array(norm["std"])
    assert norm["split"] == "train" and mean.shape == std.shape == (4, 10)
    assert np.isfinite(mean).all() and np.isfinite(std).all() and (std > 0).all()
    samples = {k: audit_archive_sample(next(iter(rows.values())), mean, std)
               for k, rows in (("train", train), ("validation", validation))}
    print(json.dumps(dict(status="cpu_staging_preflight_pass", samples=acceptance["samples"],
                          s3_artifact_checksums=len(acceptance["index_and_stats"]) + 1,
                          staging_samples=samples, tentative_subsets={"train": [3000, 20000], "validation": 2000},
                          official_test_accessed=False, gpu_used=False,
                          actual_trainer_loader_tested=False), indent=2))


if __name__ == "__main__":
    main()
