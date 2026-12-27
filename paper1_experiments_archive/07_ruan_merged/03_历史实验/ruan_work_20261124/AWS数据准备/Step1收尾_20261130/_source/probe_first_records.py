"""Compare first train and validation source records with their staged NPZs."""

import csv
import hashlib
import io
import json
import struct
import sys
import tarfile
from urllib.parse import quote
from urllib.request import Request, urlopen

import numpy as np

from fetch_evidence import ROOT, invoke

sys.path.insert(0, str(ROOT.parents[1]))
from record_io import example_type, masked_crc


def read_range(url, length):
    try:
        with urlopen(Request(url, headers={"Range": f"bytes=0-{length - 1}"}), timeout=35) as response:
            if response.status != 206:
                raise ValueError(f"Expected HTTP 206, received {response.status}")
            return response.read(length)
    except OSError as error:
        raise RuntimeError(f"Range fetch failed: {type(error).__name__} {getattr(error, 'code', '')}") from None


def verify(split, first, second):
    name = quote(f"forty_v1/1.0.0/forty_v1-{split}.tfrecord-00000-of-01024", safe="")
    raw = read_range(f"https://storage.googleapis.com/storage/v1/b/forest_typology/o/{name}?alt=media",
                     int(second["byte_offset"]))
    length, header_crc = struct.unpack("<QI", raw[:12])
    assert len(raw) == length + 16 and masked_crc(raw[:8]) == header_crc
    assert masked_crc(raw[12:-4]) == struct.unpack("<I", raw[-4:])[0]
    message = example_type()()
    message.ParseFromString(raw[12:-4])
    feature = message.features.feature
    sample_id, = feature["id"].int64_list.value
    assert sample_id == int(first["sample_id"])
    shape = (4, 128, 128, 10)
    source = np.asarray(feature["s2"].float_list.value, dtype=np.float32).reshape(shape)
    obs = np.asarray(feature["s2_mask"].int64_list.value).reshape(shape).astype(bool)
    expected = np.where(obs, np.clip(source / np.float32(10000), 0, 1), 0)
    url = invoke("$HOME/.local/bin/aws s3 presign s3://paper1-forty-20261125-7a4c/"
                 + first["archive_key"] + " --region us-west-2 --expires-in 300").decode().strip()
    packed = read_range(url, 512 + int(first["npz_bytes"]))
    with tarfile.open(fileobj=io.BytesIO(packed), mode="r:") as archive:
        member = archive.next()
        assert member.name == first["archive_member"]
        data = archive.extractfile(member).read()
    assert hashlib.sha256(data).hexdigest() == first["npz_sha256"]
    with np.load(io.BytesIO(data), allow_pickle=False) as arrays:
        assert np.array_equal(arrays["observation_mask"], obs)
        assert np.array_equal(arrays["s2"], expected)
        assert np.isfinite(arrays["s2"]).all() and int(arrays["sample_id"]) == sample_id
    observed = source[obs]
    assert observed.max() > 1
    return {"split": split, "shard": 0, "id": sample_id, "raw_observed_min": float(observed.min()),
            "raw_observed_max": float(observed.max()), "npz_sha256": first["npz_sha256"],
            "reflectance_equals_single_divide_and_clip": True, "missing_values_zero": True}


if __name__ == "__main__":
    results = []
    with tarfile.open(ROOT / "cpu-evidence-from-s3.tgz") as archive:
        for split in ("train", "validation"):
            with archive.extractfile(f"{split}_manifest.csv") as source:
                rows = csv.DictReader(line.decode() for line in source)
                results.append(verify(split, next(rows), next(rows)))
    out = ROOT.parent / "交付" / "首分片量纲抽核.json"
    out.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(results)
