"""Audit only the existing ForTy train and validation pilot files."""

import argparse
from collections import Counter
import json
from pathlib import Path
import struct

import numpy as np

from record_io import example_type, masked_crc


def probe(root):
    expected = {"train": (136, 812), "validation": (4, 812)}
    report = {"shards": [], "sample_index": [], "official_test_accessed": False}
    seen = set()
    example = example_type()
    for split, shards in expected.items():
        for shard in shards:
            name = f"{split}-{shard:05d}.tfrecord"
            raw_min, raw_max = float("inf"), float("-inf")
            counts = Counter()
            with (root / name).open("rb") as stream:
                while header := stream.read(12):
                    offset = stream.tell() - 12
                    length, header_crc = struct.unpack("<QI", header)
                    if not 0 < length <= 64 * 1024**2 or masked_crc(header[:8]) != header_crc:
                        raise ValueError(f"Invalid header at {name}:{offset}")
                    payload, tail = stream.read(length), stream.read(4)
                    if len(payload) != length or len(tail) != 4 or masked_crc(payload) != struct.unpack("<I", tail)[0]:
                        raise ValueError(f"Invalid body at {name}:{offset}")
                    parsed = example()
                    parsed.ParseFromString(payload)
                    features = parsed.features.feature
                    sample_id, = features["id"].int64_list.value
                    lat, = features["lat"].float_list.value
                    lon, = features["lon"].float_list.value
                    if sample_id in seen or not (-90 <= lat <= 90 and -180 <= lon <= 180):
                        raise ValueError(f"Invalid ID or coordinate at {name}:{offset}")
                    seen.add(sample_id)
                    x = np.asarray(features["s2"].float_list.value, dtype=np.float32).reshape(4, 128, 128, 10)
                    o = np.asarray(features["s2_mask"].int64_list.value).reshape(x.shape)
                    y = np.asarray(features["segmentation_labels"].int64_list.value).reshape(128, 128)
                    if not np.isin(o, (0, 1)).all() or not np.isin(y, range(9)).all():
                        raise ValueError(f"Invalid mask or label code at {name}:{offset}")
                    observed = o.astype(bool)
                    v = (y != 0) & observed.any(axis=(0, 3))
                    z = x[observed]
                    good = z[np.isfinite(z)]
                    if good.size > 0:
                        raw_min = min(raw_min, float(good.min()))
                        raw_max = max(raw_max, float(good.max()))
                    paired = np.isin(y, (1, 2, 3))[None] & observed[..., 6] & observed[..., 2]
                    counts.update(
                        observed=z.size,
                        nonfinite=z.size - good.size,
                        above_one=int((good > 1).sum()),
                        dn_clip_low=int((good < 0).sum()),
                        dn_clip_high=int((good > 10000).sum()),
                        b8_b4_comparable=int(paired.sum()),
                        b8_gt_b4=int((paired & (x[..., 6] > x[..., 2])).sum()),
                        usable_pixels=int(v.sum()),
                    )
                    report["sample_index"].append(dict(
                        sample_id=sample_id, split=split, shard=shard, index_in_shard=counts["records"],
                        byte_offset=offset, lat=lat, lon=lon,
                        block_id=f"{int(np.floor(lat))}:{int(np.floor(lon))}",
                    ))
                    counts["records"] += 1
            report["shards"].append(dict(split=split, shard=shard, raw_min=raw_min, raw_max=raw_max, **counts))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    print(json.dumps(probe(args.root), allow_nan=False))
