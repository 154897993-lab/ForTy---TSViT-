"""Verify staged shard receipts and publish full train/validation indexes and train moments."""

from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np

from v72_stage_forty import AWS, BUCKET, PREFIX, TOTALS, done_keys, publish


def sha256(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def candidate_subset(source, target, count):
    """Draft proportionally across geographic blocks and dominant valid classes."""
    fields = [f"valid_class_{i}" for i in range(1, 9)]
    strata = defaultdict(list)
    seed = "v72-draft-20261130"
    with source.open(encoding="utf8", newline="") as handle:
        reader = csv.DictReader(handle)
        header = reader.fieldnames
        for row in reader:
            support = [int(row[c]) for c in fields]
            label = support.index(max(support)) + 1 if any(support) else 0
            strata[row["block_id"], label].append(row)
    population = sum(map(len, strata.values()))
    if not 0 < count <= population:
        raise ValueError("Requested draft subset exceeds its parent split")
    quota = {key: len(rows) * count // population for key, rows in strata.items()}
    ranking = sorted(strata, key=lambda key: (-(len(strata[key]) * count % population), key))
    for key in ranking[:count - sum(quota.values())]:
        quota[key] += 1
    selection = []
    for key, rows in strata.items():
        rows.sort(key=lambda r: hashlib.sha256(f"{seed}:{r['split']}:{r['sample_id']}".encode()).digest())
        selection.extend(rows[:quota[key]])
    if len(selection) != count:
        raise ValueError("Incorrect draft sample count")
    selection.sort(key=lambda r: (r["archive_key"], int(r["index_in_shard"])))
    with target.open("w", encoding="utf8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=header)
        writer.writeheader()
        writer.writerows(selection)


def main():
    mount = Path("/mnt/forty-data")
    metadata = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8-sig"))
    splits = {r["name"]: list(map(int, r["shardLengths"])) for r in metadata["splits"]}
    expected = {f"{PREFIX}{s}/{i:05d}.done.json" for s in TOTALS for i in range(1024)}
    complete = done_keys()
    if expected != complete:
        raise ValueError(f"Full dataset unavailable; missing={len(expected - complete)} extra={len(complete - expected)}")

    output = mount / "v72-forty-finalize"
    if not mount.is_mount() or shutil.disk_usage(mount).free < 1024**3:
        raise ValueError("Expected mounted data volume")
    output.mkdir(exist_ok=True)
    subprocess.run([AWS, "s3", "sync", f"s3://{BUCKET}/{PREFIX}", str(output),
                    "--exclude", "*", "--include", "*.done.json", "--include", "*.csv",
                    "--only-show-errors"], check=True)
    ids, receipts, hashes = set(), [], []
    count = np.zeros((4, 10), dtype=np.int64)
    total = np.zeros((4, 10), dtype=np.float64)
    squares = np.zeros_like(total)
    sizes = Counter()
    for split, expected_total in TOTALS.items():
        path = output / f"{split}_manifest.csv"
        with path.open("w", encoding="utf8", newline="") as target:
            writer = None
            rows_written = 0
            for shard, size in enumerate(splits[split]):
                receipt = json.loads((output / split / f"{shard:05d}.done.json").read_text(encoding="utf8"))
                shard_index = output / split / f"{shard:05d}.csv"
                prefix = f"{PREFIX}{split}/{shard:05d}"
                if (receipt["split"], receipt["shard"], receipt["samples"]) != (split, shard, size):
                    raise ValueError(f"Receipt identity mismatch: {split}/{shard}")
                if (receipt["index"]["key"] != prefix + ".csv" or receipt["archive"]["key"] != prefix + ".tar"
                    or receipt["index"]["sha256"] != sha256(shard_index)):
                    raise ValueError(f"Index integrity failed: {split}/{shard}")
                receipts.append(receipt)
                sizes[split] += receipt["archive"]["bytes"]
                if split == "train":
                    moments = receipt["moments"]
                    count += np.asarray(moments["count"], dtype=np.int64)
                    total += np.asarray(moments["sum"], dtype=np.float64)
                    squares += np.asarray(moments["sum_squares"], dtype=np.float64)
                with shard_index.open(encoding="utf8", newline="") as handle:
                    source = csv.DictReader(handle)
                    if writer is None:
                        writer = csv.DictWriter(target, fieldnames=[*source.fieldnames, "archive_key"])
                        writer.writeheader()
                    shard_rows = 0
                    for i, row in enumerate(source):
                        sid = int(row["sample_id"])
                        if (sid in ids or row["split"] != split or i != int(row["index_in_shard"])
                            or row["source_shard"] != receipt["source"]["name"]):
                            raise ValueError(f"Duplicate ID or invalid provenance: {sid}")
                        ids.add(sid)
                        writer.writerow(dict(row, archive_key=receipt["archive"]["key"]))
                        shard_rows += 1
                    if shard_rows != size:
                        raise ValueError(f"Index size mismatch: {split}/{shard}")
                    rows_written += shard_rows
            if rows_written != expected_total:
                raise ValueError(f"Unexpected total for {split}: {rows_written}")
        hashes.append(publish(path, f"{PREFIX}manifests/{path.name}"))
    if (count <= 0).any():
        raise ValueError("Missing train support in at least one season/band")
    mean = total / count
    sd = np.sqrt(np.maximum(squares / count - mean**2, 0))
    if (sd <= 0).any():
        raise ValueError("Degenerate train per-channel variance")
    norm = output / "norm_stats_train160k_staging.json"
    norm.write_text(json.dumps(dict(
        split="train", count=count.tolist(), mean=mean.tolist(), std=sd.tolist(), ddof=0,
        band_order=["B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B11", "B12"],
        season_order=["DJF", "MAM", "JJA", "SON"],
        missing_value_processing="Exclude O=0 from train statistics; set O=0 to 0 after Z-score in the loader.",
    ), indent=2) + "\n", encoding="utf8")
    hashes.append(publish(norm, f"{PREFIX}manifests/{norm.name}"))
    draft_plan = (
        ("train_manifest.csv", "train_20k_DRAFT.csv", 20000),
        ("train_20k_DRAFT.csv", "train_3k_DRAFT.csv", 3000),
        ("validation_manifest.csv", "val_2000_DRAFT.csv", 2000),
    )
    for parent, name, size in draft_plan:
        draft = output / name
        candidate_subset(output / parent, draft, size)
        hashes.append(publish(draft, f"{PREFIX}manifests/{name}"))
    summary = output / "staging_acceptance.json"
    summary.write_text(json.dumps(dict(status="full_train_and_validation_staging_checked",
        samples=TOTALS, shard_counts={s: 1024 for s in TOTALS}, archive_bytes=dict(sizes),
        index_and_stats=hashes, official_test_accessed=False, formal_trainer_contract_frozen=False,
        subset_status="draft only; proportional allocation by 1-degree block and dominant valid class",
    ), indent=2) + "\n", encoding="utf8")
    publish(summary, f"{PREFIX}manifests/{summary.name}")
    print(summary.read_text(encoding="utf8"), flush=True)


if __name__ == "__main__":
    main()
