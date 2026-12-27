"""Stream-stage a manifest subset (e.g. train_3k_DRAFT / val_2000_DRAFT / Fig. A&B)
from Ruan's S3 .tar shards to verified local .npz files on EC2 NVMe.

Why: train_3k_DRAFT.csv spans 957 of 1,024 .tar shards (~176 GB total tars), while
the 3,000 .npz members themselves total only ~3.4 GB. Streaming each required .tar
once in memory and extracting only the listed members verifies npz_bytes & npz_sha256
and keeps Step 1 GPU training I/O fast and disk footprint minimal.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import tarfile
import time
from typing import Dict, List, Set, Tuple

from v72_data import read_v72_manifest


def _process_one_tar(
    bucket: str,
    archive_key: str,
    rows: List[Dict[str, object]],
    out_dir: Path,
    local_tar_root: Path | None,
) -> Tuple[int, int]:
    """Extract & verify all needed members from one .tar shard (local or S3)."""
    pending: Dict[str, Dict[str, object]] = {}
    skipped = 0
    for row in rows:
        split = str(row["split"]).strip()
        member = str(row["archive_member"]).strip()
        dst = out_dir / split / member
        if dst.is_file():
            raw = dst.read_bytes()
            if (
                len(raw) == int(row["npz_bytes"])
                and hashlib.sha256(raw).hexdigest() == str(row["npz_sha256"]).strip().lower()
            ):
                skipped += 1
                continue
        pending[Path(member).name] = row

    if not pending:
        return 0, skipped

    extracted_count = 0
    if local_tar_root is not None and (local_tar_root / archive_key).is_file():
        with tarfile.open(local_tar_root / archive_key, mode="r") as tf:
            for member_info in tf.getmembers():
                base = Path(member_info.name).name
                if base not in pending:
                    continue
                row = pending.pop(base)
                f = tf.extractfile(member_info)
                if f is None:
                    raise RuntimeError(f"Failed to read {base} from {archive_key}")
                raw = f.read()
                _verify_and_write(raw, row, out_dir)
                extracted_count += 1
    else:
        import boto3
        s3 = boto3.client("s3")
        resp = s3.get_object(Bucket=bucket, Key=archive_key.lstrip("/"))
        body = resp["Body"]
        try:
            with tarfile.open(fileobj=body, mode="r|") as tf:
                for member_info in tf:
                    if not member_info.isfile():
                        continue
                    base = Path(member_info.name).name
                    if base not in pending:
                        continue
                    row = pending.pop(base)
                    f = tf.extractfile(member_info)
                    if f is None:
                        raise RuntimeError(f"Failed to read {base} from s3://{bucket}/{archive_key}")
                    raw = f.read()
                    _verify_and_write(raw, row, out_dir)
                    extracted_count += 1
                    if not pending:
                        break
        finally:
            body.close()

    if pending:
        raise FileNotFoundError(
            f"Missing {len(pending)} members in {archive_key}: {sorted(pending.keys())[:5]}"
        )
    return extracted_count, skipped


def _verify_and_write(raw: bytes, row: Dict[str, object], out_dir: Path) -> None:
    expected_bytes = int(row["npz_bytes"])
    expected_sha = str(row["npz_sha256"]).strip().lower()
    if len(raw) != expected_bytes:
        raise ValueError(f"sample {row['sample_id']} bytes mismatch: {len(raw)} != {expected_bytes}")
    actual_sha = hashlib.sha256(raw).hexdigest()
    if actual_sha != expected_sha:
        raise ValueError(f"sample {row['sample_id']} sha256 mismatch: {actual_sha} != {expected_sha}")
    dst = out_dir / str(row["split"]).strip() / str(row["archive_member"]).strip()
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(".npz.tmp")
    tmp.write_bytes(raw)
    os.replace(tmp, dst)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", required=True, help="CSV manifest (e.g. train_3k_DRAFT.csv)")
    p.add_argument("--s3-bucket", required=True, help="S3 bucket hosting archive_key")
    p.add_argument("--out-dir", required=True, help="Local destination root for <split>/<sample_id>.npz")
    p.add_argument("--local-tar-root", default=None, help="Optional local mirror of tar shards")
    p.add_argument("--sample-ids", nargs="*", type=int, default=None, help="Optional subset of sample_ids (e.g. 98046 119361)")
    p.add_argument("--limit", type=int, default=None, help="Optional first-N rows (e.g. 32 for quick CPU check)")
    p.add_argument("--workers", type=int, default=16)
    args = p.parse_args()

    rows = read_v72_manifest(args.manifest, allow_test=False)
    if args.sample_ids:
        want: Set[int] = set(args.sample_ids)
        rows = [r for r in rows if int(r["sample_id"]) in want]
    if args.limit is not None:
        rows = rows[: args.limit]
    if not rows:
        raise ValueError("No rows selected for staging")

    grouped: Dict[str, List[Dict[str, object]]] = defaultdict(list)
    for row in rows:
        grouped[str(row["archive_key"]).strip()].append(row)

    bucket = args.s3_bucket.strip().replace("s3://", "").strip("/")
    out_dir = Path(args.out_dir).resolve()
    local_tar_root = Path(args.local_tar_root).resolve() if args.local_tar_root else None

    t0 = time.perf_counter()
    total_extracted = 0
    total_skipped = 0
    done_tars = 0
    total_tars = len(grouped)

    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futs = {
            pool.submit(_process_one_tar, bucket, key, grp, out_dir, local_tar_root): key
            for key, grp in grouped.items()
        }
        for fut in as_completed(futs):
            ext, skp = fut.result()
            total_extracted += ext
            total_skipped += skp
            done_tars += 1
            if done_tars % 50 == 0 or done_tars == total_tars:
                print(
                    f"[{done_tars}/{total_tars} tars] extracted={total_extracted} skipped={total_skipped} "
                    f"elapsed={time.perf_counter() - t0:.1f}s",
                    flush=True,
                )

    print(
        json.dumps(
            {
                "manifest": str(Path(args.manifest).resolve()),
                "out_dir": str(out_dir),
                "total_rows": len(rows),
                "total_tars": total_tars,
                "extracted": total_extracted,
                "already_verified": total_skipped,
                "elapsed_s": round(time.perf_counter() - t0, 2),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
