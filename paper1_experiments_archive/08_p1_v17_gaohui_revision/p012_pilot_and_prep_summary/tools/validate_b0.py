#!/usr/bin/env python3
"""Validate and summarize local Stage B prep artifacts (no network)."""
from __future__ import annotations

import csv
import gzip
import hashlib
import json
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
EXPECTED_ROWS = 20148
EXPECTED_VALID = 281982992
REQ_STAC_FIELDS = ["patch_id", "shard", "item_id", "datetime", "platform", "relative_orbit",
                   "processing_baseline", "mgrs_tile", "cloud_cover", "bbox", "scl_href",
                   "band_hrefs", "raster_scale_offset_nodata"]
BANDS = ["B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B11", "B12"]


def utcnow():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    out = {"generated_utc": utcnow()}
    # metadata check
    meta_path = BASE / "test_20148_metadata.csv"
    if meta_path.exists():
        with open(meta_path, encoding="utf8", newline="") as f:
            rows = list(csv.DictReader(f))
        ids = [int(r["patch_id"]) for r in rows]
        out["metadata"] = {
            "rows": len(rows), "expected_rows": EXPECTED_ROWS,
            "unique_patch_ids": len(set(ids)), "duplicate_patch_ids": len(ids) - len(set(ids)),
            "total_valid_pixels": sum(int(r["valid_pixels"]) for r in rows),
            "expected_valid_pixels": EXPECTED_VALID,
            "sha256": sha256_file(meta_path),
        }
    # reconciliation check
    rec_path = BASE / "s0_full_20148_reconciliation.json"
    if rec_path.exists():
        rec = json.loads(rec_path.read_text(encoding="utf8"))
        out["reconciliation"] = {
            "all_confusion_equal": rec.get("all_confusion_equal"),
            "all_valid_pixels_match": rec.get("all_valid_pixels_match"),
            "overall_max_errors": rec.get("overall_max_errors"),
            "n_errors": rec.get("n_errors"),
            "metadata_checks": rec.get("metadata_checks"),
            "sha256": sha256_file(rec_path),
        }
    # stac check
    stac_dir = BASE / "stac"
    stac_shards = 0
    total_items = 0
    min_per_patch = None
    max_per_patch = 0
    total_gz_bytes = 0
    total_patches = 0
    total_requests = 0
    total_pages = 0
    total_retries = 0
    total_failures = 0
    meta_json_field_errors = 0
    field_counts = Counter()
    years = Counter()
    platforms = Counter()
    tiles = set()
    problem_shards = []
    manifest_rows = []
    missing_shards = []
    for s in range(1024):
        jp = stac_dir / f"shard_{s:05d}.jsonl.gz"
        mp = stac_dir / f"shard_{s:05d}.meta.json"
        if not jp.exists() or not mp.exists():
            missing_shards.append(s)
            continue
        try:
            md = json.loads(mp.read_text(encoding="utf8"))
            got_sha = sha256_file(jp)
            if md.get("jsonl_gz_sha256") != got_sha:
                meta_json_field_errors += 1
                problem_shards.append({"shard": s, "error": "sha mismatch"})
                continue
            stac_shards += 1
            total_items += int(md.get("n_items", 0))
            total_gz_bytes += jp.stat().st_size
            total_patches += int(md.get("n_patches", 0))
            min_per_patch = (md.get("items_min_per_patch") if min_per_patch is None
                             else min(min_per_patch, md.get("items_min_per_patch")))
            max_per_patch = max(max_per_patch, md.get("items_max_per_patch", 0))
            qs = md.get("query_stats", {})
            total_requests += int(qs.get("requests", 0))
            total_pages += int(qs.get("pages", 0))
            total_retries += int(qs.get("retries", 0))
            total_failures += int(qs.get("failures", 0))
            manifest_rows.append({
                "shard": s, "n_patches": md.get("n_patches"), "n_items": md.get("n_items"),
                "items_min_per_patch": md.get("items_min_per_patch"),
                "items_max_per_patch": md.get("items_max_per_patch"),
                "jsonl_gz_bytes": jp.stat().st_size, "jsonl_gz_sha256": got_sha,
                "requests": qs.get("requests"), "pages": qs.get("pages"),
                "retries": qs.get("retries"), "failures": qs.get("failures"),
            })
            # stream-read a sample check first/last and count lines/fields; full count may be costly,
            # so verify n_items by counting lines for every shard (compressed text is small).
            nlines = 0
            first = last = None
            first_line = last_line = None
            with gzip.open(jp, "rt", encoding="utf8") as gz:
                for line in gz:
                    if not line.strip():
                        continue
                    nlines += 1
                    if first_line is None:
                        first_line = line
                    last_line = line
            if first_line is not None:
                first = json.loads(first_line)
                last = json.loads(last_line)
                for k in REQ_STAC_FIELDS:
                    if k not in first:
                        meta_json_field_errors += 1
                if set(first.get("band_hrefs", {}).keys()) != set(BANDS):
                    meta_json_field_errors += 1
                if first.get("scl_href") is None:
                    meta_json_field_errors += 1
            if nlines != int(md.get("n_items", -1)):
                meta_json_field_errors += 1
                problem_shards.append({"shard": s, "error": f"line count {nlines} != {md.get('n_items')}"})
            else:
                for obj in (first, last):
                    if obj is not None:
                        dt = (obj.get("datetime") or "")[:4]
                        years[dt] += 1
                        platforms[str(obj.get("platform"))] += 1
                        if obj.get("mgrs_tile"):
                            tiles.add(obj["mgrs_tile"])
        except Exception as e:
            meta_json_field_errors += 1
            problem_shards.append({"shard": s, "error": f"{type(e).__name__}: {e}"})
    out["stac"] = {
        "shards_present": stac_shards, "expected_shards": 1024,
        "missing_shards": missing_shards[:20], "n_missing_shards": len(missing_shards),
        "total_items": total_items, "total_patches_in_stac_shards": total_patches,
        "items_min_per_patch": min_per_patch, "items_max_per_patch": max_per_patch,
        "avg_items_per_patch": (total_items / total_patches) if total_patches else None,
        "total_jsonl_gz_bytes": total_gz_bytes,
        "total_mb": round(total_gz_bytes / (1024 * 1024), 3),
        "requests": total_requests, "pages": total_pages,
        "retries": total_retries, "failures": total_failures,
        "field_or_sha_errors": meta_json_field_errors,
        "problem_shards_sample": problem_shards[:20],
        "sample_first_item": first if stac_shards else None,
        "sample_last_item": last if stac_shards else None,
        "first_last_year_counts": dict(years), "first_last_platform_counts": dict(platforms),
        "unique_tiles_first_last": len(tiles),
    }
    if manifest_rows:
        mpath = stac_dir / "stac_manifest.csv"
        with open(mpath, "w", encoding="utf8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(manifest_rows[0].keys()))
            w.writeheader()
            w.writerows(manifest_rows)
        out["stac"]["manifest"] = str(mpath)
        out["stac"]["manifest_sha256"] = sha256_file(mpath)
    out_path = BASE / "validate_b0_summary.json"
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    print(json.dumps(out, ensure_ascii=False, indent=2)[:6000])


if __name__ == "__main__":
    main()
