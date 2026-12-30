#!/usr/bin/env python3
"""Stage B0-2: Earth Search Sentinel-2 STAC 2019-2021 candidate metadata pre-crawl.

No COG/pixel reads; metadata only.  Isolated under --prep.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import math
import os
import re
import sys
import tarfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

PREP = Path("/opt/dlami/nvme/p012_stageB_prep")
STAC_SEARCH = "https://earth-search.aws.element84.com/v1/search"
DATETIME_RANGE = "2019-01-01T00:00:00Z/2021-12-31T23:59:59Z"
COLLECTION = "sentinel-2-c1-l2a"
BAND_MAP = [
    ("B02", "blue"), ("B03", "green"), ("B04", "red"), ("B05", "rededge1"),
    ("B06", "rededge2"), ("B07", "rededge3"), ("B08", "nir"), ("B8A", "nir08"),
    ("B11", "swir16"), ("B12", "swir22"),
]
ALL_ASSETS = [k for _, k in BAND_MAP] + ["scl"]
TL = threading.local()


def utcnow():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_write_text(path, text):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf8")
    os.replace(tmp, path)


def get_session():
    s = getattr(TL, "session", None)
    if s is None:
        s = requests.Session()
        adapter = HTTPAdapter(max_retries=Retry(total=0, connect=0, read=0, redirect=3),
                              pool_connections=4, pool_maxsize=4)
        s.mount("https://", adapter)
        s.mount("http://", adapter)
        TL.session = s
    return s


class Stats:
    def __init__(self):
        self.lock = threading.Lock()
        self.data = {"requests": 0, "pages": 0, "items": 0, "retries": 0,
                     "failures": 0, "bytes": 0, "patches": 0, "query_seconds": 0.0}

    def add(self, **kw):
        with self.lock:
            for k, v in kw.items():
                self.data[k] = self.data.get(k, 0) + v

    def snapshot(self):
        with self.lock:
            return dict(self.data)


def http_request(session, method, url, body, stats, timeout=(10, 30)):
    last = None
    for attempt in range(6):
        t0 = time.time()
        try:
            if method == "POST":
                r = session.post(url, json=body, timeout=timeout)
            else:
                r = session.get(url, timeout=timeout)
            stats.add(requests=1, bytes=len(r.content))
            if r.status_code in (429, 500, 502, 503, 504):
                ra = r.headers.get("Retry-After")
                wait = float(ra) if ra and ra.isdigit() else min(30, 2 ** attempt)
                stats.add(retries=1)
                last = RuntimeError(f"HTTP {r.status_code}")
                time.sleep(wait + 0.1 * ((attempt + 1) % 3))
                continue
            if r.status_code != 200:
                raise RuntimeError(f"STAC HTTP {r.status_code}: {r.text[:160]}")
            return r.json()
        except Exception as e:
            last = e
            stats.add(retries=1)
            time.sleep(min(20, 2 ** attempt) + 0.1 * (attempt % 3))
    stats.add(failures=1)
    raise RuntimeError(f"STAC request failed after retries: {last}")


def parse_scalar_ok(v):
    if v is None:
        return None
    try:
        return int(v)
    except Exception:
        return v


def compact_candidate(item, patch_id, shard):
    props = item.get("properties", {}) or {}
    assets = item.get("assets", {}) or {}
    puri = props.get("s2:product_uri", "") or ""
    m = re.search(r"_R(\d{3})_", puri)
    orbit = m.group(1) if m else props.get("s2:relative_orbit")
    if orbit is not None:
        orbit = str(orbit).zfill(3) if str(orbit).isdigit() else str(orbit)
    tile = props.get("grid:code") or props.get("s2:tile_id") or ""
    if isinstance(tile, str) and tile.startswith("MGRS-"):
        tile = tile[len("MGRS-"):]
    scl_href = (assets.get("scl") or {}).get("href")
    band_hrefs = {}
    per_band = {}
    for band, key in BAND_MAP:
        a = assets.get(key) or {}
        if a.get("href"):
            band_hrefs[band] = a["href"]
        rb = (a.get("raster:bands") or [{}])[0]
        per_band[band] = [rb.get("scale"), rb.get("offset"), rb.get("nodata")]
    srb = ((assets.get("scl") or {}).get("raster:bands") or [{}])[0]
    per_band["SCL"] = [srb.get("scale"), srb.get("offset"), srb.get("nodata")]
    uniq = {json.dumps(v) for v in per_band.values()}
    if len(uniq) == 1:
        first = next(iter(per_band.values()))
        scale_summary = {"scale": first[0], "offset": first[1], "nodata": first[2],
                         "uniform": True, "bands_checked": list(per_band.keys())}
    else:
        scale_summary = {"uniform": False, "per_band": per_band}
    return {
        "patch_id": int(patch_id), "shard": int(shard),
        "item_id": item.get("id"),
        "datetime": props.get("datetime"),
        "platform": props.get("platform"),
        "relative_orbit": orbit,
        "processing_baseline": props.get("s2:processing_baseline"),
        "mgrs_tile": tile,
        "cloud_cover": props.get("eo:cloud_cover"),
        "bbox": item.get("bbox"),
        "scl_href": scl_href,
        "band_hrefs": band_hrefs,
        "raster_scale_offset_nodata": scale_summary,
    }


def query_patch(session, row, shard, stats):
    pid = int(row["patch_id"])
    lat = float(row["lat"])
    lon = float(row["lon"])
    dlat = 800.0 / 111320.0
    dlon = dlat / max(math.cos(math.radians(lat)), 0.05)
    bbox = [max(-180.0, lon - dlon), max(-90.0, lat - dlat),
            min(180.0, lon + dlon), min(90.0, lat + dlat)]
    # Earth Search returns HTTP 502 around limit>=400 on dense/high-lat
    # queries; limit=300 is reliable and avoids needless second pages (typical 200-204 items).
    limit = 300
    body = {"collections": [COLLECTION], "bbox": bbox,
            "datetime": DATETIME_RANGE, "limit": limit}
    url = STAC_SEARCH
    method = "POST"
    cur = body
    out = []
    seen_ids = set()
    t0 = time.time()
    seen_pages = set()
    expected = None
    for page in range(200):
        signature = (method, url, json.dumps(cur, sort_keys=True))
        if signature in seen_pages:
            raise RuntimeError("STAC pagination loop")
        seen_pages.add(signature)
        d = http_request(session, method, url, cur, stats)
        if page == 0:
            expected = d.get("numberMatched", (d.get("context") or {}).get("matched"))
        stats.add(pages=1)
        feats = d.get("features", []) or []
        for item in feats:
            iid = item.get("id")
            if iid in seen_ids:
                continue
            seen_ids.add(iid)
            out.append(compact_candidate(item, pid, shard))
        nxt = None
        for l in d.get("links", []) or []:
            if l.get("rel") == "next":
                nxt = l
                break
        # A short page may still have a next link.
        if nxt is None:
            break
        from urllib.parse import urljoin, urlparse
        target = urljoin(url, nxt["href"])
        if urlparse(target).netloc != urlparse(STAC_SEARCH).netloc or not target.startswith("https://"):
            raise RuntimeError("unexpected STAC next host")
        nm = (nxt.get("method") or "GET").upper()
        if nm == "POST":
            url = target
            method = "POST"
            cur = {**(body if nxt.get("merge") else {}), **(nxt.get("body") or {})}
        elif nm == "GET":
            url = target
            method = "GET"
            cur = None
        else:
            raise RuntimeError("unsupported STAC pagination method")
    else:
        raise RuntimeError("STAC pagination cap reached")
    if expected is not None and len(out) != int(expected):
        raise RuntimeError("STAC unique item count mismatch")
    out.sort(key=lambda r: (r.get("datetime") or "", r.get("item_id") or ""))
    stats.add(items=len(out), patches=1, query_seconds=time.time() - t0)
    return out


def make_bundle(prep, kind, shards, files_list):
    if not shards:
        return None
    outbox = prep / "outbox"
    outbox.mkdir(parents=True, exist_ok=True)
    first, last = min(shards), max(shards)
    name = f"b0_stac_stac_{first:05d}_{last:05d}.tar.gz"
    dst = outbox / name
    tmp = outbox / (name + ".part")
    with tarfile.open(tmp, "w:gz", compresslevel=6) as tf:
        for rel in files_list:
            tf.add(prep / rel, arcname=rel)
    os.replace(tmp, dst)
    sha = sha256_file(dst)
    (outbox / (name + ".sha256")).write_text(f"{sha}  {name}\n", encoding="utf8")
    manifest = {"prefix": "b0_stac", "kind": kind, "created_utc": utcnow(),
                "shards": sorted(int(s) for s in shards), "archive": name,
                "sha256": sha, "bytes": dst.stat().st_size, "files": len(files_list)}
    atomic_write_text(outbox / f"{name}.json", json.dumps(manifest, ensure_ascii=False) + "\n")
    return manifest


def load_existing_bundles(prep):
    bundled = set()
    outbox = prep / "outbox"
    if outbox.exists():
        for p in sorted(outbox.glob("b0_stac_stac_*.json")):
            try:
                d = json.loads(p.read_text())
                bundled.update(int(x) for x in d.get("shards", []))
            except Exception:
                continue
    return bundled


def bundle_stac(prep, shards):
    files = []
    for s in sorted(shards):
        files.append(f"stac/shard_{s:05d}.jsonl.gz")
        files.append(f"stac/shard_{s:05d}.meta.json")
    return make_bundle(prep, "stac", shards, files)


def read_meta(prep, shard):
    p = prep / "meta" / f"shard_{shard:05d}.csv"
    with open(p, encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def process_shard(prep, shard, workers=5):
    rows = read_meta(prep, shard)
    stats = Stats()
    out_records = {}
    def work(row):
        sess = get_session()
        recs = query_patch(sess, row, shard, stats)
        return int(row["patch_id"]), recs
    errors = []
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(work, r) for r in rows]
        for fut in as_completed(futs):
            try:
                pid, recs = fut.result()
                out_records[pid] = recs
            except Exception as e:
                errors.append(e)
                for f2 in futs:
                    f2.cancel()
                break
    if errors:
        raise RuntimeError(f"shard {shard} query errors: {errors[:3]}")
    ordered = []
    for r in rows:
        pid = int(r["patch_id"])
        ordered.extend(out_records[pid])
    tmp_jsonl = prep / "stac" / f"shard_{shard:05d}.jsonl.gz.tmp"
    with gzip.open(tmp_jsonl, "wt", encoding="utf8", compresslevel=9) as gz:
        for rec in ordered:
            gz.write(json.dumps(rec, ensure_ascii=False, separators=(",", ":")) + "\n")
    dst_jsonl = prep / "stac" / f"shard_{shard:05d}.jsonl.gz"
    os.replace(tmp_jsonl, dst_jsonl)
    per_patch = [len(out_records[int(r["patch_id"])]) for r in rows]
    meta = {
        "shard": shard, "n_patches": len(rows), "n_items": len(ordered),
        "items_min_per_patch": min(per_patch) if per_patch else 0,
        "items_max_per_patch": max(per_patch) if per_patch else 0,
        "query_stats": stats.snapshot(), "generated_utc": utcnow(),
        "jsonl_gz_sha256": sha256_file(dst_jsonl),
        "jsonl_gz_bytes": dst_jsonl.stat().st_size,
        "patches": len(out_records),
    }
    atomic_write_text(prep / "stac" / f"shard_{shard:05d}.meta.json",
                      json.dumps(meta, ensure_ascii=False, separators=(",", ":")) + "\n")
    return meta


def run_stac(prep, start, end, workers=5, bundle_every=32):
    for sub in ("stac", "outbox", "state", "logs"):
        (prep / sub).mkdir(parents=True, exist_ok=True)
    bundled = load_existing_bundles(prep)
    done = set()
    for s in range(start, end + 1):
        if ((prep / "stac" / f"shard_{s:05d}.jsonl.gz").exists()
                and (prep / "stac" / f"shard_{s:05d}.meta.json").exists()):
            done.add(s)
    pending = sorted(s for s in done if s not in bundled)
    last_bundle = time.time()
    cum_stats = {"requests": 0, "pages": 0, "items": 0, "retries": 0, "failures": 0,
                 "bytes": 0, "patches": 0, "query_seconds": 0.0}
    # seed cumulative stats from prior progress if present
    prog_path = prep / "state" / f"stac_progress_{start:05d}_{end:05d}.json"
    if prog_path.exists():
        try:
            old = json.loads(prog_path.read_text())
            for k in cum_stats:
                cum_stats[k] = old.get("cumulative", {}).get(k, 0)
        except Exception:
            pass
    t0 = time.time()
    print(f"[stac start] range={start:05d}-{end:05d} already_done={len(done)} workers={workers}", flush=True)
    for shard in range(start, end + 1):
        if (prep / "state" / "PAUSE_STAC").exists():
            print(f"[stac paused] before shard {shard:05d}", flush=True)
            break
        if shard in done:
            continue
        st = time.time()
        ok = False
        last_err = None
        for attempt in range(1, 6):
            try:
                meta = process_shard(prep, shard, workers)
                for k, v in meta["query_stats"].items():
                    cum_stats[k] = cum_stats.get(k, 0) + v
                print(f"[stac] {shard:05d} ok patches={meta['n_patches']} items={meta['n_items']} "
                      f"items/patch={meta['items_min_per_patch']}-{meta['items_max_per_patch']} "
                      f"gz={meta['jsonl_gz_bytes']} elapsed={time.time()-st:.1f}s", flush=True)
                ok = True
                break
            except Exception as e:
                last_err = e
                print(f"[stac error] shard {shard:05d} attempt={attempt} {type(e).__name__}: {e}", flush=True)
                # remove partial shard outputs
                for suf in (".jsonl.gz", ".meta.json", ".jsonl.gz.tmp", ".meta.json.tmp"):
                    p = prep / "stac" / f"shard_{shard:05d}{suf}"
                    try:
                        if p.exists():
                            p.unlink()
                    except Exception:
                        pass
                time.sleep(min(30, 5 * attempt))
        if not ok:
            raise RuntimeError(f"STAC shard {shard} failed: {last_err}")
        done.add(shard)
        if shard not in bundled:
            pending.append(shard)
        now = time.time()
        if len(pending) >= bundle_every or (pending and now - last_bundle >= 300):
            b = bundle_stac(prep, pending)
            if b:
                bundled.update(pending)
                print(f"[stac bundle] {b['archive']} shards={len(b['shards'])} bytes={b['bytes']} sha={b['sha256'][:16]}", flush=True)
            pending = []
            last_bundle = now
        progress = {"updated_utc": utcnow(), "range": [start, end], "done_in_range": len(done),
                    "pending_bundle": len(pending), "elapsed_s": round(time.time() - t0, 1),
                    "last_shard": shard, "cumulative": cum_stats}
        atomic_write_text(prog_path, json.dumps(progress) + "\n")
    if pending:
        b = bundle_stac(prep, pending)
        if b:
            bundled.update(pending)
            print(f"[stac bundle] final {b['archive']} shards={len(b['shards'])} bytes={b['bytes']} sha={b['sha256'][:16]}", flush=True)
    done_count = sum(1 for s in range(start, end + 1)
                     if (prep / "stac" / f"shard_{s:05d}.jsonl.gz").exists()
                     and (prep / "stac" / f"shard_{s:05d}.meta.json").exists())
    final = {"finished_utc": utcnow(), "range": [start, end], "done": done_count,
             "expected": end - start + 1,
             "all_outputs_bundled": all(s in bundled for s in range(start, end + 1)),
             "elapsed_s": round(time.time() - t0, 1), "cumulative": cum_stats,
             "paused": (prep / "state" / "PAUSE_STAC").exists()}
    atomic_write_text(prep / "state" / f"stac_done_{start:05d}_{end:05d}.json",
                      json.dumps(final) + "\n")
    print(f"[stac DONE] range={start:05d}-{end:05d} done={done_count}/{end-start+1} "
          f"all_bundled={final['all_outputs_bundled']} elapsed={time.time()-t0:.1f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=int, required=True)
    ap.add_argument("--end", type=int, required=True)
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--bundle-every", type=int, default=32)
    ap.add_argument("--prep", type=Path, default=PREP)
    args = ap.parse_args()
    run_stac(args.prep, args.start, args.end, args.workers, args.bundle_every)


if __name__ == "__main__":
    main()
