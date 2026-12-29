# -*- coding: utf-8 -*-
"""Stage B: Block-clustered Earth Search STAC search + multi-worker (default 64 on AWS)
1.28 km patch-level SCL cloud/shadow stratification + 2019/2021 same-season gap-filling.

Design highlights:
  - Queries STAC once per 100 km (1 deg x 1 deg) block bbox [lon_min, lat_min, lon_max, lat_max]
    instead of 20,148 single-point calls (~10-15x fewer API requests).
  - Evaluates exact 1.28 km patch-level SCL (classes 8-10 cloud, 3 shadow) via HTTP-Range COG
    reads; NEVER substitutes scene-level eo:cloud_cover for final selection.
  - Block-level checkpointing (`stac_blocks/`, `scl_blocks/`) makes 20,148-patch runs 100%
    crash-resumable.
  - Outputs strictly separated manifests for Exp 1 (2020 main), Exp 2 (2019/2021 gap-fill),
    Clear Single-Date Controls (<5%), and Exp 4 (all-4-season 2020 persistent cloud subset).
"""
from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter

# Import shared COG reader from parent realcloud_pilot/
PILOT_DIR = Path(__file__).resolve().parents[1]
if str(PILOT_DIR) not in sys.path:
    sys.path.insert(0, str(PILOT_DIR))
from cog_window import read_cog_window  # noqa: E402

STAC_SEARCH_URL = "https://earth-search.aws.element84.com/v1/search"
STAC_ITEM_BASE = "https://earth-search.aws.element84.com/v1/collections/sentinel-2-l2a/items"
COLLECTION = "sentinel-2-l2a"
SEASONS = ("DJF", "MAM", "JJA", "SON")
BINS = ("5-20%", "20-50%", ">=50%")
BIN_TARGETS = {"5-20%": 0.125, "20-50%": 0.35, ">=50%": 0.70}

COLS = [
    "patch_id", "lat", "lon", "block_id_100km", "year", "season", "date", "item_id", "tile",
    "source_collection", "processing_baseline",
    "cloud_frac_patch", "shadow_frac_patch", "valid_frac_patch",
    "year_gap", "season_gap", "source", "cloud_bin", "selection_tier",
    "scene_cloud_cover", "asset_scl_url", "asset_b04_url", "stac_item_url",
]

_TL = threading.local()


def get_session(pool_size: int = 16) -> requests.Session:
    s = getattr(_TL, "session", None)
    if s is None:
        s = requests.Session()
        ad = HTTPAdapter(pool_connections=pool_size, pool_maxsize=pool_size)
        s.mount("https://", ad)
        s.mount("http://", ad)
        _TL.session = s
    return s


def month_to_season(m: int) -> str:
    return "DJF" if m in (12, 1, 2) else ("MAM" if m in (3, 4, 5) else ("JJA" if m in (6, 7, 8) else "SON"))


def full_year_range(year: int) -> str:
    return f"{year - 1}-12-01T00:00:00Z/{year}-11-30T23:59:59Z"


def season_range(year: int, season: str) -> str:
    if season == "DJF":
        feb = "29" if (year % 4 == 0 and (year % 100 != 0 or year % 400 == 0)) else "28"
        return f"{year - 1}-12-01T00:00:00Z/{year}-02-{feb}T23:59:59Z"
    return {
        "MAM": f"{year}-03-01T00:00:00Z/{year}-05-31T23:59:59Z",
        "JJA": f"{year}-06-01T00:00:00Z/{year}-08-31T23:59:59Z",
        "SON": f"{year}-09-01T00:00:00Z/{year}-11-30T23:59:59Z",
    }[season]


def classify_bin(c: float) -> str:
    return "<5%" if c < 0.05 else ("5-20%" if c < 0.20 else ("20-50%" if c < 0.50 else ">=50%"))


def stac_search_bbox(bbox: List[float], dt_range: str, session: requests.Session, retries: int = 10) -> List[dict]:
    """Query Earth Search STAC by [lon_min, lat_min, lon_max, lat_max] bbox."""
    payload = {
        "collections": [COLLECTION],
        "bbox": bbox,
        "datetime": dt_range,
        "limit": 250,
    }
    out: List[dict] = []
    next_url: Optional[str] = STAC_SEARCH_URL
    next_body: Optional[dict] = payload
    while next_url is not None:
        data = None
        last_err = None
        for att in range(retries):
            try:
                r = session.post(next_url, json=next_body, timeout=(12, 40)) if next_body else session.get(next_url, timeout=(12, 40))
                if r.status_code == 200:
                    data = r.json()
                    break
                if r.status_code in (429, 500, 502, 503, 504):
                    last_err = f"HTTP {r.status_code}"
                    time.sleep(min(30.0, 1.5 * (1.7 ** att)))
                    continue
                r.raise_for_status()
            except Exception as exc:
                last_err = str(exc)
                time.sleep(min(30.0, 1.5 * (1.7 ** att)))
        if data is None:
            raise RuntimeError(f"STAC bbox failed {bbox} {dt_range}: {last_err}")
        for feat in data.get("features", []):
            props = feat.get("properties", {})
            assets = feat.get("assets", {})
            scl_href = assets.get("scl", {}).get("href", "")
            if not scl_href:
                continue
            out.append({
                "id": feat["id"],
                "bbox": feat.get("bbox"),
                "datetime": props.get("datetime", ""),
                "eo_cc": float(props.get("eo:cloud_cover", -1.0)),
                "tile": str(props.get("grid:code", "")).replace("MGRS-", "") or feat["id"].split("_")[1],
                "pb": f"{props.get('s2:processing_baseline', 'unknown')}|boa_offset={props.get('earthsearch:boa_offset_applied')}",
                "scl": scl_href,
                "b04": assets.get("red", {}).get("href", ""),
            })
        nxt = next((lk for lk in data.get("links", []) if lk.get("rel") == "next"), None)
        if nxt is None:
            break
        next_url = nxt["href"]
        next_body = nxt.get("body", payload) if nxt.get("method", "GET").upper() == "POST" else None
    return out


def point_in_bbox(lat: float, lon: float, bb: Optional[List[float]]) -> bool:
    return bool(bb and len(bb) >= 4 and bb[0] <= lon <= bb[2] and bb[1] <= lat <= bb[3])


def eval_patch_scene(patch_row: dict, feat: dict, year: int, source_tag: str) -> Optional[dict]:
    sess = get_session()
    try:
        scl, _ = read_cog_window(feat["scl"], lat=patch_row["lat"], lon=patch_row["lon"], window_m=1280.0, session=sess)
    except Exception:
        return None
    valid = scl != 0
    n_val = int(valid.sum())
    v_frac = n_val / float(max(1, scl.size))
    c_frac = float((np.isin(scl, (8, 9, 10)) & valid).sum()) / float(max(1, n_val)) if n_val else 0.0
    s_frac = float(((scl == 3) & valid).sum()) / float(max(1, n_val)) if n_val else 0.0
    day = feat["datetime"][:10]
    season = month_to_season(int(day[5:7]))
    c_bin = classify_bin(c_frac)
    return {
        "patch_id": int(patch_row["patch_id"]),
        "lat": float(patch_row["lat"]),
        "lon": float(patch_row["lon"]),
        "block_id_100km": str(patch_row["block_id_100km"]),
        "year": year,
        "season": season,
        "date": day,
        "item_id": feat["id"],
        "tile": feat["tile"],
        "source_collection": COLLECTION,
        "processing_baseline": feat["pb"],
        "cloud_frac_patch": round(c_frac, 4),
        "shadow_frac_patch": round(s_frac, 4),
        "valid_frac_patch": round(v_frac, 4),
        "year_gap": year - 2020,
        "season_gap": 0,
        "source": source_tag,
        "cloud_bin": c_bin,
        "selection_tier": "clear_control" if (v_frac >= 0.90 and c_frac < 0.05) else (
            "candidate_pool" if (v_frac >= 0.90 and c_frac >= 0.05) else "low_valid_excluded"
        ),
        "scene_cloud_cover": round(feat["eo_cc"], 2),
        "asset_scl_url": feat["scl"],
        "asset_b04_url": feat["b04"],
        "stac_item_url": f"{STAC_ITEM_BASE}/{feat['id']}",
    }


def select_primary_slot(slot_df: pd.DataFrame, pref_bin: str) -> Optional[dict]:
    elig = slot_df[(slot_df["valid_frac_patch"] >= 0.90) & (slot_df["cloud_frac_patch"] >= 0.05)].copy()
    if elig.empty:
        return None
    elig["abs_gap"] = elig["year_gap"].abs()
    elig = elig[elig["abs_gap"] == elig["abs_gap"].min()].copy()
    if (elig["cloud_bin"] == pref_bin).any():
        pool = elig[elig["cloud_bin"] == pref_bin].copy()
        target = BIN_TARGETS[pref_bin]
    else:
        idx = BINS.index(pref_bin)
        pool, target = elig, 0.35
        for fb in sorted(BINS, key=lambda b: abs(BINS.index(b) - idx)):
            if (elig["cloud_bin"] == fb).any():
                pool = elig[elig["cloud_bin"] == fb].copy()
                target = BIN_TARGETS[fb]
                break
    pool["yr_pref"] = pool["year"].map({2020: 0, 2021: 1, 2019: 2}).fillna(3)
    pool["dist"] = (pool["cloud_frac_patch"] - target).abs()
    row = pool.sort_values(["yr_pref", "dist", "valid_frac_patch", "date"], ascending=[True, True, False, True]).iloc[0]
    d = row[COLS].to_dict()
    yr_tag = "2020" if int(d["year_gap"]) == 0 else f"gapfill_{int(d['year'])}"
    d["selection_tier"] = f"primary_{yr_tag}_{d['cloud_bin']}"
    return d


def process_block(
    block_id: str,
    bbox: List[float],
    block_patches: List[dict],
    cache_dir: Path,
    scl_dir: Path,
    workers: int,
    max_dates_per_slot: int,
    enable_gapfill: bool,
) -> Path:
    """Process one 100 km spatial block with full caching and checkpointing."""
    out_csv = scl_dir / f"block_{block_id}.csv"
    if out_csv.is_file():
        return out_csv

    stac_file = cache_dir / f"stac_2020_{block_id}.json"
    if stac_file.is_file():
        feats_2020 = json.loads(stac_file.read_text(encoding="utf-8"))
    else:
        feats_2020 = stac_search_bbox(bbox, full_year_range(2020), get_session())
        stac_file.write_text(json.dumps(feats_2020), encoding="utf-8")

    # Build deduplicated (patch, season, date) jobs for 2020
    jobs = []
    for prow in block_patches:
        lat, lon = prow["lat"], prow["lon"]
        by_s_d: Dict[Tuple[str, str], dict] = {}
        for f in feats_2020:
            if not point_in_bbox(lat, lon, f["bbox"]):
                continue
            day = f["datetime"][:10]
            if len(day) < 10:
                continue
            season = month_to_season(int(day[5:7]))
            key = (season, day)
            if key not in by_s_d:
                by_s_d[key] = f
        for season in SEASONS:
            dates = sorted([d for (s, d) in by_s_d if s == season])
            if max_dates_per_slot > 0 and len(dates) > max_dates_per_slot:
                idxs = np.linspace(0, len(dates) - 1, max_dates_per_slot, dtype=int)
                dates = [dates[i] for i in sorted(set(idxs.tolist()))]
            for d in dates:
                jobs.append((prow, by_s_d[(season, d)], 2020, "earthsearch_s2l2a_2020"))

    recs = []
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(eval_patch_scene, *j) for j in jobs]
        for fut in as_completed(futs):
            r = fut.result()
            if r is not None:
                recs.append(r)

    # Gap-fill any (patch, season) lacking valid 2020 cloud from 2021 / 2019
    if enable_gapfill:
        df_tmp = pd.DataFrame(recs) if recs else pd.DataFrame(columns=COLS)
        missing_seasons = set()
        missing_pairs = []
        for prow in block_patches:
            pid = int(prow["patch_id"])
            for s in SEASONS:
                sub = df_tmp[
                    (df_tmp["patch_id"] == pid) & (df_tmp["season"] == s)
                    & (df_tmp["valid_frac_patch"] >= 0.90) & (df_tmp["cloud_frac_patch"] >= 0.05)
                ]
                if sub.empty:
                    missing_seasons.add(s)
                    missing_pairs.append((prow, s))
        if missing_pairs:
            gf_jobs = []
            for yr in (2021, 2019):
                for s in sorted(missing_seasons):
                    try:
                        gf_feats = stac_search_bbox(bbox, season_range(yr, s), get_session(), retries=4)
                    except Exception:
                        continue
                    for prow, ms in missing_pairs:
                        if ms != s:
                            continue
                        seen_d = set()
                        for f in gf_feats:
                            day = f["datetime"][:10]
                            if day in seen_d or not point_in_bbox(prow["lat"], prow["lon"], f["bbox"]):
                                continue
                            seen_d.add(day)
                            gf_jobs.append((prow, f, yr, f"earthsearch_s2l2a_{yr}_gapfill"))
                            if max_dates_per_slot > 0 and len(seen_d) >= max_dates_per_slot:
                                break
            with ThreadPoolExecutor(max_workers=workers) as ex:
                for fut in as_completed([ex.submit(eval_patch_scene, *j) for j in gf_jobs]):
                    r = fut.result()
                    if r is not None:
                        recs.append(r)

    df_out = pd.DataFrame(recs)[COLS] if recs else pd.DataFrame(columns=COLS)
    df_out.to_csv(out_csv, index=False)
    return out_csv


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--index-dir", type=Path, required=True, help="Output dir from Stage A")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--workers", type=int, default=64, help="Concurrent COG readers per block (or total if block-workers=1)")
    p.add_argument("--block-workers", type=int, default=8, help="Concurrent 100 km blocks to process in parallel")
    p.add_argument("--max-dates-per-slot", type=int, default=8, help="Max dates sampled per (patch, season); 0=all")
    p.add_argument("--no-gapfill", action="store_true")
    p.add_argument("--max-blocks", type=int, default=0, help="0=all blocks; >0 for smoke testing")
    args = p.parse_args()

    df_sel = pd.read_csv(args.index_dir / "test_index_selected.csv")
    blocks = json.loads((args.index_dir / "test_blocks_100km.json").read_text(encoding="utf-8"))
    cache_dir = args.out_dir / "stac_blocks"
    scl_dir = args.out_dir / "scl_blocks"
    cache_dir.mkdir(parents=True, exist_ok=True)
    scl_dir.mkdir(parents=True, exist_ok=True)

    block_ids = sorted(blocks.keys())
    if args.max_blocks > 0:
        block_ids = block_ids[: args.max_blocks]

    t0 = time.perf_counter()
    csv_files = []
    bw = max(1, min(args.block_workers, len(block_ids)))
    inner_w = max(2, args.workers // bw) if bw > 1 else args.workers

    def _run_bid(bid: str) -> Path:
        b_patches = df_sel[df_sel["block_id_100km"] == bid].to_dict(orient="records")
        return process_block(
            bid, blocks[bid]["bbox"], b_patches, cache_dir, scl_dir,
            workers=inner_w, max_dates_per_slot=args.max_dates_per_slot,
            enable_gapfill=not args.no_gapfill,
        )

    failed_blocks = []
    with ThreadPoolExecutor(max_workers=bw) as ex:
        futs = {ex.submit(_run_bid, bid): bid for bid in block_ids}
        for idx, fut in enumerate(as_completed(futs), 1):
            bid = futs[fut]
            try:
                csv_files.append(fut.result())
            except Exception as exc:
                failed_blocks.append({"block_id_100km": bid, "error": str(exc)})
                print(f"  [WARN] Block {bid} failed: {exc}", flush=True)
            if idx % 20 == 0 or idx == len(block_ids):
                dt = time.perf_counter() - t0
                rate = idx / max(dt, 1e-3)
                eta_m = (len(block_ids) - idx) / max(rate, 1e-6) / 60.0
                print(f"  Stage B blocks done: {idx}/{len(block_ids)} fail={len(failed_blocks)} ({dt:.1f}s, {rate:.2f} blk/s, ETA {eta_m:.1f}m)", flush=True)
    if failed_blocks:
        pd.DataFrame(failed_blocks).to_csv(args.out_dir / "stageB_failed_blocks.csv", index=False)

    # Merge & emit strictly separated manifests for Exp 1, Exp 2, Clear Controls, and Exp 4
    frames = [pd.read_csv(f) for f in csv_files if f.stat().st_size > 20]
    df_all = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=COLS)
    df_all.to_csv(args.out_dir / "candidates_all_fullscale.csv", index=False)

    prim_rows = []
    clear_rows = []
    for p_idx, prow in df_sel.iterrows():
        pid = int(prow["patch_id"])
        for s_idx, s in enumerate(SEASONS):
            slot = df_all[(df_all["patch_id"] == pid) & (df_all["season"] == s)]
            if slot.empty:
                continue
            pref_bin = BINS[(p_idx + s_idx) % len(BINS)]
            chosen = select_primary_slot(slot, pref_bin)
            if chosen is not None:
                prim_rows.append(chosen)
            clr = slot[(slot["year"] == 2020) & (slot["valid_frac_patch"] >= 0.90) & (slot["cloud_frac_patch"] < 0.05)]
            if not clr.empty:
                clear_rows.append(clr.sort_values(["cloud_frac_patch", "valid_frac_patch"], ascending=[True, False]).iloc[0][COLS].to_dict())

    df_prim = pd.DataFrame(prim_rows, columns=COLS)
    df_2020 = df_prim[df_prim["year_gap"] == 0].reset_index(drop=True)
    df_gf = df_prim[df_prim["year_gap"] != 0].reset_index(drop=True)
    df_clr = pd.DataFrame(clear_rows, columns=COLS)

    df_2020.to_csv(args.out_dir / "candidates_primary_2020.csv", index=False)
    df_gf.to_csv(args.out_dir / "candidates_gapfill_2019_2021.csv", index=False)
    df_clr.to_csv(args.out_dir / "candidates_clear_control_2020.csv", index=False)

    # Exp 4 subset: patches with all 4 seasons hit in 2020
    p4_ids = df_2020.groupby("patch_id")["season"].nunique()
    p4_ids = set(p4_ids[p4_ids == 4].index.tolist())
    df_exp4 = df_2020[df_2020["patch_id"].isin(p4_ids)].reset_index(drop=True)
    df_exp4.to_csv(args.out_dir / "candidates_exp4_4seasons_2020.csv", index=False)

    summary = {
        "blocks_processed": len(block_ids),
        "evaluated_scenes": int(len(df_all)),
        "exp1_primary_2020_slots": int(len(df_2020)),
        "exp2_gapfill_2019_2021_slots": int(len(df_gf)),
        "clear_control_2020_slots": int(len(df_clr)),
        "exp4_all4season_2020_patches": int(len(p4_ids)),
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    (args.out_dir / "stageB_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("Stage B complete:", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
