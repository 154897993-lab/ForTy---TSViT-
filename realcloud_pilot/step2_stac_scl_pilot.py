# -*- coding: utf-8 -*-
"""Step 2: Earth Search STAC (2020 primary + optional 2019/2021 gap-fill) and
exact 1.28 km patch-level SCL cloud/shadow stratification for 20 ForTy test patches.

Key reliability features:
  - max_workers=4 for both STAC and COG pools (proxy/rate-limit safe).
  - Short per-request timeouts; failed COG reads are logged to `outputs/failed_scenes.csv`
    and skipped cleanly without crashing.
  - STAC responses cached to `outputs/stac_2020_cache.json` so re-runs skip STAC.
  - Round-robin scheduling across all 80 (patch, season) slots + incremental CSV
    flushes every 80 evaluated scenes (resumable if interrupted).
  - `--mode 2020` runs 2020 only (writes pilot_candidates_2020.csv + candidates_primary.csv);
    `--mode gapfill` runs 2019/2021 gap-fill on slots missing 2020 clouds;
    `--mode all` runs both sequentially.
"""
from __future__ import annotations

import argparse
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter

from cog_window import read_cog_window

STAC_SEARCH_URL = "https://earth-search.aws.element84.com/v1/search"
STAC_ITEM_BASE = "https://earth-search.aws.element84.com/v1/collections/sentinel-2-l2a/items"
COLLECTION = "sentinel-2-l2a"
SEASONS = ("DJF", "MAM", "JJA", "SON")
BINS = ("5-20%", "20-50%", ">=50%")
BIN_TARGETS = {"5-20%": 0.125, "20-50%": 0.35, ">=50%": 0.70}

COLS = [
    "patch_id", "lat", "lon", "year", "season", "date", "item_id", "tile",
    "source_collection", "processing_baseline",
    "cloud_frac_patch", "shadow_frac_patch", "valid_frac_patch",
    "year_gap", "season_gap", "source", "cloud_bin", "selection_tier",
    "scene_cloud_cover", "asset_scl_url", "asset_b04_url", "stac_item_url",
]

BASE_DIR = Path(__file__).resolve().parent
OUT_DIR = BASE_DIR / "outputs"

_THREAD_LOCAL = threading.local()


def get_thread_session() -> requests.Session:
    sess = getattr(_THREAD_LOCAL, "session", None)
    if sess is None:
        sess = requests.Session()
        adapter = HTTPAdapter(pool_connections=8, pool_maxsize=8)
        sess.mount("https://", adapter)
        sess.mount("http://", adapter)
        _THREAD_LOCAL.session = sess
    return sess


def month_to_season(month: int) -> str:
    if month in (12, 1, 2):
        return "DJF"
    if month in (3, 4, 5):
        return "MAM"
    if month in (6, 7, 8):
        return "JJA"
    return "SON"


def season_date_range(year: int, season: str) -> str:
    if season == "DJF":
        is_leap = (year % 4 == 0 and (year % 100 != 0 or year % 400 == 0))
        feb_end = "29" if is_leap else "28"
        return f"{year - 1}-12-01T00:00:00Z/{year}-02-{feb_end}T23:59:59Z"
    if season == "MAM":
        return f"{year}-03-01T00:00:00Z/{year}-05-31T23:59:59Z"
    if season == "JJA":
        return f"{year}-06-01T00:00:00Z/{year}-08-31T23:59:59Z"
    if season == "SON":
        return f"{year}-09-01T00:00:00Z/{year}-11-30T23:59:59Z"
    raise ValueError(f"Unknown season: {season}")


def full_meteorological_year_range(year: int) -> str:
    return f"{year - 1}-12-01T00:00:00Z/{year}-11-30T23:59:59Z"


def classify_cloud_bin(cloud_frac: float) -> str:
    if cloud_frac < 0.05:
        return "<5%"
    if cloud_frac < 0.20:
        return "5-20%"
    if cloud_frac < 0.50:
        return "20-50%"
    return ">=50%"


def stac_search_all(
    lat: float,
    lon: float,
    datetime_range: str,
    session: requests.Session,
    retries: int = 5,
) -> List[dict]:
    """Query Earth Search STAC with pagination (GeoJSON [lon, lat])."""
    payload = {
        "collections": [COLLECTION],
        "intersects": {"type": "Point", "coordinates": [lon, lat]},
        "datetime": datetime_range,
        "limit": 250,
    }
    features: List[dict] = []
    next_url: Optional[str] = STAC_SEARCH_URL
    next_body: Optional[dict] = payload

    while next_url is not None:
        resp_json = None
        last_err = None
        for attempt in range(retries):
            try:
                if next_body is not None:
                    r = session.post(next_url, json=next_body, timeout=25)
                else:
                    r = session.get(next_url, timeout=25)
                if r.status_code == 200:
                    resp_json = r.json()
                    break
                if r.status_code in (429, 500, 502, 503, 504):
                    time.sleep(0.8 * (1.7 ** attempt))
                    continue
                r.raise_for_status()
            except Exception as exc:
                last_err = exc
                time.sleep(0.8 * (1.7 ** attempt))
        if resp_json is None:
            raise RuntimeError(f"STAC query failed ({lat},{lon}) {datetime_range}: {last_err}")

        features.extend(resp_json.get("features", []))
        next_link = None
        for lk in resp_json.get("links", []):
            if lk.get("rel") == "next":
                next_link = lk
                break
        if next_link is None:
            break
        next_url = next_link["href"]
        if next_link.get("method", "GET").upper() == "POST":
            next_body = next_link.get("body", payload)
        else:
            next_body = None
    return features


def _bbox_center_dist2(feat: dict, lat: float, lon: float) -> float:
    bb = feat.get("bbox")
    if not bb or len(bb) < 4:
        return 1e9
    cx = 0.5 * (bb[0] + bb[2])
    cy = 0.5 * (bb[1] + bb[3])
    return (cx - lon) ** 2 + (cy - lat) ** 2


def _extract_tile(feat: dict) -> str:
    props = feat.get("properties", {})
    gc = props.get("grid:code")
    if gc:
        return str(gc).replace("MGRS-", "")
    uz = props.get("mgrs:utm_zone")
    lb = props.get("mgrs:latitude_band")
    gs = props.get("mgrs:grid_square")
    if uz is not None and lb and gs:
        return f"{int(uz):02d}{lb}{gs}"
    parts = feat.get("id", "").split("_")
    return parts[1] if len(parts) > 1 else "unknown"


def _slim_feature(feat: dict) -> dict:
    props = feat.get("properties", {})
    assets = feat.get("assets", {})
    return {
        "id": feat.get("id", ""),
        "bbox": feat.get("bbox"),
        "properties": {
            "datetime": props.get("datetime", ""),
            "eo:cloud_cover": props.get("eo:cloud_cover", -1.0),
            "grid:code": props.get("grid:code"),
            "mgrs:utm_zone": props.get("mgrs:utm_zone"),
            "mgrs:latitude_band": props.get("mgrs:latitude_band"),
            "mgrs:grid_square": props.get("mgrs:grid_square"),
            "s2:processing_baseline": props.get("s2:processing_baseline"),
            "processing:software": props.get("processing:software"),
            "earthsearch:boa_offset_applied": props.get("earthsearch:boa_offset_applied"),
        },
        "assets": {
            "scl": {"href": assets.get("scl", {}).get("href", "")},
            "red": {"href": assets.get("red", {}).get("href", "")},
        },
    }


def dedup_features_by_date(features: List[dict], lat: float, lon: float) -> List[List[dict]]:
    """Group STAC features by date, sorted by tile-center proximity."""
    by_date: Dict[str, List[dict]] = {}
    for feat in features:
        scl_href = feat.get("assets", {}).get("scl", {}).get("href", "")
        dt = feat.get("properties", {}).get("datetime", "")
        if not scl_href or len(dt) < 10:
            continue
        by_date.setdefault(dt[:10], []).append(feat)
    return [
        sorted(by_date[day], key=lambda f: _bbox_center_dist2(f, lat, lon))
        for day in sorted(by_date.keys())
    ]


def interleave_jobs_round_robin(jobs: List[tuple]) -> List[tuple]:
    """Order jobs round-robin across (patch_id, season) so early flushes cover all 80 slots."""
    buckets: Dict[Tuple[int, str], List[tuple]] = {}
    for job in jobs:
        pid = job[0]
        day = job[4][0]["properties"]["datetime"][:10]
        season = month_to_season(int(day[5:7]))
        buckets.setdefault((pid, season), []).append(job)

    # Inside each bucket, sample evenly across dates (middle, 1/4, 3/4, ...) for diverse seasons
    ordered_buckets: Dict[Tuple[int, str], List[tuple]] = {}
    for k, lst in buckets.items():
        # Spread dates across the season rather than chronological clump
        n = len(lst)
        idxs = []
        step = max(1, n // 4)
        for offset in range(step):
            idxs.extend(range(offset, n, step))
        ordered_buckets[k] = [lst[i] for i in idxs]

    keys = sorted(ordered_buckets.keys())
    out: List[tuple] = []
    pos = 0
    while True:
        added = False
        for k in keys:
            lst = ordered_buckets[k]
            if pos < len(lst):
                out.append(lst[pos])
                added = True
        if not added:
            break
        pos += 1
    return out


def evaluate_date_group(
    patch_id: int,
    lat: float,
    lon: float,
    target_year: int,
    cands: List[dict],
    source_tag: str,
) -> Tuple[Optional[dict], Optional[dict]]:
    """Compute exact 1.28 km SCL cloud & shadow fraction. Returns (record, error_record)."""
    sess = get_thread_session()
    best_rec = None
    last_err = None
    for feat in cands[:2]:
        scl_href = feat["assets"]["scl"]["href"]
        try:
            scl, _info = read_cog_window(
                scl_href, lat=lat, lon=lon, window_m=1280.0,
                target_pixels=None, resample="nearest", session=sess,
            )
        except Exception as exc:
            last_err = f"{type(exc).__name__}: {exc}"
            continue

        valid_mask = scl != 0
        n_total = int(scl.size)
        n_valid = int(valid_mask.sum())
        valid_frac = n_valid / float(max(1, n_total))
        if n_valid > 0:
            cloud_mask = np.isin(scl, (8, 9, 10)) & valid_mask
            shadow_mask = (scl == 3) & valid_mask
            cloud_frac = float(cloud_mask.sum()) / float(n_valid)
            shadow_frac = float(shadow_mask.sum()) / float(n_valid)
        else:
            cloud_frac = 0.0
            shadow_frac = 0.0

        props = feat.get("properties", {})
        day = props.get("datetime", "")[:10]
        season = month_to_season(int(day[5:7]))
        item_id = feat["id"]
        tile = _extract_tile(feat)
        b04_href = feat.get("assets", {}).get("red", {}).get("href", "")
        pb = props.get("s2:processing_baseline")
        if pb is None:
            sw = props.get("processing:software")
            pb = next(iter(sw.values()), "") if isinstance(sw, dict) else (str(sw) if sw else "unknown")
        boa_off = props.get("earthsearch:boa_offset_applied")
        pb_str = str(pb) if boa_off is None else f"{pb}|boa_offset={boa_off}"
        c_bin = classify_cloud_bin(cloud_frac)
        rec = {
            "patch_id": patch_id,
            "lat": lat,
            "lon": lon,
            "year": target_year,
            "season": season,
            "date": day,
            "item_id": item_id,
            "tile": tile,
            "source_collection": COLLECTION,
            "processing_baseline": pb_str,
            "cloud_frac_patch": round(cloud_frac, 4),
            "shadow_frac_patch": round(shadow_frac, 4),
            "valid_frac_patch": round(valid_frac, 4),
            "year_gap": target_year - 2020,
            "season_gap": 0,
            "source": source_tag,
            "cloud_bin": c_bin,
            "selection_tier": (
                "clear_control" if (valid_frac >= 0.90 and cloud_frac < 0.05) else (
                    "candidate_pool" if (valid_frac >= 0.90 and cloud_frac >= 0.05) else "low_valid_excluded"
                )
            ),
            "scene_cloud_cover": round(float(props.get("eo:cloud_cover", -1.0)), 2),
            "asset_scl_url": scl_href,
            "asset_b04_url": b04_href,
            "stac_item_url": f"{STAC_ITEM_BASE}/{item_id}",
        }
        if best_rec is None or rec["valid_frac_patch"] > best_rec["valid_frac_patch"]:
            best_rec = rec
        if rec["valid_frac_patch"] >= 0.95:
            break

    if best_rec is None:
        feat0 = cands[0]
        err_rec = {
            "patch_id": patch_id,
            "year": target_year,
            "date": feat0.get("properties", {}).get("datetime", "")[:10],
            "item_id": feat0.get("id", ""),
            "asset_scl_url": feat0.get("assets", {}).get("scl", {}).get("href", ""),
            "error": last_err or "unknown_error",
        }
        return None, err_rec
    return best_rec, None


def select_primary(df_slot: pd.DataFrame, preferred_bin: str) -> Optional[pd.Series]:
    elig = df_slot[(df_slot["valid_frac_patch"] >= 0.90) & (df_slot["cloud_frac_patch"] >= 0.05)].copy()
    if elig.empty:
        return None
    elig["abs_gap"] = elig["year_gap"].abs()
    elig = elig[elig["abs_gap"] == elig["abs_gap"].min()].copy()

    if (elig["cloud_bin"] == preferred_bin).any():
        pool = elig[elig["cloud_bin"] == preferred_bin].copy()
        target = BIN_TARGETS[preferred_bin]
    else:
        idx = BINS.index(preferred_bin)
        pool = elig
        target = 0.35
        for fb in sorted(BINS, key=lambda b: abs(BINS.index(b) - idx)):
            if (elig["cloud_bin"] == fb).any():
                pool = elig[elig["cloud_bin"] == fb].copy()
                target = BIN_TARGETS[fb]
                break

    pool["year_pref"] = pool["year"].map({2020: 0, 2021: 1, 2019: 2}).fillna(3)
    pool["dist_target"] = (pool["cloud_frac_patch"] - target).abs()
    pool = pool.sort_values(
        by=["year_pref", "dist_target", "valid_frac_patch", "date"],
        ascending=[True, True, False, True],
    )
    return pool.iloc[0]


def flush_outputs(
    patches: pd.DataFrame,
    all_records: List[dict],
    failed_records: List[dict],
    pending_count: int,
    elapsed_s: float,
) -> dict:
    """Write all CSVs + pilot_stats.json cleanly at any checkpoint."""
    if not all_records:
        return {}
    df_all = pd.DataFrame(all_records)[COLS].drop_duplicates(
        subset=["patch_id", "date", "year"], keep="last"
    ).sort_values(by=["patch_id", "year", "season", "date"]).reset_index(drop=True)

    primary_rows = []
    primary_keys = set()
    gap_rows = []
    for p_idx, row in patches.iterrows():
        pid = int(row["patch_id"])
        lat, lon = float(row["lat"]), float(row["lon"])
        for s_idx, season in enumerate(SEASONS):
            slot = df_all[(df_all["patch_id"] == pid) & (df_all["season"] == season)]
            pref_bin = BINS[(p_idx + s_idx) % len(BINS)]
            chosen = select_primary(slot, preferred_bin=pref_bin)
            if chosen is not None:
                d = chosen[COLS].to_dict()
                yr_tag = "2020" if int(d["year_gap"]) == 0 else f"gapfill_{int(d['year'])}"
                d["selection_tier"] = f"primary_{yr_tag}_{d['cloud_bin']}"
                primary_rows.append(d)
                primary_keys.add((int(d["patch_id"]), str(d["item_id"])))

            slot_2020_elig = slot[
                (slot["year"] == 2020)
                & (slot["valid_frac_patch"] >= 0.90)
                & (slot["cloud_frac_patch"] >= 0.05)
            ]
            if slot_2020_elig.empty:
                n_2020 = int((slot["year"] == 2020).sum())
                n_2019_elig = int((
                    (slot["year"] == 2019)
                    & (slot["valid_frac_patch"] >= 0.90)
                    & (slot["cloud_frac_patch"] >= 0.05)
                ).sum())
                n_2021_elig = int((
                    (slot["year"] == 2021)
                    & (slot["valid_frac_patch"] >= 0.90)
                    & (slot["cloud_frac_patch"] >= 0.05)
                ).sum())
                gap_rows.append({
                    "patch_id": pid,
                    "lat": lat,
                    "lon": lon,
                    "season": season,
                    "n_2020_evaluated": n_2020,
                    "n_2019_cloudy_elig": n_2019_elig,
                    "n_2021_cloudy_elig": n_2021_elig,
                    "filled_by_year": int(chosen["year"]) if chosen is not None else "UNFILLED",
                    "filled_date": str(chosen["date"]) if chosen is not None else "",
                    "filled_cloud_frac": float(chosen["cloud_frac_patch"]) if chosen is not None else None,
                    "reason": (
                        "pending_eval" if pending_count > 0 else (
                            "no_optical_acq_polar_winter" if (n_2020 == 0 and n_2019_elig == 0 and n_2021_elig == 0)
                            else ("filled_by_cross_year" if chosen is not None else "no_cloudy_scene_2019_2021")
                        )
                    ),
                })

    def _tier_upd(r):
        if (int(r["patch_id"]), str(r["item_id"])) in primary_keys:
            yr_tag = "2020" if int(r["year_gap"]) == 0 else f"gapfill_{int(r['year'])}"
            return f"primary_{yr_tag}_{r['cloud_bin']}"
        return r["selection_tier"]

    df_all["selection_tier"] = df_all.apply(_tier_upd, axis=1)
    df_all.to_csv(OUT_DIR / "candidates_all.csv", index=False)
    df_all[df_all["year"] == 2020].to_csv(OUT_DIR / "pilot_candidates_2020.csv", index=False)

    df_primary = (
        pd.DataFrame(primary_rows)[COLS].sort_values(by=["patch_id", "season"]).reset_index(drop=True)
        if primary_rows else pd.DataFrame(columns=COLS)
    )
    df_primary.to_csv(OUT_DIR / "candidates_primary.csv", index=False)
    pd.DataFrame(gap_rows).to_csv(OUT_DIR / "gap_patches_need_2019_2021.csv", index=False)
    if failed_records:
        pd.DataFrame(failed_records).to_csv(OUT_DIR / "failed_scenes.csv", index=False)

    n_slots = len(patches) * len(SEASONS)
    n_2020 = int((df_primary["year"] == 2020).sum()) if not df_primary.empty else 0
    n_2019 = int((df_primary["year"] == 2019).sum()) if not df_primary.empty else 0
    n_2021 = int((df_primary["year"] == 2021).sum()) if not df_primary.empty else 0
    n_total = len(df_primary)
    df_clear_2020 = df_all[
        (df_all["year"] == 2020)
        & (df_all["valid_frac_patch"] >= 0.90)
        & (df_all["cloud_frac_patch"] < 0.05)
    ]
    by_season = {}
    for s in SEASONS:
        sub = df_primary[df_primary["season"] == s] if not df_primary.empty else df_primary
        by_season[s] = {
            "total_filled": int(len(sub)),
            "y2020": int((sub["year"] == 2020).sum()) if not sub.empty else 0,
            "y2021": int((sub["year"] == 2021).sum()) if not sub.empty else 0,
            "y2019": int((sub["year"] == 2019).sum()) if not sub.empty else 0,
            "unfilled": len(patches) - int(len(sub)),
        }

    stats = {
        "status": "PARTIAL_RUNNING" if pending_count > 0 else "COMPLETE",
        "pending_scenes": int(pending_count),
        "failed_scenes": int(len(failed_records)),
        "n_patches": int(len(patches)),
        "n_patch_season_slots": int(n_slots),
        "patches_hit_2020": int(df_primary[df_primary["year"] == 2020]["patch_id"].nunique()) if not df_primary.empty else 0,
        "patches_hit_total": int(df_primary["patch_id"].nunique()) if not df_primary.empty else 0,
        "total_evaluated_patch_dates": int(len(df_all)),
        "evaluated_2020_dates": int((df_all["year"] == 2020).sum()),
        "primary_total_filled": int(n_total),
        "primary_2020_only": n_2020,
        "primary_2019_gapfill": n_2019,
        "primary_2021_gapfill": n_2021,
        "primary_unfilled": n_slots - n_total,
        "hit_rate_2020_pct": round(100.0 * n_2020 / n_slots, 2),
        "hit_rate_with_2019_2021_pct": round(100.0 * n_total / n_slots, 2),
        "patches_with_all_4_seasons_2020": int(
            (df_primary[df_primary["year"] == 2020].groupby("patch_id").size() == 4).sum()
        ) if not df_primary.empty else 0,
        "patches_with_all_4_seasons_total": int(
            (df_primary.groupby("patch_id").size() == 4).sum()
        ) if not df_primary.empty else 0,
        "clear_single_date_2020_slots": int(df_clear_2020.groupby(["patch_id", "season"]).ngroups),
        "primary_by_cloud_bin": {
            b: int((df_primary["cloud_bin"] == b).sum()) if not df_primary.empty else 0
            for b in BINS
        },
        "primary_by_season": by_season,
        "elapsed_seconds": round(elapsed_s, 1),
    }
    (OUT_DIR / "pilot_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return stats


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("2020", "gapfill", "finish_gaps", "all"), default="all")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--flush-every", type=int, default=80)
    parser.add_argument("--max-2020-scenes", type=int, default=0, help="0 = all 1693 scenes")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    patches = pd.read_csv(OUT_DIR / "pilot_patches_20.csv")
    t0 = time.perf_counter()

    # Load any previously evaluated records for resume
    all_records: List[dict] = []
    done_keys = set()
    cand_all_path = OUT_DIR / "candidates_all.csv"
    if cand_all_path.is_file():
        prev = pd.read_csv(cand_all_path)
        if not prev.empty:
            all_records = prev[COLS].to_dict(orient="records")
            done_keys = {(int(r["patch_id"]), int(r["year"]), str(r["date"])) for r in all_records}
            print(f"Resumed {len(all_records)} already-evaluated scenes from {cand_all_path.name}", flush=True)

    failed_records: List[dict] = []
    failed_path = OUT_DIR / "failed_scenes.csv"
    if failed_path.is_file():
        try:
            failed_records = pd.read_csv(failed_path).to_dict(orient="records")
        except Exception:
            failed_records = []

    if args.mode in ("2020", "all"):
        cache_path = OUT_DIR / "stac_2020_cache.json"
        if cache_path.is_file():
            stac_cache = json.loads(cache_path.read_text(encoding="utf-8"))
            print(f"Loaded cached 2020 STAC catalog for {len(stac_cache)}/20 patches.", flush=True)
        else:
            stac_cache = {}
            def _q2020(pid: int, lat: float, lon: float):
                feats = stac_search_all(lat, lon, full_meteorological_year_range(2020), get_thread_session())
                return pid, [_slim_feature(f) for f in feats]

            with ThreadPoolExecutor(max_workers=args.workers) as ex:
                futs = [
                    ex.submit(_q2020, int(r["patch_id"]), float(r["lat"]), float(r["lon"]))
                    for _, r in patches.iterrows()
                ]
                for fut in as_completed(futs):
                    pid, slim_feats = fut.result()
                    stac_cache[str(pid)] = slim_feats
            cache_path.write_text(json.dumps(stac_cache), encoding="utf-8")
            print(f"Phase A STAC 2020 done & cached ({len(stac_cache)}/20 patches, {time.perf_counter()-t0:.1f}s).", flush=True)

        jobs_2020 = []
        for _, row in patches.iterrows():
            pid = int(row["patch_id"])
            lat, lon = float(row["lat"]), float(row["lon"])
            grouped = dedup_features_by_date(stac_cache[str(pid)], lat, lon)
            for cands in grouped:
                day = cands[0]["properties"]["datetime"][:10]
                if (pid, 2020, day) not in done_keys:
                    jobs_2020.append((pid, lat, lon, 2020, cands, "earthsearch_s2l2a_2020"))

        jobs_2020 = interleave_jobs_round_robin(jobs_2020)
        total_2020_pending = len(jobs_2020)
        if args.max_2020_scenes > 0 and len(jobs_2020) > args.max_2020_scenes:
            jobs_2020 = jobs_2020[: args.max_2020_scenes]
        remaining_after_cap = total_2020_pending - len(jobs_2020)
        print(
            f"Phase A SCL 2020: running {len(jobs_2020)} scenes with max_workers={args.workers} "
            f"(already done={len(done_keys)}, remaining_after_cap={remaining_after_cap})...",
            flush=True,
        )

        done_cnt = 0
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = [ex.submit(evaluate_date_group, *job) for job in jobs_2020]
            for fut in as_completed(futs):
                rec, err = fut.result()
                if rec is not None:
                    all_records.append(rec)
                    done_keys.add((int(rec["patch_id"]), int(rec["year"]), str(rec["date"])))
                if err is not None:
                    failed_records.append(err)
                done_cnt += 1
                if done_cnt % args.flush_every == 0 or done_cnt == len(futs):
                    pending = (len(futs) - done_cnt) + remaining_after_cap
                    st = flush_outputs(patches, all_records, failed_records, pending, time.perf_counter() - t0)
                    print(
                        f"  [2020 SCL] {done_cnt}/{len(futs)} ({time.perf_counter()-t0:.1f}s) | "
                        f"ok={len(all_records)} fail={len(failed_records)} | "
                        f"2020_slots={st.get('primary_2020_only',0)}/80 ({st.get('hit_rate_2020_pct',0)}%)",
                        flush=True,
                    )

    if args.mode in ("gapfill", "finish_gaps", "all"):
        # If finish_gaps: first exhaust ALL remaining 2020 dates for currently unfilled slots!
        cache_path = OUT_DIR / "stac_2020_cache.json"
        if args.mode == "finish_gaps" and cache_path.is_file():
            stac_cache = json.loads(cache_path.read_text(encoding="utf-8"))
            df_now = pd.DataFrame(all_records) if all_records else pd.DataFrame(columns=COLS)
            unfilled_2020 = set()
            for _, row in patches.iterrows():
                pid = int(row["patch_id"])
                for season in SEASONS:
                    sub = df_now[
                        (df_now["patch_id"] == pid)
                        & (df_now["season"] == season)
                        & (df_now["year"] == 2020)
                        & (df_now["valid_frac_patch"] >= 0.90)
                        & (df_now["cloud_frac_patch"] >= 0.05)
                    ]
                    if sub.empty:
                        unfilled_2020.add((pid, season))

            gap2020_jobs = []
            pending_2020_rows = []
            for _, row in patches.iterrows():
                pid = int(row["patch_id"])
                lat, lon = float(row["lat"]), float(row["lon"])
                grouped = dedup_features_by_date(stac_cache[str(pid)], lat, lon)
                for cands in grouped:
                    day = cands[0]["properties"]["datetime"][:10]
                    season = month_to_season(int(day[5:7]))
                    if (pid, 2020, day) in done_keys:
                        continue
                    if (pid, season) in unfilled_2020:
                        gap2020_jobs.append((pid, lat, lon, 2020, cands, "earthsearch_s2l2a_2020"))
                    else:
                        f0 = cands[0]
                        pending_2020_rows.append({
                            "patch_id": pid, "lat": lat, "lon": lon, "year": 2020, "season": season,
                            "date": day, "item_id": f0["id"], "tile": _extract_tile(f0),
                            "status": "pending_redundant_slot_already_hit",
                            "asset_scl_url": f0["assets"]["scl"]["href"],
                            "stac_item_url": f"{STAC_ITEM_BASE}/{f0['id']}",
                        })

            pd.DataFrame(pending_2020_rows).to_csv(OUT_DIR / "pilot_candidates_2020_pending.csv", index=False)
            print(
                f"Phase A2 (exhaust 2020 for {len(unfilled_2020)} unfilled slots): "
                f"running {len(gap2020_jobs)} scenes (saved {len(pending_2020_rows)} redundant dates as pending)...",
                flush=True,
            )
            done_a2 = 0
            with ThreadPoolExecutor(max_workers=args.workers) as ex:
                futs = [ex.submit(evaluate_date_group, *job) for job in gap2020_jobs]
                for fut in as_completed(futs):
                    rec, err = fut.result()
                    if rec is not None:
                        all_records.append(rec)
                        done_keys.add((int(rec["patch_id"]), int(rec["year"]), str(rec["date"])))
                    if err is not None:
                        failed_records.append(err)
                    done_a2 += 1
                    if done_a2 % 40 == 0 or done_a2 == len(futs):
                        st = flush_outputs(patches, all_records, failed_records, len(futs) - done_a2, time.perf_counter() - t0)
                        print(
                            f"  [2020 Exhaust] {done_a2}/{len(futs)} ({time.perf_counter()-t0:.1f}s) | "
                            f"2020_slots={st.get('primary_2020_only',0)}/80 ({st.get('hit_rate_2020_pct',0)}%)",
                            flush=True,
                        )

        # Identify (patch, season) slots STILL lacking 2020 cloudy candidate
        df_now = pd.DataFrame(all_records) if all_records else pd.DataFrame(columns=COLS)
        gap_slots = []
        for _, row in patches.iterrows():
            pid = int(row["patch_id"])
            lat, lon = float(row["lat"]), float(row["lon"])
            for season in SEASONS:
                sub = df_now[
                    (df_now["patch_id"] == pid)
                    & (df_now["season"] == season)
                    & (df_now["year"] == 2020)
                    & (df_now["valid_frac_patch"] >= 0.90)
                    & (df_now["cloud_frac_patch"] >= 0.05)
                ]
                if sub.empty:
                    gap_slots.append((pid, lat, lon, season))
        print(f"Phase B gap-fill: {len(gap_slots)} slots missing 2020 clouds -> querying 2021 & 2019...", flush=True)

        gap_jobs = []
        sess = get_thread_session()
        for pid, lat, lon, season in gap_slots:
            for yr in (2021, 2019):
                try:
                    feats = stac_search_all(lat, lon, season_date_range(yr, season), sess)
                except Exception as exc:
                    failed_records.append({
                        "patch_id": pid, "year": yr, "date": season,
                        "item_id": "STAC_GAPFILL", "asset_scl_url": "", "error": str(exc)
                    })
                    continue
                grouped = dedup_features_by_date([_slim_feature(f) for f in feats], lat, lon)
                for cands in grouped:
                    day = cands[0]["properties"]["datetime"][:10]
                    if (pid, yr, day) not in done_keys:
                        gap_jobs.append((pid, lat, lon, yr, cands, f"earthsearch_s2l2a_{yr}_gapfill"))

        print(f"Phase B SCL gap-fill: evaluating {len(gap_jobs)} scenes with max_workers={args.workers}...", flush=True)
        done_g = 0
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = [ex.submit(evaluate_date_group, *job) for job in gap_jobs]
            for fut in as_completed(futs):
                rec, err = fut.result()
                if rec is not None:
                    all_records.append(rec)
                if err is not None:
                    failed_records.append(err)
                done_g += 1
                if done_g % 40 == 0 or done_g == len(futs):
                    st = flush_outputs(patches, all_records, failed_records, len(futs) - done_g, time.perf_counter() - t0)
                    print(
                        f"  [GapFill SCL] {done_g}/{len(futs)} ({time.perf_counter()-t0:.1f}s) | "
                        f"total_slots={st.get('primary_total_filled',0)}/80 "
                        f"(2020={st.get('primary_2020_only',0)}, 2021={st.get('primary_2021_gapfill',0)}, 2019={st.get('primary_2019_gapfill',0)})",
                        flush=True,
                    )

    final_stats = flush_outputs(patches, all_records, failed_records, 0, time.perf_counter() - t0)
    print("\n=== FINAL PILOT STATS ===", flush=True)
    print(json.dumps(final_stats, indent=2), flush=True)


if __name__ == "__main__":
    main()
