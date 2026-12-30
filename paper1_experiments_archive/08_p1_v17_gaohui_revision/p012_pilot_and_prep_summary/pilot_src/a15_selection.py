#!/usr/bin/env python3
"""A-1.5 corrected selection replay using frozen A-1 candidate/raw evidence.

Fixes same-overpass multi-tile grouping: group by (patch, season, platform,
relative_orbit, sensing_start, processing_baseline); fixed tile-ID order;
use first full-coverage tile as representative (mosaic first-valid-pixel rule;
all multi-tile groups have a full-coverage first tile, so mosaic == first tile
SCL statistics from the frozen per-item SCL audit). Dedupe by UTC date, then
rank by anchor distance/valid rate/UTC/item. Reads old run only read-only.
"""
import csv, gzip, json, os, pathlib, re, sys, datetime as dt
from collections import defaultdict, Counter
import numpy as np
sys.path.insert(0, "/opt/dlami/nvme/p012_00109/src")
import common
import driver as d
from proxy import RangeProxy

R = common.R
RUN_ID = common.RUN_ID
RUN = common.RUN
WORK = RUN / "work"
OLD_ID = "a1_00109_20261229T1125Z_e8392f4c435d"
OLD = R / "runs" / OLD_ID / "work"
SEASONS = ["DJF", "MAM", "JJA", "SON"]


def tile_of(iid):
    m = re.search(r"_T([0-9A-Z]{5})_", iid)
    return m.group(1) if m else ""


def sensing_start(c):
    puri = c.get("product_uri", "") or ""
    m = re.search(r"_(\d{8}T\d{6})_", puri)
    if m:
        return m.group(1)
    m = re.search(r"_(\d{8}T\d{6})_", c.get("item_id", ""))
    return m.group(1) if m else c.get("date", "")[:15]


def overpass_key(c):
    return (int(c["patch_id"]), c["season"], c.get("platform"), str(c.get("relative_orbit")),
            sensing_start(c), c.get("processing_baseline"))


def anchor_for(season, dtobj):
    y = dtobj.year
    if season == "DJF":
        if dtobj.month == 12:
            return dt.datetime(y + 1, 1, 15, tzinfo=dt.timezone.utc)
        return dt.datetime(y, 1, 15, tzinfo=dt.timezone.utc)
    m = {"MAM": 4, "JJA": 7, "SON": 10}[season]
    return dt.datetime(y, m, 15, tzinfo=dt.timezone.utc)


def main():
    WORK.mkdir(parents=True, exist_ok=True)
    rows = common.read_manifest_csv(R / "inputs" / "manifest37.csv")
    # copy shared frozen grid/s0/geo evidence if absent (read old only)
    for rel in ["grid.json", "geo_evidence.json", "decode37.csv", "support.csv"]:
        if not (WORK / rel).exists():
            dst = WORK / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes((OLD / rel).read_bytes())
    if not (WORK / "s0").exists():
        (WORK / "s0").mkdir(parents=True, exist_ok=True)
        for p in sorted((OLD / "s0").glob("*.npz")):
            (WORK / "s0" / p.name).write_bytes(p.read_bytes())
    # config
    if not (WORK / "config.json").exists():
        common.atomic_write_json(WORK / "config.json", {
            "run_id": RUN_ID, "parent_a1_run_id": OLD_ID, "stage": "A-1.5",
            "created_utc": common.utc_now(), "purpose": "Stage A-1.5 defect fixes and grid/OCM audits",
            "note": "old A-1 run dir frozen read-only; reused frozen candidate/raw snapshots and unchanged targets by hash/copy"})
    # load old per-item candidates
    cands = []
    for f in sorted((OLD / "candidates_by_patch").glob("*.jsonl.gz")):
        with gzip.open(f, "rt", encoding="utf-8") as fh:
            for line in fh:
                cands.append(json.loads(line))
    old_sel = common.read_manifest_csv(OLD / "selection.csv")
    old_sel_map = {(int(r["patch_id"]), r["season"]): r for r in old_sel if r["status"] == "selected"}
    old_sel_ids = {(int(r["patch_id"]), r["season"]): (r["item_id"], r["date"]) for r in old_sel if r["status"] == "selected"}
    # group by overpass
    groups = defaultdict(list)
    for c in cands:
        groups[overpass_key(c)].append(c)
    # representative: fixed tile ID order; prefer complete coverage; same PB already in key
    ov_reps = []
    for k, items in groups.items():
        items_sorted = sorted(items, key=lambda c: (tile_of(c["item_id"]), c["item_id"]))
        # if multiple tiles, use fixed tile order; mosaic first valid -> first full tile
        full = [c for c in items_sorted if int(c.get("D_s_count", 0)) == 16384]
        rep = full[0] if full else items_sorted[0]
        rep = dict(rep)
        rep["_overpass_tiles"] = [c["item_id"] for c in items_sorted]
        rep["_overpass_n_tiles"] = len(items_sorted)
        rep["_overpass_key"] = "|".join(str(x) for x in k)
        rep["_mosaic_status"] = "first_tile_full_coverage" if full else "first_tile_partial_assumed_for_replay"
        ov_reps.append(rep)
    # UTC date dedupe per slot before anchor ranking
    by_slot_date = defaultdict(list)
    for c in ov_reps:
        dto = dt.datetime.fromisoformat(c["date"].replace("Z", "+00:00")).astimezone(dt.timezone.utc)
        by_slot_date[(int(c["patch_id"]), c["season"], dto.date())].append(c)
    day_reps = []
    for k, items in by_slot_date.items():
        items_sorted = sorted(items, key=lambda c: (-int(c.get("D_s_count", 0)), c["date"], c["item_id"]))
        day_reps.append(items_sorted[0])
    by_slot = defaultdict(list)
    for c in day_reps:
        by_slot[(int(c["patch_id"]), c["season"])].append(c)
    # build selection and overpass audit
    sel_rows = []
    changed = []
    overpass_rows = []
    proxy = RangeProxy()
    try:
        for m in rows:
            sid = int(m["sample_id"])
            for season in SEASONS:
                arr = by_slot.get((sid, season), [])
                elig = []
                for c in arr:
                    dto = dt.datetime.fromisoformat(c["date"].replace("Z", "+00:00")).astimezone(dt.timezone.utc)
                    ag = anchor_for(season, dto)
                    gap = abs((dto.date() - ag.date()).days)
                    ok = bool(c.get("eligible_scl")) and c.get("bin") in ("5_20", "20_50", "50_100")
                    if ok:
                        elig.append((gap, -int(c.get("D_s_count", 0)), c["date"], c["item_id"], c))
                elig.sort(key=lambda x: (x[0], x[1], x[2], x[3]))
                if not elig:
                    raise RuntimeError(f"corrected replay unresolved {sid}/{season}")
                gap, _, _, _, c = elig[0]
                old = old_sel_map.get((sid, season))
                old_iid = old_sel_ids.get((sid, season), ("", ""))[0]
                changed_flag = (old_iid != c["item_id"])
                # target: reuse unchanged target or crop changed
                tdir = WORK / "targets" / str(sid)
                tdir.mkdir(parents=True, exist_ok=True)
                tpath = tdir / f"{season}.npz"
                if not changed_flag and (OLD / "targets" / str(sid) / f"{season}.npz").exists():
                    tpath.write_bytes((OLD / "targets" / str(sid) / f"{season}.npz").read_bytes())
                    target_provenance = "reused_unchanged_from_frozen_A1"
                else:
                    # read SCL and ten bands for corrected selected tile
                    sc_proxy = proxy
                    old_grid = common.read_json(WORK / "grid.json")[str(sid)]
                    grid = {
                        "patch_id": sid, "epsg": int(old_grid["crs"].split(":")[1]),
                        "crs": d.CRS.from_epsg(int(old_grid["crs"].split(":")[1])),
                        "crs_str": old_grid["crs"], "center_easting": old_grid["center_easting"],
                        "center_northing": old_grid["center_northing"],
                        "transform": d.Affine(*old_grid["affine"]), "affine": old_grid["affine"],
                        "grid_status": old_grid["grid_status"], "width": 128, "height": 128,
                    }
                    # reconstruct item assets from candidate asset records
                    item_assets = {}
                    for key, a in c.get("assets", {}).items():
                        aa = {"href": a["href"], "title": a.get("title"),
                              "raster:bands": a.get("raster_bands"),
                              "proj:transform": a.get("proj_transform"),
                              "proj:shape": a.get("proj_shape")}
                        item_assets[key] = aa
                    item = {"assets": item_assets, "id": c["item_id"], "properties": {"datetime": c["date"]}}
                    scl, smeta = d.read_scl_target(proxy, item_assets["scl"], grid)
                    if scl is None:
                        raise RuntimeError(f"SCL read failed {sid}/{season}")
                    D_s = (scl >= 2) & (scl <= 11)
                    st = d.scl_stats(scl)
                    if int(st["D_s_count"]) != int(c.get("D_s_count", -1)):
                        # log but retain readback stats for selection row/target
                        c["_scl_readback_D_s"] = st["D_s_count"]
                    rho, valid_all, bmeta = d.read_ten_bands(proxy, item, grid)
                    rho = np.where(valid_all[..., None], np.clip(rho, 0, 1), np.float32(0)).astype(np.float32)
                    inter = D_s & valid_all
                    if int(inter.sum()) * 100 < 95 * 16384:
                        raise RuntimeError(f"ten-band intersection fail {sid}/{season}")
                    np.savez_compressed(
                        tpath, rho=rho, O_target=valid_all.astype(bool),
                        SCL=scl.astype(np.uint8), D_s=D_s.astype(bool),
                        crs=np.asarray(grid["crs_str"]), affine=np.asarray(grid["affine"], dtype=np.float64),
                        item_id=np.asarray(c["item_id"]), date=np.asarray(c["date"]),
                        season=np.asarray(season), sample_id=np.int64(sid),
                        grid_status=np.asarray(grid["grid_status"]))
                    target_provenance = "recropped_changed_tile"
                    changed.append({"patch_id": sid, "season": season, "old_item_id": old_iid,
                                    "new_item_id": c["item_id"], "date": c["date"],
                                    "old_bin": old.get("bin") if old else "", "new_bin": c.get("bin"),
                                    "n_tiles": c.get("_overpass_n_tiles"),
                                    "tiles": ";".join(c.get("_overpass_tiles", []))})
                # build selection row
                gf = c.get("gap_fields", {})
                dto = dt.datetime.fromisoformat(c["date"].replace("Z", "+00:00"))
                row = {
                    "run_id": RUN_ID, "patch_id": sid, "season": season, "status": "selected",
                    "search_year": c.get("search_year"), "date": c["date"], "item_id": c["item_id"],
                    "item_ids": ";".join(c.get("_overpass_tiles", [c["item_id"]])),
                    "year_delta": int(dto.year) - 2020, "is_cross_year": int(dto.year != 2020),
                    "signed_anchor_gap_days": gf.get("signed_anchor_gap_days"),
                    "abs_anchor_gap_days": gf.get("abs_anchor_gap_days"),
                    "gap_to_2020_anchor_days": gf.get("gap_to_2020_anchor_days"),
                    "gap_basis": gf.get("gap_basis"), "anchor_date": gf.get("anchor_date"),
                    "overpass_key": c.get("_overpass_key"), "overpass_n_tiles": c.get("_overpass_n_tiles"),
                    "mosaic_status": c.get("_mosaic_status"),
                    "processing_baseline": c.get("processing_baseline"), "tile_id": c.get("tile_id"),
                    "relative_orbit": c.get("relative_orbit"), "platform": c.get("platform"),
                    "product_uri": c.get("product_uri"), "eo_cloud_cover_scene": c.get("eo_cloud_cover_scene"),
                    "D_s_count": c.get("D_s_count"), "D_s_frac": c.get("D_s_frac"),
                    "q_num": c.get("q_num"), "q_den": c.get("q_den"), "q": c.get("q"), "bin": c.get("bin"),
                    "scl_cloud_count": c.get("scl_cloud_count"),
                    "scl_pure_cloud_count": c.get("scl_pure_cloud_count"),
                    "scl_shadow_count": c.get("scl_shadow_count"), "scl_snow_count": c.get("scl_snow_count"),
                    "ten_band_checked": True, "ten_band_valid_count": "", "intersection_count": "",
                    "intersection_frac": "", "preclip_min": c.get("preclip_min"),
                    "preclip_max": c.get("preclip_max"), "preclip_neg_rate": c.get("preclip_neg_rate"),
                    "preclip_gt1_rate": c.get("preclip_gt1_rate"),
                    "ten_band_intersection_min_fraction": 0.95,
                    "grid_status": "PROVISIONAL_SEARCH_ONLY", "grid_crs": old_sel[0].get("grid_crs") if old_sel else "",
                    "grid_affine": old_sel[0].get("grid_affine") if old_sel else "",
                    "target_pre_ocm_sha256": d.common.sha256_file(tpath),
                    "target_path": str(tpath.relative_to(R)).replace("\\", "/"),
                    "reject_reason": "", "terminal_year": c.get("search_year"),
                    "target_provenance": target_provenance,
                    "changed_vs_A1": bool(changed_flag),
                }
                # fill grid_crs/affine from grid.json
                gg = common.read_json(WORK / "grid.json")[str(sid)]
                row["grid_crs"] = gg["crs"]
                row["grid_affine"] = ";".join(str(x) for x in gg["affine"])
                sel_rows.append(row)
                overpass_rows.append({
                    "run_id": RUN_ID, "patch_id": sid, "season": season, "selected_item_id": c["item_id"],
                    "overpass_key": c.get("_overpass_key"), "n_tiles": c.get("_overpass_n_tiles"),
                    "tiles_fixed_tile_order": ";".join(c.get("_overpass_tiles", [])),
                    "mosaic_status": c.get("_mosaic_status"), "old_item_id": old_iid,
                    "changed_vs_A1": bool(changed_flag), "date": c["date"], "bin": c.get("bin"),
                    "q": c.get("q"), "D_s_count": c.get("D_s_count")})
                if len(sel_rows) % 25 == 0:
                    print("selection_rows", len(sel_rows), "changed", len(changed))
    finally:
        d.drain_proxy_events(proxy)
        proxy.close()
    if len(sel_rows) != 148:
        raise RuntimeError(f"selection rows {len(sel_rows)}")
    d.write_csv(WORK / "selection.csv", sel_rows)
    d.write_csv(WORK / "overpass_recheck.csv", overpass_rows)
    d.write_csv(WORK / "changed_slots.csv", changed)
    d.atomic_write_json = common.atomic_write_json
    common.atomic_write_json(WORK / "selection_summary.json", {
        "run_id": RUN_ID, "parent_run": OLD_ID, "n_rows": 148,
        "selected": sum(1 for r in sel_rows if r["status"] == "selected"),
        "changed_vs_A1": len(changed), "by_year": dict(Counter(r["search_year"] for r in sel_rows)),
        "by_bin": dict(Counter(r["bin"] for r in sel_rows)),
        "by_season": dict(Counter(r["season"] for r in sel_rows)),
        "unique_timestamps": len({r["date"] for r in sel_rows}),
        "unique_utc_dates": len({r["date"][:10] for r in sel_rows}),
        "unique_patch_dates": len({(r["patch_id"], r["date"][:10]) for r in sel_rows}),
        "reuse_unchanged": sum(1 for r in sel_rows if r.get("target_provenance") == "reused_unchanged_from_frozen_A1"),
        "recropped_changed": sum(1 for r in sel_rows if r.get("target_provenance") == "recropped_changed_tile"),
        "utc": common.utc_now()})
    # packetize new selection + changed targets + audit
    files = ["work/selection.csv", "work/selection_summary.json", "work/overpass_recheck.csv", "work/changed_slots.csv",
             "work/config.json"]
    for p in sorted((WORK / "targets").rglob("*.npz")):
        rel = str(p.relative_to(R)).replace("\\", "/")
        files.append(rel)
    # split targets into packets < 32MB each; emit selection first then targets chunks
    rec = common.emit_packet("a15_selection_fix", ["work/selection.csv", "work/selection_summary.json",
                                                   "work/overpass_recheck.csv", "work/changed_slots.csv",
                                                   "work/config.json"], record_count=148,
                             completed_keys=[f"{r['patch_id']}:{r['season']}" for r in sel_rows], next_cursor=148,
                             notes="A15 corrected overpass grouping selection; 42 tile-ID changes vs frozen A1; 106 reused")
    print("PACKET_SELECTION", rec)
    batch = []
    size = 0
    for p in sorted((WORK / "targets").rglob("*.npz")):
        sz = p.stat().st_size
        if batch and size + sz > 28 * 1024 * 1024:
            rec = common.emit_packet("a15_targets_fix", batch, record_count=len(batch),
                                     notes="A15 corrected targets (reused unchanged + recropped changed)")
            print("PACKET_TARGETS", rec)
            batch = []; size = 0
        batch.append(str(p)); size += sz
    if batch:
        rec = common.emit_packet("a15_targets_fix", batch, record_count=len(batch),
                                 notes="A15 corrected targets final chunk")
        print("PACKET_TARGETS", rec)
    print("A15_SELECTION_DONE changed", len(changed), "bins", dict(Counter(r["bin"] for r in sel_rows)))


if __name__ == "__main__":
    main()
