#!/usr/bin/env python3
"""A-1.5 grid hypothesis audit with independent 2020 low-cloud control dates.

Phase correlation follows GPT review algorithm:
- target/s0 B2/B3/B4/B8 high-pass (center minus 4-neighbour mean at distance 2,
  clip +-0.05, masks circularly shifted, outer 2 rows/cols zeroed);
- sum F_target*conj(F_s0) over bands, normalize magnitude floor 1e-15,
  radial bandpass (0.035, 0.36] cycles/px;
- inverse FFT integer peak + local direct DFT search +-0.6 px step 0.05 px;
- PSR=(peak-sidelobe mean)/sidelobe std excluding 9x9 around integer peak;
- 7 other dihedral orientations of S0 for orientation control.
Tests H0/H1/H2/H3 families without shifting images by hand.
"""
import csv, datetime as dt, gzip, json, math, os, pathlib, re, sys
from collections import defaultdict, Counter
import numpy as np
sys.path.insert(0, "/opt/dlami/nvme/p012_00109/src")
import common
import driver as d
from proxy import RangeProxy
import rasterio
import rasterio.warp
from rasterio.windows import Window
from rasterio.enums import Resampling
from rasterio.transform import Affine
from rasterio.crs import CRS
from pyproj import Transformer

R = common.R
WORK = common.RUN / "work"
OLD_ID = "a1_00109_20261229T1125Z_e8392f4c435d"
OLD = R / "runs" / OLD_ID / "work"
SEASONS = ["DJF", "MAM", "JJA", "SON"]
BANDS = [("B2", "blue", 0), ("B3", "green", 1), ("B4", "red", 2), ("B8", "nir", 6)]


def tile_of(iid):
    m = re.search(r"_T([0-9A-Z]{5})_", iid)
    return m.group(1) if m else ""


def sensing_start(c):
    puri = c.get("product_uri", "") or ""
    m = re.search(r"_(\d{8}T\d{6})_", puri)
    if m: return m.group(1)
    m = re.search(r"_(\d{8}T\d{6})_", c.get("item_id", ""))
    return m.group(1) if m else c.get("date", "")[:15]


def overpass_key(c):
    return (int(c["patch_id"]), c["season"], c.get("platform"), str(c.get("relative_orbit")),
            sensing_start(c), c.get("processing_baseline"))


def season_of_date(dtobj):
    m = dtobj.month
    return "DJF" if m in (12, 1, 2) else ("MAM" if m in (3, 4, 5) else ("JJA" if m in (6, 7, 8) else "SON"))


def anchor_for(season, dtobj):
    y = dtobj.year
    if season == "DJF":
        if dtobj.month == 12: return dt.datetime(y + 1, 1, 15, tzinfo=dt.timezone.utc)
        return dt.datetime(y, 1, 15, tzinfo=dt.timezone.utc)
    m = {"MAM": 4, "JJA": 7, "SON": 10}[season]
    return dt.datetime(y, m, 15, tzinfo=dt.timezone.utc)


def grids_for_hypotheses(pid, item, grid0):
    lat = float(grid0["lat"]); lon = float(grid0["lon"])
    E = float(grid0["center_easting"]); N = float(grid0["center_northing"])
    epsg = int(grid0["crs"].split(":")[1]); utm = CRS.from_epsg(epsg)
    pt = item.get("assets", {}).get("blue", {}).get("proj_transform")
    if not pt:
        pt = [10, 0, math.floor((E - 640) / 10) * 10, 0, -10, math.ceil((N + 640) / 10) * 10]
    ox, oy, step = float(pt[2]), float(pt[5]), float(pt[0])
    # H1 native 10m pixel grid aligned (round/floor)
    left_r = ox + round((E - 640 - ox) / step) * step
    top_r = oy - round((oy - (N + 640)) / step) * step
    left_f = ox + math.floor((E - 640 - ox) / step) * step
    top_f = oy - math.floor((oy - (N + 640)) / step) * step
    # H2 web mercator and WGS84 ground-metre approximations
    tx, ty = Transformer.from_crs("EPSG:4326", "EPSG:3857", always_xy=True).transform(lon, lat)
    crs3857 = CRS.from_epsg(3857)
    tr3857 = Affine(10.0, 0.0, tx - 640.0, 0.0, -10.0, ty + 640.0)
    dlat = 10.0 / 111320.0
    dlon = 10.0 / (111320.0 * max(0.1, math.cos(math.radians(lat))))
    tr4326 = Affine(dlon, 0.0, lon - 64.0 * dlon, 0.0, -dlat, lat + 64.0 * dlat)
    return [
        {"hypothesis": "H0_UTM_center_boundary", "family": "H0", "crs": utm, "transform": Affine(10.0, 0.0, E - 640.0, 0.0, -10.0, N + 640.0)},
        {"hypothesis": "H1_UTM_native_round", "family": "H1", "crs": utm, "transform": Affine(10.0, 0.0, left_r, 0.0, -10.0, top_r)},
        {"hypothesis": "H1_UTM_native_floor", "family": "H1", "crs": utm, "transform": Affine(10.0, 0.0, left_f, 0.0, -10.0, top_f)},
        {"hypothesis": "H2_EPSG3857_10m", "family": "H2", "crs": crs3857, "transform": tr3857},
        {"hypothesis": "H2_EPSG4326_ground10m", "family": "H2", "crs": CRS.from_epsg(4326), "transform": tr4326},
        {"hypothesis": "H3_UTM_center645_plus_half", "family": "H3", "crs": utm, "transform": Affine(10.0, 0.0, E - 645.0, 0.0, -10.0, N + 645.0)},
        {"hypothesis": "H3_UTM_center635_minus_half", "family": "H3", "crs": utm, "transform": Affine(10.0, 0.0, E - 635.0, 0.0, -10.0, N + 635.0)},
    ]


def read_source_band(proxy, asset, grid0, src_crs_utm, radius_m=900):
    href = asset["href"]
    rb = asset.get("raster:bands") or asset.get("raster_bands") or [{}]
    rb = rb[0]
    scale = rb.get("scale"); offset = rb.get("offset"); nodata = rb.get("nodata")
    E = float(grid0["center_easting"]); N = float(grid0["center_northing"])
    with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", GDAL_HTTP_TIMEOUT="60",
                      GDAL_HTTP_CONNECTTIMEOUT="15", CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif", VSI_CACHE="FALSE"):
        with d.proxy_open(proxy, href) as ds:
            src_crs = ds.crs; src_transform = ds.transform
            b = rasterio.warp.transform_bounds(src_crs_utm, src_crs, E - radius_m, N - radius_m,
                                               E + radius_m, N + radius_m, densify_pts=21)
            inv = ~src_transform
            coords = [inv * (x, y) for x in (b[0], b[2]) for y in (b[1], b[3])]
            cols = [c[0] for c in coords]; rows = [c[1] for c in coords]
            col_off = max(0, int(math.floor(min(cols))) - 4); row_off = max(0, int(math.floor(min(rows))) - 4)
            col_end = min(ds.width, int(math.ceil(max(cols))) + 4); row_end = min(ds.height, int(math.ceil(max(rows))) + 4)
            if col_end <= col_off or row_end <= row_off:
                raise RuntimeError("empty source window")
            win = Window(col_off, row_off, col_end - col_off, row_end - row_off)
            arr = ds.read(1, window=win)
            if nodata is None:
                nodata = ds.nodata
            valid = np.isfinite(arr)
            if nodata is not None:
                valid &= (arr != nodata)
            vals = arr.astype(np.float32)
            if scale is not None: vals = vals * np.float32(scale)
            if offset is not None: vals = vals + np.float32(offset)
            vals = np.where(valid, vals, np.float32(-9999.0)).astype(np.float32)
            sub = rasterio.windows.transform(win, src_transform)
            return vals, valid.astype(bool), src_transform, src_crs, sub


def reproject_band(vals, src_crs, src_transform_sub, hyp, src_nodata=-9999.0, nearest=False):
    dst = np.full((128, 128), np.float32(-9999.0), dtype=np.float32)
    rasterio.warp.reproject(source=vals, destination=dst, src_transform=src_transform_sub,
                            src_crs=src_crs, dst_transform=hyp["transform"], dst_crs=hyp["crs"],
                            resampling=Resampling.nearest if nearest else Resampling.bilinear,
                            src_nodata=src_nodata, dst_nodata=-9999.0)
    return dst != np.float32(-9999.0), dst


def highpass_image(img, mask, r=2):
    fd = np.roll(img, -r, axis=0); fu = np.roll(img, r, axis=0)
    fl = np.roll(img, -r, axis=1); fr = np.roll(img, r, axis=1)
    md = np.roll(mask, -r, axis=0); mu = np.roll(mask, r, axis=0)
    ml = np.roll(mask, -r, axis=1); mr = np.roll(mask, r, axis=1)
    valid = mask & md & mu & ml & mr
    neigh = (np.where(md, fd, 0) + np.where(mu, fu, 0) + np.where(ml, fl, 0) + np.where(mr, fr, 0)) / 4.0
    hp = np.clip(img.astype(np.float32) - neigh, -0.05, 0.05)
    hp[~valid] = 0.0
    hp[:2, :] = 0; hp[-2:, :] = 0; hp[:, :2] = 0; hp[:, -2:] = 0
    return hp, valid


def n5_count(mask, r=2):
    m = mask.astype(bool)
    return int((m & np.roll(m, -r, 0) & np.roll(m, r, 0) & np.roll(m, -r, 1) & np.roll(m, r, 1)).sum())


def dihedral(arr, k):
    # 8 dihedral ops: k 0=id, 1..3 rot90, 4 flipud, 5..7 flipud+rot
    if k >= 4:
        arr = np.flipud(arr)
        k -= 4
    if k:
        arr = np.rot90(arr, k)
    return arr


def phase_corr(hp_t_list, hp_s_list, masks_t, masks_s, subpixel=True):
    N = 128
    cross = np.zeros((N, N), dtype=np.complex128)
    used = 0
    for ht, hs, mt, ms in zip(hp_t_list, hp_s_list, masks_t, masks_s):
        if mt.sum() < 16 or ms.sum() < 16:
            continue
        Ft = np.fft.fft2(ht)
        Fs = np.fft.fft2(hs)
        cross += Ft * np.conj(Fs)
        used += 1
    if used == 0:
        return None
    mag = np.abs(cross)
    G = cross / np.maximum(mag, 1e-15)
    fy = np.fft.fftfreq(N)[:, None]
    fx = np.fft.fftfreq(N)[None, :]
    rad = np.sqrt(fx * fx + fy * fy)
    bp = (rad > 0.035) & (rad <= 0.36)
    G = G * bp
    if np.sum(np.abs(G)) == 0:
        return None
    corr = np.fft.ifft2(G).real
    idx = int(np.argmax(corr))
    y0, x0 = np.unravel_index(idx, corr.shape)
    peak_int = float(corr[y0, x0])
    dx = 0.0; dy = 0.0; peak_val = peak_int
    if subpixel:
        ky = np.fft.fftfreq(N) * N
        kx = np.fft.fftfreq(N) * N
        offs = np.arange(-0.6, 0.6001, 0.05)
        ycoords = y0 + offs
        xcoords = x0 + offs
        Ey = np.exp(2j * np.pi * ky[:, None] * ycoords[None, :] / N)
        Ex = np.exp(2j * np.pi * kx[:, None] * xcoords[None, :] / N)
        vals = (Ey.T @ G @ Ex).real / (N * N)
        iy, ix = np.unravel_index(int(np.argmax(vals)), vals.shape)
        dx = float(x0 + offs[ix]); dy = float(y0 + offs[iy])
        if dx > 64: dx -= 128
        if dy > 64: dy -= 128
        peak_val = float(vals[iy, ix])
    # PSR on full map excluding 9x9 around integer peak (toroidal)
    mask_excl = np.ones((N, N), dtype=bool)
    for yy0 in range(y0 - 4, y0 + 5):
        for xx0 in range(x0 - 4, x0 + 5):
            mask_excl[yy0 % N, xx0 % N] = False
    side = corr[mask_excl]
    sd = float(np.std(side))
    psr = (peak_int - float(np.mean(side))) / sd if sd > 0 else 0.0
    return {"dx": float(dx), "dy": float(dy), "psr": float(psr), "peak": peak_int,
            "peak_int_val": float(peak_int), "n_bands_used": used}


def compute_for_candidate(proxy, cand, s0, grid0, hyps):
    # source reads for 4 bands + SCL
    src = {}
    for band, key, idx in BANDS:
        a = {"href": cand["assets"][key]["href"], "raster:bands": cand["assets"][key].get("raster_bands")}
        src[band] = read_source_band(proxy, a, grid0, CRS.from_epsg(int(grid0["crs"].split(":")[1])))[:1] + \
                    read_source_band(proxy, a, grid0, CRS.from_epsg(int(grid0["crs"].split(":")[1])))[1:]
    # above duplicates opening! fix with single call caching below
    return src


def read_all_sources(proxy, cand, grid0):
    utm = CRS.from_epsg(int(grid0["crs"].split(":")[1]))
    out = {}
    for band, key, idx in BANDS:
        a = {"href": cand["assets"][key]["href"],
             "raster:bands": cand["assets"][key].get("raster_bands")}
        out[band] = read_source_band(proxy, a, grid0, utm)
    a_scl = {"href": cand["assets"]["scl"]["href"],
             "raster:bands": cand["assets"]["scl"].get("raster_bands")}
    out["SCL"] = read_source_band(proxy, a_scl, grid0, utm)
    return out


def eval_candidate_for_hypotheses(proxy, cand, s0_rho, s0_O, grid0, hyps, season):
    src = read_all_sources(proxy, cand, grid0)
    sid = int(cand["patch_id"])
    season_idx = SEASONS.index(season)
    results = []
    # Precompute S0 highpass per orientation? S0 highpass computed per band once then transformed.
    # S0 base masks/images per band (same for all hypotheses)
    s0_hp_base = {}
    for band, key, bidx in BANDS:
        img = s0_rho[season_idx, :, :, bidx]
        mask = s0_O[season_idx, :, :, bidx]
        hp, valid = highpass_image(img, mask, 2)
        s0_hp_base[band] = (hp, valid)
    for hyp in hyps:
        # reproject target 4 bands and SCL
        t_hp_list = []
        t_masks = []
        t_clear_masks = []
        bands_ok = True
        for band, key, bidx in BANDS:
            vals, srcvalid, src_tr, src_crs, sub = src[band]
            valid, dst = reproject_band(vals, src_crs, sub, hyp)
            # clip to [0,1] after masking, matching model input protocol
            arr = np.where(valid, np.clip(dst, 0, 1), np.float32(0.0)).astype(np.float32)
            t_masks.append(valid)
        vals_scl, srcvalid_s, src_tr_s, src_crs_s, sub_s = src["SCL"]
        # nearest reproject SCL: use raw values; valid source mask 2..11? use nodata -9999
        vals_scl_int = np.where(srcvalid_s, vals_scl, 0).astype(np.float32)
        valid_scl, scl_dst = reproject_band(vals_scl_int, src_crs_s, sub_s, hyp, src_nodata=0.0, nearest=True)
        scl = np.where(valid_scl, scl_dst, 0).astype(np.uint8)
        clear = (scl >= 4) & (scl <= 6) & valid_scl
        t_base_mask = clear & t_masks[0] & t_masks[1] & t_masks[2] & t_masks[3]
        n5 = n5_count(t_base_mask, 2)
        # high-pass target bands
        hp_t = []; masks_t = []
        for bi, (band, key, bidx) in enumerate(BANDS):
            vals, srcvalid, src_tr, src_crs, sub = src[band]
            valid, dst = reproject_band(vals, src_crs, sub, hyp)
            arr = np.where(valid, np.clip(dst, 0, 1), np.float32(0.0)).astype(np.float32)
            hp, m = highpass_image(arr, t_base_mask & valid, 2)
            hp_t.append(hp); masks_t.append(m)
        # S0 bands (same grids, fixed; use S0 valid mask)
        hp_s = []; masks_s = []
        for band, key, bidx in BANDS:
            hp0, m0 = s0_hp_base[band]
            hp_s.append(hp0); masks_s.append(m0)
        res = phase_corr(hp_t, hp_s, masks_t, masks_s)
        if res is None:
            results.append({"patch_id": sid, "season": season, "date": cand["date"], "item_id": cand["item_id"],
                            "hypothesis": hyp["hypothesis"], "family": hyp["family"],
                            "n5": n5, "dx": None, "dy": None, "psr": None, "other_psr_max": None,
                            "peak_int": None, "reliable": False})
            continue
        # other 7 orientations of S0
        other_psrs = []
        for k in range(1, 8):
            hp_s_k = []
            ms_k = []
            for bi, (band, key, bidx) in enumerate(BANDS):
                hp0, m0 = s0_hp_base[band]
                hp_s_k.append(dihedral(hp0, k)); ms_k.append(dihedral(m0, k))
            r2 = phase_corr(hp_t, hp_s_k, masks_t, ms_k, subpixel=False)
            other_psrs.append(r2["psr"] if r2 is not None else 0.0)
        other_max = max(other_psrs) if other_psrs else 0.0
        reliable = bool(n5 >= 256 and res["psr"] >= 8.0 and res["psr"] >= 1.5 * other_max)
        results.append({"patch_id": sid, "season": season, "date": cand["date"], "item_id": cand["item_id"],
                        "hypothesis": hyp["hypothesis"], "family": hyp["family"],
                        "n5": n5, "dx": res["dx"], "dy": res["dy"], "psr": res["psr"],
                        "other_psr_max": other_max, "peak_int": res["peak_int_val"],
                        "reliable": reliable})
    return results


def selftest_phase_corr():
    rng = np.random.default_rng(7)
    ref = rng.normal(0, 1, (128, 128)).astype(np.float32)
    # known shift target = roll(ref, +3 rows, +2 cols) relative to ref
    tgt = np.roll(np.roll(ref, 3, axis=0), 2, axis=1)
    mask = np.ones((128, 128), dtype=bool)
    hp_t, mt = highpass_image(tgt, mask); hp_s, ms = highpass_image(ref, mask)
    res = phase_corr([hp_t], [hp_s], [mt], [ms])
    # expected dx=+2, dy=+3 (columns right, rows down) if convention matches; record sign
    return {"test_shift_expect_dx2_dy3": [res["dx"], res["dy"]] if res else None}


def main():
    rows_sel = common.read_manifest_csv(WORK / "selection.csv")
    grid_map = common.read_json(WORK / "grid.json")
    old_sel = common.read_manifest_csv(OLD / "selection.csv")
    selected_dates = set()
    for r in old_sel + rows_sel:
        if r.get("status") == "selected" and r.get("date"):
            selected_dates.add((int(r["patch_id"]), r["date"][:10]))
    # low-cloud control candidates from frozen old candidates using corrected overpass reps
    cands = []
    for f in sorted((OLD / "candidates_by_patch").glob("*.jsonl.gz")):
        with gzip.open(f, "rt", encoding="utf-8") as fh:
            for line in fh:
                cands.append(json.loads(line))
    groups = defaultdict(list)
    for c in cands:
        groups[overpass_key(c)].append(c)
    reps = []
    for k, items in groups.items():
        items_sorted = sorted(items, key=lambda c: (tile_of(c["item_id"]), c["item_id"]))
        full = [c for c in items_sorted if int(c.get("D_s_count", 0)) == 16384]
        rep = dict(full[0] if full else items_sorted[0])
        reps.append(rep)
    by_patch = defaultdict(list)
    for c in reps:
        if c.get("search_year") != 2020:
            continue
        if not (int(c.get("D_s_count", 0)) * 100 >= 95 * 16384):
            continue
        if c.get("q") is None or float(c["q"]) >= 0.05:
            continue
        pid = int(c["patch_id"])
        if (pid, c["date"][:10]) in selected_dates:
            continue
        by_patch[pid].append(c)
    controls = []
    control_info = []
    for m in common.read_manifest_csv(R / "inputs" / "manifest37.csv"):
        pid = int(m["sample_id"])
        arr = by_patch.get(pid, [])
        # dedupe UTC date; choose two independent dates preferably different seasons
        by_date = defaultdict(list)
        for c in arr:
            by_date[c["date"][:10]].append(c)
        dates = sorted(by_date.keys(), key=lambda ds: (ds,))
        def score(ds):
            c = by_date[ds][0]
            dto = dt.datetime.fromisoformat(c["date"].replace("Z", "+00:00"))
            season = season_of_date(dto)
            return (abs((dto.date() - anchor_for(season, dto).date()).days), float(c.get("q", 1)), ds)
        dates_sorted = sorted(dates, key=score)
        chosen = []
        if dates_sorted:
            d1 = dates_sorted[0]; chosen.append(d1)
            s1 = season_of_date(dt.datetime.fromisoformat(by_date[d1][0]["date"].replace("Z", "+00:00")))
            for ds in dates_sorted[1:]:
                s2 = season_of_date(dt.datetime.fromisoformat(by_date[ds][0]["date"].replace("Z", "+00:00")))
                if s2 != s1:
                    chosen.append(ds); break
            if len(chosen) < 2:
                for ds in dates_sorted[1:]:
                    if ds not in chosen:
                        chosen.append(ds); break
        for ds in chosen:
            c = sorted(by_date[ds], key=lambda x: (float(x.get("q", 1)), x["date"], x["item_id"]))[0]
            controls.append(c)
            dto = dt.datetime.fromisoformat(c["date"].replace("Z", "+00:00"))
            control_info.append({"patch_id": pid, "date": c["date"], "utc_date": ds,
                                 "season": season_of_date(dto), "item_id": c["item_id"],
                                 "q": c.get("q"), "n5": None})
    print("controls_selected", len(controls), "patches", len({int(c["patch_id"]) for c in controls}))
    # dedupe controls by patch/date
    seen = set(); controls2 = []
    for c in controls:
        k = (int(c["patch_id"]), c["date"][:10])
        if k in seen: continue
        seen.add(k); controls2.append(c)
    controls = controls2
    selftest = selftest_phase_corr()
    print("SELFTEST", json.dumps(selftest))
    proxy = RangeProxy()
    obs_rows = []
    try:
        # load s0 per patch lazily
        s0_cache = {}
        for ci, cand in enumerate(controls):
            pid = int(cand["patch_id"])
            if pid not in s0_cache:
                z = np.load(WORK / "s0" / f"{pid}.npz", allow_pickle=False)
                s0_cache[pid] = (z["rho"].astype(np.float32), z["O"].astype(bool))
            s0_rho, s0_O = s0_cache[pid]
            grid0 = grid_map[str(pid)]
            hyps = grids_for_hypotheses(pid, cand, grid0)
            dto = dt.datetime.fromisoformat(cand["date"].replace("Z", "+00:00"))
            season = season_of_date(dto)
            try:
                res = eval_candidate_for_hypotheses(proxy, cand, s0_rho, s0_O, grid0, hyps, season)
                for rr in res:
                    rr["utc_date"] = cand["date"][:10]; rr["q"] = cand.get("q")
                    obs_rows.append(rr)
                print("done_control", ci + 1, "/", len(controls), pid, cand["date"][:10], [round(r["dx"],2) if r["dx"] is not None else None for r in res])
            except Exception as e:
                print("control_error", pid, cand["item_id"], type(e).__name__, str(e)[:160])
                for hyp in hyps:
                    obs_rows.append({"patch_id": pid, "season": season, "date": cand["date"], "utc_date": cand["date"][:10],
                                     "item_id": cand["item_id"], "hypothesis": hyp["hypothesis"], "family": hyp["family"],
                                     "q": cand.get("q"), "n5": None, "dx": None, "dy": None, "psr": None,
                                     "other_psr_max": None, "peak_int": None, "reliable": False, "error": str(e)[:100]})
    finally:
        d.drain_proxy_events(proxy)
        proxy.close()
    d.write_csv(WORK / "grid_hypothesis_observations.csv", obs_rows)
    # aggregate per hypothesis
    hyps_order = ["H0_UTM_center_boundary", "H1_UTM_native_round", "H1_UTM_native_floor",
                  "H2_EPSG3857_10m", "H2_EPSG4326_ground10m",
                  "H3_UTM_center645_plus_half", "H3_UTM_center635_minus_half"]
    summary_rows = []
    for hyp in hyps_order:
        rr = [r for r in obs_rows if r["hypothesis"] == hyp]
        rel = [r for r in rr if r.get("reliable") and r["dx"] is not None]
        # per-patch site-equal-weight median across reliable control observations
        byp = defaultdict(list)
        for r in rel:
            byp[int(r["patch_id"])].append(r)
        patch_meds = []
        for pid, xs in sorted(byp.items()):
            patch_meds.append({"patch_id": pid,
                               "dx": float(np.median([x["dx"] for x in xs])),
                               "dy": float(np.median([x["dy"] for x in xs])),
                               "lat": float(next((it["lat"] for it in common.read_manifest_csv(R / "inputs" / "manifest37.csv") if int(it["sample_id"]) == pid), 0.0)),
                               "n": len(xs)})
        dxs = [p["dx"] for p in patch_meds]; dys = [p["dy"] for p in patch_meds]
        pass_rate = (sum(1 for p in patch_meds if abs(p["dx"]) <= 0.5 and abs(p["dy"]) <= 0.5) / len(patch_meds)) if patch_meds else None
        max_res = max([max(abs(r["dx"]), abs(r["dy"])) for r in rel]) if rel else None
        max_patch = max([max(abs(p["dx"]), abs(p["dy"])) for p in patch_meds]) if patch_meds else None
        north = [p["dy"] for p in patch_meds if p["lat"] >= 0]
        south = [p["dy"] for p in patch_meds if p["lat"] < 0]
        lats = [p["lat"] for p in patch_meds]
        def corr(a, b):
            if len(a) < 3 or np.std(a) == 0 or np.std(b) == 0: return None
            return float(np.corrcoef(a, b)[0, 1])
        summary_rows.append({
            "hypothesis": hyp,
            "family": next(r["family"] for r in rr if "family" in r) if rr else hyp.split("_")[0],
            "n_controls": len({(r["patch_id"], r["utc_date"]) for r in rr}),
            "n_observations": len(rr), "n_reliable_obs": len(rel),
            "n_patches_with_reliable": len(patch_meds),
            "site_equal_weight_dx_median": float(np.median(dxs)) if dxs else None,
            "site_equal_weight_dy_median": float(np.median(dys)) if dys else None,
            "dual_axis_pass_rate_0.5px": pass_rate,
            "max_abs_residual_reliable_obs": max_res,
            "max_abs_patch_median_residual": max_patch,
            "north_dy_median": float(np.median(north)) if north else None,
            "south_dy_median": float(np.median(south)) if south else None,
            "lat_dx_corr": corr(lats, dxs),
            "lat_dy_corr": corr(lats, dys),
            "selftest_expect_dx2_dy3": json.dumps(selftest.get("test_shift_expect_dx2_dy3")),
            "note": "phase-correlation relative residual (target vs S0); low-cloud q<5% independent 2020 control dates; PROVISIONAL grid study only",
        })
    d.write_csv(WORK / "grid_hypothesis_audit.csv", summary_rows)
    common.atomic_write_json(WORK / "grid_hypothesis_controls.json", control_info)
    common.atomic_write_json(WORK / "grid_hypothesis_selftest.json", selftest)
    rec = common.emit_packet("a15_grid_hypothesis_audit", [
        "work/grid_hypothesis_audit.csv", "work/grid_hypothesis_observations.csv",
        "work/grid_hypothesis_controls.json", "work/grid_hypothesis_selftest.json"], record_count=len(controls),
        completed_keys=[], next_cursor=len(obs_rows),
        notes="A15 grid hypothesis phase-correlation audit on low-cloud controls")
    print("PACKET_GRID", rec)
    print("A15_GRID_DONE", json.dumps(summary_rows, ensure_ascii=False))


if __name__ == "__main__":
    main()
