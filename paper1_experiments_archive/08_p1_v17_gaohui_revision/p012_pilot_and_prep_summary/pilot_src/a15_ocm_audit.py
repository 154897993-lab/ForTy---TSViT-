#!/usr/bin/env python3
"""A-1.5 OCM extreme-divergence audit on frozen A-1 selected targets.

For slots with SCL cloud/shadow >90% while OCM cloud/shadow <5% (including
28420/DJF), inspect B4/B3/B8 value range, saturation, SCL classes, and compare
OCM 128x128 direct inference vs contextual 256x256 / 512x512 center-cropped
inference (and an unclipped-input variant where available).
"""
import csv, gzip, json, math, pathlib, sys
from collections import defaultdict, Counter
import numpy as np
sys.path.insert(0, "/opt/dlami/nvme/p012_00109/src")
import common
import driver as d
from proxy import RangeProxy

R = common.R
WORK = common.RUN / "work"
OLD_ID = "a1_00109_20261229T1125Z_e8392f4c435d"
OLD = R / "runs" / OLD_ID / "work"


def read_band_large(proxy, asset, grid, size):
    href = asset["href"]
    rb = (asset.get("raster:bands") or [{}])[0] if "raster:bands" in asset else (asset.get("raster_bands") or [{}])[0]
    scale = rb.get("scale", None); offset = rb.get("offset", None); nodata = rb.get("nodata", None)
    import rasterio
    from rasterio.windows import Window
    from rasterio.enums import Resampling
    from rasterio.transform import Affine
    half = size * 10.0 / 2.0
    t_transform = Affine(10.0, 0.0, grid["E"] - half, 0.0, -10.0, grid["N"] + half)
    t_crs = grid["crs"]
    with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", GDAL_HTTP_TIMEOUT="60",
                      GDAL_HTTP_CONNECTTIMEOUT="15", CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif", VSI_CACHE="FALSE"):
        with d.proxy_open(proxy, href) as ds:
            src_crs = ds.crs; src_transform = ds.transform
            b = rasterio.warp.transform_bounds(t_crs, src_crs, grid["E"] - half, grid["N"] - half,
                                               grid["E"] + half, grid["N"] + half, densify_pts=21)
            inv = ~src_transform
            coords = [inv * (x, y) for x in (b[0], b[2]) for y in (b[1], b[3])]
            cols = [c[0] for c in coords]; rows = [c[1] for c in coords]
            col_off = max(0, int(math.floor(min(cols))) - 6)
            row_off = max(0, int(math.floor(min(rows))) - 6)
            col_end = min(ds.width, int(math.ceil(max(cols))) + 6)
            row_end = min(ds.height, int(math.ceil(max(rows))) + 6)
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
            dst = np.full((size, size), np.float32(-9999.0), dtype=np.float32)
            rasterio.warp.reproject(source=vals, destination=dst, src_transform=sub, src_crs=src_crs,
                                    dst_transform=t_transform, dst_crs=t_crs, resampling=Resampling.bilinear,
                                    src_nodata=-9999.0, dst_nodata=-9999.0)
            return dst, dst != np.float32(-9999.0)


def main():
    import torch, omnicloudmask
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    old_sel = common.read_manifest_csv(OLD / "selection.csv")
    old_sel = [r for r in old_sel if r["status"] == "selected"]
    # candidate assets
    cand_by = {}
    for f in sorted((OLD / "candidates_by_patch").glob("*.jsonl.gz")):
        with gzip.open(f, "rt", encoding="utf-8") as fh:
            for line in fh:
                c = json.loads(line)
                cand_by[(int(c["patch_id"]), c["season"], c["item_id"])] = c
    grid_map = common.read_json(OLD / "grid.json")
    # find old mask agreement extreme slots
    old_ma = { (int(r["patch_id"]), r["season"]): r for r in common.read_manifest_csv(OLD / "mask_agreement.csv") }
    extremes = []
    for r in old_sel:
        pid = int(r["patch_id"]); season = r["season"]
        ma = old_ma.get((pid, season))
        if not ma:
            continue
        sc = float(ma.get("scl_cloud_frac_full") or 0)
        oc = float(ma.get("ocm_123_frac_valid") or 0)
        if (sc > 0.9 and oc < 0.05):
            extremes.append(r)
    print("extreme_slots", len(extremes), [(int(r["patch_id"]), r["season"]) for r in extremes])
    model_dir = R / "models" / "ocm"
    proxy = RangeProxy()
    rows = []
    try:
        for r in extremes:
            pid = int(r["patch_id"]); season = r["season"]
            z = np.load(OLD / "targets" / str(pid) / f"{season}.npz", allow_pickle=False)
            rho128 = z["rho"].astype(np.float32); O128 = z["O_target"].astype(bool)
            SCL = z["SCL"].astype(np.uint8); D_s = z["D_s"].astype(bool)
            OCM128 = z["OCM"].astype(np.uint8); OCM_valid = z["OCM_valid"].astype(bool)
            c = cand_by.get((pid, season, r["item_id"]))
            grid0 = grid_map[str(pid)]
            grid = {"E": float(grid0["center_easting"]), "N": float(grid0["center_northing"]),
                    "crs": d.CRS.from_epsg(int(grid0["crs"].split(":")[1]))}
            # read B4/B3/B8 on 512 grid once
            vals = {}
            valid = {}
            for band, key in [("B4", "red"), ("B3", "green"), ("B8", "nir")]:
                asset = c["assets"][key]
                asset = {"href": asset["href"], "raster:bands": asset.get("raster_bands")}
                vals[band], valid[band] = read_band_large(proxy, asset, grid, 512)
            # build frames for sizes 512,256,128 clipped
            def make_frames(size, clip=True):
                start = (512 - size) // 2
                arrs = []
                for band in ["B4", "B3", "B8"]:
                    v = vals[band][start:start+size, start:start+size].copy()
                    ok = valid[band][start:start+size, start:start+size]
                    if clip:
                        v = np.clip(v, 0.0, 1.0)
                    v = np.where(ok, v, np.float32(-1.0)).astype(np.float32)
                    arrs.append(v)
                return np.ascontiguousarray(np.stack(arrs, 0))  # [3,size,size]
            f128 = make_frames(128, True)
            O128_valid = (valid["B4"][192:320,192:320] & valid["B3"][192:320,192:320] & valid["B8"][192:320,192:320])
            f128[:, ~O128_valid] = -1.0
            f256 = make_frames(256, True); f512 = make_frames(512, True)
            f128_unclipped = make_frames(128, False); f128_unclipped[:, ~O128_valid] = -1.0
            def pred(frames, bs=4):
                out = omnicloudmask.predict_from_batch(
                    np.ascontiguousarray(frames[None]), batch_size=1, inference_device="cuda",
                    inference_dtype=torch.float32, no_data_value=-1.0, apply_no_data_mask=True,
                    destination_model_dir=str(model_dir), model_download_source="hugging_face")
                return np.asarray(out)[0, 0].astype(np.uint8)
            pred128 = pred(f128)
            pred128_unclip = pred(f128_unclipped)
            pred256 = pred(f256)
            pred512 = pred(f512)
            c256 = pred256[64:192, 64:192]
            c512 = pred512[192:320, 192:320]
            valid256 = np.all(f256 > -0.999, axis=0)
            valid512 = np.all(f512 > -0.999, axis=0)
            def cf(p, validmask):
                if validmask.sum() == 0: return None
                return float(np.isin(p[validmask], (1, 2, 3)).sum() / validmask.sum())
            valid128 = O128
            B4 = rho128[..., 2]; B3 = rho128[..., 1]; B8 = rho128[..., 6]
            all_b = np.stack([B4, B3, B8], 0)
            rows.append({
                "patch_id": pid, "season": season, "date": r["date"], "item_id": r["item_id"],
                "q_scl": r.get("q"), "bin": r.get("bin"),
                "scl_cloud_frac_full": old_ma[(pid, season)].get("scl_cloud_frac_full"),
                "scl_cloud_frac_dual": old_ma[(pid, season)].get("scl_cloud_frac_dual"),
                "ocm_123_frac_valid_old": old_ma[(pid, season)].get("ocm_123_frac_valid"),
                "ocm_123_frac_dual_old": old_ma[(pid, season)].get("ocm_123_frac_dual"),
                # input stats
                "B4_min": float(B4.min()), "B4_median": float(np.median(B4)), "B4_max": float(B4.max()),
                "B3_min": float(B3.min()), "B3_median": float(np.median(B3)), "B3_max": float(B3.max()),
                "B8_min": float(B8.min()), "B8_median": float(np.median(B8)), "B8_max": float(B8.max()),
                "frac_eq_0_all3_mean": float((all_b.mean(0) == 0).mean()),
                "frac_eq_1_saturated_any_channel": float((all_b >= 1.0).any(0).mean()),
                "frac_eq_1_saturated_all_channels": float((all_b >= 1.0).all(0).mean()),
                "mean_three_channel": float(all_b.mean()),
                "O_target_frac": float(O128.mean()),
                "D_s_frac": float(D_s.mean()),
                "SCL_class_counts": json.dumps({str(k): int(v) for k, v in zip(*np.unique(SCL, return_counts=True))}),
                "OCM128_class_counts": json.dumps({str(k): int(v) for k, v in zip(*np.unique(OCM128, return_counts=True))}),
                "OCM128_cloud_frac_on_O": cf(OCM128, OCM_valid),
                "OCM128_only_123_count": int(np.isin(OCM128, (1,2,3)).sum()),
                # recompute direct 128 with model (using reloaded grid) compare old saved
                "OCM_recomputed_128_class_counts": json.dumps({str(k): int(v) for k, v in zip(*np.unique(pred128, return_counts=True))}),
                "OCM_recomputed_128_cloud_frac": cf(pred128, O128_valid),
                "OCM_128_vs_old_changed_pixels": int((pred128 != OCM128).sum()),
                "OCM_128_unclipped_cloud_frac": cf(pred128_unclip, O128_valid),
                "OCM_128_unclipped_changed_vs_clipped": int((pred128_unclip != pred128).sum()),
                "OCM_256_center128_cloud_frac": cf(c256, O128_valid),
                "OCM_256_vs_128_changed_pixels": int((c256 != pred128).sum()),
                "OCM_512_center128_cloud_frac": cf(c512, O128_valid),
                "OCM_512_vs_128_changed_pixels": int((c512 != pred128).sum()),
                "OCM_256_full_cloud_frac": cf(pred256, valid256),
                "OCM_512_full_cloud_frac": cf(pred512, valid512),
            })
            print("audit", pid, season, "B4max", rows[-1]["B4_max"], "sat_all", rows[-1]["frac_eq_1_saturated_all_channels"],
                  "lat_cloud", rows[-1]["OCM128_cloud_frac_on_O"], "u", rows[-1]["OCM_128_unclipped_cloud_frac"],
                  "c256", rows[-1]["OCM_256_center128_cloud_frac"], "c512", rows[-1]["OCM_512_center128_cloud_frac"])
    finally:
        d.drain_proxy_events(proxy)
        proxy.close()
    d.write_csv(WORK / "ocm_divergence_audit.csv", rows)
    summary = {"n_extreme": len(rows), "n_scl_gt90_ocm_lt5": len(rows),
               "slots": [f"{r['patch_id']}:{r['season']}" for r in rows],
               "mean_saturation_all3": float(np.mean([r["frac_eq_1_saturated_all_channels"] for r in rows])) if rows else None,
               "n_context_changed_256": sum(1 for r in rows if r["OCM_256_vs_128_changed_pixels"] > 0),
               "n_context_changed_512": sum(1 for r in rows if r["OCM_512_vs_128_changed_pixels"] > 0),
               "n_unclipped_changed": sum(1 for r in rows if r["OCM_128_unclipped_changed_vs_clipped"] > 0),
               "n_old_vs_recomputed_128_changed": sum(1 for r in rows if r["OCM_128_vs_old_changed_pixels"] > 0)}
    common.atomic_write_json(WORK / "ocm_divergence_summary.json", summary)
    rec = common.emit_packet("a15_ocm_divergence_audit", [
        "work/ocm_divergence_audit.csv", "work/ocm_divergence_summary.json"], record_count=len(rows),
        completed_keys=[f"{r['patch_id']}:{r['season']}" for r in rows], next_cursor=len(rows),
        notes="OCM extreme divergence audit: value range/saturation/SCL classes + 128 vs 256/512 context + unclipped")
    print("PACKET_OCM_AUDIT", rec)
    print("A15_OCM_AUDIT_DONE", json.dumps(summary))


if __name__ == "__main__":
    main()
