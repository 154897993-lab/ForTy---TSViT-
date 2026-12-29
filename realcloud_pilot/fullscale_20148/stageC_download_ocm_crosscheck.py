# -*- coding: utf-8 -*-
"""Stage C: Parallel 10-band 1.28 km cutout downloader + pinned OmniCloudMask 1.8.1
dual-mask cross-check for full-scale ForTy test real-cloud evaluation.

Features:
  - Downloads 10 ForTy optical bands (B2..B8, B8A, B11, B12) + SCL over exact 1280m x 1280m
    UTM windows, resampled to (10, 128, 128) float32 reflectance in [0, 1] + (128, 128) uint8 SCL.
  - Verifies pinned `omnicloudmask==1.8.1` (input [B4, B3, B8] reflectance, classes 1+2 = cloud,
    class 3 = shadow) and records SCL vs OCM agreement (IoU, Precision, Recall) per patch.
  - Crash-resumable: skips already-downloaded valid `.npz` files; logs SHA-256 & audit stats.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter

PILOT_DIR = Path(__file__).resolve().parents[1]
if str(PILOT_DIR) not in sys.path:
    sys.path.insert(0, str(PILOT_DIR))
from cog_window import read_cog_window  # noqa: E402

BAND_ORDER = [
    ("B2", "blue", "bilinear"),
    ("B3", "green", "bilinear"),
    ("B4", "red", "bilinear"),
    ("B5", "rededge1", "bilinear"),
    ("B6", "rededge2", "bilinear"),
    ("B7", "rededge3", "bilinear"),
    ("B8", "nir", "bilinear"),
    ("B8A", "nir08", "bilinear"),
    ("B11", "swir16", "bilinear"),
    ("B12", "swir22", "bilinear"),
]

_TL = threading.local()


def get_session() -> requests.Session:
    s = getattr(_TL, "session", None)
    if s is None:
        s = requests.Session()
        ad = HTTPAdapter(pool_connections=16, pool_maxsize=16)
        s.mount("https://", ad)
        s.mount("http://", ad)
        _TL.session = s
    return s


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def load_pinned_ocm(expected_version: str = "1.8.1", allow_missing: bool = False):
    try:
        ver = importlib.metadata.version("omnicloudmask")
        if expected_version and ver != expected_version:
            raise RuntimeError(f"Expected omnicloudmask=={expected_version}, found {ver}")
        from omnicloudmask import predict_from_array
        return predict_from_array, ver
    except Exception as exc:
        if allow_missing:
            print(f"[WARN] OmniCloudMask unavailable ({exc}); running with OCM skipped.", flush=True)
            return None, None
        raise RuntimeError(
            f"Pinned omnicloudmask=={expected_version} required for full-scale Stage C "
            f"(pass --allow-no-ocm only for local dry-runs): {exc}"
        )


def download_one(row: dict, out_dir: Path) -> dict:
    pid = int(row["patch_id"])
    season = str(row["season"])
    date = str(row["date"])
    lat, lon = float(row["lat"]), float(row["lon"])
    npz_path = out_dir / f"patch_{pid}_{season}_{date}.npz"

    if npz_path.is_file() and npz_path.stat().st_size > 10000:
        data = np.load(npz_path)
        cube = data["s2_10b"]
        scl = data["scl"]
        epsg = int(data["epsg"])
    else:
        sess = get_session()
        r = None
        last_err = None
        for att in range(4):
            try:
                r = sess.get(str(row["stac_item_url"]), timeout=(10, 25))
                if r.status_code == 200:
                    break
                if r.status_code in (429, 500, 502, 503, 504):
                    time.sleep(1.0 * (2 ** att))
                    continue
                r.raise_for_status()
            except Exception as exc:
                last_err = exc
                time.sleep(1.0 * (2 ** att))
        if r is None or r.status_code != 200:
            raise RuntimeError(f"STAC item fetch failed: {last_err}")
        assets = r.json()["assets"]
        bands = []
        epsg = 0
        for _bn, akey, rmode in BAND_ORDER:
            arr, info = read_cog_window(
                assets[akey]["href"], lat=lat, lon=lon, window_m=1280.0,
                target_pixels=128, resample=rmode, session=sess,
            )
            epsg = int(info["epsg"])
            bands.append(np.clip(arr.astype(np.float32) / 10000.0, 0.0, 1.0))
        cube = np.stack(bands, axis=0)
        scl_arr, _ = read_cog_window(
            assets["scl"]["href"], lat=lat, lon=lon, window_m=1280.0,
            target_pixels=128, resample="nearest", session=sess,
        )
        scl = scl_arr.astype(np.uint8)
        np.savez_compressed(
            npz_path, s2_10b=cube, scl=scl,
            patch_id=np.int64(pid), lat=np.float64(lat), lon=np.float64(lon), epsg=np.int64(epsg),
        )

    valid = scl != 0
    n_val = int(valid.sum())
    scl_cloud = np.isin(scl, (8, 9, 10)) & valid
    scl_shadow = (scl == 3) & valid
    veg = (scl == 4) & valid
    b8_gt_b4 = float((cube[6][veg] > cube[2][veg]).mean()) if int(veg.sum()) >= 20 else None
    return {
        "patch_id": pid,
        "season": season,
        "date": date,
        "year": int(row["year"]),
        "year_gap": int(row["year_gap"]),
        "cloud_bin": str(row["cloud_bin"]),
        "epsg": epsg,
        "valid_frac_128": round(n_val / float(128 * 128), 4),
        "scl_cloud_frac": round(float(scl_cloud.sum()) / max(1, n_val), 4),
        "scl_shadow_frac": round(float(scl_shadow.sum()) / max(1, n_val), 4),
        "veg_b8_gt_b4": round(b8_gt_b4, 4) if b8_gt_b4 is not None else None,
        "finite_ok": bool(np.isfinite(cube).all()),
        "npz_path": str(npz_path),
        "npz_sha256": sha256_file(npz_path),
    }


def run_ocm_on_downloaded(records: list[dict], predict_fn, ocm_ver: str) -> list[dict]:
    """Run pinned OmniCloudMask 1.8.1 sequentially (GPU-batched internally by OCM) and compute SCL agreement."""
    for rec in records:
        if predict_fn is None:
            rec.update({
                "ocm_version": "SKIPPED",
                "ocm_cloud_frac": None,
                "ocm_shadow_frac": None,
                "scl_ocm_cloud_iou": None,
            })
            continue
        data = np.load(rec["npz_path"])
        cube = data["s2_10b"]
        scl = data["scl"]
        valid = scl != 0
        n_val = max(1, int(valid.sum()))
        # OCM expects [Red=B4(2), Green=B3(1), NIR=B8(6)] in [0, 1] reflectance
        rgn = np.stack([cube[2], cube[1], cube[6]], axis=0).astype(np.float32)
        pred = predict_fn(rgn)
        if pred.ndim == 3:
            pred = pred[0]
        ocm_c = np.isin(pred, (1, 2)) & valid
        ocm_s = (pred == 3) & valid
        scl_c = np.isin(scl, (8, 9, 10)) & valid
        inter = int((ocm_c & scl_c).sum())
        union = int((ocm_c | scl_c).sum())
        # Save ocm mask back alongside s2_10b & scl for Stage D dual-mask scoring
        np.savez_compressed(
            rec["npz_path"], s2_10b=cube, scl=scl, ocm_mask=pred.astype(np.uint8),
            patch_id=data["patch_id"], lat=data["lat"], lon=data["lon"], epsg=data["epsg"],
        )
        rec.update({
            "ocm_version": ocm_ver,
            "ocm_cloud_frac": round(float(ocm_c.sum()) / n_val, 4),
            "ocm_shadow_frac": round(float(ocm_s.sum()) / n_val, 4),
            "scl_ocm_cloud_iou": round(inter / union, 4) if union > 0 else 1.0,
            "npz_sha256": sha256_file(Path(rec["npz_path"])),
        })
    return records


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest-csv", type=Path, required=True, help="Stage B candidate CSV")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--limit", type=int, default=0, help="0=all rows; >0 for smoke test")
    p.add_argument("--require-ocm-version", default="1.8.1")
    p.add_argument("--allow-no-ocm", action="store_true")
    args = p.parse_args()

    npz_dir = args.out_dir / "cutouts_npz"
    npz_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(args.manifest_csv)
    if args.limit > 0:
        df = df.head(args.limit)

    predict_fn, ocm_ver = load_pinned_ocm(args.require_ocm_version, allow_missing=args.allow_no_ocm)
    t0 = time.perf_counter()
    records = []
    failed = []
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(download_one, r.to_dict(), npz_dir): r for _, r in df.iterrows()}
        for i, fut in enumerate(as_completed(futs), 1):
            try:
                records.append(fut.result())
            except Exception as exc:
                r = futs[fut]
                failed.append({"patch_id": int(r["patch_id"]), "date": str(r["date"]), "error": str(exc)})
            if i % 20 == 0 or i == len(futs):
                print(f"  Stage C download: {i}/{len(futs)} ok={len(records)} fail={len(failed)} ({time.perf_counter()-t0:.1f}s)", flush=True)

    records = run_ocm_on_downloaded(records, predict_fn, ocm_ver or "SKIPPED")
    out_csv = args.out_dir / "ocm_crosscheck_summary.csv"
    pd.DataFrame(records).to_csv(out_csv, index=False)
    if failed:
        pd.DataFrame(failed).to_csv(args.out_dir / "stageC_failed.csv", index=False)
    audit = {
        "manifest": str(args.manifest_csv),
        "downloaded_ok": len(records),
        "failed": len(failed),
        "ocm_version": ocm_ver or "SKIPPED",
        "mean_scl_ocm_iou": (
            round(float(np.nanmean([r["scl_ocm_cloud_iou"] for r in records if r["scl_ocm_cloud_iou"] is not None])), 4)
            if predict_fn is not None and records else None
        ),
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    (args.out_dir / "stageC_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print("Stage C complete:", json.dumps(audit, indent=2), flush=True)


if __name__ == "__main__":
    main()
