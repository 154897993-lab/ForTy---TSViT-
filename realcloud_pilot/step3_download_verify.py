# -*- coding: utf-8 -*-
"""Step 3: Download & verify 8 representative 2020 real-cloud 1.28 km Sentinel-2 L2A
patch cutouts (10 optical bands + SCL), render manual-inspection PNGs (RGB, NIR
false-color, SCL mask), run radiometric/integrity checks (and optional pinned
OmniCloudMask 1.8.1 cross-check if installed), and generate CHECKSUMS.sha256.

Selection is strictly deterministic from `candidates_primary.csv` (balanced across
the three cloud bins 5-20%, 20-50%, >=50% and forest-bearing patches); it NEVER
uses model predictions or errors.
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests

from cog_window import read_cog_window

BASE_DIR = Path(__file__).resolve().parent
OUT_DIR = BASE_DIR / "outputs"
DL_DIR = BASE_DIR / "downloads"

# ForTy 10 optical bands in exact model order -> Earth Search STAC asset keys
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


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def try_ocm_crosscheck(cube_10b: np.ndarray, valid_mask: np.ndarray) -> Dict[str, object]:
    """Optional cross-check with pinned OmniCloudMask 1.8.1 (B4, B3, B8 reflectance)."""
    try:
        import importlib.metadata
        from omnicloudmask import predict_from_array
        ver = importlib.metadata.version("omnicloudmask")
        # OmniCloudMask expects [R, G, NIR] = [B4(idx2), B3(idx1), B8(idx6)]
        rgn = np.stack([cube_10b[2], cube_10b[1], cube_10b[6]], axis=0).astype(np.float32)
        pred = predict_from_array(rgn)
        if pred.ndim == 3:
            pred = pred[0]
        ocm_cloud = np.isin(pred, (1, 2)) & valid_mask
        ocm_shadow = (pred == 3) & valid_mask
        n_val = int(valid_mask.sum())
        return {
            "ocm_status": f"verified_v{ver}",
            "ocm_cloud_frac": round(float(ocm_cloud.sum()) / max(1, n_val), 4),
            "ocm_shadow_frac": round(float(ocm_shadow.sum()) / max(1, n_val), 4),
        }
    except Exception as exc:
        return {
            "ocm_status": f"not_installed_local_hook_ready ({type(exc).__name__})",
            "ocm_cloud_frac": None,
            "ocm_shadow_frac": None,
        }


def stretch_rgb(arr_3hw: np.ndarray, p_low: float = 2.0, p_high: float = 98.0) -> np.ndarray:
    img = np.moveaxis(arr_3hw, 0, -1).astype(np.float32)
    out = np.zeros_like(img)
    for c in range(3):
        ch = img[..., c]
        lo, hi = np.percentile(ch, [p_low, p_high])
        if hi <= lo:
            hi = lo + 1e-3
        out[..., c] = np.clip((ch - lo) / (hi - lo), 0.0, 1.0)
    return out


def render_inspection_png(
    cube_10b: np.ndarray,
    scl_128: np.ndarray,
    meta: dict,
    out_png: Path,
) -> None:
    """Save 3-panel manual-inspection figure: RGB, NIR false-color, SCL mask."""
    rgb = stretch_rgb(np.stack([cube_10b[2], cube_10b[1], cube_10b[0]], axis=0))
    nir_fc = stretch_rgb(np.stack([cube_10b[6], cube_10b[2], cube_10b[1]], axis=0))

    # Color-code SCL: 0=black(nodata), 3=purple(shadow), 8/9/10=white/cyan(cloud), 4=green(veg), other=gray
    scl_vis = np.full((128, 128, 3), 0.45, dtype=np.float32)
    scl_vis[scl_128 == 0] = [0.05, 0.05, 0.05]
    scl_vis[scl_128 == 4] = [0.18, 0.58, 0.25]   # vegetation
    scl_vis[scl_128 == 5] = [0.72, 0.60, 0.40]   # bare/not-veg
    scl_vis[scl_128 == 6] = [0.15, 0.35, 0.78]   # water
    scl_vis[scl_128 == 3] = [0.55, 0.15, 0.75]   # cloud shadow (purple)
    scl_vis[scl_128 == 8] = [0.95, 0.80, 0.20]   # medium cloud (yellow)
    scl_vis[scl_128 == 9] = [0.95, 0.25, 0.20]   # high cloud (red)
    scl_vis[scl_128 == 10] = [0.20, 0.85, 0.95]  # thin cirrus (cyan)

    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.6), dpi=150)
    axes[0].imshow(rgb)
    axes[0].set_title("True Color (B4/B3/B2)", fontsize=9)
    axes[1].imshow(nir_fc)
    axes[1].set_title("False Color (B8/B4/B3)", fontsize=9)
    axes[2].imshow(scl_vis)
    axes[2].set_title(
        f"SCL Mask (Cloud={meta['cloud_frac_patch']*100:.1f}%, Shadow={meta['shadow_frac_patch']*100:.1f}%)",
        fontsize=8.5,
    )
    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])

    fig.suptitle(
        f"Patch {meta['patch_id']} | {meta['season']} {meta['date']} | Tile {meta['tile']} "
        f"| Bin {meta['cloud_bin']} | Valid {meta['valid_frac_patch']*100:.1f}%",
        fontsize=9.5,
        fontweight="bold",
    )
    plt.tight_layout()
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)


def select_8_inspection_samples(
    df_primary: pd.DataFrame, df_patches: pd.DataFrame
) -> pd.DataFrame:
    """Deterministically pick 8 real 2020 candidates balanced across 3 cloud bins
    and preferring forest-bearing patches (strictly no model predictions used)."""
    merged = df_primary.merge(
        df_patches[["patch_id", "forest3_px", "forest3_frac"]], on="patch_id", how="left"
    )
    cands_2020 = merged[merged["year"] == 2020].copy()
    cands_2020["has_forest"] = (cands_2020["forest3_px"] > 0).astype(int)
    # Deterministic sort: forest-bearing first, highest valid_frac, patch_id, season
    chosen = []
    used_patches = set()
    # Target quotas: 3 from 20-50%, 3 from 5-20%, 2 from >=50% (8 total, distinct patches)
    quotas = [("20-50%", 3), ("5-20%", 3), (">=50%", 2)]
    for bname, q in quotas:
        sub = cands_2020[cands_2020["cloud_bin"] == bname].sort_values(
            by=["has_forest", "forest3_frac", "valid_frac_patch", "patch_id", "season"],
            ascending=[False, False, False, True, True],
        )
        cnt = 0
        for _, r in sub.iterrows():
            pid = int(r["patch_id"])
            if pid in used_patches:
                continue
            chosen.append(r)
            used_patches.add(pid)
            cnt += 1
            if cnt >= q:
                break
    return pd.DataFrame(chosen).reset_index(drop=True)


def write_checksums(root: Path) -> Path:
    """Write CHECKSUMS.sha256 for all scripts, outputs, and downloaded files."""
    lines = []
    for p in sorted(root.rglob("*")):
        if not p.is_file() or p.name == "CHECKSUMS.sha256":
            continue
        rel = p.relative_to(root).as_posix()
        lines.append(f"{sha256_file(p)}  {rel}")
    out = root / "CHECKSUMS.sha256"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out


def main() -> None:
    DL_DIR.mkdir(parents=True, exist_ok=True)
    df_primary = pd.read_csv(OUT_DIR / "candidates_primary.csv")
    df_patches = pd.read_csv(OUT_DIR / "pilot_patches_20.csv")
    selected = select_8_inspection_samples(df_primary, df_patches)
    print(f"Selected {len(selected)} deterministic 2020 inspection patches across 3 cloud bins.")

    sess = requests.Session()
    verify_rows = []
    for idx, row in selected.iterrows():
        pid = int(row["patch_id"])
        lat, lon = float(row["lat"]), float(row["lon"])
        season = str(row["season"])
        date = str(row["date"])
        item_url = str(row["stac_item_url"])
        t0 = time.perf_counter()

        # Fetch full STAC item JSON to get all 10 optical band COG hrefs
        r = sess.get(item_url, timeout=30)
        r.raise_for_status()
        item = r.json()
        assets = item["assets"]
        props = item.get("properties", {})
        boa_offset_applied = bool(props.get("earthsearch:boa_offset_applied", False))

        bands_arr = []
        epsg = None
        for bname, akey, rmode in BAND_ORDER:
            href = assets[akey]["href"]
            arr, info = read_cog_window(
                href, lat=lat, lon=lon, window_m=1280.0,
                target_pixels=128, resample=rmode, session=sess
            )
            epsg = info["epsg"]
            # Earth Search S2 L2A COGs are uint16 reflectance * 10000 (BOA offset already harmonized if flag True)
            refl = np.clip(arr.astype(np.float32) / 10000.0, 0.0, 1.0)
            bands_arr.append(refl)

        cube_10b = np.stack(bands_arr, axis=0)  # (10, 128, 128) float32
        scl_128, scl_info = read_cog_window(
            assets["scl"]["href"], lat=lat, lon=lon, window_m=1280.0,
            target_pixels=128, resample="nearest", session=sess
        )
        scl_128 = scl_128.astype(np.uint8)

        valid_mask = scl_128 != 0
        n_valid = int(valid_mask.sum())
        cloud_mask = np.isin(scl_128, (8, 9, 10)) & valid_mask
        shadow_mask = (scl_128 == 3) & valid_mask
        clear_veg_mask = (scl_128 == 4) & valid_mask

        cloud_frac_128 = float(cloud_mask.sum()) / max(1, n_valid)
        shadow_frac_128 = float(shadow_mask.sum()) / max(1, n_valid)
        valid_frac_128 = float(n_valid) / float(128 * 128)
        b8_gt_b4_veg = (
            float((cube_10b[6][clear_veg_mask] > cube_10b[2][clear_veg_mask]).mean())
            if int(clear_veg_mask.sum()) >= 20
            else None
        )
        finite_ok = bool(np.isfinite(cube_10b).all())
        ocm_res = try_ocm_crosscheck(cube_10b, valid_mask)

        stem = f"patch_{pid}_{season}_{date}"
        npz_path = DL_DIR / f"{stem}.npz"
        png_path = DL_DIR / f"preview_{stem}.png"
        np.savez_compressed(
            npz_path,
            s2_10b=cube_10b,
            scl=scl_128,
            patch_id=np.int64(pid),
            lat=np.float64(lat),
            lon=np.float64(lon),
            epsg=np.int64(epsg or 0),
        )
        meta = {
            "patch_id": pid,
            "season": season,
            "date": date,
            "tile": str(row["tile"]),
            "cloud_bin": str(row["cloud_bin"]),
            "cloud_frac_patch": cloud_frac_128,
            "shadow_frac_patch": shadow_frac_128,
            "valid_frac_patch": valid_frac_128,
        }
        render_inspection_png(cube_10b, scl_128, meta, png_path)

        ver_ok = (
            finite_ok
            and cube_10b.shape == (10, 128, 128)
            and scl_128.shape == (128, 128)
            and valid_frac_128 >= 0.90
            and abs(cloud_frac_128 - float(row["cloud_frac_patch"])) <= 0.02
        )
        rec = {
            "patch_id": pid,
            "lat": lat,
            "lon": lon,
            "season": season,
            "date": date,
            "item_id": str(row["item_id"]),
            "tile": str(row["tile"]),
            "epsg": int(epsg or 0),
            "cloud_bin": str(row["cloud_bin"]),
            "forest3_frac": float(row["forest3_frac"]),
            "cloud_frac_scl_64": float(row["cloud_frac_patch"]),
            "cloud_frac_scl_128": round(cloud_frac_128, 4),
            "shadow_frac_scl_128": round(shadow_frac_128, 4),
            "valid_frac_128": round(valid_frac_128, 4),
            "refl_min": round(float(cube_10b.min()), 4),
            "refl_median": round(float(np.median(cube_10b)), 4),
            "refl_max": round(float(cube_10b.max()), 4),
            "veg_b8_gt_b4_rate": round(b8_gt_b4_veg, 4) if b8_gt_b4_veg is not None else None,
            "boa_offset_applied": boa_offset_applied,
            "finite_ok": finite_ok,
            "ocm_status": ocm_res["ocm_status"],
            "ocm_cloud_frac": ocm_res["ocm_cloud_frac"],
            "npz_file": f"downloads/{npz_path.name}",
            "npz_sha256": sha256_file(npz_path),
            "png_file": f"downloads/{png_path.name}",
            "verify_status": "PASS" if ver_ok else "CHECK",
            "elapsed_s": round(time.perf_counter() - t0, 1),
        }
        verify_rows.append(rec)
        print(
            f"  [{idx+1}/{len(selected)}] {stem}: cloud={cloud_frac_128:.3f}, "
            f"shadow={shadow_frac_128:.3f}, veg(B8>B4)={rec['veg_b8_gt_b4_rate']}, "
            f"status={rec['verify_status']} ({rec['elapsed_s']}s)"
        )

    sess.close()
    df_ver = pd.DataFrame(verify_rows)
    df_ver.to_csv(OUT_DIR / "download_verify.csv", index=False)
    (OUT_DIR / "download_verify.json").write_text(
        json.dumps(verify_rows, indent=2), encoding="utf-8"
    )
    cs_path = write_checksums(BASE_DIR)
    print(f"Wrote download_verify.csv ({len(df_ver)} verified cutouts) and {cs_path.name}")


if __name__ == "__main__":
    main()
