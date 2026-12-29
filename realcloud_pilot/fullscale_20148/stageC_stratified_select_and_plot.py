# -*- coding: utf-8 -*-
"""Deterministic stratified sampler for Stage C (10-band cutouts + pinned OmniCloudMask 1.8.1
dual-mask cross-check) and 4-panel visual verification plotter (RGB | NIR | SCL | OCM 1.8.1).

Strictly deterministic across (cloud_bin, season, block_id_100km); NEVER uses model
predictions or errors.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SEASONS = ("DJF", "MAM", "JJA", "SON")
BINS = ("5-20%", "20-50%", ">=50%")


def select_stratified(
    primary_csv: Path,
    out_csv: Path,
    target_n: int = 300,
    seed: int = 20261230,
) -> pd.DataFrame:
    df = pd.read_csv(primary_csv)
    df = df[df["year_gap"] == 0].copy()
    if len(df) <= target_n:
        df.to_csv(out_csv, index=False)
        return df

    rng = np.random.default_rng(seed)
    per_cell = max(1, target_n // (len(BINS) * len(SEASONS)))
    chosen_idx = []
    used_idx = set()

    # Round 1: balanced across (cloud_bin, season), spreading across distinct 100 km blocks
    for b in BINS:
        for s in SEASONS:
            sub = df[(df["cloud_bin"] == b) & (df["season"] == s)].copy()
            if sub.empty:
                continue
            # Shuffle blocks deterministically, pick 1 per block first
            blocks = sorted(sub["block_id_100km"].unique().tolist())
            rng.shuffle(blocks)
            picked = []
            by_blk = {blk: rng.permutation(g.index.to_numpy()).tolist() for blk, g in sub.groupby("block_id_100km")}
            pos = 0
            while len(picked) < per_cell:
                added = False
                for blk in blocks:
                    lst = by_blk[blk]
                    if pos < len(lst) and lst[pos] not in used_idx:
                        picked.append(lst[pos])
                        used_idx.add(lst[pos])
                        added = True
                        if len(picked) >= per_cell:
                            break
                if not added:
                    break
                pos += 1
            chosen_idx.extend(picked)

    # Round 2: top up to target_n deterministically if any cell had fewer rows
    if len(chosen_idx) < target_n:
        rem = [i for i in df.index.tolist() if i not in used_idx]
        rng.shuffle(rem)
        need = target_n - len(chosen_idx)
        chosen_idx.extend(rem[:need])

    sel = df.loc[chosen_idx].sort_values(["patch_id", "season"]).reset_index(drop=True)
    sel.to_csv(out_csv, index=False)
    return sel


def _stretch_rgb(arr_3hw: np.ndarray, p_lo: float = 2.0, p_hi: float = 98.0) -> np.ndarray:
    img = np.moveaxis(arr_3hw, 0, -1).astype(np.float32)
    out = np.zeros_like(img)
    for c in range(3):
        ch = img[..., c]
        lo, hi = np.percentile(ch, [p_lo, p_hi])
        if hi <= lo:
            hi = lo + 1e-3
        out[..., c] = np.clip((ch - lo) / (hi - lo), 0.0, 1.0)
    return out


def _colorize_scl(scl: np.ndarray) -> np.ndarray:
    vis = np.full((scl.shape[0], scl.shape[1], 3), 0.45, dtype=np.float32)
    vis[scl == 0] = [0.05, 0.05, 0.05]
    vis[scl == 4] = [0.18, 0.58, 0.25]
    vis[scl == 5] = [0.72, 0.60, 0.40]
    vis[scl == 6] = [0.15, 0.35, 0.78]
    vis[scl == 3] = [0.55, 0.15, 0.75]
    vis[scl == 8] = [0.95, 0.80, 0.20]
    vis[scl == 9] = [0.95, 0.25, 0.20]
    vis[scl == 10] = [0.20, 0.85, 0.95]
    return vis


def _colorize_ocm(ocm: np.ndarray) -> np.ndarray:
    # OCM classes: 0=clear, 1=thick cloud, 2=thin cloud, 3=cloud shadow
    vis = np.full((ocm.shape[0], ocm.shape[1], 3), 0.18, dtype=np.float32)
    vis[ocm == 0] = [0.18, 0.58, 0.25]
    vis[ocm == 1] = [0.95, 0.25, 0.20]
    vis[ocm == 2] = [0.95, 0.80, 0.20]
    vis[ocm == 3] = [0.55, 0.15, 0.75]
    return vis


def render_ocm_comparisons(summary_csv: Path, out_dir: Path, max_plots: int = 12) -> list[str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(summary_csv)
    if df.empty:
        return []
    # Pick balanced across 3 bins (4 per bin)
    chosen = []
    per_bin = max(1, max_plots // len(BINS))
    for b in BINS:
        sub = df[df["cloud_bin"] == b].sort_values(["scl_ocm_cloud_iou", "patch_id"], ascending=[False, True])
        if len(sub) > 0:
            idxs = np.linspace(0, len(sub) - 1, min(per_bin, len(sub)), dtype=int)
            chosen.append(sub.iloc[sorted(set(idxs.tolist()))])
    sel = pd.concat(chosen, ignore_index=True) if chosen else df.head(max_plots)

    saved = []
    for _, r in sel.iterrows():
        npz_p = Path(str(r["npz_path"]))
        if not npz_p.is_file():
            continue
        data = np.load(npz_p)
        cube = data["s2_10b"]
        scl = data["scl"]
        ocm = data["ocm_mask"] if "ocm_mask" in data else np.zeros_like(scl)

        rgb = _stretch_rgb(np.stack([cube[2], cube[1], cube[0]], axis=0))
        nir = _stretch_rgb(np.stack([cube[6], cube[2], cube[1]], axis=0))
        scl_v = _colorize_scl(scl)
        ocm_v = _colorize_ocm(ocm)

        fig, axes = plt.subplots(1, 4, figsize=(13.5, 3.6), dpi=140)
        axes[0].imshow(rgb)
        axes[0].set_title("True Color (B4/B3/B2)", fontsize=9)
        axes[1].imshow(nir)
        axes[1].set_title("False Color (B8/B4/B3)", fontsize=9)
        axes[2].imshow(scl_v)
        axes[2].set_title(
            f"ESA SCL (Cloud={float(r['scl_cloud_frac'])*100:.1f}%, Shd={float(r['scl_shadow_frac'])*100:.1f}%)",
            fontsize=8.5,
        )
        axes[3].imshow(ocm_v)
        ocm_c = r["ocm_cloud_frac"]
        ocm_s = r["ocm_shadow_frac"]
        iou = r["scl_ocm_cloud_iou"]
        axes[3].set_title(
            f"OCM 1.8.1 (Cloud={float(ocm_c)*100:.1f}%, Shd={float(ocm_s)*100:.1f}%, IoU={float(iou):.2f})",
            fontsize=8.5,
        )
        for ax in axes:
            ax.set_xticks([])
            ax.set_yticks([])
        fig.suptitle(
            f"Patch {int(r['patch_id'])} | {r['season']} {r['date']} | Bin {r['cloud_bin']} | EPSG:{int(r['epsg'])}",
            fontsize=10,
            fontweight="bold",
        )
        plt.tight_layout()
        png_path = out_dir / f"ocm_cmp_patch_{int(r['patch_id'])}_{r['season']}_{r['date']}.png"
        fig.savefig(png_path, bbox_inches="tight")
        plt.close(fig)
        saved.append(str(png_path))
    return saved


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    p1 = sub.add_parser("select")
    p1.add_argument("--primary-csv", type=Path, required=True)
    p1.add_argument("--out-csv", type=Path, required=True)
    p1.add_argument("--target-n", type=int, default=300)
    p2 = sub.add_parser("plot")
    p2.add_argument("--summary-csv", type=Path, required=True)
    p2.add_argument("--out-dir", type=Path, required=True)
    p2.add_argument("--max-plots", type=int, default=12)
    args = p.parse_args()

    if args.cmd == "select":
        sel = select_stratified(args.primary_csv, args.out_csv, target_n=args.target_n)
        print(json.dumps({
            "selected_rows": int(len(sel)),
            "unique_patches": int(sel["patch_id"].nunique()),
            "unique_blocks": int(sel["block_id_100km"].nunique()),
            "by_bin": sel["cloud_bin"].value_counts().to_dict(),
            "by_season": sel["season"].value_counts().to_dict(),
        }, indent=2))
    elif args.cmd == "plot":
        saved = render_ocm_comparisons(args.summary_csv, args.out_dir, max_plots=args.max_plots)
        print(f"Saved {len(saved)} OCM comparison PNGs into {args.out_dir}")


if __name__ == "__main__":
    main()
