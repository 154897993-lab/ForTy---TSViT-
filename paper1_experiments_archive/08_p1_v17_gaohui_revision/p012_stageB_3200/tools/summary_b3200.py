#!/usr/bin/env python3
"""Stage B-3200 local summary builder.

Reads 50 locally verified batch tar.gz files and produces the required tables.
Runs on Windows with D:\\Anaconda\\envs\\chong-paper1\\python.exe.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import os
import tarfile
import time
from collections import defaultdict
from pathlib import Path
import warnings
warnings.filterwarnings("ignore", category=RuntimeWarning)

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
BATCH_DIR = ROOT / "batches"
MANIFEST = ROOT / "b3200_manifest.csv"
OUT_DEFAULT = ROOT / "summary"

DOMAINS_S = ["all_S_valid", "all_S_cloud", "all_S_clear_in_cloudy", "all_S_ocm_cloud"]
DOMAINS_PAIRED = ["common", "fixed_S_cloud", "cloud_intersection", "fixed_S_ocm", "ocm_intersection"]
ALL_DOMAINS = DOMAINS_S + DOMAINS_PAIRED
GEOM_DOMAINS = ["common", "fixed_S_cloud"]
ARMS = ["S0", "S", "C"]
METHODS = ["Clear-Only", "Oracle-Median", "DualSup", "CAC"]
CONTRASTS = [
    ("CAC-Clear-Only", 3, 0),
    ("DualSup-Clear-Only", 2, 0),
    ("CAC-DualSup", 3, 2),
    ("DualSup-Oracle-Median", 2, 1),
]
BINS = ["all", "5_20", "20_50", "50_100"]
BAND_COLS = ["B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B11", "B12"]
S0_BAND_NAMES = ["B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B11", "B12"]
NBOOT = 5000
RNG_SEED = 13
GEOM_TERMS = [
    ("G_A", "G", 0), ("G_A+R", "G", 1), ("G_DualSup", "G", 2), ("G_CAC", "G", 3),
    ("D_A+R-A", "D", 0), ("D_DualSup-A", "D", 1), ("D_CAC-A", "D", 2),
    ("D_CAC-DualSup", "D", 3), ("D_DualSup-A+R", "D", 4),
]


def js_float(x):
    return x


def none_if_nan(x):
    try:
        f = float(x)
        return f if np.isfinite(f) else ""
    except Exception:
        return ""


def ratio_pct(num, den, mult=100.0):
    num = np.asarray(num, dtype=np.float64)
    den = np.asarray(den, dtype=np.float64)
    return np.divide(mult * num, den, out=np.full(np.broadcast(num, den).shape, np.nan), where=den > 0)


def metrics_from_cm(cm):
    """cm shape (...,9,9) -> P,R,F1 arrays (...,8), macro3 (...,), macro8 (...,)."""
    diag = np.diagonal(cm, axis1=-2, axis2=-1)
    true = cm.sum(axis=-1)
    pred = cm.sum(axis=-2)
    tp = diag[..., 1:9]
    tr = true[..., 1:9]
    pr = pred[..., 1:9]
    P = ratio_pct(tp, pr, 100.0)
    R = ratio_pct(tp, tr, 100.0)
    F1 = ratio_pct(2.0 * tp, tr + pr, 100.0)
    macro3 = np.nanmean(F1[..., 0:3], axis=-1)
    macro8 = np.nanmean(F1[..., 0:8], axis=-1)
    return P, R, F1, macro3, macro8


def triplet_from_cm3(cm3):
    """cm3 shape (3,4,3,9,9) -> triplet (3,4,3,3classes,3stats)."""
    diag = np.diagonal(cm3, axis1=-2, axis2=-1)
    true = cm3.sum(axis=-1)
    pred = cm3.sum(axis=-2)
    tp = diag[..., 1:4]
    tr = true[..., 1:4]
    pr = pred[..., 1:4]
    return np.stack([tp, tr, pr], axis=-1)


def macro3_from_triplet_draws(t):
    """t shape (...,arms,methods,seeds,3classes,3stats) -> macro3 shape (...,arms,methods)."""
    tp = t[..., 0]
    tr = t[..., 1]
    pr = t[..., 2]
    den = tr + pr
    f1 = np.divide(200.0 * tp, den, out=np.full(den.shape, np.nan), where=den > 0)
    m_class = np.nanmean(f1, axis=-1)  # classes
    m_seed = np.nanmean(m_class, axis=-1)  # seeds
    return m_seed


def contrast_values(macro):
    """macro shape (...,arms,4) -> dict contrast -> array (...)."""
    out = {}
    for name, b, a in CONTRASTS:
        out[name] = macro[..., b] - macro[..., a]
    return out


def load_manifest():
    rows = list(csv.DictReader(open(MANIFEST, encoding="utf-8")))
    assert len(rows) == 3200, len(rows)
    pids = [r["patch_id"] for r in rows]
    assert len(set(pids)) == 3200
    pid2idx = {p: i for i, p in enumerate(pids)}
    blocks = sorted({r["block_1deg"] for r in rows})
    block2idx = {b: i for i, b in enumerate(blocks)}
    strata = sorted({r["stratum"] for r in rows})
    stratum2idx = {s: i for i, s in enumerate(strata)}
    npatches = len(rows)
    weights = np.array([float(r["design_weight"]) for r in rows], dtype=np.float64)
    stratum_idx = np.array([stratum2idx[r["stratum"]] for r in rows], dtype=np.int32)
    block_idx = np.array([block2idx[r["block_1deg"]] for r in rows], dtype=np.int32)
    is_dev = np.array([int(r["is_00109"]) == 1 or int(r["is_iv100"]) == 1 for r in rows], dtype=bool)
    N_h = {}
    n_h = {}
    for r in rows:
        s = r["stratum"]
        N_h[s] = int(r["N_h"])
        n_h[s] = int(r["n_h"])
    return dict(rows=rows, pids=pids, pid2idx=pid2idx, blocks=blocks, block2idx=block2idx,
                strata=strata, stratum2idx=stratum2idx, weights=weights, stratum_idx=stratum_idx,
                block_idx=block_idx, is_dev=is_dev, N_h=N_h, n_h=n_h, npatches=npatches, nblocks=len(blocks))


def load_crossyear(rows):
    out = []
    for r in rows:
        pid = r["patch_id"]
        slot = r["slot"]
        season = r["season"]
        year = r["year"]
        fallback = r["fallback"]
        arm = r["arm"]
        npx = int(r["n_clear_pixels"]) if r["n_clear_pixels"] not in ("", None) else 0
        rec = dict(slot=slot, patch_id=pid, season=season, year=year, fallback=fallback,
                   arm=arm, n_clear_pixels=npx)
        for b in BAND_COLS:
            for key in (f"mae_{b}", f"bias_{b}"):
                v = r.get(key, "")
                rec[key] = float(v) if v not in ("", None) else None
        out.append(rec)
    return out


def verify_batch_files(max_batches, allow_partial):
    files = sorted(BATCH_DIR.glob("batch_*.tar.gz"))
    if max_batches:
        files = files[:max_batches]
    if not allow_partial:
        assert len(files) == 50, f"expected 50 batches, found {len(files)}"
    verified = []
    for p in files:
        sp = p.with_name(p.name[:-7] + ".sha256")
        assert sp.exists(), f"missing sha {sp}"
        expected = sp.read_text(encoding="utf8").strip().split()[0]
        h = hashlib.sha256(p.read_bytes()).hexdigest()
        assert h == expected, f"sha mismatch {p.name}"
        verified.append((p, h))
    return verified


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(OUT_DEFAULT))
    ap.add_argument("--max-batches", type=int, default=0)
    ap.add_argument("--allow-partial", action="store_true")
    args = ap.parse_args()
    t_start = time.monotonic()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    man = load_manifest()
    blocks = man["blocks"]
    nblocks = len(blocks)
    npatches = man["npatches"]
    weights = man["weights"]
    stratum_idx = man["stratum_idx"]
    block_idx_manifest = man["block_idx"]
    is_dev = man["is_dev"]
    verified = verify_batch_files(args.max_batches, args.allow_partial)

    # Accumulators
    global_cm = {}  # (subset, dom, bin) -> dict unw, w, slots, sites(set), supp_unw, supp_w
    patch_triplets = {}  # (dom, bin) primary2020 -> int32 (npatches,3,4,3,3,3)
    block_feats = {}  # (subset,dom,bin) -> int32 (nblocks,3,4,3,3,3)
    block_present = {}  # (subset,dom,bin) -> bool (nblocks,)
    block_feats_excl = {}  # (subset,dom,bin) -> int32 for geometry domains
    block_present_excl = {}
    geom_counts = defaultdict(lambda: [0, 0, 0.0])  # (sample,dom) -> slots, supp_unw, supp_w
    cov = defaultdict(lambda: [0, 0.0])  # (section,key,subkey) -> [unweighted_count, weighted_count]
    bin_cross = defaultdict(lambda: [0, 0.0])
    slot_2x2_ge5 = defaultdict(lambda: [0, 0.0])
    slot_2x2_ocmpos = defaultdict(lambda: [0, 0.0])
    cross_agg = defaultdict(lambda: dict(n_slots=0, n_px=0.0, w_px=0.0,
                                          sum_n_mae=defaultdict(float), sum_n_bias=defaultdict(float),
                                          sum_wn_mae=defaultdict(float), sum_wn_bias=defaultdict(float)))
    batch_meta = []
    slot_rows_total = 0
    seen_slots = set()
    missing_domains = defaultdict(int)

    def add_cov(section, key, subkey, unw=1, w=0.0):
        a = cov[(section, key, subkey)]
        a[0] += unw
        a[1] += w

    for bi, (tp, sha_expected) in enumerate(verified):
        with tarfile.open(tp, "r:gz") as tf:
            stats = json.loads(tf.extractfile("batch_stats.json").read())
            rows = list(csv.DictReader(io.StringIO(tf.extractfile("slot_records.csv").read().decode("utf8"))))
            npz_bytes = tf.extractfile("confusions.npz").read()
            cross_raw = list(csv.DictReader(io.StringIO(tf.extractfile("crossyear_sanity.csv").read().decode("utf8"))))
        npz = np.load(io.BytesIO(npz_bytes))
        npz_keys = set(npz.files)
        batch_meta.append(dict(stem=tp.name, sha256=sha_expected, stats=stats))
        # group rows by patch to aggregate patch-level triplet later; actually per-row accumulation is fine
        for row in rows:
            slot_rows_total += 1
            slot = row["slot"]
            assert slot not in seen_slots, f"duplicate slot {slot}"
            seen_slots.add(slot)
            pid = row["patch_id"]
            pidx = man["pid2idx"][pid]
            w = float(man["weights"][pidx])
            status = row["status"]
            calib = row["calibration_status"]
            yr = row["year"]
            add_cov("coverage", "total_slots", "all", 1, w)
            add_cov("coverage", "status", status, 1, w)
            add_cov("coverage", "calibration_status", calib, 1, w)
            add_cov("coverage", "year", yr if yr else "none", 1, w)
            add_cov("coverage", "stratum_total", row["stratum"], 1, w)
            if status == "selected":
                add_cov("coverage", "stratum_selected", row["stratum"], 1, w)
            if status != "selected":
                add_cov("coverage", "stratum_not_selected", row["stratum"], 1, w)
            if yr in ("2019", "2021"):
                add_cov("coverage", "fallback_year", yr, 1, w)
            bin_slot = row["scl_bin"]
            ocm_bin = row["ocm_bin"]
            if status == "selected":
                bin_cross[(bin_slot, ocm_bin)][0] += 1
                bin_cross[(bin_slot, ocm_bin)][1] += w
                add_cov("coverage", "arm_slots", "S_arm_slot", 1, w)
                qs = float(row["q_scl"]) if row["q_scl"] not in ("", None) else 0.0
                of = float(row["ocm_cloud_frac"]) if row["ocm_cloud_frac"] not in ("", None) else 0.0
                oc = int(row["ocm_cloud_count"]) if row["ocm_cloud_count"] not in ("", None) else 0
                scl_cl = qs >= 0.05
                ocm5 = of >= 0.05
                slot_2x2_ge5[(int(scl_cl), int(ocm5))][0] += 1
                slot_2x2_ge5[(int(scl_cl), int(ocm5))][1] += w
                slot_2x2_ocmpos[(int(scl_cl), int(oc > 0))][0] += 1
                slot_2x2_ocmpos[(int(scl_cl), int(oc > 0))][1] += w
            if status != "selected":
                continue
            subset = "2020" if yr == "2020" else "fallback"
            bins_here = ["all"] + ([bin_slot] if bin_slot in ("5_20", "20_50", "50_100") else [])
            had_common = False
            for dom in ALL_DOMAINS:
                key = f"{slot}::{dom}"
                if key not in npz_keys:
                    missing_domains[(dom, calib)] += 1
                    continue
                if dom == "common":
                    had_common = True
                cm = np.asarray(npz[key], dtype=np.int64)
                cm3 = np.zeros((3, 4, 3, 9, 9), dtype=np.int64)
                n_arms = cm.shape[0]
                cm3[:n_arms] = cm
                supp = int(cm[0, 0, 0].sum())
                # verify all arms/methods/seeds share support
                tri = triplet_from_cm3(cm3).astype(np.int32)
                for bk in bins_here:
                    gkey = (subset, dom, bk)
                    g = global_cm.get(gkey)
                    if g is None:
                        g = dict(unw=np.zeros((3, 4, 3, 9, 9), dtype=np.int64),
                                 w=np.zeros((3, 4, 3, 9, 9), dtype=np.float64),
                                 slots=0, sites=set(), supp_unw=0, supp_w=0.0)
                        global_cm[gkey] = g
                    g["unw"] += cm3
                    g["w"] += cm3.astype(np.float64) * w
                    g["slots"] += 1
                    g["sites"].add(pid)
                    g["supp_unw"] += supp
                    g["supp_w"] += supp * w
                    bkey = (subset, dom, bk)
                    if bkey not in block_feats:
                        block_feats[bkey] = np.zeros((nblocks, 3, 4, 3, 3, 3), dtype=np.int32)
                        block_present[bkey] = np.zeros((nblocks,), dtype=bool)
                    bidx = int(man["block_idx"][pidx])
                    block_feats[bkey][bidx] += tri
                    block_present[bkey][bidx] = True
                    if subset == "2020":
                        pkey = (dom, bk)
                        if pkey not in patch_triplets:
                            patch_triplets[pkey] = np.zeros((npatches, 3, 4, 3, 3, 3), dtype=np.int32)
                        patch_triplets[pkey][pidx] += tri
                    if dom in GEOM_DOMAINS and bk == "all":
                        gk = ("all_3200", dom)
                        geom_counts[gk][0] += 1
                        geom_counts[gk][1] += supp
                        geom_counts[gk][2] += supp * w
                        if not bool(is_dev[pidx]):
                            gk2 = ("exclude_dev", dom)
                            geom_counts[gk2][0] += 1
                            geom_counts[gk2][1] += supp
                            geom_counts[gk2][2] += supp * w
                            ekey = (subset, dom, bk)
                            if ekey not in block_feats_excl:
                                block_feats_excl[ekey] = np.zeros((nblocks, 3, 4, 3, 3, 3), dtype=np.int32)
                                block_present_excl[ekey] = np.zeros((nblocks,), dtype=bool)
                            block_feats_excl[ekey][bidx] += tri
                            block_present_excl[ekey][bidx] = True
            if had_common:
                add_cov("coverage", "arm_slots", "C_arm_slot", 1, w)
        # crossyear aggregation
        for cr in cross_raw:
            year = cr["year"]
            arm = cr["arm"]
            npx = int(cr["n_clear_pixels"]) if cr["n_clear_pixels"] not in ("", None) else 0
            if npx <= 0:
                continue
            pidx = man["pid2idx"][cr["patch_id"]]
            w = float(man["weights"][pidx])
            for bcol in BAND_COLS:
                key = (year, arm, bcol)
                a = cross_agg[key]
                a["n_slots"] += 1
                a["n_px"] += npx
                a["w_px"] += npx * w
                a["sum_n_mae"][bcol] += npx * float(cr[f"mae_{bcol}"])
                a["sum_n_bias"][bcol] += npx * float(cr[f"bias_{bcol}"])
                a["sum_wn_mae"][bcol] += npx * w * float(cr[f"mae_{bcol}"])
                a["sum_wn_bias"][bcol] += npx * w * float(cr[f"bias_{bcol}"])
    print(f"loaded {len(verified)} batches, {slot_rows_total} slots, {len(global_cm)} global groups, "
          f"{time.monotonic()-t_start:.1f}s", flush=True)
    if not args.allow_partial:
        assert slot_rows_total == 12800, slot_rows_total
        assert len(seen_slots) == 12800
    # ---- helper to get combined/global groups ----
    def get_group(subset, dom, bk):
        if subset == "combined":
            out_g = None
            for ss in ("2020", "fallback"):
                g = global_cm.get((ss, dom, bk))
                if g is None:
                    continue
                if out_g is None:
                    out_g = dict(unw=g["unw"].copy(), w=g["w"].copy(), slots=g["slots"],
                                 sites=set(g["sites"]), supp_unw=g["supp_unw"], supp_w=g["supp_w"])
                else:
                    out_g["unw"] += g["unw"]
                    out_g["w"] += g["w"]
                    out_g["slots"] += g["slots"]
                    out_g["sites"] |= g["sites"]
                    out_g["supp_unw"] += g["supp_unw"]
                    out_g["supp_w"] += g["supp_w"]
            return out_g, None
        return global_cm.get((subset, dom, bk)), block_present.get((subset, dom, bk))

    # ---- block bootstrap machinery ----
    def block_boot_macro3(bkey):
        arr = block_feats.get(bkey)
        pres = block_present.get(bkey)
        if arr is None or pres is None:
            return None, None, 0
        idx = np.where(pres)[0]
        if len(idx) == 0:
            return None, None, 0
        n = len(idx)
        rng = np.random.default_rng(RNG_SEED)
        W = rng.multinomial(n, np.full(n, 1.0 / n), size=NBOOT).astype(np.float64)
        feats = arr[idx].reshape(n, -1).astype(np.float64)
        boots = (W @ feats).reshape(NBOOT, 3, 4, 3, 3, 3)
        macro_draws = macro3_from_triplet_draws(boots)
        point_tri = arr[idx].sum(axis=0).astype(np.float64)
        point_macro = macro3_from_triplet_draws(point_tri)
        return macro_draws, point_macro, n

    def geom_boot_macro3(domain, sample):
        src = block_feats if sample == "all_3200" else block_feats_excl
        pres_src = block_present if sample == "all_3200" else block_present_excl
        arr = None
        pres = np.zeros((nblocks,), dtype=bool)
        for ss in ("2020", "fallback"):
            a = src.get((ss, domain, "all"))
            if a is None:
                continue
            p = pres_src.get((ss, domain, "all"))
            if arr is None:
                arr = a.copy()
            else:
                arr += a
            if p is not None:
                pres |= p
        if arr is None:
            return None, None, 0
        idx = np.where(pres)[0]
        n = len(idx)
        if n == 0:
            return None, None, 0
        rng = np.random.default_rng(RNG_SEED)
        W = rng.multinomial(n, np.full(n, 1.0 / n), size=NBOOT).astype(np.float64)
        feats = arr[idx].reshape(n, -1).astype(np.float64)
        boots = (W @ feats).reshape(NBOOT, 3, 4, 3, 3, 3)
        macro_draws = macro3_from_triplet_draws(boots)
        point_macro = macro3_from_triplet_draws(arr[idx].sum(axis=0).astype(np.float64))
        return macro_draws, point_macro, n

    # ---- design CI via Taylor linearization ----
    strata_idx = man["stratum_idx"]
    strata = man["strata"]
    N_h_arr = np.array([man["N_h"][s] for s in strata], dtype=np.float64)
    n_h_arr = np.array([man["n_h"][s] for s in strata], dtype=np.float64)

    def design_lin_for_method(feat, mi):
        # feat shape (npatches,3,4,3,3,3): axes arm,method,seed,class(3),stat(tp,true,pred)
        tp = feat[:, :, mi, :, :, 0].astype(np.float64)  # (npatches,arms,seeds,classes)
        tr = feat[:, :, mi, :, :, 1].astype(np.float64)
        pr = feat[:, :, mi, :, :, 2].astype(np.float64)
        b = tr + pr
        w4 = weights[:, None, None, None]
        A = (tp * w4).sum(axis=0)  # arms,seeds,classes
        B = (b * w4).sum(axis=0)
        f = np.divide(A, B, out=np.zeros_like(A), where=B > 0)
        coef = np.divide(200.0, B, out=np.zeros_like(B), where=B > 0)
        # per-seed valid class count and valid seed count (valid defined B>0)
        valid = B > 0  # arms,seeds,classes
        q_s = valid.sum(axis=-1)  # arms,seeds
        # weight per seed = (1/q_sd)*(1/q_s); q_sd = number of seeds with q_s>0
        q_sd = (q_s > 0).sum(axis=-1)  # arms
        # construct coefficient factor per arm,seed,class
        factor = np.zeros_like(B)
        for ai in range(3):
            if q_sd[ai] == 0:
                continue
            for si in range(3):
                if q_s[ai, si] == 0:
                    continue
                factor[ai, si, :] = 1.0 / (q_sd[ai] * q_s[ai, si])
        C = coef * factor  # arms,seeds,classes (includes 200/B * weight)
        # linearized per patch/arm: sum_{s,k} C*(tp - f*b)
        term = tp - f[None, :, :, :] * b  # npatches,arms,seeds,classes
        u = (term * C[None, :, :, :]).sum(axis=(2, 3))  # npatches,arms
        return u * weights[:, None]

    def design_ci_from_u(u_delta, arm_idx):
        var = 0.0
        for hi, s in enumerate(strata):
            mask = strata_idx == hi
            u_h = u_delta[mask, arm_idx]
            n = float(n_h_arr[hi])
            N = float(N_h_arr[hi])
            if n <= 1 or n >= N:
                continue
            var += n * (1.0 - n / N) * np.var(u_h, ddof=1)
        se = math.sqrt(max(var, 0.0))
        return se, 1.96 * se

    # ---- metric and contrast rows ----
    METRIC_FIELDS = [
        "table", "row_type", "subset", "domain", "cloud_bin", "arm", "method_or_contrast",
        "weighting", "n_sites", "n_slots", "support_unweighted", "support_design_weighted",
        "macro3_f1_mean_pct", "macro3_f1_sd_pct", "macro8_f1_mean_pct", "macro8_f1_sd_pct",
        "macro3_f1_seed13_pct", "macro3_f1_seed14_pct", "macro3_f1_seed15_pct",
        "point_diff_pp", "block_bootstrap95_low_pp", "block_bootstrap95_high_pp",
        "design_95_low_pp", "design_95_high_pp", "ci_method_note", "contrast_desc",
    ]
    for ci in range(1, 9):
        for stat in ("P", "R", "F1"):
            METRIC_FIELDS += [f"class{ci}_{stat}_mean_pct", f"class{ci}_{stat}_sd_pct"]

    rows_by_table = defaultdict(list)

    def metric_row(table, subset, dom, bk, arm_idx, mi, weighting, arr, g, field_prefix):
        P, R, F1, macro3, macro8 = metrics_from_cm(arr)
        macro3_am = macro3[arm_idx, mi, :]  # seeds 3
        macro8_am = macro8[arm_idx, mi, :]
        row = {k: "" for k in METRIC_FIELDS}
        row.update({"table": table, "row_type": "metric", "subset": subset, "domain": dom,
                    "cloud_bin": bk, "arm": ARMS[arm_idx], "method_or_contrast": METHODS[mi],
                    "weighting": weighting, "n_sites": len(g["sites"]), "n_slots": g["slots"],
                    "support_unweighted": g["supp_unw"], "support_design_weighted": g["supp_w"]})
        row["macro3_f1_mean_pct"] = none_if_nan(np.nanmean(macro3_am))
        row["macro3_f1_sd_pct"] = none_if_nan(np.nanstd(macro3_am, ddof=1))
        row["macro8_f1_mean_pct"] = none_if_nan(np.nanmean(macro8_am))
        row["macro8_f1_sd_pct"] = none_if_nan(np.nanstd(macro8_am, ddof=1))
        for si, seed in enumerate((13, 14, 15)):
            row[f"macro3_f1_seed{seed}_pct"] = none_if_nan(macro3_am[si])
        for ci in range(1, 9):
            for stat_name, arrv in (("P", P), ("R", R), ("F1", F1)):
                vals = arrv[arm_idx, mi, :, ci - 1]
                row[f"class{ci}_{stat_name}_mean_pct"] = none_if_nan(np.nanmean(vals))
                row[f"class{ci}_{stat_name}_sd_pct"] = none_if_nan(np.nanstd(vals, ddof=1))
        rows_by_table[table].append(row)

    def contrast_row(table, subset, dom, bk, arm_idx, contrast_name, b, a, weighting,
                     point_diff, block_ci=None, design_ci=None):
        row = {k: "" for k in METRIC_FIELDS}
        row.update({"table": table, "row_type": "contrast", "subset": subset, "domain": dom,
                    "cloud_bin": bk, "arm": ARMS[arm_idx],
                    "method_or_contrast": contrast_name, "weighting": weighting,
                    "point_diff_pp": none_if_nan(point_diff),
                    "contrast_desc": f"{METHODS[b]} minus {METHODS[a]}"})
        if block_ci is not None:
            row["block_bootstrap95_low_pp"] = none_if_nan(block_ci[0])
            row["block_bootstrap95_high_pp"] = none_if_nan(block_ci[1])
        if design_ci is not None:
            row["design_95_low_pp"] = none_if_nan(design_ci[0])
            row["design_95_high_pp"] = none_if_nan(design_ci[1])
        rows_by_table[table].append(row)

    subsets_out = [("2020", "table_primary_2020_only.csv"),
                   ("fallback", "table_fallback_2019_2021.csv"),
                   ("combined", "table_combined_all_years.csv")]

    # Precompute primary block bootstrap per group (unweighted) and design linearizations
    primary_cache = {}
    for bk in BINS:
        for dom in ALL_DOMAINS:
            g, _ = get_group("2020", dom, bk)
            if g is None:
                continue
            # block bootstrap
            macro_draws, point_macro, nboot = block_boot_macro3(("2020", dom, bk))
            # design linearized values for each method (if patch_triplets available)
            u_methods = {}
            if (dom, bk) in patch_triplets:
                feat = patch_triplets[(dom, bk)]
                for mi in range(4):
                    u_methods[mi] = design_lin_for_method(feat, mi)
            primary_cache[(dom, bk)] = dict(macro_draws=macro_draws, point_macro=point_macro,
                                            nboot=nboot, u_methods=u_methods)

    for subset, table in subsets_out:
        for dom in ALL_DOMAINS:
            arms_allowed = [0, 1] if dom in DOMAINS_S else [0, 1, 2]
            for bk in BINS:
                g, _ = get_group(subset, dom, bk)
                if g is None:
                    continue
                # metric rows both weightings
                for weighting, arr in (("unweighted", g["unw"]), ("design_weighted", g["w"])):
                    P, R, F1, macro3, macro8 = metrics_from_cm(arr)
                    # verify arms zero for all_S domain C
                    for arm_idx in arms_allowed:
                        for mi in range(4):
                            metric_row(table, subset, dom, bk, arm_idx, mi, weighting, arr, g, "")
                    # contrast rows
                    macro_mean = np.nanmean(macro3, axis=-1)  # arms,4
                    for arm_idx in arms_allowed:
                        for cname, b, a in CONTRASTS:
                            pdiff = macro_mean[arm_idx, b] - macro_mean[arm_idx, a]
                            if subset == "2020":
                                if weighting == "unweighted":
                                    cache = primary_cache.get((dom, bk), {})
                                    draws = cache.get("macro_draws")
                                    ci = None
                                    if draws is not None:
                                        cd = draws[:, arm_idx, b] - draws[:, arm_idx, a]
                                        cd = cd[np.isfinite(cd)]
                                        if len(cd) > 0:
                                            ci = (float(np.percentile(cd, 2.5)), float(np.percentile(cd, 97.5)))
                                    contrast_row(table, subset, dom, bk, arm_idx, cname, b, a,
                                                 weighting, pdiff, block_ci=ci, design_ci=None)
                                else:
                                    cache = primary_cache.get((dom, bk), {})
                                    um = cache.get("u_methods", {})
                                    dci = None
                                    if b in um and a in um:
                                        u_delta = um[b] - um[a]
                                        se, rad = design_ci_from_u(u_delta, arm_idx)
                                        dci = (float(pdiff - rad), float(pdiff + rad))
                                    contrast_row(table, subset, dom, bk, arm_idx, cname, b, a,
                                                 weighting, pdiff, block_ci=None, design_ci=dci)
                            else:
                                contrast_row(table, subset, dom, bk, arm_idx, cname, b, a,
                                             weighting, pdiff, block_ci=None, design_ci=None)
        print(f"built {table}: {len(rows_by_table[table])} rows", flush=True)

    # ---- geometry sensitivity ----
    geom_rows = []
    for sample in ("all_3200", "exclude_dev"):
        for dom in GEOM_DOMAINS:
            macro_draws, point_macro, nboot = geom_boot_macro3(dom, sample)
            if macro_draws is None:
                continue
            point_terms = []
            point_g = point_macro[2, :] - point_macro[1, :]  # C - S, 4 methods
            for ci in range(4):
                point_terms.append(point_g[ci])
            point_terms += [point_g[1] - point_g[0], point_g[2] - point_g[0],
                            point_g[3] - point_g[0], point_g[3] - point_g[2],
                            point_g[2] - point_g[1]]
            point_terms = np.array(point_terms, dtype=np.float64)
            draw_g = macro_draws[:, 2, :] - macro_draws[:, 1, :]  # B,4
            draw_terms = np.concatenate([
                draw_g,
                (draw_g[:, 1] - draw_g[:, 0])[:, None],
                (draw_g[:, 2] - draw_g[:, 0])[:, None],
                (draw_g[:, 3] - draw_g[:, 0])[:, None],
                (draw_g[:, 3] - draw_g[:, 2])[:, None],
                (draw_g[:, 2] - draw_g[:, 1])[:, None],
            ], axis=1)
            valid = np.isfinite(draw_terms).all(axis=1) & np.isfinite(point_terms).all()
            if valid.sum() > 0:
                radius = float(np.percentile(np.abs(draw_terms[valid] - point_terms).max(axis=1), 95))
            else:
                radius = None
            gc = geom_counts.get((sample, dom), [0, 0, 0.0])
            for (tname, kind, idx), val in zip(GEOM_TERMS, point_terms):
                tol = 1.0 if kind == "G" else 0.5
                gl = float(val - radius) if radius is not None else None
                gh = float(val + radius) if radius is not None else None
                geom_rows.append(dict(
                    sample=sample, domain=dom, term=tname, kind=kind,
                    value_pp=float(val), tolerance_pp=tol,
                    simultaneous95_low_pp=gl, simultaneous95_high_pp=gh,
                    point_inside=bool(abs(val) <= tol),
                    interval_inside=bool(radius is not None and abs(val) + radius <= tol),
                    radius_pp=radius, n_blocks_present=nboot, n_slots=gc[0],
                    support_unweighted=gc[1], support_design_weighted=gc[2],
                    bootstrap_draws=int(valid.sum()), weighting="unweighted",
                    ci_note="1-degree spatial block paired bootstrap B=5000, simultaneous max-abs radius across 9 terms within domain"))
    print(f"geometry rows {len(geom_rows)}", flush=True)

    # ---- crossyear sanity summary ----
    cross_rows = []
    for (year, arm, bcol), a in sorted(cross_agg.items()):
        row = dict(year=year, fallback=(year != "2020"), arm=arm, band=bcol,
                   n_slots=a["n_slots"], n_clear_pixels=int(a["n_px"]),
                   weighted_pixels=float(a["w_px"]))
        row["mae_unweighted"] = a["sum_n_mae"][bcol] / a["n_px"] if a["n_px"] > 0 else ""
        row["bias_unweighted"] = a["sum_n_bias"][bcol] / a["n_px"] if a["n_px"] > 0 else ""
        row["mae_design_weighted"] = a["sum_wn_mae"][bcol] / a["w_px"] if a["w_px"] > 0 else ""
        row["bias_design_weighted"] = a["sum_wn_bias"][bcol] / a["w_px"] if a["w_px"] > 0 else ""
        cross_rows.append(row)
    present_cross = {(r["year"], r["arm"], r["band"]) for r in cross_rows}
    for y in ("2019", "2020", "2021"):
        for arm in ("S", "C"):
            for bcol in BAND_COLS:
                if (y, arm, bcol) not in present_cross:
                    cross_rows.append(dict(year=y, fallback=(y != "2020"), arm=arm, band=bcol,
                                           n_slots=0, n_clear_pixels=0, weighted_pixels=0.0,
                                           mae_unweighted="", bias_unweighted="",
                                           mae_design_weighted="", bias_design_weighted=""))
    cross_rows.sort(key=lambda r: (r["year"], r["arm"], r["band"]))

    # ---- coverage funnel ----
    funnel_rows = []
    def add_funnel(section, key, subkey, unw, w, notes=""):
        funnel_rows.append(dict(section=section, key=key, subkey=subkey,
                                count_unweighted=unw, count_design_weighted=w,
                                note=notes))
    # total slots weighted full-pop slot mass
    total_unw = 0
    total_w = 0.0
    for (section, key, subkey), (u, ww) in sorted(cov.items()):
        add_funnel(section, key, subkey, u, ww)
        if section == "coverage" and key == "total_slots" and subkey == "all":
            total_unw, total_w = u, ww
    # explicit zero rows for required coverage categories
    explicit = [
        ("coverage", "status", "selected"), ("coverage", "status", "no_candidate"),
        ("coverage", "status", "error"), ("coverage", "year", "2020"),
        ("coverage", "year", "2019"), ("coverage", "year", "2021"),
        ("coverage", "calibration_status", "calibrated"),
        ("coverage", "calibration_status", "missing_calibration"),
        ("coverage", "arm_slots", "S_arm_slot"), ("coverage", "arm_slots", "C_arm_slot"),
        ("coverage", "fallback_year", "2019"), ("coverage", "fallback_year", "2021"),
    ]
    existing_keys = {(r["section"], r["key"], r["subkey"]) for r in funnel_rows}
    for sec, k, sk in explicit:
        if (sec, k, sk) not in existing_keys:
            add_funnel(sec, k, sk, 0, 0.0)
    # slot-level 2x2 consistency tables
    for (sc, oc), (u, ww) in sorted(slot_2x2_ge5.items()):
        add_funnel("slot_2x2_scl_ge5_x_ocm_ge5", f"scl_ge5_{sc}", f"ocm_ge5_{oc}", u, ww)
    for (sc, oc), (u, ww) in sorted(slot_2x2_ocmpos.items()):
        add_funnel("slot_2x2_scl_ge5_x_ocm_pos", f"scl_ge5_{sc}", f"ocm_pos_{oc}", u, ww)
    # slot-level bins crosstab
    for (sb, ob), (u, ww) in sorted(bin_cross.items()):
        add_funnel("slot_bin_crosstab", sb, ob, u, ww)
    # pixel support funnel (combined all selected slots)
    supp = {}
    for dom in ("all_S_valid", "all_S_cloud", "all_S_clear_in_cloudy", "all_S_ocm_cloud"):
        g, _ = get_group("combined", dom, "all")
        if g is None:
            supp[dom] = (0, 0.0)
        else:
            supp[dom] = (g["supp_unw"], g["supp_w"])
    valid = supp["all_S_valid"]
    cloud = supp["all_S_cloud"]
    clear_ic = supp["all_S_clear_in_cloudy"]
    ocm_cloud = supp["all_S_ocm_cloud"]
    add_funnel("pixel_support_domain", "all_S_valid", "all", valid[0], valid[1],
               "all_S_valid = SCL 2..11")
    add_funnel("pixel_support_domain", "all_S_cloud", "all", cloud[0], cloud[1],
               "SCL 3/8/9/10")
    add_funnel("pixel_support_domain", "all_S_clear_in_cloudy", "all", clear_ic[0], clear_ic[1],
               "SCL 4/5/6 & OCM==0")
    add_funnel("pixel_support_domain", "all_S_ocm_cloud", "all", ocm_cloud[0], ocm_cloud[1],
               "OCM>0 on all_S_valid")
    # 2x2 conceptual table seeded from available domain supports:
    # exact cells: SCL clear4/5/6 & OCM clear = all_S_clear_in_cloudy; OCM cloud total = all_S_ocm_cloud;
    # derive non-SCLcloud OCM cloud as valid - cloud - clear_in_cloudy (includes SCL 2/7/11 OCM cloud; documented)
    rem = (valid[0] - cloud[0] - clear_ic[0], valid[1] - cloud[1] - clear_ic[1])
    scl_cloud_ocm_cloud = (max(0, ocm_cloud[0] - rem[0]), max(0.0, ocm_cloud[1] - rem[1]))
    add_funnel("pixel_2x2_derived", "scl_clear_in_cloudy", "ocm_clear", clear_ic[0], clear_ic[1],
               "exact domain all_S_clear_in_cloudy")
    add_funnel("pixel_2x2_derived", "scl_not_cloud_ocm_cloud", "ocm_cloud", rem[0], rem[1],
               "valid - cloud - clear_in_cloudy; includes SCL 2/7/11&OCM>0")
    add_funnel("pixel_2x2_derived", "scl_cloud_ocm_cloud", "ocm_cloud", scl_cloud_ocm_cloud[0], scl_cloud_ocm_cloud[1],
               "derived = all_S_ocm_cloud - previous cell (approximate if SCL 2/7/11 present)")
    add_funnel("pixel_2x2_derived", "scl_cloud_ocm_clear", "ocm_clear",
               max(0, cloud[0] - scl_cloud_ocm_cloud[0]), max(0.0, cloud[1] - scl_cloud_ocm_cloud[1]),
               "derived = all_S_cloud - scl_cloud_ocm_cloud")
    # missing domain counts
    for (dom, calib), n in sorted(missing_domains.items()):
        add_funnel("missing_domain_keys", dom, calib, n, "", "paired C domains absent for missing_calibration slots")

    # ---- write CSVs ----
    def write_csv(path, fields, rows):
        with open(path, "w", encoding="utf8", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
            wr.writeheader()
            for r in rows:
                wr.writerow({k: (none_if_nan(v) if isinstance(v, (float, np.floating)) else v) for k, v in r.items()})
    for table, rows in rows_by_table.items():
        write_csv(out / table, METRIC_FIELDS, rows)
    write_csv(out / "table_geometry_sensitivity_SC.csv",
              ["sample", "domain", "term", "kind", "value_pp", "tolerance_pp",
               "simultaneous95_low_pp", "simultaneous95_high_pp", "point_inside", "interval_inside",
               "radius_pp", "n_blocks_present", "n_slots", "support_unweighted",
               "support_design_weighted", "bootstrap_draws", "weighting", "ci_note"], geom_rows)
    write_csv(out / "table_crossyear_sanity.csv",
              ["year", "fallback", "arm", "band", "n_slots", "n_clear_pixels", "weighted_pixels",
               "mae_unweighted", "bias_unweighted", "mae_design_weighted", "bias_design_weighted"], cross_rows)
    write_csv(out / "table_coverage_funnel_12800.csv",
              ["section", "key", "subkey", "count_unweighted", "count_design_weighted", "note"], funnel_rows)

    # ---- summary JSON ----
    # aggregate key numbers for receipt
    batch_stats = [bm["stats"] for bm in batch_meta]
    total_time = sum(float(s["timing_s"]["total"]) for s in batch_stats)
    total_requests = sum(int(s["requests"]["total_requests"]) for s in batch_stats)
    total_bytes = sum(int(s["requests"]["total_bytes"]) for s in batch_stats)
    s0_meta_checked = sum(int(s["s0_check"]["metadata_checked"]) for s in batch_stats)
    s0_meta_exact = all(bool(s["s0_check"]["metadata_all_exact"]) for s in batch_stats)
    s0_ref_checked = sum(int(s["s0_check"]["a2_00109_ref_checked"]) for s in batch_stats)
    s0_ref_equal = all(bool(s["s0_check"]["a2_00109_ref_all_equal"]) for s in batch_stats)
    summary = {
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "batches": len(batch_meta), "slots": slot_rows_total,
        "batch_seconds": [float(s["timing_s"]["total"]) for s in batch_stats],
        "total_runner_seconds": total_time,
        "avg_batch_seconds": total_time / max(1, len(batch_stats)),
        "requests_total": total_requests, "bytes_total": total_bytes,
        "s0_metadata_checked": s0_meta_checked, "s0_metadata_all_exact": s0_meta_exact,
        "s0_a2_ref_checked": s0_ref_checked, "s0_a2_ref_all_equal": s0_ref_equal,
        "missing_domain_counts": {f"{k[0]}|{k[1]}": v for k, v in missing_domains.items()},
        "coverage": {f"{s}|{k}|{sk}": dict(unw=v[0], w=v[1]) for (s, k, sk), v in cov.items()},
    }
    (out / "summary_stats.json").write_text(json.dumps(summary, indent=2, sort_keys=True, default=str), encoding="utf8")
    print(f"summary written to {out} in {time.monotonic()-t_start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
