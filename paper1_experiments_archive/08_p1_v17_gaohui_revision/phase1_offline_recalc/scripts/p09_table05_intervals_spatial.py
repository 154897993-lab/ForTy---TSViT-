"""Task 1.4 (P0-9): Table 5 stats, France paired intervals/sensitivity, US status, ForTy spatial audit."""
import csv
import gzip
import json
import math
import sys
from collections import defaultdict, Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (  # noqa: E402
    ROOT, A0, B, C, H, T, F, U, I, V0, TABLES_DIR, TRAIN_MANIFEST, VAL_MANIFEST, TEST_MANIFEST,
    read_rows, sha256_file, write_table, load_source_index, Checks,
)

M3 = ["A", "DualSup", "CACstar"]
DISP3 = {"A": "Clear-Only", "DualSup": "DualSup", "CACstar": "CAC"}
VIEWS = [
    ("Clear", ("overall", "sunny", "clear")),
    ("Cloudy scene", ("overall", "cloudy", "all")),
    ("Clear in cloudy", ("overall", "cloudy", "clear")),
    ("Cloud pixels", ("overall", "cloudy", "cloud")),
]
VIEW_COUNTS = {"Clear": (520, 63584114), "Cloudy scene": (520, 73392035),
               "Clear in cloudy": (518, 13384257), "Cloud pixels": (520, 42824779)}
DOC_INTERVALS = {
    "Clear": {
        "abs": {"Clear-Only": (79.483, 84.127), "DualSup": (79.047, 83.804), "CAC": (78.990, 83.805)},
        "diff": {"DualSup-Clear-Only": (-0.746, -0.035), "CAC-Clear-Only": (-0.798, -0.036),
                 "CAC-DualSup": (-0.286, 0.236)},
        "diff_point": {"CAC-DualSup": -0.015},
        "ew_point": {"Clear-Only": 80.073, "DualSup": 79.891, "CAC": 79.825},
    },
    "Cloudy scene": {
        "abs": {"Clear-Only": (56.729, 61.865), "DualSup": (71.790, 76.927), "CAC": (73.289, 78.384)},
        "diff": {"DualSup-Clear-Only": (14.003, 16.190), "CAC-Clear-Only": (15.479, 17.739),
                 "CAC-DualSup": (1.079, 1.909)},
        "diff_point": {"CAC-DualSup": 1.498},
        "ew_point": {"Clear-Only": 56.396, "DualSup": 71.441, "CAC": 73.007},
    },
    "Clear in cloudy": {
        "abs": {"Clear-Only": (77.887, 82.473), "DualSup": (77.962, 82.764), "CAC": (78.548, 83.302)},
        "diff": {"DualSup-Clear-Only": (-0.453, 0.735), "CAC-Clear-Only": (0.170, 1.319),
                 "CAC-DualSup": (0.246, 0.944)},
        "diff_point": {"CAC-DualSup": 0.589},
        "ew_point": {"Clear-Only": 76.222, "DualSup": 76.269, "CAC": 77.185},
    },
    "Cloud pixels": {
        "abs": {"Clear-Only": (39.051, 44.587), "DualSup": (68.451, 73.879), "CAC": (70.577, 75.921)},
        "diff": {"DualSup-Clear-Only": (27.927, 31.079), "CAC-Clear-Only": (30.055, 33.058),
                 "CAC-DualSup": (1.544, 2.550)},
        "diff_point": {"CAC-DualSup": 2.059},
        "ew_point": {"Clear-Only": 39.224, "DualSup": 68.338, "CAC": 70.289},
    },
}
US_DOC_CLOUDY_CI = {
    ("US1045", "DualSup"): (2.763, 3.612), ("US1045", "CAC"): (3.331, 4.676),
    ("US560", "DualSup"): (2.595, 3.671), ("US560", "CAC"): (3.078, 4.698),
}


def f1_counts(tp, fp, fn):
    den = 2.0 * tp + fp + fn
    with np.errstate(divide="ignore", invalid="ignore"):
        out = 200.0 * tp / den
    return np.where(den > 0, out, np.nan)


def main():
    chk = Checks("Task 1.4 (P0-9)")

    # ---------- load France grouped counts ----------
    A = defaultdict(lambda: np.zeros((520, 3, 3, 4), dtype=np.int64))
    seen = set()
    with gzip.open(F / "FR_grouped_counts.csv.gz", "rt", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            key = (r["experiment"], r["variant"], r["region"])
            ij = (int(r["roi"]), M3.index(r["method"]), int(r["seed"]) - 13)
            assert (key, ij) not in seen
            seen.add((key, ij))
            A[key][ij] = [int(r["tp"]), int(r["fp"]), int(r["fn"]), int(r["pixels"])]
    A = dict(A)
    chk.eq("T14.fr_grouped_rows", len(seen), 200826, "FR_grouped_counts 200,826 rows loaded")
    for key, x in A.items():
        assert (x >= 0).all()
        assert (x[..., :3].sum(-1) <= x[..., 3]).all(), key
        for y in (x[..., 3], x[..., 0] + x[..., 2]):
            assert (y == y[:, :1, :1]).all(), key
    chk.eq("T14.fr_counts_consistency", True, True,
           "France grouped counts: nonneg, tp+fp+fn<=pixels, pixels and tp+fn identical across methods/seeds per ROI")

    # ---------- load US counts & auxiliary ----------
    us_rows = read_rows(F / "us_counts.csv")
    chk.eq("T14.us_counts_rows", len(us_rows), 108, "us_counts.csv has 108 rows")
    us_map = defaultdict(list)
    for r in us_rows:
        us_map[(r["cohort"], r["slice"], r["method"])].append(r)
    us_support = {}
    for key, rows in us_map.items():
        seeds = sorted(int(r["seed"]) for r in rows)
        assert seeds == [13, 14, 15], (key, seeds)
        pix = set(int(r["pixels"]) for r in rows)
        tpf = set(int(r["tp"]) + int(r["fn"]) for r in rows)
        assert len(pix) == 1 and len(tpf) == 1, key
        us_support[key] = (pix.pop(), tpf.pop())
    for cohort in ("all_1045", "four_paired_seasons_560"):
        for sl in ("clear", "cloudy", "covered"):
            keys = [k for k in us_map if k[0] == cohort and k[1] == sl]
            pix_set = set(us_support[k][0] for k in keys)
            tpf_set = set(us_support[k][1] for k in keys)
            assert len(pix_set) == 1 and len(tpf_set) == 1, (cohort, sl)
    chk.eq("T14.us_support_consistency", True, True,
           "US same region: pixel support and TP+FN identical across methods and seeds")

    # ---------- Table 5 complete stats ----------
    t05 = read_rows(F / "table05_full_precision.csv")
    chk.eq("T14.table05_rows", len(t05), 39, "table05_full_precision.csv has 39 rows")
    t05_map = {(r["Dataset"], r["Protocol"], r["Method"], r["Region"]): r for r in t05}
    chk.eq("T14.table05_unique_keys", len(t05_map), 39, "39 unique Dataset/Protocol/Method/Region keys")

    fr_views = {"Clear": "Clear", "Cloudy scene": "Cloudy scene", "Clear in cloudy": "Clear in cloudy",
                "Cloud pixels": "Cloud pixels"}
    fr_method_map = {"A": "A", "DualSup": "DualSup", "CAC": "CACstar"}
    us_row_specs = []
    for ds, cohort in (("CONUS", "all_1045"), ("CONUS 560", "four_paired_seasons_560")):
        proto_list = [("Primary", {"A": "A_raw", "DualSup": "DualSup_raw", "CAC": "CACstar_raw"})]
        if ds == "CONUS":
            proto_list.append(("SCL", {"Masked DualSup": "DualSup_mask", "Routing": "FSG_111",
                                       "Routing + fusion": "Fusion_route"}))
        for proto, mm in proto_list:
            for method, us_m in mm.items():
                for region in ("Clear", "Cloudy scene", "Cloud pixels"):
                    us_row_specs.append((ds, proto, method, region, cohort, us_m))
    chk.eq("T14.us_table_rows_expected", len(us_row_specs), 27, "US Table 5 rows expected: 9 + 9 + 9 = 27")
    # helper US F1 per seed from counts
    us_f1_seed = {}
    us_stats = {}
    for ds, proto, method, region, cohort, us_m in us_row_specs:
        sl = {"Clear": "clear", "Cloudy scene": "cloudy", "Cloud pixels": "covered"}[region]
        rows_s = sorted(us_map[(cohort, sl, us_m)], key=lambda r: int(r["seed"]))
        per = []
        for r in rows_s:
            tp, fp, fn = int(r["tp"]), int(r["fp"]), int(r["fn"])
            f = float(f1_counts(tp, fp, fn))
            assert abs(f - float(r["F1_pct"])) < 1e-12
            per.append(f)
        us_f1_seed[(ds, proto, method, region)] = per
    # A reference per dataset/region (all protocols compare against A_raw)
    us_a_ref = {}
    for ds, cohort in (("CONUS", "all_1045"), ("CONUS 560", "four_paired_seasons_560")):
        for region in ("Clear", "Cloudy scene", "Cloud pixels"):
            sl = {"Clear": "clear", "Cloudy scene": "cloudy", "Cloud pixels": "covered"}[region]
            rows_s = us_f1_seed[(ds, "Primary", "A", region)]
            us_a_ref[(ds, region)] = float(np.mean(rows_s))

    t05_out = []
    max_mean_resid = 0.0
    max_sd_resid = 0.0
    max_delta_resid = 0.0
    fr_support_info = {}
    for row in t05:
        ds, proto, method, region = row["Dataset"], row["Protocol"], row["Method"], row["Region"]
        if ds == "FLAIR-HUB":
            # France view from grouped counts
            key = dict(VIEWS)[region]
            x = A[key]
            n_sup, pix_sum = VIEW_COUNTS[region]
            observed_sup = int(np.count_nonzero(x[:, 0, 0, 3] > 0))
            observed_pix = int(x[:, 0, 0, 3].sum())
            assert observed_sup == n_sup and observed_pix == pix_sum, (region, observed_sup, observed_pix)
            fr_support_info[region] = {"n_sup": observed_sup, "pixels": observed_pix}
            mi = M3.index(fr_method_map[method])
            per = []
            for si in range(3):
                tp, fp, fn = int(x[:, mi, si, 0].sum()), int(x[:, mi, si, 1].sum()), int(x[:, mi, si, 2].sum())
                per.append(float(f1_counts(tp, fp, fn)))
            mean = float(np.mean(per))
            sd = float(np.std(per, ddof=1))
            a_per = []
            for si in range(3):
                a_per.append(float(f1_counts(int(x[:, 0, si, 0].sum()), int(x[:, 0, si, 1].sum()),
                                             int(x[:, 0, si, 2].sum()))))
            delta = mean - float(np.mean(a_per))
            source_counts = f"FR_grouped_counts.csv.gz:{key[0]}/{key[1]}/{key[2]}"
            pixel_summary = observed_pix
            pixel_doc = pix_sum
            support_consistent = 1
            ci_status = "reference_A" if method == "A" else "recomputed_in_p09_france_intervals_and_sensitivity.csv"
            notes = "n=3 training seeds; F1 from FR_grouped_counts overall"
        else:
            cohort = "all_1045" if ds == "CONUS" else "four_paired_seasons_560"
            assert (ds, proto, method, region) in us_f1_seed, (ds, proto, method, region)
            per = us_f1_seed[(ds, proto, method, region)]
            mean = float(np.mean(per))
            sd = float(np.std(per, ddof=1))
            delta = mean - us_a_ref[(ds, region)]
            sl = {"Clear": "clear", "Cloudy scene": "cloudy", "Cloud pixels": "covered"}[region]
            us_m = ({("Primary", "A"): "A_raw", ("Primary", "DualSup"): "DualSup_raw",
                     ("Primary", "CAC"): "CACstar_raw", ("SCL", "Masked DualSup"): "DualSup_mask",
                     ("SCL", "Routing"): "FSG_111", ("SCL", "Routing + fusion"): "Fusion_route"})[(proto, method)]
            pixel_summary, _ = us_support[(cohort, sl, us_m)]
            pixel_doc = None
            support_consistent = 1
            source_counts = f"us_counts.csv:{cohort}/{sl}/{us_m}"
            ci_status = "reference_A" if method == "A" else "published_archive_CI_vs_Clear-Only"
            notes = "n=3 training seeds; F1 from tp/fp/fn; delta vs A within same cohort/region"
        pub_mean = float(row["F1_pct"])
        pub_sd = float(row["SD_pp"])
        pub_delta = float(row["Delta_vs_A_pp"])
        r_mean = abs(mean - pub_mean)
        r_sd = abs(sd - pub_sd)
        r_delta = abs(delta - pub_delta)
        max_mean_resid = max(max_mean_resid, r_mean)
        max_sd_resid = max(max_sd_resid, r_sd)
        max_delta_resid = max(max_delta_resid, r_delta)
        ci_low = row["CI_low_pp"] if row["CI_low_pp"] != "" else None
        ci_high = row["CI_high_pp"] if row["CI_high_pp"] != "" else None
        t05_out.append({
            "dataset": ds, "protocol": proto, "method": method, "region": region,
            "n_seeds": 3, "seeds": "13;14;15",
            "pixel_evaluations_sum": pixel_summary, "pixel_evaluations_doc_ref": pixel_doc,
            "support_consistent": support_consistent,
            "seed13_F1_pct": per[0], "seed14_F1_pct": per[1], "seed15_F1_pct": per[2],
            "F1_pct_recalc": mean, "SD_pp_recalc": sd, "Delta_vs_A_pp_recalc": delta,
            "CI_low_pp_published": float(ci_low) if ci_low is not None else None,
            "CI_high_pp_published": float(ci_high) if ci_high is not None else None,
            "published_F1_pct": pub_mean, "published_SD_pp": pub_sd, "published_Delta_vs_A_pp": pub_delta,
            "F1_abs_residual_pp": r_mean, "SD_abs_residual_pp": r_sd, "Delta_abs_residual_pp": r_delta,
            "source_counts": source_counts, "CI_status": ci_status, "notes": notes,
        })
    fields_t05 = ["dataset", "protocol", "method", "region", "n_seeds", "seeds",
                  "pixel_evaluations_sum", "pixel_evaluations_doc_ref", "support_consistent",
                  "seed13_F1_pct", "seed14_F1_pct", "seed15_F1_pct",
                  "F1_pct_recalc", "SD_pp_recalc", "Delta_vs_A_pp_recalc",
                  "CI_low_pp_published", "CI_high_pp_published",
                  "published_F1_pct", "published_SD_pp", "published_Delta_vs_A_pp",
                  "F1_abs_residual_pp", "SD_abs_residual_pp", "Delta_abs_residual_pp",
                  "source_counts", "CI_status", "notes"]
    write_table("p09_table05_complete_stats.csv", fields_t05, t05_out)
    chk.close("T14.table05_F1_mean_residual", max_mean_resid, 1e-12,
              "39 rows F1 mean recomputed from counts vs table05_full_precision (<1e-12 pp)")
    chk.close("T14.table05_SD_residual", max_sd_resid, 1e-12,
              "39 rows SD ddof=1 recomputed vs table05_full_precision (<1e-12 pp)")
    chk.close("T14.table05_delta_residual", max_delta_resid, 1e-12,
              "39 rows Delta_vs_A recomputed vs table05_full_precision (<1e-12 pp)")
    chk.eq("T14.fr_four_views_pixels", fr_support_info, {
        "Clear": {"n_sup": 520, "pixels": 63584114}, "Cloudy scene": {"n_sup": 520, "pixels": 73392035},
        "Clear in cloudy": {"n_sup": 518, "pixels": 13384257}, "Cloud pixels": {"n_sup": 520, "pixels": 42824779},
    }, "France four view supports/pixels match gpt §4.1")

    # fr_metrics check (all experiment=overall rows)
    fr_metrics = read_rows(F / "fr_metrics.csv")
    key_map_metrics = {("sunny", "all"): ("overall", "sunny", "all"), ("sunny", "clear"): ("overall", "sunny", "clear"),
                       ("sunny", "cloud"): ("overall", "sunny", "cloud"), ("cloudy", "all"): ("overall", "cloudy", "all"),
                       ("cloudy", "clear"): ("overall", "cloudy", "clear"), ("cloudy", "cloud"): ("overall", "cloudy", "cloud")}
    fr_metrics_resid = 0.0
    fr_metrics_rows = 0
    for r in fr_metrics:
        if r["experiment"] != "overall":
            continue
        if not r["seed"].isdigit():
            continue
        key = key_map_metrics[(r["variant"], r["subset"])]
        x = A[key]
        mi = M3.index(r["model"])
        si = int(r["seed"]) - 13
        tp, fp, fn = x[:, mi, si, 0].sum(), x[:, mi, si, 1].sum(), x[:, mi, si, 2].sum()
        f = float(f1_counts(tp, fp, fn))
        fr_metrics_resid = max(fr_metrics_resid, abs(f - float(r["forest_F1"])))
        fr_metrics_rows += 1
    chk.close("T14.fr_metrics_overall_crosscheck", fr_metrics_resid, 1e-9,
              "F/fr_metrics.csv experiment=overall rows match recomputed forest_F1",
              {"rows": fr_metrics_rows})

    # ---------- France intervals & sensitivity ----------
    t1_scores = read_rows(F / "T1_scores.csv")
    t1_map = {(r["cohort"], r["view"], r["method"]): r for r in t1_scores}
    interval_rows = []
    loo_detail_rows = []
    fr_diff_ci = {}  # (view, contrast) -> (lo, hi)
    max_published_resid = 0.0
    max_doc_resid = 0.0
    max_ew_doc_resid = 0.0
    interval_summary = {}
    terms_abs = ["Clear-Only", "DualSup", "CAC"]
    contrasts = [("DualSup-Clear-Only", 1, 0), ("CAC-Clear-Only", 2, 0), ("CAC-DualSup", 2, 1)]
    for view, key in VIEWS:
        x_all = A[key]
        pix_vec = x_all[:, 0, 0, 3]
        sup = np.flatnonzero(pix_vec > 0)
        n = len(sup)
        n_exp, pix_exp = VIEW_COUNTS[view]
        assert n == n_exp and int(pix_vec.sum()) == pix_exp
        x = x_all[sup].astype(np.float64)
        # primary pooled
        sums0 = x.sum(0)
        full_mat = f1_counts(sums0[..., 0], sums0[..., 1], sums0[..., 2])
        full_mean = np.nanmean(full_mat, axis=-1)  # (3 methods)
        rng = np.random.default_rng(13)
        w = rng.multinomial(n, np.full(n, 1.0 / n), size=5000)
        zc = (w @ x.reshape(n, -1)).reshape(5000, 3, 3, 4)
        zf = f1_counts(zc[..., 0], zc[..., 1], zc[..., 2])
        zm = np.nanmean(zf, axis=-1)  # (5000,3)
        # equal weight per site
        denom = x[:, 0, 0, 3]
        assert (denom > 0).all()
        xn = x / denom[:, None, None, None]
        fulln_mat = f1_counts(xn.sum(0)[..., 0], xn.sum(0)[..., 1], xn.sum(0)[..., 2])
        fulln_mean = np.nanmean(fulln_mat, axis=-1)
        znc = (w @ xn.reshape(n, -1)).reshape(5000, 3, 3, 4)
        znf = f1_counts(znc[..., 0], znc[..., 1], znc[..., 2])
        znm = np.nanmean(znf, axis=-1)
        # LOO domains
        audit_dom = {}
        for r in read_rows(T / "screening" / "france" / "roi_audit.csv"):
            if r["group"] == "test_seen":
                audit_dom.setdefault(r["roi"], r["domain"])
        centers = read_rows(F / "FR_centers.csv")
        rois = [c["roi"] for c in centers]
        dom_sup = np.array([audit_dom[rois[i]] for i in sup])
        doms = sorted(set(dom_sup))
        assert len(doms) == 16, len(doms)
        loo_vals = {t: [] for t in terms_abs}
        for cname, a, b in contrasts:
            loo_vals[cname] = []
        for d in doms:
            mask = dom_sup != d
            xs = x[mask]
            fm = np.nanmean(f1_counts(xs.sum(0)[..., 0], xs.sum(0)[..., 1], xs.sum(0)[..., 2]), axis=-1)
            for ti, t in enumerate(terms_abs):
                loo_vals[t].append(float(fm[ti]))
            for cname, a, b in contrasts:
                loo_vals[cname].append(float(fm[a] - fm[b]))
            for ti, t in enumerate(terms_abs):
                loo_detail_rows.append({"view": view, "held_out_domain": d, "estimand": "absolute",
                                        "term": t, "unit": "%", "value": float(fm[ti])})
            for cname, a, b in contrasts:
                loo_detail_rows.append({"view": view, "held_out_domain": d, "estimand": "difference",
                                        "term": cname, "unit": "pp", "value": float(fm[a] - fm[b])})
        # helper add interval row
        def add_int(weighting, estimand, term, unit, point, lo, hi, nvalid,
                    pub_point=None, pub_lo=None, pub_hi=None,
                    doc_point=None, doc_lo=None, doc_hi=None, status="PASS", notes=""):
            nonlocal max_published_resid, max_doc_resid, max_ew_doc_resid
            pres = None
            vals = []
            if pub_point is not None:
                vals.append(abs(point - pub_point))
            if pub_lo is not None:
                vals.append(abs(lo - pub_lo))
            if pub_hi is not None:
                vals.append(abs(hi - pub_hi))
            if vals:
                pres = max(vals)
                max_published_resid = max(max_published_resid, pres)
            dres = None
            if weighting in ("site_pooled_primary", "site_equal_weight"):
                dvals = []
                if doc_point is not None:
                    dvals.append(abs(point - doc_point))
                if doc_lo is not None:
                    dvals.append(abs(lo - doc_lo))
                if doc_hi is not None:
                    dvals.append(abs(hi - doc_hi))
                if dvals:
                    dres = max(dvals)
                    if weighting == "site_equal_weight":
                        max_ew_doc_resid = max(max_ew_doc_resid, dres)
                    else:
                        max_doc_resid = max(max_doc_resid, dres)
            interval_rows.append({
                "view": view, "weighting": weighting, "estimand": estimand, "term": term, "unit": unit,
                "point": point, "lo95": lo, "hi95": hi,
                "n_rois": 520, "n_supported_rois": n, "n_boot": 5000, "n_valid": nvalid,
                "rng_seed": 13,
                "published_point": pub_point, "published_lo95": pub_lo, "published_hi95": pub_hi,
                "doc_reference_point": doc_point, "doc_reference_lo95": doc_lo, "doc_reference_hi95": doc_hi,
                "max_abs_residual_vs_published_pp": pres,
                "doc_rounding_residual": dres,
                "status": status, "notes": notes,
            })
        docv = DOC_INTERVALS[view]
        # primary absolute rows
        summary_view = {}
        for ti, t in enumerate(terms_abs):
            row_t05 = t05_map[("FLAIR-HUB", "Primary", "A" if t == "Clear-Only" else t, view)]
            pub_point = float(row_t05["F1_pct"])
            lo, hi = np.percentile(zm[:, ti], [2.5, 97.5])
            nvalid = int(np.isfinite(zm[:, ti]).sum())
            dl, dh = docv["abs"][t]
            add_int("site_pooled_primary", "absolute_F1", t, "%", float(full_mean[ti]), float(lo), float(hi),
                    nvalid, pub_point=pub_point, pub_lo=None, pub_hi=None,
                    doc_point=None, doc_lo=dl, doc_hi=dh,
                    status="PASS" if nvalid >= 4750 else "FAIL",
                    notes="pooled pixels; per-view default_rng(13) multinomial over supported ROIs")
            summary_view[(t, "abs")] = (float(full_mean[ti]), float(lo), float(hi), nvalid)
        # primary contrasts
        for cname, a, b in contrasts:
            point = float(full_mean[a] - full_mean[b])
            diff = zm[:, a] - zm[:, b]
            valid = np.isfinite(diff)
            nvalid = int(valid.sum())
            lo, hi = np.percentile(diff[valid], [2.5, 97.5])
            fr_diff_ci[(view, cname)] = (float(lo), float(hi))
            pub_row = t05_map[("FLAIR-HUB", "Primary", "DualSup" if a == 1 else "CAC", view)]
            if cname in ("DualSup-Clear-Only", "CAC-Clear-Only"):
                pub_point = float(pub_row["Delta_vs_A_pp"])
                pub_lo = float(pub_row["CI_low_pp"])
                pub_hi = float(pub_row["CI_high_pp"])
            else:
                pub_point = pub_lo = pub_hi = None
            doc_lo, doc_hi = docv["diff"][cname]
            doc_point = docv["diff_point"].get(cname)
            add_int("site_pooled_primary", "difference", cname, "pp", point, float(lo), float(hi),
                    nvalid, pub_point=pub_point, pub_lo=pub_lo, pub_hi=pub_hi,
                    doc_point=doc_point, doc_lo=doc_lo, doc_hi=doc_hi,
                    status="PASS" if nvalid >= 4750 else "FAIL",
                    notes="paired difference of per-seed F1 averaged across 3 seeds; same bootstrap weights all methods/seeds")
            summary_view[(cname, "diff")] = (point, float(lo), float(hi), nvalid)
        # site-equal-weight absolute rows
        for ti, t in enumerate(terms_abs):
            lo, hi = np.percentile(znm[:, ti], [2.5, 97.5])
            nvalid = int(np.isfinite(znm[:, ti]).sum())
            doc_point = docv["ew_point"][t]
            add_int("site_equal_weight", "absolute_F1", t, "%", float(fulln_mean[ti]), float(lo), float(hi),
                    nvalid, doc_point=doc_point, status="PASS" if nvalid >= 4750 else "FAIL",
                    notes="per-ROI counts divided by ROI pixels, then summed; same bootstrap matrix as primary")
            summary_view[(t, "ew_abs")] = (float(fulln_mean[ti]), float(lo), float(hi), nvalid)
        for cname, a, b in contrasts:
            point = float(fulln_mean[a] - fulln_mean[b])
            diff = znm[:, a] - znm[:, b]
            valid = np.isfinite(diff)
            nvalid = int(valid.sum())
            lo, hi = np.percentile(diff[valid], [2.5, 97.5])
            add_int("site_equal_weight", "difference", cname, "pp", point, float(lo), float(hi),
                    nvalid, status="PASS" if nvalid >= 4750 else "FAIL",
                    notes="site-equal-weight paired difference; same bootstrap matrix")
            summary_view[(cname, "ew_diff")] = (point, float(lo), float(hi), nvalid)
        # LOO domain range rows
        for t in terms_abs:
            vals = loo_vals[t]
            add_int("loo_domain_range", "absolute_F1", t, "%", None, float(min(vals)), float(max(vals)), None,
                    status="OK", notes="min/max over 16 leave-one-domain-out pooled estimates")
        for cname, a, b in contrasts:
            vals = loo_vals[cname]
            add_int("loo_domain_range", "difference", cname, "pp", None, float(min(vals)), float(max(vals)), None,
                    status="OK", notes="min/max over 16 leave-one-domain-out pooled estimates")
        interval_summary[view] = summary_view
    fields_int = ["view", "weighting", "estimand", "term", "unit", "point", "lo95", "hi95",
                  "n_rois", "n_supported_rois", "n_boot", "n_valid", "rng_seed",
                  "published_point", "published_lo95", "published_hi95",
                  "doc_reference_point", "doc_reference_lo95", "doc_reference_hi95",
                  "max_abs_residual_vs_published_pp", "doc_rounding_residual", "status", "notes"]
    write_table("p09_france_intervals_and_sensitivity.csv", fields_int, interval_rows)
    fields_loo = ["view", "held_out_domain", "estimand", "term", "unit", "value"]
    write_table("p09_france_loo_domain_detail.csv", fields_loo, loo_detail_rows)
    chk.close("T14.fr_intervals_vs_table05_T1", max_published_resid, 1e-9,
              "France primary absolute points & DualSup/CAC vs A CIs match table05/T1 full precision (<1e-9)")
    chk.close("T14.fr_intervals_doc_rounding", max_doc_resid, 0.0006,
              "France primary intervals match gpt §4.2 table (3-decimal rounding tolerance)")
    chk.close("T14.fr_equal_weight_doc_rounding", max_ew_doc_resid, 0.0006,
              "France site-equal-weight point values match gpt §4.2 prose (3-decimal)")
    chk.eq("T14.fr_intervals_nvalid",
           all(r["n_valid"] == 5000 for r in interval_rows if r["n_valid"] is not None), True,
           "all 5000 bootstrap draws valid (NA-free; >=4750 required)")
    chk.eq("T14.fr_intervals_rows", len(interval_rows), 4 * 18, "France intervals table: 4 views x 18 rows = 72")
    # T1_scores and T1_seeds reconciliation
    t1_scores_resid = 0.0
    t1_ci_resid = 0.0
    t1_seed_resid = 0.0
    t1_views_map = {"clear": "Clear", "cloudy": "Cloudy scene", "covered": "Cloud pixels"}
    for r in t1_scores:
        cohort, view_n, method = r["cohort"], r["view"], r["method"]
        if cohort == "FR520":
            key = dict(VIEWS)[t1_views_map[view_n]]
            x = A[key]
            mi = M3.index(method)
            per = np.array([f1_counts(x[:, mi, si, 0].sum(), x[:, mi, si, 1].sum(), x[:, mi, si, 2].sum()) for si in range(3)], dtype=float)
            prec = np.array([x[:, mi, si, 0].sum() / (x[:, mi, si, 0].sum() + x[:, mi, si, 1].sum()) * 100 for si in range(3)])
            rec = np.array([x[:, mi, si, 0].sum() / (x[:, mi, si, 0].sum() + x[:, mi, si, 2].sum()) * 100 for si in range(3)])
            tp_fn = x[:, 0, 0, 0].sum() + x[:, 0, 0, 2].sum()
            pix = int(x[:, 0, 0, 3].sum())
            assert pix == int(r["pixel_evaluations"])
            for val, ref in ((per.mean(), r["F1"]), (per.std(ddof=1), r["seed_SD"]),
                             (prec.mean(), r["precision"]), (rec.mean(), r["recall"])):
                t1_scores_resid = max(t1_scores_resid, abs(val - float(ref)))
            if method != "A":
                a_per = np.array([f1_counts(x[:, 0, si, 0].sum(), x[:, 0, si, 1].sum(), x[:, 0, si, 2].sum()) for si in range(3)], dtype=float)
                delta = per.mean() - a_per.mean()
                t1_scores_resid = max(t1_scores_resid, abs(delta - float(r["delta_A"])))
                cname = "DualSup-Clear-Only" if method == "DualSup" else "CAC-Clear-Only"
                lo, hi = fr_diff_ci[(t1_views_map[view_n], cname)]
                t1_ci_resid = max(t1_ci_resid, abs(lo - float(r["lo95"])), abs(hi - float(r["hi95"])))
        else:
            cohort_us = "all_1045" if cohort == "US1045" else "four_paired_seasons_560"
            sl = {"clear": "clear", "cloudy": "cloudy", "covered": "covered"}[view_n]
            us_m = {"A": "A_raw", "DualSup": "DualSup_raw", "CACstar": "CACstar_raw"}[method]
            rows_s = sorted(us_map[(cohort_us, sl, us_m)], key=lambda r: int(r["seed"]))
            per = np.array([float(r["F1_pct"]) for r in rows_s])
            prec = np.array([int(r["tp"]) / (int(r["tp"]) + int(r["fp"])) * 100 for r in rows_s])
            rec = np.array([int(r["tp"]) / (int(r["tp"]) + int(r["fn"])) * 100 for r in rows_s])
            assert int(rows_s[0]["pixels"]) == int(r["pixel_evaluations"])
            for val, ref in ((per.mean(), r["F1"]), (per.std(ddof=1), r["seed_SD"]),
                             (prec.mean(), r["precision"]), (rec.mean(), r["recall"])):
                t1_scores_resid = max(t1_scores_resid, abs(val - float(ref)))
            if method != "A":
                a_rows = sorted(us_map[(cohort_us, sl, "A_raw")], key=lambda r: int(r["seed"]))
                a_mean = np.mean([float(u["F1_pct"]) for u in a_rows])
                delta = per.mean() - a_mean
                t1_scores_resid = max(t1_scores_resid, abs(delta - float(r["delta_A"])))
    # US T1 CI vs table05 separate check
    us_ci_resid = 0.0
    for r in t1_scores:
        if r["cohort"] == "FR520" or r["method"] == "A":
            continue
        ds = "CONUS" if r["cohort"] == "US1045" else "CONUS 560"
        reg = {"clear": "Clear", "cloudy": "Cloudy scene", "covered": "Cloud pixels"}[r["view"]]
        meth = "DualSup" if r["method"] == "DualSup" else "CAC"
        prow = t05_map[(ds, "Primary", meth, reg)]
        us_ci_resid = max(us_ci_resid, abs(float(r["lo95"]) - float(prow["CI_low_pp"])),
                          abs(float(r["hi95"]) - float(prow["CI_high_pp"])))
    t1_seeds = read_rows(F / "T1_seeds.csv")
    chk.eq("T14.T1_scores_rows", len(t1_scores), 27, "T1_scores 27 rows")
    chk.eq("T14.T1_seeds_rows", len(t1_seeds), 81, "T1_seeds 81 rows")
    chk.close("T14.T1_scores_match", t1_scores_resid, 1e-9,
              "T1_scores F1/SD/precision/recall/delta match recomputed counts")
    chk.close("T14.T1_FR_diff_CI_match", t1_ci_resid, 1e-9,
              "T1_scores FR520 diff CI matches our France bootstrap exactly")
    chk.close("T14.T1_US_CI_vs_table05", us_ci_resid, 1e-12,
              "T1_scores US primary diff CI equals table05 full precision")
    # T1_seeds per-seed check
    for r in t1_seeds:
        cohort, view_n, method, seed = r["cohort"], r["view"], r["method"], int(r["seed"])
        if cohort == "FR520":
            key = dict(VIEWS)[t1_views_map[view_n]]
            x = A[key]
            mi = M3.index(method)
            si = seed - 13
            tp, fp, fn = x[:, mi, si, 0].sum(), x[:, mi, si, 1].sum(), x[:, mi, si, 2].sum()
            f = float(f1_counts(tp, fp, fn))
            p = tp / (tp + fp) * 100.0
            rc = tp / (tp + fn) * 100.0
            p10 = A[key][:, 0, si, 0].sum()
            p11 = A[key][:, 0, si, 1].sum()
            p12 = A[key][:, 0, si, 2].sum()
            fa = float(f1_counts(p10, p11, p12))
            for val, ref in ((f, r["F1"]), (p, r["precision"]), (rc, r["recall"]), (f - fa, r["delta_A"])):
                t1_seed_resid = max(t1_seed_resid, abs(val - float(ref)))
        else:
            cohort_us = "all_1045" if cohort == "US1045" else "four_paired_seasons_560"
            sl = {"clear": "clear", "cloudy": "cloudy", "covered": "covered"}[view_n]
            us_m = {"A": "A_raw", "DualSup": "DualSup_raw", "CACstar": "CACstar_raw"}[method]
            row = [u for u in us_map[(cohort_us, sl, us_m)] if int(u["seed"]) == seed][0]
            tp, fp, fn = int(row["tp"]), int(row["fp"]), int(row["fn"])
            f = float(f1_counts(tp, fp, fn))
            p = tp / (tp + fp) * 100.0
            rc = tp / (tp + fn) * 100.0
            a_row = [u for u in us_map[(cohort_us, sl, "A_raw")] if int(u["seed"]) == seed][0]
            fa = float(a_row["F1_pct"])
            for val, ref in ((f, r["F1"]), (p, r["precision"]), (rc, r["recall"]), (f - fa, r["delta_A"])):
                t1_seed_resid = max(t1_seed_resid, abs(val - float(ref)))
    chk.close("T14.T1_seeds_match", t1_seed_resid, 1e-9,
              "T1_seeds 81 per-seed rows match recomputed F1/precision/recall/delta")

    # ---------- US statistics status ----------
    us_status_rows = []
    for ds, cohort_lbl in (("CONUS", "US1045"), ("CONUS 560", "US560")):
        cohort = "all_1045" if ds == "CONUS" else "four_paired_seasons_560"
        for region in ("Clear", "Cloudy scene", "Cloud pixels"):
            # method rows
            method_specs = [("Primary", "A", "Clear-Only"), ("Primary", "DualSup", "DualSup"),
                            ("Primary", "CAC", "CAC")]
            if ds == "CONUS":
                method_specs += [("SCL", "Masked DualSup", "Masked DualSup"), ("SCL", "Routing", "Routing"),
                                 ("SCL", "Routing + fusion", "Routing + fusion")]
            for proto, method, disp in method_specs:
                prow = t05_map.get((ds, proto, method, region))
                assert prow is not None, (ds, proto, method, region)
                ci_lo = float(prow["CI_low_pp"]) if prow["CI_low_pp"] != "" else None
                ci_hi = float(prow["CI_high_pp"]) if prow["CI_high_pp"] != "" else None
                delta = float(prow["Delta_vs_A_pp"])
                if disp == "Clear-Only":
                    ci_status = "reference_Clear-Only"
                else:
                    ci_status = "published_archive_CI_vs_Clear-Only"
                us_status_rows.append({
                    "cohort": cohort_lbl, "dataset": ds, "protocol": proto, "region": region,
                    "row_type": "method", "method_or_contrast": disp,
                    "F1_pct": float(prow["F1_pct"]), "SD_pp": float(prow["SD_pp"]),
                    "delta_vs_ClearOnly_pp": delta, "point_diff_pp": None,
                    "CI_low_pp": ci_lo, "CI_high_pp": ci_hi,
                    "CI_status": ci_status, "source": "table05_full_precision.csv",
                    "notes": ("CI vs Clear-Only (A) from archived table; delta 0 is reference" if disp == "Clear-Only"
                              else "CI is delta vs Clear-Only (A) as stored in table05; not recomputed (no group counts)"),
                })
            # contrast CAC - DualSup
            cac = t05_map[(ds, "Primary", "CAC", region)]
            dsu = t05_map[(ds, "Primary", "DualSup", region)]
            point = float(cac["F1_pct"]) - float(dsu["F1_pct"])
            us_status_rows.append({
                "cohort": cohort_lbl, "dataset": ds, "protocol": "Primary", "region": region,
                "row_type": "contrast_CAC_minus_DualSup", "method_or_contrast": "CAC-DualSup",
                "F1_pct": None, "SD_pp": None, "delta_vs_ClearOnly_pp": None,
                "point_diff_pp": point, "CI_low_pp": "MISSING_UPSTREAM", "CI_high_pp": "MISSING_UPSTREAM",
                "CI_status": "MISSING_UPSTREAM",
                "source": "us_counts.csv + table05_full_precision.csv",
                "notes": "point diff = CAC mean F1 - DualSup mean F1; 95% paired CI MISSING_UPSTREAM: no 1-degree block joint count table (cohort,slice,site_id,group,method,seed,tp,fp,fn,pixels) locally",
            })
    fields_us = ["cohort", "dataset", "protocol", "region", "row_type", "method_or_contrast",
                 "F1_pct", "SD_pp", "delta_vs_ClearOnly_pp", "point_diff_pp",
                 "CI_low_pp", "CI_high_pp", "CI_status", "source", "notes"]
    write_table("p09_us_statistics_status.csv", fields_us, us_status_rows)
    chk.eq("T14.us_status_rows", len(us_status_rows), 21 + 12,
           "US status table: US1045 3x(6 methods+1 contrast)=21 + US560 3x(3 methods+1 contrast)=12 = 33 rows")
    miss_rows = [r for r in us_status_rows if r["CI_status"] == "MISSING_UPSTREAM"]
    chk.eq("T14.us_cac_minus_dualsup_ci_missing", len(miss_rows), 6,
           "all 6 US CAC-DualSup contrast rows mark CI MISSING_UPSTREAM")
    us_cloudy_ci_resid = 0.0
    us_doc_pt_resid = 0.0
    for r in us_status_rows:
        if r["row_type"] == "method" and r["protocol"] == "Primary" and r["region"] == "Cloudy scene" and \
                r["method_or_contrast"] in ("DualSup", "CAC"):
            dl, dh = US_DOC_CLOUDY_CI[(r["cohort"], r["method_or_contrast"])]
            us_cloudy_ci_resid = max(us_cloudy_ci_resid,
                                     abs(float(r["CI_low_pp"]) - dl), abs(float(r["CI_high_pp"]) - dh))
        if r["row_type"] == "contrast_CAC_minus_DualSup" and r["region"] == "Cloudy scene":
            ref = 0.814 if r["cohort"] == "US1045" else 0.741
            us_doc_pt_resid = max(us_doc_pt_resid, abs(float(r["point_diff_pp"]) - ref))
    chk.close("T14.us_cloudy_CI_doc_rounding", us_cloudy_ci_resid, 0.0006,
              "US cloudy-scene DualSup/CAC vs Clear-Only 95% CI matches gpt §4.2 quoted intervals")
    chk.close("T14.us_cloudy_cac_dualsup_point_doc", us_doc_pt_resid, 0.0006,
              "US cloudy-scene CAC-DualSup point diff matches gpt approx +0.814 / +0.741")
    # US inventory / fusion by_seed crosscheck
    us_inv = json.loads((F / "US_inventory.json").read_text(encoding="utf-8"))
    fusion_coh = read_rows(T / "us_ablation" / "fusion" / "cohorts.csv")
    coh_map = {r["cohort"]: r for r in fusion_coh}
    chk.eq("T14.us_inventory_cohorts",
           (us_inv["sites"], us_inv["degree_groups"], us_inv["cloud"], int(coh_map["all_1045"]["sites"]),
            int(coh_map["all_1045"]["blocks"]), int(coh_map["all_1045"]["cloud_pairs"]),
            int(coh_map["four_paired_seasons_560"]["sites"]), int(coh_map["four_paired_seasons_560"]["blocks"]),
            int(coh_map["four_paired_seasons_560"]["cloud_pairs"])),
           (1045, 130, 8373, 1045, 130, 8373, 560, 105, 5172),
           "US inventory: 1045 sites/130 groups/8373 pairs; 560/105/5172")
    fusion_bs = read_rows(T / "us_ablation" / "fusion" / "by_seed.csv")
    fus_map = {(r["cohort"], r["slice"], r["method"], int(r["seed"])): r for r in fusion_bs}
    fus_resid = 0.0
    fus_checked = 0
    for r in us_rows:
        key = (r["cohort"], r["slice"], r["method"], int(r["seed"]))
        if key in fus_map:
            f = fus_map[key]
            for fld in ("tp", "fp", "fn", "pixels"):
                fus_resid = max(fus_resid, abs(int(r[fld]) - int(f[fld])))
            fus_resid = max(fus_resid, abs(float(r["F1_pct"]) - float(f["F1_pct"])))
            fus_checked += 1
    chk.eq("T14.us_fusion_by_seed_rows_matched", fus_checked, 108,
           "all 108 us_counts rows cross-checked against us_ablation/fusion/by_seed.csv")
    chk.close("T14.us_fusion_by_seed_diff", fus_resid, 0.0,
              "us_counts vs fusion/by_seed identical (tp/fp/fn/pixels/F1)")

    # ---------- ForTy spatial audit ----------
    def load_manifest(path, split_name):
        rows = read_rows(path)
        info = {"path": str(path), "rows": len(rows)}
        ids = set()
        coords = set()
        blocks = set()
        mismatch = 0
        for r in rows:
            ids.add(r["sample_id"])
            coords.add((r["lat"], r["lon"]))
            blocks.add(r["block_id"])
            exp = f"{math.floor(float(r['lat']))}:{math.floor(float(r['lon']))}"
            if r["block_id"] != exp:
                mismatch += 1
        info.update({"n_ids": len(ids), "n_coords": len(coords), "n_blocks": len(blocks),
                     "block_id_mismatch": mismatch,
                     "ids": ids, "coords": coords, "blocks": blocks, "rows_list": rows})
        return info

    tr = load_manifest(TRAIN_MANIFEST, "train")
    va = load_manifest(VAL_MANIFEST, "validation")
    te = load_manifest(TEST_MANIFEST, "test")
    chk.eq("T14.spatial_counts", (tr["rows"], va["rows"], te["rows"]), (160191, 19661, 20148),
           "manifest sizes 160,191 / 19,661 / 20,148")
    chk.eq("T14.spatial_unique_ids", (tr["n_ids"], va["n_ids"], te["n_ids"]),
           (160191, 19661, 20148), "sample_id unique within each manifest")
    chk.eq("T14.spatial_unique_blocks", (tr["n_blocks"], va["n_blocks"], te["n_blocks"]),
           (13727, 1663, 1690), "degree-grid block counts 13,727 / 1,663 / 1,690")
    chk.eq("T14.spatial_floor_rule", (tr["block_id_mismatch"], va["block_id_mismatch"], te["block_id_mismatch"]),
           (0, 0, 0), "local block_id == floor(lat):floor(lon) for all 3 manifests")
    chk.eq("T14.spatial_id_overlap",
           (len(tr["ids"] & va["ids"]), len(va["ids"] & te["ids"]), len(tr["ids"] & te["ids"])),
           (0, 0, 0), "sample_id pairwise overlaps are zero")
    chk.eq("T14.spatial_coord_overlap",
           (len(tr["coords"] & va["coords"]), len(va["coords"] & te["coords"]), len(tr["coords"] & te["coords"])),
           (0, 0, 0), "exact (lat,lon) pairwise overlaps are zero")
    cell_tv = sorted(tr["blocks"] & va["blocks"])
    cell_vt = sorted(va["blocks"] & te["blocks"])
    cell_tt = sorted(tr["blocks"] & te["blocks"])
    chk.eq("T14.spatial_cell_overlap", (cell_tv, cell_vt, cell_tt), ([], [], ["54:115"]),
           "degree-cell overlaps: train-val 0, val-test 0, train-test 1 block 54:115")
    # manifest SHA checks
    manifest_shas = {
        "train": sha256_file(TRAIN_MANIFEST),
        "validation": sha256_file(VAL_MANIFEST),
        "test": sha256_file(TEST_MANIFEST),
    }
    exp_shas = {
        "train": "aa0adf990bd9f1fed917202e781b996ac98451fa9da7d9463dc51f5abe79270e",
        "validation": "9e9f41aa8b3777654bf44f20ea3abecd3e509706541ea4ed33e8caef7ed24ac3",
        "test": "d2424f23b4b79a92b355d451f55c5675ef190d1b97ac4281dd357ff39aa5ac44",
    }
    chk.eq("T14.spatial_manifest_sha", {k: manifest_shas[k] == exp_shas[k] for k in exp_shas},
           {k: True for k in exp_shas},
           "manifest file SHA-256 match: train aa0adf.., validation 9e9f41.. (=val receipt val_manifest_sha256, not monitor_val 171198..), test d2424..")
    conflict_rows = []
    for split_name, info in (("train", tr), ("validation", va), ("test", te)):
        for r in info["rows_list"]:
            if r["block_id"] == "54:115" and split_name in ("train", "test"):
                exp = f"{math.floor(float(r['lat']))}:{math.floor(float(r['lon']))}"
                conflict_rows.append({
                    "split": split_name, "sample_id": r["sample_id"], "lat": r["lat"], "lon": r["lon"],
                    "block_id": r["block_id"], "degree_cell": r["block_id"],
                    "floor_expected": exp, "floor_check": "PASS" if r["block_id"] == exp else "FAIL",
                    "source_shard": r["source_shard"], "index_in_shard": r["index_in_shard"],
                    "archive_member": r["archive_member"], "archive_key": r["archive_key"],
                    "conflict_cell": "54:115",
                    "official_100km_block_status": "MISSING_UPSTREAM: official 100 km block definition not locally verified",
                    "note": "shared train-test 1-degree cell; 4 train + 1 test samples; boundary point preserved at original precision",
                })
    fields_sp = ["split", "sample_id", "lat", "lon", "block_id", "degree_cell", "floor_expected",
                 "floor_check", "source_shard", "index_in_shard", "archive_member", "archive_key",
                 "conflict_cell", "official_100km_block_status", "note"]
    write_table("p09_forty_spatial_audit.csv", fields_sp, conflict_rows)
    chk.eq("T14.spatial_conflict_rows", len(conflict_rows), 5, "5 conflict samples exported (4 train + 1 test)")
    chk.eq("T14.spatial_conflict_ids",
           sorted((r["split"], r["sample_id"]) for r in conflict_rows),
           sorted([("train", "176028"), ("train", "135996"), ("train", "132987"), ("train", "64247"), ("test", "55137")]),
           "conflict sample IDs match gpt §4.3 (176028,135996,132987,64247 train; 55137 test)")
    test_conf = [r for r in conflict_rows if r["split"] == "test"][0]
    chk.eq("T14.spatial_test_conflict_55237_meta",
           (test_conf["lat"], round(float(test_conf["lon"]), 6), test_conf["block_id"]),
           ("54.0", 115.442932, "54:115"), "test conflict 55137 lat=54.0 lon~115.442932 block 54:115")
    chk.eq("T14.spatial_official_100km_status",
           all("MISSING_UPSTREAM" in r["official_100km_block_status"] for r in conflict_rows), True,
           "official 100 km blocking explicitly recorded as not independently verified locally")

    chk.info("files", {
        "p09_table05_complete_stats.csv": len(t05_out),
        "p09_france_intervals_and_sensitivity.csv": len(interval_rows),
        "p09_france_loo_domain_detail.csv": len(loo_detail_rows),
        "p09_us_statistics_status.csv": len(us_status_rows),
        "p09_forty_spatial_audit.csv": len(conflict_rows),
    })
    chk.info("table05_max_mean_resid", max_mean_resid)
    chk.info("table05_max_sd_resid", max_sd_resid)
    chk.info("table05_max_delta_resid", max_delta_resid)
    chk.info("fr_published_resid", max_published_resid)
    chk.info("fr_doc_rounding_resid", max_doc_resid)
    chk.info("fr_equal_weight_doc_resid", max_ew_doc_resid)
    chk.info("fr_diff_ci", {f"{v}|{c}": fr_diff_ci[(v, c)] for v, _ in VIEWS for c in
                            ["DualSup-Clear-Only", "CAC-Clear-Only", "CAC-DualSup"]})
    chk.info("manifest_shas", manifest_shas)
    chk.finish("p09_checks.json")


if __name__ == "__main__":
    main()
