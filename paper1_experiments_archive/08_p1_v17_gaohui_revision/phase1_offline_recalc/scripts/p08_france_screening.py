"""Task 1.3 (P0-8): France 520->424->420 screening funnel, 420 vs 100 summaries, 16-combination levels."""
import csv
import gzip
import json
import math
import sys
from collections import defaultdict, Counter
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (  # noqa: E402
    ROOT, T, F, U, TABLES_DIR, read_rows, sha256_file, write_table, load_source_index, Checks,
)

SEASONS = ["DJF", "MAM", "JJA", "SON"]
M3 = ["A", "DualSup", "CACstar"]
DISPLAY3 = {"A": "Clear-Only", "DualSup": "DualSup", "CACstar": "CAC"}
EMPTY_COMMON_ROIS = ["D026-2020_UA-S1-6", "D061-2020_AU-S1-19", "D071-2020_UA-S1-3", "D084-2021_AA-S1-47"]
DEPT_REF = {
    "D012-2019": (24, 10), "D015-2020": (29, 5), "D022-2021": (24, 0), "D026-2020": (44, 11),
    "D036-2020": (17, 4), "D061-2020": (18, 6), "D064-2021": (25, 7), "D068-2021": (13, 15),
    "D069-2020": (20, 4), "D071-2020": (21, 14), "D073-2022": (3, 0), "D075-2021": (54, 3),
    "D076-2019": (45, 5), "D083-2020": (20, 2), "D084-2021": (29, 11), "D085-2019": (34, 3),
}


def f1_calc(x):
    tp, fp, fn, n = np.moveaxis(x, -1, 0)
    den = 2.0 * tp + fp + fn
    with np.errstate(divide="ignore", invalid="ignore"):
        out = 200.0 * tp / den
    return np.where(den > 0, out, np.nan)


def avg_f1(x):
    return np.nanmean(f1_calc(x.sum(0)), axis=-1)


def safe_mean_seed(z):
    return np.nanmean(z, axis=-1)


def main():
    chk = Checks("Task 1.3 (P0-8)")

    # ---------- roi_audit ----------
    audit_all = read_rows(T / "screening" / "france" / "roi_audit.csv")
    chk.eq("T13.roi_audit_rows_total", len(audit_all), 14832, "roi_audit.csv has 14,832 rows")
    ts_rows = [r for r in audit_all if r["group"] == "test_seen"]
    other_rois = set(r["roi"] for r in audit_all if r["group"] == "test_other")
    chk.eq("T13.roi_audit_test_seen_rows", len(ts_rows), 14040, "test_seen rows = 14,040")
    chk.eq("T13.roi_audit_test_other_unique", len(other_rois), 30, "test_other excluded (30 unique ROIs)")
    by_roi = defaultdict(list)
    for r in ts_rows:
        by_roi[r["roi"]].append(r)
    const_fields = ["domain", "label_forest", "label_other", "observations", "clear_dates", "base_seasons", "all_dates"]
    bad_const = [k for k, v in by_roi.items() if any(len(set(x[f] for x in v)) != 1 for f in const_fields)]
    chk.eq("T13.roi_audit_constancy", len(bad_const), 0, "fields constant across duplicate rows per ROI")
    chk.eq("T13.roi_audit_unique_rois", len(by_roi), 520, "520 unique test_seen ROIs")
    aud = {k: v[0] for k, v in by_roi.items()}
    chk.eq("T13.roi_audit_observations_total",
           sum(int(r["observations"]) for r in aud.values()), 19644, "total observations across 520 test_seen ROIs = 19,644")

    # ---------- FR_centers ----------
    centers = read_rows(F / "FR_centers.csv")
    chk.eq("T13.fr_centers_rows", len(centers), 520, "FR_centers.csv 520 rows")
    rois = [x["roi"] for x in centers]
    chk.eq("T13.fr_centers_order_equals_sorted", rois == sorted(aud.keys()), True,
           "FR_centers order equals plan ROI string sort")
    chk.eq("T13.fr_centers_same_set", set(rois) == set(aud.keys()), True, "FR_centers ROI set matches roi_audit")
    pairs4 = {x["roi"]: int(x["pairs4"]) for x in centers}
    chk.eq("T13.fr_centers_pairs4_counts",
           {"pairs4=0": sum(1 for v in pairs4.values() if v == 0), "pairs4=1": sum(1 for v in pairs4.values() if v == 1)},
           {"pairs4=0": 96, "pairs4=1": 424}, "FR_centers pairs4: 96 zeros, 424 ones")

    # ---------- plans via source index ----------
    src_rows = load_source_index()
    plan_src = [x for x in src_rows if "night/plans/" in x["原路径"]]
    chk.eq("T13.plan_source_rows", len(plan_src), 1526, "1,526 source-index rows match night/plans/")
    uniq_plan = {}
    for x in plan_src:
        uniq_plan.setdefault(x["包内路径"], x)
    chk.eq("T13.plan_unique_paths", len(uniq_plan), 763, "763 unique package paths for night/plans JSONs")
    plan_sha_ok = 0
    plans_all = {}
    for path, meta in uniq_plan.items():
        p = U / path
        assert p.exists(), p
        assert p.stat().st_size == int(meta["bytes"])
        if sha256_file(p) == meta["SHA256"]:
            plan_sha_ok += 1
        d = json.loads(p.read_text(encoding="utf-8"))
        plans_all[d["roi"]] = d
    chk.eq("T13.plan_sha_ok", plan_sha_ok, 763, "all 763 plan JSON SHA-256 match source index")
    grp = Counter(d["group"] for d in plans_all.values())
    chk.eq("T13.plan_groups", dict(grp), {"test_seen": 520, "extra_train": 172, "extra_valid": 41, "test_other": 30},
           "plan group counts")
    plans = {k: v for k, v in plans_all.items() if v["group"] == "test_seen"}
    chk.eq("T13.plans_test_seen", len(plans), 520, "520 test_seen plan JSONs")
    chk.eq("T13.plans_same_set_as_audit", set(plans) == set(aud), True, "plan ROI set equals roi_audit test_seen set")
    chk.eq("T13.plans_domain_match", sum(1 for r in rois if plans[r]["domain"] != aud[r]["domain"]), 0,
           "plan domain matches roi_audit domain")
    chk.eq("T13.plans_status_ok", dict(Counter(p["status"] for p in plans.values())), {"ok": 520},
           "all 520 plans status=ok")
    chk.eq("T13.plans_base_seasons_match",
           sum(1 for r in rois if sum(1 for b in plans[r]["base"] if b is not None) != int(aud[r]["base_seasons"])), 0,
           "plan base count matches roi_audit base_seasons")
    chk.eq("T13.pairs4_equals_four_pairs",
           sum(1 for r in rois if (sum(1 for m in plans[r]["multi"] if m is not None) == 4) != (pairs4[r] == 1)), 0,
           "pairs4 == (all 4 seasons have multi pair) for 520 ROIs")

    # ---------- grouped counts ----------
    A = defaultdict(lambda: np.zeros((520, 3, 3, 4), dtype=np.int64))
    seen_keys = set()
    with gzip.open(F / "FR_grouped_counts.csv.gz", "rt", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            key = (r["experiment"], r["variant"], r["region"])
            ij = (int(r["roi"]), M3.index(r["method"]), int(r["seed"]) - 13)
            assert (key, ij) not in seen_keys, (key, ij)
            seen_keys.add((key, ij))
            A[key][ij] = [int(r["tp"]), int(r["fp"]), int(r["fn"]), int(r["pixels"])]
    A = dict(A)
    chk.eq("T13.grouped_counts_rows", len(seen_keys), 200826, "FR_grouped_counts has 200,826 data rows")
    for key, x in A.items():
        assert (x >= 0).all()
        assert (x[..., :3].sum(-1) <= x[..., 3]).all(), key
        for y in (x[..., 3], x[..., 0] + x[..., 2]):
            assert (y == y[:, :1, :1]).all(), (key, "support consistency across methods/seeds")
    # ROI order mapping verify via overall/cloudy/all A/13 vs roi_audit A13
    audit_a13 = {}
    for r in ts_rows:
        if (r["experiment"], r["variant"], r["subset"], r["model"]) == ("overall", "cloudy", "all", "A13"):
            audit_a13[r["roi"]] = (int(r["tp"]), int(r["fp"]), int(r["fn"]), int(r["pixels"]))
    g = A[("overall", "cloudy", "all")]
    map_ok = sum(1 for i, roi in enumerate(rois) if tuple(int(v) for v in g[i, 0, 0]) == audit_a13.get(roi))
    chk.eq("T13.roi_index_mapping", map_ok, 520, "520/520 ROI index mapping verified (overall/cloudy/all A/13 vs roi_audit A13)")
    chk.eq("T13.audit_a13_rows", len(audit_a13), 520, "roi_audit A13 overall/cloudy/all has 520 ROI rows")

    # common support from grouped counts
    pix0 = A[("multi_combo", "0", "all")]
    pix0_vec = pix0[:, 0, 0, 3]
    support0 = [int(i) for i in np.flatnonzero(pix0_vec > 0)]
    chk.eq("T13.common_support_rois", len(support0), 420, "420 ROIs have common evaluation support > 0")
    chk.eq("T13.common_positions_total", int(pix0_vec.sum()), 2080204,
           "common evaluation positions total = 2,080,204")
    same16 = 0
    for j in range(16):
        dvec = A[("multi_combo", str(j), "all")][:, 0, 0, 3]
        if np.array_equal(dvec, pix0_vec):
            same16 += 1
    chk.eq("T13.common_pixels_same_all_16_combos", same16, 16,
           "per-ROI common pixels identical across all 16 combination codes")
    for k in range(5):
        d = A[("multi", str(k), "all")]
        dvec = d[:, 0, 0, 3]
        nsup = int(np.count_nonzero(dvec > 0))
        tot = int(dvec.sum())
        nobs = sum(1 for j in range(16) if bin(j).count("1") == k)
        assert nsup == 420 and tot == nobs * 2080204, (k, nsup, tot)
    chk.eq("T13.multi_level_positions", True, True,
           "multi k=0..4 supports 420 ROI and pixels 2080204*C(4,k)")

    keep_set = set(rois[i] for i in support0)

    # ---------- exclusion table ----------
    excl_rows = []
    missing_season_counter = Counter()
    no_ref_counter = Counter()
    base_none_counter = Counter()
    for i, roi in enumerate(rois):
        a = aud[roi]
        p = plans[roi]
        base_seasons = int(a["base_seasons"])
        k_pairs = sum(1 for m in p["multi"] if m is not None)
        miss = []
        flags = []
        for idx, ss in enumerate(SEASONS):
            if p["multi"][idx] is None:
                miss.append(ss)
                missing_season_counter[ss] += 1
                if p["base"][idx] is None:
                    flags.append(f"{ss}=no_reference")
                    no_ref_counter[ss] += 1
                else:
                    flags.append(f"{ss}=no_pair")
            if p["base"][idx] is None:
                base_none_counter[ss] += 1
        common = int(pix0_vec[i]) if pix0_vec[i] > 0 else 0
        keep = 1 if roi in keep_set else 0
        if keep:
            assert k_pairs == 4 and base_seasons == 4 and common > 0
            reason_primary = "KEEP"
            reason_detail = "all 4 seasons paired; common evaluation support present"
        else:
            assert common == 0
            if base_seasons < 4:
                reason_primary = "BASE_INCOMPLETE_NO_REFERENCE"
                reason_detail = f"base_seasons={base_seasons}; missing base reference in {','.join(ss for j,ss in enumerate(SEASONS) if p['base'][j] is None)}; k_pairs={k_pairs}"
            elif k_pairs < 4:
                reason_primary = "NO_QUALIFYING_PAIR"
                reason_detail = f"base_seasons=4; missing qualifying pair in {','.join(miss)}; k_pairs={k_pairs}"
            else:
                assert roi in EMPTY_COMMON_ROIS, roi
                assert k_pairs == 4 and base_seasons == 4 and pairs4[roi] == 1
                reason_primary = "EMPTY_COMMON_SUPPORT"
                reason_detail = "pairs4=1; all 4 multi pairs present; common support pixels=0 (absent from multi_combo/0/all)"
        excl_rows.append({
            "roi": roi, "domain": a["domain"], "base_seasons": base_seasons, "k_pairs": k_pairs,
            "missing_seasons": ";".join(miss) if miss else "NONE",
            "missing_ref_flags": ";".join(flags) if flags else "NONE",
            "common_pixels": common, "keep": keep, "reason_primary": reason_primary,
            "reason_detail": reason_detail, "pairs4": pairs4[roi],
            "label_forest": int(a["label_forest"]), "label_other": int(a["label_other"]),
            "observations": int(a["observations"]), "clear_dates": int(a["clear_dates"]),
            "all_dates": int(a["all_dates"]),
        })
    fields_excl = ["roi", "domain", "base_seasons", "k_pairs", "missing_seasons", "missing_ref_flags",
                   "common_pixels", "keep", "reason_primary", "reason_detail", "pairs4",
                   "label_forest", "label_other", "observations", "clear_dates", "all_dates"]
    write_table("p08_france_exclusion_520.csv", fields_excl, excl_rows)
    chk.eq("T13.exclusion_rows", len(excl_rows), 520, "exclusion table 520 unique rows")
    chk.eq("T13.exclusion_unique_rois", len(set(r["roi"] for r in excl_rows)), 520, "520 unique ROI in exclusion table")
    chk.eq("T13.keep_excluded_counts",
           {"keep": sum(r["keep"] for r in excl_rows), "excluded": sum(1 - r["keep"] for r in excl_rows)},
           {"keep": 420, "excluded": 100}, "420 keep + 100 excluded")
    rc = Counter(r["reason_primary"] for r in excl_rows if not r["keep"])
    chk.eq("T13.reason_primary_counts", dict(rc),
           {"BASE_INCOMPLETE_NO_REFERENCE": 13, "NO_QUALIFYING_PAIR": 83, "EMPTY_COMMON_SUPPORT": 4},
           "excluded primary reasons 13 + 83 + 4 = 100")
    empty_rois = sorted(r["roi"] for r in excl_rows if r["reason_primary"] == "EMPTY_COMMON_SUPPORT")
    chk.eq("T13.empty_common_roi_list", empty_rois, sorted(EMPTY_COMMON_ROIS),
           "4 pairs4=1 but empty common intersection ROIs match gpt §3.1")
    chk.eq("T13.excluded_base_seasons_dist",
           dict(Counter(r["base_seasons"] for r in excl_rows if r["keep"] == 0 and r["reason_primary"] == "BASE_INCOMPLETE_NO_REFERENCE")),
           {3: 11, 2: 2}, "13 base-incomplete excluded ROIs: 11 with 3 seasons, 2 with 2 seasons")
    chk.eq("T13.missing_pair_per_season", dict(missing_season_counter),
           {"DJF": 30, "MAM": 23, "JJA": 20, "SON": 34}, "missing pair counts per season 30/23/20/34")
    chk.eq("T13.missing_no_reference_per_season", dict(no_ref_counter),
           {"DJF": 3, "MAM": 3, "JJA": 7, "SON": 2}, "missing because no reference per season 3/3/7/2")
    chk.eq("T13.base_none_per_season", dict(base_none_counter),
           {"DJF": 3, "MAM": 3, "JJA": 7, "SON": 2}, "base None per season 3/3/7/2")

    # ---------- pairs detail table + summary ----------
    pair_rows = []
    for i, roi in enumerate(rois):
        a = aud[roi]
        lf, lo = int(a["label_forest"]), int(a["label_other"])
        denom = lf + lo
        frac = (lf / denom) if denom > 0 else None
        grp = "420_keep" if roi in keep_set else "100_excluded"
        for k, m in enumerate(plans[roi]["multi"]):
            if m is None:
                continue
            cloud_date, ref_date = m[2], m[3]
            dc = datetime.strptime(cloud_date, "%Y%m%d")
            dr = datetime.strptime(ref_date, "%Y%m%d")
            assert int(cloud_date[4:6]) % 12 // 3 == k and int(ref_date[4:6]) % 12 // 3 == k
            delta = (dc - dr).days
            assert abs(delta) <= 30
            pair_rows.append({
                "roi": roi, "domain": a["domain"], "group": grp, "season": SEASONS[k],
                "multi_index": k, "cloud_date": cloud_date, "ref_date": ref_date,
                "abs_gap_days": abs(delta), "signed_gap_days": delta,
                "roi_forest_fraction": frac, "roi_forest_denominator": denom,
                "label_forest": lf, "label_other": lo,
            })
    fields_pairs = ["roi", "domain", "group", "season", "multi_index", "cloud_date", "ref_date",
                    "abs_gap_days", "signed_gap_days", "roi_forest_fraction", "roi_forest_denominator",
                    "label_forest", "label_other"]
    write_table("p08_france_multi_pairs.csv", fields_pairs, pair_rows)
    chk.eq("T13.multi_pairs_rows", len(pair_rows), 1973, "all non-null multi pairs = 1,973 (1680 keep + 293 excluded)")
    chk.eq("T13.multi_pairs_by_group",
           dict(Counter(r["group"] for r in pair_rows)), {"420_keep": 1680, "100_excluded": 293},
           "multi season pairs 1,680 keep / 293 excluded")

    summary_rows = []

    def add_row(group, scope, metric, value, unit, num=None, den=None, n_rois=None, notes=""):
        summary_rows.append({
            "group": group, "scope": scope, "metric": metric, "value": value, "unit": unit,
            "num": num, "den": den, "n_rois": n_rois, "notes": notes,
        })

    group_stats = {}
    for grp, keep_flag in (("420_keep", 1), ("100_excluded", 0)):
        g_rois = [r for r in excl_rows if r["keep"] == keep_flag]
        n = len(g_rois)
        fr_vals = []
        for r in g_rois:
            den = r["label_forest"] + r["label_other"]
            if den > 0:
                fr_vals.append(r["label_forest"] / den)
        fr_arr = np.asarray(fr_vals, dtype=np.float64)
        sum_lf = sum(r["label_forest"] for r in g_rois)
        sum_den = sum(r["label_forest"] + r["label_other"] for r in g_rois)
        depts = len(set(r["domain"] for r in g_rois))
        obs = sum(r["observations"] for r in g_rois)
        gpairs = [r for r in pair_rows if r["group"] == grp]
        gaps = np.asarray([r["abs_gap_days"] for r in gpairs], dtype=np.float64)
        roi_means = []
        for r in g_rois:
            vals = [x["abs_gap_days"] for x in gpairs if x["roi"] == r["roi"]]
            if vals:
                roi_means.append(float(np.mean(vals)))
        season_stats = {}
        for s in SEASONS:
            vals = [r["abs_gap_days"] for r in gpairs if r["season"] == s]
            miss = sum(1 for r in g_rois if SEASONS.index(s) >= 0 and plans[r["roi"]]["multi"][SEASONS.index(s)] is None)
            season_stats[s] = (vals, miss)
        season_equal_weight_mean = float(np.mean([np.mean(season_stats[s][0]) for s in SEASONS if season_stats[s][0]]))
        group_stats[grp] = dict(
            n=n, fr_n=len(fr_vals), fr_mean=float(np.mean(fr_arr) * 100.0),
            fr_median=float(np.median(fr_arr) * 100.0), pooled=float(sum_lf / sum_den * 100.0),
            depts=depts, obs=obs, npairs=len(gpairs), mean=float(np.mean(gaps)),
            q1=float(np.percentile(gaps, 25)), med=float(np.median(gaps)),
            q3=float(np.percentile(gaps, 75)), min=float(np.min(gaps)), max=float(np.max(gaps)),
            roi_then=float(np.mean(roi_means)), gt15=float(np.mean(gaps > 15) * 100.0),
            season_eq_mean=season_equal_weight_mean,
            signed_mean=float(np.mean([abs(r["signed_gap_days"]) * 0 + r["signed_gap_days"] for r in gpairs])),
            season=season_stats,
        )
        add_row(grp, "ALL", "n_rois", n, "count", n_rois=n)
        add_row(grp, "ALL", "n_rois_forest_fraction_valid", len(fr_vals), "count", n_rois=n)
        add_row(grp, "ALL", "roi_equal_weight_forest_mean_pct", float(np.mean(fr_arr) * 100.0), "%",
                num=float(np.sum(fr_vals)), den=len(fr_vals), n_rois=n)
        add_row(grp, "ALL", "roi_equal_weight_forest_median_pct", float(np.median(fr_arr) * 100.0), "%", n_rois=n)
        add_row(grp, "ALL", "pooled_forest_share_pct", float(sum_lf / sum_den * 100.0), "%",
                num=sum_lf, den=sum_den, n_rois=n)
        add_row(grp, "ALL", "department_years", depts, "count", n_rois=n)
        add_row(grp, "ALL", "observations", obs, "count", n_rois=n)
        add_row(grp, "ALL", "multi_season_pairs", len(gpairs), "count", n_rois=n)
        add_row(grp, "ALL", "mean_abs_gap_days", float(np.mean(gaps)), "days", n_rois=n)
        add_row(grp, "ALL", "q1_abs_gap_days", float(np.percentile(gaps, 25)), "days", n_rois=n)
        add_row(grp, "ALL", "median_abs_gap_days", float(np.median(gaps)), "days", n_rois=n)
        add_row(grp, "ALL", "q3_abs_gap_days", float(np.percentile(gaps, 75)), "days", n_rois=n)
        add_row(grp, "ALL", "min_abs_gap_days", float(np.min(gaps)), "days", n_rois=n)
        add_row(grp, "ALL", "max_abs_gap_days", float(np.max(gaps)), "days", n_rois=n)
        add_row(grp, "ALL", "roi_mean_then_group_mean_gap_days", float(np.mean(roi_means)), "days", n_rois=n)
        add_row(grp, "ALL", "gt15_share_pct", float(np.mean(gaps > 15) * 100.0), "%", n_rois=n)
        add_row(grp, "ALL", "season_equal_weight_mean_abs_gap_days", season_equal_weight_mean, "days", n_rois=n)
        add_row(grp, "ALL", "mean_signed_gap_days", group_stats[grp]["signed_mean"], "days", n_rois=n,
                notes="signed_gap = cloud_date - ref_date (days)")
        for si, s in enumerate(SEASONS):
            vals, miss = season_stats[s]
            arr = np.asarray(vals, dtype=np.float64)
            add_row(grp, s, "n_season_slots", n, "count", n_rois=n)
            add_row(grp, s, "n_pairs", len(vals), "count", n_rois=n)
            add_row(grp, s, "n_missing", miss, "count", n_rois=n)
            add_row(grp, s, "missing_rate_pct", miss / n * 100.0, "%", num=miss, den=n, n_rois=n)
            add_row(grp, s, "mean_abs_gap_days", float(np.mean(arr)), "days", n_rois=n)
            add_row(grp, s, "q1_abs_gap_days", float(np.percentile(arr, 25)), "days", n_rois=n)
            add_row(grp, s, "median_abs_gap_days", float(np.median(arr)), "days", n_rois=n)
            add_row(grp, s, "q3_abs_gap_days", float(np.percentile(arr, 75)), "days", n_rois=n)
            add_row(grp, s, "gt15_share_pct", float(np.mean(arr > 15) * 100.0), "%", n_rois=n)
    # contrast rows
    k_st, e_st = group_stats["420_keep"], group_stats["100_excluded"]
    contrasts = [
        ("roi_equal_weight_forest_mean_pct", "pp", k_st["fr_mean"] - e_st["fr_mean"]),
        ("roi_equal_weight_forest_median_pct", "pp", k_st["fr_median"] - e_st["fr_median"]),
        ("pooled_forest_share_pct", "pp", k_st["pooled"] - e_st["pooled"]),
        ("observations", "count", k_st["obs"] - e_st["obs"]),
        ("multi_season_pairs", "count", k_st["npairs"] - e_st["npairs"]),
        ("mean_abs_gap_days", "days", k_st["mean"] - e_st["mean"]),
        ("median_abs_gap_days", "days", k_st["med"] - e_st["med"]),
        ("q1_abs_gap_days", "days", k_st["q1"] - e_st["q1"]),
        ("q3_abs_gap_days", "days", k_st["q3"] - e_st["q3"]),
        ("roi_mean_then_group_mean_gap_days", "days", k_st["roi_then"] - e_st["roi_then"]),
        ("department_years", "count", k_st["depts"] - e_st["depts"]),
    ]
    for metric, unit, val in contrasts:
        add_row("contrast_420_minus_100", "ALL", metric, float(val), unit,
                notes="420_keep minus 100_excluded")
    fields_sum = ["group", "scope", "metric", "value", "unit", "num", "den", "n_rois", "notes"]
    write_table("p08_france_420_vs_100_summary.csv", fields_sum, summary_rows)

    def get_metric(group, scope, metric):
        rr = [r for r in summary_rows if r["group"] == group and r["scope"] == scope and r["metric"] == metric]
        assert len(rr) == 1, (group, scope, metric, len(rr))
        return float(rr[0]["value"])

    doc_ref_keep = {
        "roi_equal_weight_forest_mean_pct": 29.249, "roi_equal_weight_forest_median_pct": 15.948,
        "pooled_forest_share_pct": 29.826, "multi_season_pairs": 1680, "mean_abs_gap_days": 4.538,
        "q1_abs_gap_days": 2, "median_abs_gap_days": 3, "q3_abs_gap_days": 5,
        "roi_mean_then_group_mean_gap_days": 4.538,
    }
    doc_ref_excl = {
        "roi_equal_weight_forest_mean_pct": 20.988, "roi_equal_weight_forest_median_pct": 15.032,
        "pooled_forest_share_pct": 20.809, "multi_season_pairs": 293, "mean_abs_gap_days": 7.297,
        "q1_abs_gap_days": 3, "median_abs_gap_days": 5, "q3_abs_gap_days": 10,
        "roi_mean_then_group_mean_gap_days": 7.525,
    }
    doc_resid = 0.0
    for grp, ref in (("420_keep", doc_ref_keep), ("100_excluded", doc_ref_excl)):
        for metric, vref in ref.items():
            v = get_metric(grp, "ALL", metric)
            doc_resid = max(doc_resid, abs(v - vref))
    chk.close("T13.summary_vs_doc_rounding", doc_resid, 0.0006,
              "420 vs 100 summary values match gpt §3.2 table (3-decimal rounding tolerance)",
              {"max_abs_resid": doc_resid})
    chk.eq("T13.summary_fixed_counts",
           (get_metric("420_keep", "ALL", "department_years"), get_metric("420_keep", "ALL", "observations"),
            get_metric("420_keep", "ALL", "multi_season_pairs"),
            get_metric("100_excluded", "ALL", "department_years"),
            get_metric("100_excluded", "ALL", "observations"),
            get_metric("100_excluded", "ALL", "multi_season_pairs")),
           (16.0, 16087.0, 1680.0, 14.0, 3557.0, 293.0),
           "department-years/observations/multi pairs: 16,16087,1680 / 14,3557,293")
    chk.eq("T13.summary_gap_range",
           (get_metric("420_keep", "ALL", "min_abs_gap_days"), get_metric("420_keep", "ALL", "max_abs_gap_days"),
            get_metric("100_excluded", "ALL", "min_abs_gap_days"), get_metric("100_excluded", "ALL", "max_abs_gap_days")),
           (2.0, 30.0, 2.0, 30.0), "both groups gap range 2-30 days")
    chk.eq("T13.summary_season_missing_counts",
           tuple(get_metric("100_excluded", s, "n_missing") for s in SEASONS), (30.0, 23.0, 20.0, 34.0),
           "excluded missing pair per season DJF/MAM/JJA/SON = 30/23/20/34")
    chk.eq("T13.summary_keep_season_missing_zero",
           tuple(get_metric("420_keep", s, "n_missing") for s in SEASONS), (0.0, 0.0, 0.0, 0.0),
           "420 keep group has 0 missing pairs in every season")
    chk.close("T13.forest_mean_gap_8.26pp",
              abs(get_metric("420_keep", "ALL", "roi_equal_weight_forest_mean_pct") -
                  get_metric("100_excluded", "ALL", "roi_equal_weight_forest_mean_pct") - 8.26), 0.01,
              "ROI-equal-weight forest mean difference ~8.26 pp (gpt §3.2)")

    # ---------- department breakdown ----------
    dpt = defaultdict(lambda: [0, 0])
    for r in excl_rows:
        dpt[r["domain"]][0 if r["keep"] else 1] += 1
    chk.eq("T13.department_count", len(dpt), 16, "16 department-years")
    dept_rows = []
    dept_exact = {}
    for d in sorted(dpt):
        kn, en = dpt[d]
        dept_exact[d] = (kn, en)
        fracs_k = [r["label_forest"] / (r["label_forest"] + r["label_other"]) * 100.0
                   for r in excl_rows if r["domain"] == d and r["keep"] == 1 and
                   (r["label_forest"] + r["label_other"]) > 0]
        fracs_e = [r["label_forest"] / (r["label_forest"] + r["label_other"]) * 100.0
                   for r in excl_rows if r["domain"] == d and r["keep"] == 0 and
                   (r["label_forest"] + r["label_other"]) > 0]
        fk = float(np.mean(fracs_k)) if fracs_k else None
        fe = float(np.mean(fracs_e)) if fracs_e else None
        share_k = kn / 420.0 * 100.0
        share_e = en / 100.0 * 100.0
        dept_rows.append({
            "department_year": d, "n_total": kn + en, "keep_n": kn, "excluded_n": en,
            "keep_rate_pct": kn / (kn + en) * 100.0,
            "share_in_420_keep_pct": share_k, "share_in_100_excluded_pct": share_e,
            "share_diff_pp": share_k - share_e,
            "forest_frac_keep_mean_pct": fk, "forest_frac_excluded_mean_pct": fe,
            "forest_frac_diff_pp": (fk - fe) if (fk is not None and fe is not None) else None,
            "n_keep_forest_valid": len(fracs_k), "n_excl_forest_valid": len(fracs_e),
        })
    fields_dept = ["department_year", "n_total", "keep_n", "excluded_n", "keep_rate_pct",
                   "share_in_420_keep_pct", "share_in_100_excluded_pct", "share_diff_pp",
                   "forest_frac_keep_mean_pct", "forest_frac_excluded_mean_pct", "forest_frac_diff_pp",
                   "n_keep_forest_valid", "n_excl_forest_valid"]
    write_table("p08_france_department_breakdown.csv", fields_dept, dept_rows)
    chk.eq("T13.department_counts_exact", dept_exact, DEPT_REF,
           "16 department-year keep/excluded counts match gpt §3.2 exact list")
    chk.eq("T13.department_sums", (sum(v[0] for v in dept_exact.values()), sum(v[1] for v in dept_exact.values())),
           (420, 100), "department breakdown sums to 420 keep / 100 excluded")

    # ---------- 16 combinations + 5 levels ----------
    M = M3
    levels_pub = read_rows(F / "T3_FR_levels.csv")
    combos_pub = read_rows(F / "T3_FR_combinations.csv")
    hits_pub = read_rows(F / "T3_FR_hits.csv")
    # hits checks
    hits_checked = 0
    for r in hits_pub:
        k = int(r["n_cloudy"])
        mi = M.index(r["method"])
        v = r["hits"]
        x = A[("multi", str(k), v)]
        y = A[("anchor", str(k), v)]
        nsup = int(np.count_nonzero(x[:, 0, 0, 3]))
        psum = int(x[:, 0, 0, 3].sum())
        assert (nsup, psum) == (int(r["ROIs"]), int(r["pixels"])), r
        assert np.array_equal(x[..., 3], y[..., 3])
        assert np.array_equal(x[..., 0] + x[..., 2], y[..., 0] + y[..., 2])
        assert abs(avg_f1(x)[mi] - float(r["cloudy_F1"])) < 1e-7
        assert abs(avg_f1(y)[mi] - float(r["clear_F1"])) < 1e-7
        hits_checked += 1
    chk.eq("T13.hits_rows_checked", hits_checked, 33, "T3_FR_hits 33 rows: support, anchor masks, F1 verified")
    # algebra checks
    algebra_ok = True
    combo_sum_ok = True
    for k in range(5):
        x = A[("multi", str(k), "all")]
        combs = [j for j in range(16) if j.bit_count() == k]
        assert int(np.count_nonzero(x[:, 0, 0, 3])) == 420
        assert int(x[:, 0, 0, 3].sum()) == len(combs) * 2080204
        if not np.array_equal(sum(A[("multi_combo", str(j), "all")] for j in combs), x):
            combo_sum_ok = False
        if k > 0:
            for w in ("multi", "anchor"):
                once = A[(w, str(k), "once")]
                rep = A[(w, str(k), "repeat")] if k > 1 else 0
                if not np.array_equal(once + rep, A[(w, str(k), "any")]):
                    algebra_ok = False
            if not np.array_equal(A[("multi", str(k), "any")] + A[("multi", str(k), "none")], x):
                algebra_ok = False
    chk.eq("T13.combo_sum_equals_multi_level", combo_sum_ok, True,
           "sum of 16 multi_combo codes by bit_count equals multi k all matrix (all k)")
    chk.eq("T13.hits_algebra", algebra_ok, True, "once+repeat=any and any+none=all hold for all k")
    rep_k4 = [r for r in hits_pub if r["n_cloudy"] == "4" and r["hits"] == "repeat" and r["method"] == "A"][0]
    chk.eq("T13.k4_ge2_hits_positions", int(rep_k4["pixels"]), 2044237,
           "k=4 positions with >=2 hits = 2,044,237 (gpt §3.3)")
    # combo F1 verify published
    combo_f1_resid = 0.0
    for r in combos_pub:
        code = int(r["code"])
        x = A[("multi_combo", str(code), "all")]
        assert int(np.count_nonzero(x[:, 0, 0, 3])) == 420 and int(x[:, 0, 0, 3].sum()) == 2080204
        assert int(r["n_cloudy"]) == code.bit_count()
        v = avg_f1(x)
        for mi, m in enumerate(M):
            combo_f1_resid = max(combo_f1_resid, abs(v[mi] - float(r[m])))
    chk.close("T13.combination_F1_vs_T3", combo_f1_resid, 1e-9,
              "16-combination F1 recomputed from FR_grouped_counts matches T3_FR_combinations")
    # bootstrap on 420 supported ROI (same W for all combos/levels)
    x0 = A[("multi", "0", "all")]
    sup = np.flatnonzero(x0[:, 0, 0, 3] > 0)
    assert len(sup) == 420 and list(sup) == support0
    rng = np.random.default_rng(13)
    w = rng.multinomial(420, np.full(420, 1.0 / 420.0), size=5000)
    chk.eq("T13.bootstrap_shape", str(w.shape), "(5000, 420)", "ROI bootstrap weights 5000 x 420")
    level_pub_map = {(int(r["n_cloudy"]), r["method"]): r for r in levels_pub}
    combo_out_rows = []
    level_ci_resid = 0.0
    level_f1_resid = 0.0
    for k in range(5):
        x = A[("multi", str(k), "all")][sup]
        z = f1_calc((w @ x.reshape(420, -1).astype(np.float64)).reshape(5000, 3, 3, 4))
        z_mean = safe_mean_seed(z)
        for mi, m in enumerate(M):
            pub = level_pub_map[(k, m)]
            fval = float(avg_f1(x)[mi])
            nvalid = int(np.isfinite(z_mean[:, mi]).sum())
            lo = float(np.percentile(z_mean[:, mi], 2.5))
            hi = float(np.percentile(z_mean[:, mi], 97.5))
            level_f1_resid = max(level_f1_resid, abs(fval - float(pub["F1"])))
            level_ci_resid = max(level_ci_resid, abs(lo - float(pub["lo95"])), abs(hi - float(pub["hi95"])))
            ncomb = len([j for j in range(16) if j.bit_count() == k])
            seasons_lbl = "Clear" if k == 0 else ("DJF,MAM,JJA,SON" if k == 4 else f"ALL_COMBINATIONS_K{k}")
            combo_out_rows.append({
                "row_type": "level", "code": None, "n_cloudy": k, "seasons": seasons_lbl,
                "n_combinations": ncomb, "ROIs": 420, "unique_positions": 2080204,
                "position_evaluations": ncomb * 2080204,
                "method": m, "display_name": DISPLAY3[m], "F1_pct": fval,
                "lo95_pct": lo, "hi95_pct": hi, "n_boot": 5000, "n_valid": nvalid,
                "rng_seed": 13, "published_F1_pct": float(pub["F1"]),
                "published_lo95_pct": float(pub["lo95"]), "published_hi95_pct": float(pub["hi95"]),
                "F1_residual_pp": fval - float(pub["F1"]),
                "CI_max_abs_residual_pp": max(abs(lo - float(pub["lo95"])), abs(hi - float(pub["hi95"]))),
                "status": "PASS" if nvalid >= 4750 and abs(fval - float(pub["F1"])) <= 1e-9 and
                          max(abs(lo - float(pub["lo95"])), abs(hi - float(pub["hi95"]))) <= 1e-9 else "FAIL",
                "source_reference": "F/T3_FR_levels.csv",
            })
    for r in combos_pub:
        code = int(r["code"])
        x = A[("multi_combo", str(code), "all")][sup]
        z = f1_calc((w @ x.reshape(420, -1).astype(np.float64)).reshape(5000, 3, 3, 4))
        z_mean = safe_mean_seed(z)
        fvals = avg_f1(x)
        for mi, m in enumerate(M):
            nvalid = int(np.isfinite(z_mean[:, mi]).sum())
            lo = float(np.percentile(z_mean[:, mi], 2.5))
            hi = float(np.percentile(z_mean[:, mi], 97.5))
            pubf = float(r[m])
            combo_out_rows.append({
                "row_type": "combination", "code": code, "n_cloudy": int(r["n_cloudy"]),
                "seasons": r["seasons"], "n_combinations": 1, "ROIs": 420,
                "unique_positions": 2080204, "position_evaluations": 2080204,
                "method": m, "display_name": DISPLAY3[m], "F1_pct": float(fvals[mi]),
                "lo95_pct": lo, "hi95_pct": hi, "n_boot": 5000, "n_valid": nvalid,
                "rng_seed": 13, "published_F1_pct": pubf,
                "published_lo95_pct": None, "published_hi95_pct": None,
                "F1_residual_pp": float(fvals[mi] - pubf),
                "CI_max_abs_residual_pp": None,
                "status": "PASS" if nvalid >= 4750 and abs(fvals[mi] - pubf) <= 1e-9 else "FAIL",
                "source_reference": "F/T3_FR_combinations.csv",
            })
    fields_combo = ["row_type", "code", "n_cloudy", "seasons", "n_combinations", "ROIs",
                    "unique_positions", "position_evaluations", "method", "display_name",
                    "F1_pct", "lo95_pct", "hi95_pct", "n_boot", "n_valid", "rng_seed",
                    "published_F1_pct", "published_lo95_pct", "published_hi95_pct",
                    "F1_residual_pp", "CI_max_abs_residual_pp", "status", "source_reference"]
    write_table("p08_france_16combo_levels.csv", fields_combo, combo_out_rows)
    chk.eq("T13.combo_table_rows", len(combo_out_rows), 15 + 48, "16-combo/levels table: 15 level rows + 48 combo rows = 63")
    chk.close("T13.level_F1_vs_T3", level_f1_resid, 1e-9,
              "5-level F1 matches T3_FR_levels")
    chk.close("T13.level_CI_vs_T3", level_ci_resid, 1e-9,
              "5-level 420-ROI bootstrap 95% CI matches T3_FR_levels lo95/hi95")
    chk.eq("T13.combo_ci_nvalid_all", all(r["n_valid"] == 5000 for r in combo_out_rows), True,
           "all bootstrap CIs have n_valid=5000 (>=4750)")
    chk.eq("T13.combo_status_all_pass", all(r["status"] == "PASS" for r in combo_out_rows), True,
           "all combo/level status PASS")
    # k=0 combo CI equals level k=0 CI
    for mi, m in enumerate(M):
        lr = [r for r in combo_out_rows if r["row_type"] == "level" and r["n_cloudy"] == 0 and r["method"] == m][0]
        cr = [r for r in combo_out_rows if r["row_type"] == "combination" and r["code"] == 0 and r["method"] == m][0]
        assert abs(lr["F1_pct"] - cr["F1_pct"]) < 1e-12 and abs(lr["lo95_pct"] - cr["lo95_pct"]) < 1e-12
    chk.info("files", {
        "p08_france_exclusion_520.csv": len(excl_rows),
        "p08_france_420_vs_100_summary.csv": len(summary_rows),
        "p08_france_department_breakdown.csv": len(dept_rows),
        "p08_france_16combo_levels.csv": len(combo_out_rows),
        "p08_france_multi_pairs.csv": len(pair_rows),
    })
    chk.info("summary_doc_residual", doc_resid)
    chk.info("combo_f1_residual", combo_f1_resid)
    chk.info("level_f1_residual", level_f1_resid)
    chk.info("level_ci_residual", level_ci_resid)
    chk.finish("p08_checks.json")


if __name__ == "__main__":
    main()
