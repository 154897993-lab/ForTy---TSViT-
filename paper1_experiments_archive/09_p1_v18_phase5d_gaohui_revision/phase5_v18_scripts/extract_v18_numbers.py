#!/usr/bin/env python3
"""Extract all exact v18 numbers from audited Phase 5B/5C/5D/5E + US_rerun + PASTIS files."""
import csv
import json
import os
import numpy as np

ROOT = r"D:\zzzzz\Chong\第二周\项目工作区\p1_v17_revision\experiments"
OUT = r"D:\zzzzz\Chong\第二周\项目工作区\p1_v17_revision\experiments\phase5_v18_scripts\v18_all_numbers.json"

out = {}

# 1. Fig 4a/4b/4c aggregated on test_20148
def agg_4a():
    rows = list(csv.DictReader(open(os.path.join(ROOT, r"phase5b_test20148_full\summary\fig4a_coverage_sweep_test20148.csv"), encoding="utf-8")))
    by = {}
    for r in rows:
        by.setdefault((r["model"], float(r["coverage"]), r["train_seed"]), []).append(float(r["forest_macro_f1"]) * 100.0)
    res = {}
    for (m, c, ts), vs in by.items():
        res.setdefault((m, c), []).append(float(np.mean(vs)))
    return {f"{m}|{c:.2f}": {"mean": float(np.mean(vs)), "sd": float(np.std(vs, ddof=1))} for (m, c), vs in sorted(res.items())}

def agg_4b():
    rows = list(csv.DictReader(open(os.path.join(ROOT, r"phase5b_test20148_full\summary\fig4b_opacity_sweep_test20148.csv"), encoding="utf-8")))
    by = {}
    for r in rows:
        by.setdefault((r["model"], float(r["opacity"]), r["train_seed"]), []).append(float(r["forest_macro_f1"]) * 100.0)
    res = {}
    for (m, a, ts), vs in by.items():
        res.setdefault((m, a), []).append(float(np.mean(vs)))
    return {f"{m}|{a:.2f}": {"mean": float(np.mean(vs)), "sd": float(np.std(vs, ddof=1))} for (m, a), vs in sorted(res.items())}

def agg_4c():
    rows = list(csv.DictReader(open(os.path.join(ROOT, r"phase5b_test20148_full\summary\fig4c_cac_grid_test20148.csv"), encoding="utf-8")))
    by = {}
    for r in rows:
        by.setdefault((float(r["coverage"]), float(r["opacity"])), []).append(float(r["forest_macro_f1"]) * 100.0)
    return {f"{c:.2f}|{a:.2f}": {"mean": float(np.mean(vs)), "sd": float(np.std(vs, ddof=1))} for (c, a), vs in sorted(by.items())}

out["fig4a"] = agg_4a()
out["fig4b"] = agg_4b()
out["fig4c"] = agg_4c()

print("=== FIG 4a key points (test_20148, S3 opacity=0.60) ===")
for m in ["Clear-Only", "Oracle-Median", "Random-Erase", "DualSup", "CAC"]:
    vals = [f"{int(c*100)}%={out['fig4a'][f'{m}|{c:.2f}']['mean']:.2f}" for c in [0.2, 0.4, 0.6, 0.8]]
    print(f"  {m:15s}: " + ", ".join(vals))

print("=== FIG 4b key points (test_20148, cov=0.40 F_cloud) ===")
for m in ["Clear-Only", "Oracle-Median", "Random-Erase", "DualSup", "CAC"]:
    vals = [f"a={a:.2f}:{out['fig4b'][f'{m}|{a:.2f}']['mean']:.2f}" for a in [0.25, 0.45, 0.60, 0.75, 0.90]]
    print(f"  {m:15s}: " + ", ".join(vals))

print("=== FIG 4c corners (test_20148, CAC S3) ===")
for k in ["0.20|0.25", "0.40|0.60", "0.80|0.90"]:
    print(f"  {k}: {out['fig4c'][k]['mean']:.2f} +- {out['fig4c'][k]['sd']:.2f}")

# 2. Phase 5E Stage B-3200 primary, fallback, combined, geometry
p5e = os.path.join(ROOT, r"phase5e_stageB3200_e05_g\summary")
p5e_prim = {}
with open(os.path.join(p5e, "table_primary_2020_only.csv"), encoding="utf-8") as f:
    for r in csv.DictReader(f):
        if r["arm"] != "S":
            continue
        k = f"{r['row_type']}|{r['domain']}|{r['cloud_bin']}|{r['weighting']}|{r['method_or_contrast']}"
        p5e_prim[k] = r
out["stageB_5e_primary"] = p5e_prim

print("\n=== Stage B-3200 5E all_S_cloud P/R/F1 (DualSup-Matched & Random-Erase) ===")
for m in ["DualSup-Matched", "Random-Erase"]:
    for w in ["design_weighted", "unweighted"]:
        r = p5e_prim[f"metric|all_S_cloud|all|{w}|{m}"]
        print(
            f"  {m:15s} {w[:2]}: macro={float(r['macro3_f1_mean_pct']):.2f}+-{float(r['macro3_f1_sd_pct']):.2f} | "
            f"Nat={float(r['class1_P_mean_pct']):.2f}+-{float(r['class1_P_sd_pct']):.2f}/"
            f"{float(r['class1_R_mean_pct']):.2f}+-{float(r['class1_R_sd_pct']):.2f}/"
            f"{float(r['class1_F1_mean_pct']):.2f}+-{float(r['class1_F1_sd_pct']):.2f} | "
            f"Plt={float(r['class2_P_mean_pct']):.2f}+-{float(r['class2_P_sd_pct']):.2f}/"
            f"{float(r['class2_R_mean_pct']):.2f}+-{float(r['class2_R_sd_pct']):.2f}/"
            f"{float(r['class2_F1_mean_pct']):.2f}+-{float(r['class2_F1_sd_pct']):.2f} | "
            f"TC={float(r['class3_P_mean_pct']):.2f}+-{float(r['class3_P_sd_pct']):.2f}/"
            f"{float(r['class3_R_mean_pct']):.2f}+-{float(r['class3_R_sd_pct']):.2f}/"
            f"{float(r['class3_F1_mean_pct']):.2f}+-{float(r['class3_F1_sd_pct']):.2f}"
        )

print("\n=== Stage B-3200 5E Fallback & Combined (DualSup-Matched & Random-Erase) ===")
for fn in ["table_fallback_2019_2021.csv", "table_combined_all_years.csv"]:
    print("  --", fn)
    with open(os.path.join(p5e, fn), encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["row_type"] == "metric" and r["arm"] == "S" and r["domain"] == "all_S_cloud" and r["cloud_bin"] == "all" and r["method_or_contrast"] in ("DualSup-Matched", "Random-Erase"):
                print(
                    f"    {r['method_or_contrast']:15s} {r['weighting'][:2]}: macro={float(r['macro3_f1_mean_pct']):.2f} | "
                    f"Nat={float(r['class1_P_mean_pct']):.2f}/{float(r['class1_R_mean_pct']):.2f}/{float(r['class1_F1_mean_pct']):.2f} | "
                    f"Plt={float(r['class2_P_mean_pct']):.2f}/{float(r['class2_R_mean_pct']):.2f}/{float(r['class2_F1_mean_pct']):.2f} | "
                    f"TC={float(r['class3_P_mean_pct']):.2f}/{float(r['class3_R_mean_pct']):.2f}/{float(r['class3_F1_mean_pct']):.2f}"
                )

# 3. Positive support check in table_primary_2020_only.csv vs old Table 5 (check n_sites vs positive_sites!)
print("\n=== Stage B-3200 5E summary_stats.json keys & positive support ===")
ss = json.load(open(os.path.join(p5e, "summary_stats.json"), encoding="utf-8"))
for k in ["positive_support", "registered_counts", "domain_support_counts", "counts"]:
    if k in ss:
        print(" ", k, ss[k])

# 4. E05 3-class P/R/F1 & 8-class P/R/F1 on test_20148
e05_paths = [
    os.path.join(ROOT, r"phase5b_test20148_full\results\wave1\models\E05_s13\eval_summary.json"),
    os.path.join(ROOT, r"phase5c_e05_retrain\E05\seed14\test20148_eval\eval_summary.json"),
    os.path.join(ROOT, r"phase5c_e05_retrain\E05\seed15\test20148_eval\eval_summary.json"),
]
print("\n=== E05 DualSup-Matched test_20148 3-class P/R/F1 ===")
e05_cls = {}
for sc_mode in ["S0", "F_cloud"]:
    for cname in ["natural", "planted", "tree_crops"]:
        ps, rs, fs = [], [], []
        for p in e05_paths:
            d = json.load(open(p, encoding="utf-8"))
            if sc_mode == "S0":
                c = d["scenarios"]["S0"]["classes"][cname]
                ps.append(c["ua"] * 100); rs.append(c["pa"] * 100); fs.append(c["f1"] * 100)
            else:
                klist = [k for k in d["scenarios"] if k.startswith(("S1_", "S2_", "S3_"))]
                ps.append(np.mean([d["scenarios"][k]["classes"][cname]["ua"] * 100 for k in klist]))
                rs.append(np.mean([d["scenarios"][k]["classes"][cname]["pa"] * 100 for k in klist]))
                fs.append(np.mean([d["scenarios"][k]["classes"][cname]["f1"] * 100 for k in klist]))
        e05_cls[f"{sc_mode}|{cname}"] = {
            "P_mean": float(np.mean(ps)), "P_sd": float(np.std(ps, ddof=1)),
            "R_mean": float(np.mean(rs)), "R_sd": float(np.std(rs, ddof=1)),
            "F1_mean": float(np.mean(fs)), "F1_sd": float(np.std(fs, ddof=1)),
        }
        print(f"  {sc_mode:8s} {cname:10s}: P={np.mean(ps):.2f}+-{np.std(ps,ddof=1):.2f} R={np.mean(rs):.2f}+-{np.std(rs,ddof=1):.2f} F1={np.mean(fs):.2f}+-{np.std(fs,ddof=1):.2f}")
out["e05_test20148_3class"] = e05_cls

# 5. E01 Dual-BN clean_bn & cloud_bn 3-class P/R/F1 on test_20148
print("\n=== E01 Dual-BN test_20148 3-class P/R/F1 (clean_bn) ===")
e01_cls = {}
for br in ["clean_bn", "cloud_bn"]:
    sub = "" if br == "clean_bn" else "cloud_bn"
    paths = [os.path.join(ROOT, f"phase5d_e01_dualbn\\E01\\seed{s}\\test20148_eval", sub, "eval_summary.json") for s in [13, 14, 15]]
    for sc_mode in ["S0", "F_cloud"]:
        for cname in ["natural", "planted", "tree_crops"]:
            ps, rs, fs = [], [], []
            for p in paths:
                d = json.load(open(p, encoding="utf-8"))
                if sc_mode == "S0":
                    c = d["scenarios"]["S0"]["classes"][cname]
                    ps.append(c["ua"] * 100); rs.append(c["pa"] * 100); fs.append(c["f1"] * 100)
                else:
                    klist = [k for k in d["scenarios"] if k.startswith(("S1_", "S2_", "S3_"))]
                    ps.append(np.mean([d["scenarios"][k]["classes"][cname]["ua"] * 100 for k in klist]))
                    rs.append(np.mean([d["scenarios"][k]["classes"][cname]["pa"] * 100 for k in klist]))
                    fs.append(np.mean([d["scenarios"][k]["classes"][cname]["f1"] * 100 for k in klist]))
            e01_cls[f"{br}|{sc_mode}|{cname}"] = {
                "P_mean": float(np.mean(ps)), "P_sd": float(np.std(ps, ddof=1)),
                "R_mean": float(np.mean(rs)), "R_sd": float(np.std(rs, ddof=1)),
                "F1_mean": float(np.mean(fs)), "F1_sd": float(np.std(fs, ddof=1)),
            }
            if br == "clean_bn":
                print(f"  {sc_mode:8s} {cname:10s}: P={np.mean(ps):.2f}+-{np.std(ps,ddof=1):.2f} R={np.mean(rs):.2f}+-{np.std(rs,ddof=1):.2f} F1={np.mean(fs):.2f}+-{np.std(fs,ddof=1):.2f}")
out["e01_test20148_3class"] = e01_cls

# 6. Check TENT - BN-Recal exact unrounded diff on test_20148
t4 = {}
with open(os.path.join(ROOT, r"phase5b_test20148_full\summary\table4_test20148_summary.csv"), encoding="utf-8") as f:
    for r in csv.DictReader(f):
        if r["n_seeds"] != "0":
            t4[(r["method"], r["metric"])] = float(r["mean_pct"])
tent_diff = t4[("TENT-Episodic (E13 TENT-post)", "F_cloud")] - t4[("BN-Recal (E13 BN-only)", "F_cloud")]
print(f"\nTENT - BN-Recal F_cloud on test_20148: {tent_diff:+.6f} pp")
out["tent_minus_bn_test20148_pp"] = tent_diff

os.makedirs(os.path.dirname(OUT), exist_ok=True)
json.dump(out, open(OUT, "w", encoding="utf-8"), indent=2)
print("Saved", OUT)
