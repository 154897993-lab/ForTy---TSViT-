import csv, json, os

base = r"D:\zzzzz\Chong\第二周\项目工作区\p1_v17_revision\experiments"

print("================ TABLE 2 / TABLE 4 (test_20148, n=3) ================")
with open(os.path.join(base, r"phase5b_test20148_full\summary\table4_test20148_summary.csv"), encoding="utf-8-sig") as f:
    t4 = list(csv.DictReader(f))
methods_5b = []
for r in t4:
    if r["display_name"] not in methods_5b:
        methods_5b.append(r["display_name"])
def flt(x):
    return float(x) if x not in ("", None, "NA", "nan") else float("nan")

for m in methods_5b:
    d = {r["metric"]: (flt(r["mean_pct"]), flt(r["sd_pp"])) for r in t4 if r["display_name"] == m}
    s = f"{m:26s} | S0={d['S0'][0]:.2f}±{d['S0'][1]:.2f} | S1={d['S1'][0]:.2f}±{d['S1'][1]:.2f} | S2={d['S2'][0]:.2f}±{d['S2'][1]:.2f} | S3={d['S3'][0]:.2f}±{d['S3'][1]:.2f} | F={d['F_cloud'][0]:.2f}±{d['F_cloud'][1]:.2f}"
    if "SCG" in d:
        s += f" | SCG={d['SCG'][0]:.2f}±{d['SCG'][1]:.2f}"
    else:
        s += " | SCG=---"
    s += f" | M>0.9={d['M > 0.9'][0]:.2f}±{d['M > 0.9'][1]:.2f}"
    print(s)
    # 4-bin
    b_str = " | ".join([f"{b}={d[b][0]:.2f}±{d[b][1]:.2f}" for b in ["M <= 0.1", "0.1 < M <= 0.5", "0.5 < M <= 0.9", "M > 0.9"]])
    print(f"    bins: {b_str}")

# Check exact TENT vs BN-Recal unrounded diff
bn_list = [float(r["mean_pct"]) for r in t4 if "BN" in r["display_name"] and "Dual" not in r["display_name"] and r["metric"] == "F_cloud"]
tent_list = [float(r["mean_pct"]) for r in t4 if "TENT" in r["display_name"] and r["metric"] == "F_cloud"]
if bn_list and tent_list:
    bn, tent = bn_list[0], tent_list[0]
    print(f"TENT - BN-Recal F_cloud = {tent - bn:+.6f} pp (BN={bn:.6f}, TENT={tent:.6f})")

print("\n--- Phase 5C DualSup-Matched (E05) ---")
with open(os.path.join(base, r"phase5c_e05_retrain\summary\e05_3seed_test20148_summary.csv"), encoding="utf-8-sig") as f:
    for r in csv.DictReader(f):
        print(" ", r["metric"], f"{float(r['mean_pct']):.4f}±{float(r['sd_pp']):.4f}")

print("\n--- Phase 5D Dual-BN (E01) ---")
with open(os.path.join(base, r"phase5d_e01_dualbn\summary\phase5d_test20148_summary.csv"), encoding="utf-8-sig") as f:
    for r in csv.DictReader(f):
        print(" ", r["branch"], r["metric"], f"{float(r['mean_pct']):.4f}±{float(r['sd_pp']):.4f}")

print("\n================ STAGE B-3200 6-METHOD MERGED (Phase 5E) ================")
with open(os.path.join(base, r"phase5e_stageB3200_e05_g\summary\table_primary_2020_only.csv"), encoding="utf-8-sig") as f:
    p5e = list(csv.DictReader(f))

domains = ["all_S_valid", "all_S_cloud", "all_S_clear_in_cloudy", "all_S_ocm_cloud", "fixed_S_cloud"]
meths = ["Clear-Only", "Random-Erase", "DualSup", "DualSup-Matched", "CAC", "Oracle-Median"]

for w in ["design_weighted", "unweighted"]:
    print(f"\n--- 2020-only S arm ({w}) ---")
    for dom in domains:
        vals = []
        for m in meths:
            hit = [r for r in p5e if r["row_type"]=="metric" and r["domain"]==dom and r["cloud_bin"]=="all" and r["arm"]=="S" and r["weighting"]==w and r["method_or_contrast"]==m]
            vals.append(f"{m}={float(hit[0]['macro3_f1_mean_pct']):.2f}±{float(hit[0]['macro3_f1_sd_pct']):.2f}")
        print(f"  {dom:22s}: " + " | ".join(vals))
    for cb in ["5_20", "20_50", "50_100"]:
        vals = []
        for m in meths:
            hit = [r for r in p5e if r["row_type"]=="metric" and r["domain"]=="all_S_cloud" and r["cloud_bin"]==cb and r["arm"]=="S" and r["weighting"]==w and r["method_or_contrast"]==m]
            vals.append(f"{m}={float(hit[0]['macro3_f1_mean_pct']):.2f}±{float(hit[0]['macro3_f1_sd_pct']):.2f}")
        print(f"  SCL {cb:18s}: " + " | ".join(vals))

print("\n--- 2020-only S arm CONTRASTS ---")
contrasts = sorted({r["method_or_contrast"] for r in p5e if r["row_type"]=="contrast"})
print("Available contrasts:", contrasts)
for w in ["design_weighted", "unweighted"]:
    print(f"\n  [{w}]")
    for c in contrasts:
        row_s = f"  {c:28s}:"
        for dom in ["all_S_valid", "all_S_cloud", "all_S_clear_in_cloudy", "all_S_ocm_cloud"]:
            hit = [r for r in p5e if r["row_type"]=="contrast" and r["domain"]==dom and r["cloud_bin"]=="all" and r["arm"]=="S" and r["weighting"]==w and r["method_or_contrast"]==c]
            if not hit:
                continue
            r = hit[0]
            pt = float(r["point_diff_pp"])
            lo = float(r["design_95_low_pp"] if w=="design_weighted" else r["block_bootstrap95_low_pp"])
            hi = float(r["design_95_high_pp"] if w=="design_weighted" else r["block_bootstrap95_high_pp"])
            row_s += f" {dom}={pt:+.2f}[{lo:+.2f},{hi:+.2f}]"
        print(row_s)

print("\n--- 2020-only all_S_cloud 3-class P/R/F1 (DualSup-Matched & Random-Erase) ---")
for m in ["Random-Erase", "DualSup-Matched"]:
    for w in ["design_weighted", "unweighted"]:
        hit = [r for r in p5e if r["row_type"]=="metric" and r["domain"]=="all_S_cloud" and r["cloud_bin"]=="all" and r["arm"]=="S" and r["weighting"]==w and r["method_or_contrast"]==m][0]
        print(f"  {m:16s} {w:15s} | macro={float(hit['macro3_f1_mean_pct']):.2f} | "
              f"Nat {float(hit['class1_P_mean_pct']):.2f}±{float(hit['class1_P_sd_pct']):.2f} / {float(hit['class1_R_mean_pct']):.2f}±{float(hit['class1_R_sd_pct']):.2f} / {float(hit['class1_F1_mean_pct']):.2f}±{float(hit['class1_F1_sd_pct']):.2f} | "
              f"Pla {float(hit['class2_P_mean_pct']):.2f}±{float(hit['class2_P_sd_pct']):.2f} / {float(hit['class2_R_mean_pct']):.2f}±{float(hit['class2_R_sd_pct']):.2f} / {float(hit['class2_F1_mean_pct']):.2f}±{float(hit['class2_F1_sd_pct']):.2f} | "
              f"TC  {float(hit['class3_P_mean_pct']):.2f}±{float(hit['class3_P_sd_pct']):.2f} / {float(hit['class3_R_mean_pct']):.2f}±{float(hit['class3_R_sd_pct']):.2f} / {float(hit['class3_F1_mean_pct']):.2f}±{float(hit['class3_F1_sd_pct']):.2f}")

print("\n--- Fallback & Combined (Random-Erase & DualSup-Matched) ---")
for fn, tag in [(r"phase5e_stageB3200_e05_g\summary\table_fallback_2019_2021.csv", "FB"),
                (r"phase5e_stageB3200_e05_g\summary\table_combined_all_years.csv", "Comb")]:
    with open(os.path.join(base, fn), encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    for m in ["Random-Erase", "DualSup-Matched"]:
        for w in ["design_weighted", "unweighted"]:
            hit = [r for r in rows if r["row_type"]=="metric" and r["domain"]=="all_S_cloud" and r["cloud_bin"]=="all" and r["arm"]=="S" and r["weighting"]==w and r["method_or_contrast"]==m][0]
            print(f"  {tag:4s} {m:16s} {w:15s} | macro={float(hit['macro3_f1_mean_pct']):.2f} | "
                  f"Nat {float(hit['class1_P_mean_pct']):.2f}/{float(hit['class1_R_mean_pct']):.2f}/{float(hit['class1_F1_mean_pct']):.2f} | "
                  f"Pla {float(hit['class2_P_mean_pct']):.2f}/{float(hit['class2_R_mean_pct']):.2f}/{float(hit['class2_F1_mean_pct']):.2f} | "
                  f"TC  {float(hit['class3_P_mean_pct']):.2f}/{float(hit['class3_R_mean_pct']):.2f}/{float(hit['class3_F1_mean_pct']):.2f}")

print("\n--- Geometry Sensitivity (56 rows) ---")
with open(os.path.join(base, r"phase5e_stageB3200_e05_g\summary\table_geometry_sensitivity_SC.csv"), encoding="utf-8-sig") as f:
    grows = list(csv.DictReader(f))
for r in grows:
    print(f"  {r['sample']:11s} {r['domain']:13s} {r['term']:20s} n={r['n_slots']} val={float(r['value_pp']):+.4f} [{float(r['simultaneous95_low_pp']):+.4f},{float(r['simultaneous95_high_pp']):+.4f}] r={float(r['radius_pp']):.4f} in={r['point_inside']}/{r['interval_inside']} tol={r['tolerance_pp']}")
