#!/usr/bin/env python
"""Generate regenerated v18 vector figures (Fig. 4, Fig. 5, Fig. 6) in paper_v18_final/figures/.

Reads ONLY audited Phase 1 & Phase 5B/5C/5D/5E summary CSVs.
All 160K ForTy figures (Fig. 4a/b/c/d and Fig. 5a/b) use formal test_20148 (n=3 seeds).
Fig. 6 uses the merged 6-method Stage B-3200 Phase 5E summaries (14 S/C geometry terms).
"""
from __future__ import annotations

import csv
import os
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np

EXP_BASE = r"D:\zzzzz\Chong\第二周\项目工作区\p1_v17_revision\experiments"
P1_TABS = os.path.join(EXP_BASE, "phase1_offline_recalc", "tables")
P5B_SUM = os.path.join(EXP_BASE, "phase5b_test20148_full", "summary")
P5C_SUM = os.path.join(EXP_BASE, "phase5c_e05_retrain", "summary")
P5D_SUM = os.path.join(EXP_BASE, "phase5d_e01_dualbn", "summary")
P5E_SUM = os.path.join(EXP_BASE, "phase5e_stageB3200_e05_g", "summary")

OUT_DIR = r"D:\zzzzz\Chong\第二周\项目工作区\p1_v17_revision\paper_v18_final\figures"
PREV_DIR = os.path.join(EXP_BASE, "phase5_v18_scripts")

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.2,
    "axes.titlesize": 8.8,
    "axes.labelsize": 8.2,
    "xtick.labelsize": 7.3,
    "ytick.labelsize": 7.3,
    "legend.fontsize": 6.8,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.7,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.03,
})

COLORS = {
    "Clear-Only": "#4D4D4D",
    "Oracle-Median": "#8C564B",
    "Random-Erase": "#9467BD",
    "DualSup": "#1F77B4",
    "DualSup-Matched": "#008B8B",
    "CAC": "#D9482B",
    "Dual-BN": "#2CA02C",
    "OCM-Median + Clear-Only": "#F2A541",
    "OCM-Median + CAC": "#B8860B",
    "BN-Recal": "#7F7F7F",
    "TENT-1step": "#17A9B5",
}
MARKERS = {
    "Clear-Only": "o",
    "Oracle-Median": "D",
    "Random-Erase": "^",
    "DualSup": "o",
    "DualSup-Matched": "v",
    "CAC": "s",
    "Dual-BN": "^",
    "OCM-Median + Clear-Only": "v",
    "OCM-Median + CAC": "P",
    "BN-Recal": "x",
    "TENT-1step": "+",
}
LINESTYLES = {
    "Clear-Only": "-",
    "Oracle-Median": "--",
    "Random-Erase": ":",
    "DualSup": "-",
    "DualSup-Matched": "--",
    "CAC": "-",
    "Dual-BN": "-.",
    "OCM-Median + Clear-Only": "-.",
    "OCM-Median + CAC": "-.",
    "BN-Recal": "--",
    "TENT-1step": ":",
}


def read_csv(path: str):
    with open(path, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def save_both(fig, filename: str):
    pdf_path = os.path.join(OUT_DIR, filename)
    fig.savefig(pdf_path, format="pdf")
    png_path = os.path.join(PREV_DIR, "_preview_" + filename.replace(".pdf", ".png"))
    fig.savefig(png_path, format="png", dpi=200)
    plt.close(fig)
    print(f"Wrote {pdf_path} ({os.path.getsize(pdf_path)} B) and preview {png_path}")


def make_fig04():
    """Fig. 4: Formal test_20148 cloud-stress analysis (n=3 seeds everywhere)."""
    f4a = read_csv(os.path.join(P5B_SUM, "fig4a_coverage_sweep_test20148.csv"))
    f4b = read_csv(os.path.join(P5B_SUM, "fig4b_opacity_sweep_test20148.csv"))
    f4c = read_csv(os.path.join(P5B_SUM, "fig4c_cac_grid_test20148.csv"))
    t4_5b = read_csv(os.path.join(P5B_SUM, "table4_test20148_summary.csv"))
    t4_5c = read_csv(os.path.join(P5C_SUM, "e05_3seed_test20148_summary.csv"))
    t4_5d = read_csv(os.path.join(P5D_SUM, "phase5d_test20148_summary.csv"))

    order = ["Clear-Only", "Oracle-Median", "Random-Erase", "DualSup", "CAC"]

    fig = plt.figure(figsize=(7.2, 7.65))
    gs = fig.add_gridspec(2, 2, hspace=0.44, wspace=0.28)
    axa = fig.add_subplot(gs[0, 0])
    axb = fig.add_subplot(gs[0, 1])
    axc = fig.add_subplot(gs[1, 0])
    axd = fig.add_subplot(gs[1, 1])

    # --- Panel (a): coverage sweep on test_20148 (S3, opacity 0.60) ---
    # Aggregate: mean over 3 cloud seeds per (model, coverage, train_seed), then mean/ddof=1 SD over 3 train seeds
    agg_a = defaultdict(lambda: defaultdict(list))
    for r in f4a:
        agg_a[(r["model"], float(r["coverage"]))][r["train_seed"]].append(float(r["forest_macro_f1"]) * 100.0)

    covs_a = sorted({float(r["coverage"]) for r in f4a})
    for name in order:
        xs, ys, sds = [], [], []
        for cov in covs_a:
            per_seed = [np.mean(v) for v in agg_a[(name, cov)].values()]
            xs.append(cov * 100.0)
            ys.append(float(np.mean(per_seed)))
            sds.append(float(np.std(per_seed, ddof=1)))
        x, y, sd = np.array(xs), np.array(ys), np.array(sds)
        axa.plot(x, y, ls=LINESTYLES[name], marker=MARKERS[name], ms=4.0,
                 lw=1.35, color=COLORS[name], label=name)
        axa.fill_between(x, y - sd, y + sd, color=COLORS[name], alpha=0.11, lw=0)
    axa.axvline(65, color="#555555", ls="--", lw=0.75)
    axa.text(66.2, 47.0, "training\ncoverage limit", fontsize=6.3, color="#444444", va="center")
    axa.set_xlabel("Cloud coverage (%)")
    axa.set_ylabel("Forest-type macro-F1 (%)")
    axa.set_title("(a) Two-season overlapping cloud, opacity 0.60", loc="left")
    axa.set_xlim(15, 85)
    axa.set_ylim(10, 78)
    axa.grid(axis="y", color="#DDDDDD", lw=0.5)
    axa.legend(loc="lower left", frameon=False, handlelength=2.0, borderaxespad=0.2)

    # --- Panel (b): opacity sweep on test_20148 (F_cloud across S1/S2/S3, coverage 40%) ---
    agg_b = defaultdict(lambda: defaultdict(list))
    for r in f4b:
        agg_b[(r["model"], float(r["opacity"]))][r["train_seed"]].append(float(r["forest_macro_f1"]) * 100.0)

    ops_b = sorted({float(r["opacity"]) for r in f4b})
    for name in order:
        xs, ys, sds = [], [], []
        for op in ops_b:
            per_seed = [np.mean(v) for v in agg_b[(name, op)].values()]
            xs.append(op)
            ys.append(float(np.mean(per_seed)))
            sds.append(float(np.std(per_seed, ddof=1)))
        x, y, sd = np.array(xs), np.array(ys), np.array(sds)
        axb.plot(x, y, ls=LINESTYLES[name], marker=MARKERS[name], ms=3.8,
                 lw=1.30, color=COLORS[name])
        axb.fill_between(x, y - sd, y + sd, color=COLORS[name], alpha=0.10, lw=0)
    for a in (0.35, 0.60, 0.85):
        axb.axvline(a, color="#777777", ls=":", lw=0.7)
    axb.text(0.36, 12.0, "training opacities", fontsize=6.3, color="#555555")
    axb.set_xlabel("Cloud opacity")
    axb.set_ylabel("Mean simulated-cloud macro-F1 (%)")
    axb.set_title("(b) Opacity sweep, coverage 40%", loc="left")
    axb.set_xlim(0.20, 0.95)
    axb.set_xticks(ops_b)
    axb.set_xticklabels([f"{a:.2f}" for a in ops_b])
    axb.set_ylim(10, 78)
    axb.grid(axis="y", color="#DDDDDD", lw=0.5)

    # --- Panel (c): coverage-opacity grid for CAC on test_20148 (fixed cloud_seed=20261201) ---
    agg_c = defaultdict(list)
    for r in f4c:
        agg_c[(float(r["coverage"]), float(r["opacity"]))].append(float(r["forest_macro_f1"]) * 100.0)
    covs_c = sorted({k[0] for k in agg_c})
    ops_c = sorted({k[1] for k in agg_c})
    mat = np.full((len(covs_c), len(ops_c)), np.nan)
    for i, c in enumerate(covs_c):
        for j, o in enumerate(ops_c):
            mat[i, j] = float(np.mean(agg_c[(c, o)]))
    im = axc.imshow(mat, origin="lower", aspect="auto", cmap="magma_r", vmin=60, vmax=72)
    axc.set_xticks(range(len(ops_c)))
    axc.set_xticklabels([f"{a:.2f}" for a in ops_c])
    axc.set_yticks(range(len(covs_c)))
    axc.set_yticklabels([f"{int(round(c * 100))}%" for c in covs_c])
    axc.set_xlabel("Cloud opacity")
    axc.set_ylabel("Cloud coverage")
    axc.set_title("(c) CAC on coverage–opacity grid", loc="left")
    for i in range(len(covs_c)):
        for j in range(len(ops_c)):
            v = mat[i, j]
            rr, gg, bb, _ = im.cmap(im.norm(v))
            lum = 0.2126 * rr + 0.7152 * gg + 0.0722 * bb
            axc.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=6.6,
                     color="white" if lum < 0.42 else "black")
    cbar = fig.colorbar(im, ax=axc, fraction=0.046, pad=0.035)
    cbar.set_label("CAC macro-F1 (%)", fontsize=7.2)
    cbar.ax.tick_params(labelsize=6.6)

    # --- Panel (d): mask-intensity bins on formal test_20148 (ALL n=3 seeds) ---
    bin_order = ["M <= 0.1", "0.1 < M <= 0.5", "0.5 < M <= 0.9", "M > 0.9"]
    bin_labels = ["≤0.1", "0.1–0.5", "0.5–0.9", ">0.9"]

    bin_data = {}
    name_map_5b = {
        "DualSup": "DualSup",
        "CAC": "CAC",
        "OCM-Median + CAC (E11)": "OCM-Median + CAC",
        "OCM-Median + Clear-Only (E10)": "OCM-Median + Clear-Only",
        "BN-Recal (E13 BN-only)": "BN-Recal",
        "TENT-Episodic (E13 TENT-post)": "TENT-1step",
    }
    for r in t4_5b:
        canon = name_map_5b.get(r["display_name"])
        if canon and r["metric"] in bin_order:
            bin_data[(canon, r["metric"])] = (float(r["mean_pct"]), float(r["sd_pp"]))
    for r in t4_5c:
        if r["metric"] in bin_order:
            bin_data[("DualSup-Matched", r["metric"])] = (float(r["mean_pct"]), float(r["sd_pp"]))
    for r in t4_5d:
        if r["branch"] == "clean_bn" and r["metric"] in bin_order:
            bin_data[("Dual-BN", r["metric"])] = (float(r["mean_pct"]), float(r["sd_pp"]))

    bin_methods = [
        "DualSup", "DualSup-Matched", "CAC", "Dual-BN",
        "OCM-Median + CAC", "OCM-Median + Clear-Only", "BN-Recal", "TENT-1step",
    ]
    x = np.arange(len(bin_order))
    for name in bin_methods:
        y = np.array([bin_data[(name, b)][0] for b in bin_order])
        sd = np.array([bin_data[(name, b)][1] for b in bin_order])
        axd.plot(x, y, ls=LINESTYLES[name], marker=MARKERS[name], ms=4.0,
                 lw=1.25, color=COLORS[name], label=name)
        axd.fill_between(x, y - sd, y + sd, color=COLORS[name], alpha=0.10, lw=0)

    axd.set_xticks(x)
    axd.set_xticklabels(bin_labels)
    axd.set_xlabel("Simulated mask intensity bin ($M$)")
    axd.set_ylabel("Forest-type macro-F1 (%)")
    axd.set_title("(d) Accuracy by simulated mask intensity", loc="left")
    axd.set_ylim(20, 74)
    axd.grid(axis="y", color="#DDDDDD", lw=0.5)
    axd.legend(loc="upper center", bbox_to_anchor=(0.45, -0.23), ncol=4,
               frameon=False, fontsize=6.1, columnspacing=0.9, handlelength=1.8,
               labelspacing=0.35, borderaxespad=0.2)

    fig.subplots_adjust(left=0.08, right=0.97, top=0.96, bottom=0.18)
    save_both(fig, "fig04_cloud_stress_160k.pdf")


def make_fig05():
    """Fig. 5: Formal test_20148 class-level error structure and latency-accuracy trade-off."""
    rows = read_csv(os.path.join(P1_TABS, "p03_test20148_class_scores.csv"))
    fp = read_csv(os.path.join(P1_TABS, "p03_test20148_fp_sources.csv"))
    lat = read_csv(os.path.join(P1_TABS, "p01_fig5_latency_160k.csv"))
    t4_5b = read_csv(os.path.join(P5B_SUM, "table4_test20148_summary.csv"))

    # Formal test_20148 F_cloud for the 5 timed checkpoints
    test_fcloud = {}
    map_5b = {
        "Clear-Only": "Clear-Only",
        "CAC": "CAC",
        "Oracle-Median": "Oracle-Median",
        "OCM-Median + Clear-Only (E10)": "OCM-Median + Clear-Only",
        "OCM-Median + CAC (E11)": "OCM-Median + CAC",
    }
    for r in t4_5b:
        if r["metric"] == "F_cloud" and r["display_name"] in map_5b:
            test_fcloud[map_5b[r["display_name"]]] = float(r["mean_pct"])

    focal = ["Clear-Only", "DualSup", "CAC"]
    classes = [("natural", "Natural"), ("planted", "Planted"), ("tree_crops", "Tree crops")]

    fig = plt.figure(figsize=(7.2, 3.30))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.55, 1.0, 1.18], wspace=0.42)
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])
    ax3 = fig.add_subplot(gs[0, 2])

    # (a1) per-class forest F1
    width = 0.115
    xbase = np.arange(len(classes))
    offsets = {
        ("Clear-Only", "S0"): -2.5, ("Clear-Only", "F_cloud"): -1.5,
        ("DualSup", "S0"): -0.5, ("DualSup", "F_cloud"): 0.5,
        ("CAC", "S0"): 1.5, ("CAC", "F_cloud"): 2.5,
    }
    for model in focal:
        for scene, hatch, alpha in (("S0", "///", 0.42), ("F_cloud", "", 0.90)):
            vals, errs = [], []
            for cid, _ in classes:
                hit = [r for r in rows if r["row_type"] == "model_summary"
                       and r["display_name"] == model and r["scene"] == scene
                       and r["class_name"] == cid]
                vals.append(float(hit[0]["F1_pct"]) if hit else np.nan)
                errs.append(float(hit[0]["F1_sd_pp"]) if hit else np.nan)
            pos = xbase + offsets[(model, scene)] * (width / 2.0)
            ax1.bar(pos, vals, width=width, color=COLORS[model], alpha=alpha,
                    edgecolor=COLORS[model], linewidth=0.7, hatch=hatch)
            if scene == "F_cloud":
                ax1.errorbar(pos, vals, yerr=errs, fmt="none", ecolor="#222222",
                             elinewidth=0.55, capsize=1.4, capthick=0.55)
    ax1.set_xticks(xbase)
    ax1.set_xticklabels([c[1] for c in classes])
    ax1.set_ylabel("Forest F1 (%)")
    ax1.set_ylim(0, 100)
    ax1.grid(axis="y", color="#DDDDDD", lw=0.5)
    ax1.set_axisbelow(True)
    ax1.set_title("Forest-class F1", fontsize=8.0, loc="left")
    handles = [plt.Rectangle((0, 0), 1, 1, facecolor=COLORS[m], edgecolor=COLORS[m], alpha=0.85)
               for m in focal]
    handles += [plt.Rectangle((0, 0), 1, 1, facecolor="white", edgecolor="#333333", hatch="///")]
    ax1.legend(handles, ["Clear-Only", "DualSup", "CAC", "Clear ref. (hatched)"],
               loc="upper center", bbox_to_anchor=(0.50, -0.22), ncol=2, frameon=False,
               fontsize=6.0, columnspacing=0.8, handlelength=1.2, labelspacing=0.25)

    # (a2) non-forest false-positive source rates
    nf_order = ["other_veg", "built", "water", "ice", "bare"]
    nf_labels = ["Other\nvegetation", "Built", "Water", "Ice", "Bare\nground"]
    w = 0.25
    x = np.arange(len(nf_order))
    for k, model in enumerate(focal):
        vals = []
        for cid in nf_order:
            hit = [r for r in fp if r["row_type"] == "negative_class_fp"
                   and r["display_name"] == model and r["truth_name"] == cid]
            vals.append(float(hit[0]["source_rate_pct"]) if hit else np.nan)
        ax2.bar(x + (k - 1) * w, vals, width=w, color=COLORS[model],
                edgecolor=COLORS[model], alpha=0.86)
    ax2.set_yscale("log")
    ax2.set_ylim(0.05, 10)
    ax2.set_xticks(x)
    ax2.set_xticklabels(nf_labels, fontsize=6.2)
    ax2.set_ylabel("Non-forest→forest source rate (%)")
    ax2.grid(axis="y", which="both", color="#DDDDDD", lw=0.45)
    ax2.set_axisbelow(True)
    ax2.set_title("Non-forest FP source rate", fontsize=8.0, loc="left")

    # (b) formal test_20148 F_cloud vs single-tile median latency
    lat_map = {
        "A": "Clear-Only", "CAC": "CAC", "Oracle-R+A": "Oracle-Median",
        "OCM-R+A": "OCM-Median + Clear-Only", "OCM-R+CAC": "OCM-Median + CAC",
    }
    label_offsets = {
        "Clear-Only": (7, -8, "left"),
        "CAC": (7, 7, "left"),
        "Oracle-Median": (-7, -11, "right"),
        "OCM-Median + Clear-Only": (-7, -11, "right"),
        "OCM-Median + CAC": (-7, 7, "right"),
    }
    for r in lat:
        name = lat_map[r["model_id"]]
        xval = float(r["latency_batch1_p50_ms"])
        yval = test_fcloud[name]
        col = COLORS[name]
        ax3.scatter([xval], [yval], s=34, color=col, edgecolor="white", linewidth=0.6, zorder=3)
        dx, dy, ha = label_offsets[name]
        ax3.annotate(name, xy=(xval, yval), xytext=(dx, dy), textcoords="offset points",
                     fontsize=5.8, color="#222222", ha=ha)
    ax3.set_xscale("log")
    ax3.set_xlim(1.35, 82)
    ax3.set_xticks([2, 5, 10, 20, 50])
    ax3.set_xticklabels(["2", "5", "10", "20", "50"])
    ax3.xaxis.set_minor_formatter(mticker.NullFormatter())
    ax3.set_ylim(42, 76)
    ax3.set_xlabel("Single-tile latency (ms, log scale)")
    ax3.set_ylabel("Test macro-F1 (%)")
    ax3.grid(True, which="major", color="#E2E2E2", lw=0.5)
    ax3.set_axisbelow(True)
    ax3.set_title("Accuracy vs. latency", fontsize=8.0, loc="left")

    fig.text(0.085, 0.985, "(a)", fontsize=9.2, fontweight="bold", ha="left", va="top")
    fig.text(0.665, 0.985, "(b)", fontsize=9.2, fontweight="bold", ha="left", va="top")
    fig.subplots_adjust(left=0.075, right=0.985, top=0.87, bottom=0.28, wspace=0.45)
    save_both(fig, "fig05_class_and_efficiency_160k.pdf")


def make_fig06():
    """Fig. 6: Merged 6-method Stage B-3200 real-cloud ForTy evaluation (Phase 5E)."""
    primary = read_csv(os.path.join(P5E_SUM, "table_primary_2020_only.csv"))
    geom = read_csv(os.path.join(P5E_SUM, "table_geometry_sensitivity_SC.csv"))
    assert len(geom) == 56, f"Expected 56 geometry rows, got {len(geom)}"

    order6 = ["Clear-Only", "Random-Erase", "DualSup", "DualSup-Matched", "CAC", "Oracle-Median"]
    domain_order = ["all_S_clear_in_cloudy", "all_S_valid", "all_S_cloud", "all_S_ocm_cloud"]
    domain_labels = {
        "all_S_clear_in_cloudy": "Clear in cloudy",
        "all_S_valid": "Whole cloudy\nscene",
        "all_S_cloud": "SCL cloud+\nshadow",
        "all_S_ocm_cloud": "OCM cloud+\nshadow",
    }
    support_sites = {
        "all_S_clear_in_cloudy": "2,317 sites",
        "all_S_valid": "3,197 sites",
        "all_S_cloud": "3,197 sites",
        "all_S_ocm_cloud": "3,195 sites",
    }

    def metric(domain, binv, method, col):
        for r in primary:
            if (r["row_type"] == "metric" and r["domain"] == domain and r["cloud_bin"] == binv
                    and r["arm"] == "S" and r["method_or_contrast"] == method
                    and r["weighting"] == "design_weighted"):
                return float(r[col])
        raise KeyError((domain, binv, method, col))

    def contrast(domain, name):
        for r in primary:
            if (r["row_type"] == "contrast" and r["domain"] == domain and r["cloud_bin"] == "all"
                    and r["arm"] == "S" and r["method_or_contrast"] == name
                    and r["weighting"] == "design_weighted"):
                return float(r["point_diff_pp"])
        raise KeyError((domain, name))

    fig = plt.figure(figsize=(7.35, 8.65))
    outer = fig.add_gridspec(2, 2, height_ratios=[1.02, 1.72], width_ratios=[1.38, 1.05],
                             hspace=0.44, wspace=0.52)
    axa = fig.add_subplot(outer[0, :])
    subb = outer[1, 0].subgridspec(2, 1, hspace=0.60)
    axb1 = fig.add_subplot(subb[0])
    axb2 = fig.add_subplot(subb[1])
    axc = fig.add_subplot(outer[1, 1])

    # --- Panel (a): 6-method grouped bars across 4 domains ---
    x = np.arange(len(domain_order), dtype=float)
    width = 0.132
    offsets = (np.arange(6) - 2.5) * width
    bar_handles = []
    for mi, meth in enumerate(order6):
        means = [metric(d, "all", meth, "macro3_f1_mean_pct") for d in domain_order]
        sds = [metric(d, "all", meth, "macro3_f1_sd_pct") for d in domain_order]
        axa.bar(x + offsets[mi], means, width=width * 0.90, color=COLORS[meth],
                edgecolor="white", linewidth=0.3,
                yerr=sds, error_kw=dict(ecolor="#333333", lw=0.6, capsize=1.3),
                label=meth, zorder=3)
        bar_handles.append(Patch(facecolor=COLORS[meth], edgecolor="white", label=meth))
        for xx, yy, sd in zip(x + offsets[mi], means, sds):
            if meth in ("Clear-Only", "CAC"):
                axa.text(xx, yy + sd + 0.8, f"{yy:.1f}", ha="center", va="bottom",
                         fontsize=5.6, color="#252525")

    gain_scl = contrast("all_S_cloud", "CAC-Clear-Only")
    gain_ocm = contrast("all_S_ocm_cloud", "CAC-Clear-Only")
    for di, gval, ypos in [(2, gain_scl, 77.5), (3, gain_ocm, 77.5)]:
        x0 = x[di] + offsets[0]
        x1 = x[di] + offsets[4]
        axa.annotate("", xy=(x1, ypos), xytext=(x0, ypos),
                     arrowprops=dict(arrowstyle="<->", lw=0.8, color="#164A5E",
                                     shrinkA=0, shrinkB=0))
        axa.text((x0 + x1) / 2, ypos + 1.0, f"+{gval:.2f} pp", ha="center", va="bottom",
                 fontsize=6.4, color="#164A5E", fontweight="bold")

    axa.set_xticks(x)
    axa.set_xticklabels([domain_labels[d] + "\n" + support_sites[d] for d in domain_order],
                        fontsize=6.9)
    axa.set_ylabel("Forest-type macro-F1 (%)")
    axa.set_ylim(0, 102)
    axa.set_yticks(np.arange(0, 101, 20))
    axa.grid(axis="y", color="#DDDDDD", lw=0.5, zorder=0)
    axa.set_title("(a) 2020-only real-cloud macro-F1, design-weighted mean ± SD (n = 3 seeds)",
                  loc="left")
    axa.legend(handles=bar_handles, ncol=6, frameon=False,
               loc="upper center", bbox_to_anchor=(0.50, 0.995), handlelength=1.1,
               columnspacing=0.95, fontsize=6.4, borderaxespad=0.0)

    # --- Panel (b1): SCL cloud-cover decay for all 6 methods ---
    bin_order = ["5_20", "20_50", "50_100"]
    bin_labels = ["5–20%", "20–50%", "≥50%"]
    bx = np.arange(len(bin_order))
    for meth in order6:
        ys = [metric("all_S_cloud", b, meth, "macro3_f1_mean_pct") for b in bin_order]
        sds = [metric("all_S_cloud", b, meth, "macro3_f1_sd_pct") for b in bin_order]
        axb1.errorbar(bx, ys, yerr=sds, color=COLORS[meth], marker=MARKERS[meth], ms=3.8,
                      lw=1.30, ls=LINESTYLES[meth], capsize=1.8, elinewidth=0.65,
                      label=meth, zorder=3)
    axb1.set_xticks(bx)
    axb1.set_xticklabels(bin_labels)
    axb1.set_xlim(-0.25, 2.25)
    axb1.set_ylim(18, 76)
    axb1.set_yticks(np.arange(20, 81, 20))
    axb1.grid(axis="y", color="#DDDDDD", lw=0.5)
    axb1.set_xlabel("SCL cloud-cover bin")
    axb1.set_ylabel("Macro-F1 (%)")
    axb1.set_title("(b) Cloud-cover decay in SCL cloud+shadow", loc="left")
    axb1.legend(ncol=2, frameon=False, loc="lower left", handlelength=1.4,
                columnspacing=0.8, fontsize=5.8, borderaxespad=0.15)

    # --- Panel (b2): 3 forest classes under SCL cloud+shadow for all 6 methods ---
    cls_names = ["Natural", "Planted", "Tree crops"]
    cls_cols = ["class1_F1_mean_pct", "class2_F1_mean_pct", "class3_F1_mean_pct"]
    cx = np.arange(3, dtype=float)
    cwidth = 0.132
    coff = (np.arange(6) - 2.5) * cwidth
    for mi, meth in enumerate(order6):
        ys = [metric("all_S_cloud", "all", meth, c) for c in cls_cols]
        axb2.bar(cx + coff[mi], ys, width=cwidth * 0.90, color=COLORS[meth],
                 edgecolor="white", linewidth=0.3, zorder=3)
    axb2.set_xticks(cx)
    axb2.set_xticklabels(cls_names)
    axb2.set_ylim(0, 100)
    axb2.set_yticks(np.arange(0, 101, 20))
    axb2.grid(axis="y", color="#DDDDDD", lw=0.5)
    axb2.set_ylabel("F1 (%)")
    axb2.set_title("(b, cont.) Forest-class F1 under SCL cloud+shadow", loc="left")
    axb2.annotate("Planted weakest\nall methods", xy=(cx[1], 52), xytext=(cx[1] + 0.02, 91),
                  ha="center", va="top", fontsize=5.9, color="#333333",
                  arrowprops=dict(arrowstyle="-|>", lw=0.65, color="#666666",
                                  shrinkA=1, shrinkB=2))

    # --- Panel (c): 14 S/C geometry terms with paired common & fixed_S_cloud markers ---
    terms_g = [
        ("G_A", "G: Clear-Only"),
        ("G_G", "G: Random-Erase"),
        ("G_DualSup", "G: DualSup"),
        ("G_E05", "G: DualSup-Matched"),
        ("G_CAC", "G: CAC"),
        ("G_A+R", "G: Oracle-Median"),
    ]
    terms_d = [
        ("D_A+R-A", "D: Oracle - Clear"),
        ("D_DualSup-A", "D: DualSup - Clear"),
        ("D_E05-A", "D: DualSup-M - Clear"),
        ("D_CAC-A", "D: CAC - Clear"),
        ("D_CAC-DualSup", "D: CAC - DualSup"),
        ("D_CAC-E05", "D: CAC - DualSup-M"),
        ("D_E05-DualSup", "D: DualSup-M - DualSup"),
        ("D_DualSup-A+R", "D: DualSup - Oracle"),
    ]
    dom_colors = {"common": "#1F77B4", "fixed_S_cloud": "#D9482B"}
    dom_markers = {"common": "o", "fixed_S_cloud": "s"}
    dom_dy = {"common": +0.16, "fixed_S_cloud": -0.16}

    axc.axvline(0.0, color="#222222", lw=0.85, zorder=1)
    axc.axvline(0.5, color="#777777", lw=0.75, ls=(0, (3, 2)), zorder=0)
    axc.axvline(-0.5, color="#777777", lw=0.75, ls=(0, (3, 2)), zorder=0)
    axc.axvspan(-0.5, 0.5, color="#F3F4F5", zorder=0)

    yt, yl = [], []
    y = 0.0
    sep_y = None
    for gi, group in enumerate([terms_g, terms_d]):
        if gi == 1:
            sep_y = y + 0.35
            y -= 0.45
        for term_key, term_label in group:
            yt.append(y)
            yl.append(term_label)
            for dom in ("common", "fixed_S_cloud"):
                rec = next(r for r in geom if r["sample"] == "all_3200"
                           and r["domain"] == dom and r["term"] == term_key)
                val = float(rec["value_pp"])
                lo = float(rec["simultaneous95_low_pp"])
                hi = float(rec["simultaneous95_high_pp"])
                axc.errorbar(val, y + dom_dy[dom],
                             xerr=[[val - lo], [hi - val]],
                             fmt=dom_markers[dom], color=dom_colors[dom],
                             ecolor=dom_colors[dom], ms=3.1,
                             lw=0.85, capsize=1.5, elinewidth=0.75, zorder=3)
            y -= 1.0

    axc.axhline(sep_y, color="#CCCCCC", lw=0.6, ls="-")
    axc.set_yticks(yt)
    axc.set_yticklabels(yl, fontsize=6.2)
    axc.set_ylim(y + 0.2, 2.55)
    axc.set_xlim(-0.55, 0.55)
    axc.set_xticks([-0.5, -0.25, 0.0, 0.25, 0.5])
    axc.set_xlabel("C - S / method-difference contrast (pp)")
    axc.set_title("(c) S/C geometry sensitivity, full 3,200 sample", loc="left", fontsize=8.2)
    legend_handles = [
        Line2D([0], [0], color=dom_colors["common"], marker=dom_markers["common"],
               markersize=3.3, lw=0.85, label="Whole scene (common)"),
        Line2D([0], [0], color=dom_colors["fixed_S_cloud"], marker=dom_markers["fixed_S_cloud"],
               markersize=3.3, lw=0.85, label="Cloud+shadow (fixed S)"),
        Line2D([0], [0], color="#777777", lw=0.75, ls=(0, (3, 2)), label="±0.5 pp tolerance (D)"),
    ]
    axc.legend(handles=legend_handles, loc="upper center", bbox_to_anchor=(0.50, 0.992),
               frameon=True, facecolor="white", edgecolor="#D0D0D0", framealpha=0.96,
               borderpad=0.35, labelspacing=0.28, handlelength=1.4, fontsize=5.8,
               borderaxespad=0.4)

    fig.subplots_adjust(left=0.09, right=0.985, top=0.965, bottom=0.065)
    save_both(fig, "fig06_forty_real_cloud_3200.pdf")


if __name__ == "__main__":
    os.makedirs(OUT_DIR, exist_ok=True)
    make_fig04()
    make_fig05()
    make_fig06()
