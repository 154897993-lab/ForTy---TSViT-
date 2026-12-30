#!/usr/bin/env python
"""Generate the three standardized 160K vector figures of the Phase 2 rewrite.

Inputs are the frozen Phase 1 full-precision CSVs. Only numpy, matplotlib and
the Python standard library are used. Display labels are canonical academic
names; internal archive identifiers never enter the figures.
"""
from __future__ import annotations

import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.patches import Rectangle
import numpy as np

BASE = r"D:\zzzzz\Chong\第二周\docs\final\phase1_offline_recalc\tables"
OUT = r"D:\zzzzz\Chong\第二周\docs\paper\figures"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.2,
    "axes.titlesize": 8.8,
    "axes.labelsize": 8.2,
    "xtick.labelsize": 7.3,
    "ytick.labelsize": 7.3,
    "legend.fontsize": 7.0,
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
    "CAC": "#D9482B",
    "Dual-BN": "#2CA02C",
    "OCM-Median + Clear-Only": "#F2A541",
    "OCM-Median + CAC": "#B8860B",
    "BN-Recal": "#7F7F7F",
    "TENT-1step": "#17A9B5",
    "DualSup-Matched": "#1F77B4",
}
MARKERS = {
    "Clear-Only": "o",
    "Oracle-Median": "s",
    "Random-Erase": "D",
    "DualSup": "o",
    "CAC": "s",
    "Dual-BN": "^",
    "OCM-Median + Clear-Only": "v",
    "OCM-Median + CAC": "P",
    "BN-Recal": "x",
    "TENT-1step": "+",
    "DualSup-Matched": "o",
}
LINESTYLES = {
    "Clear-Only": "-",
    "Oracle-Median": "--",
    "Random-Erase": ":",
    "DualSup": "-",
    "CAC": "-",
    "Dual-BN": "--",
    "OCM-Median + Clear-Only": "-.",
    "OCM-Median + CAC": "-.",
    "BN-Recal": "--",
    "TENT-1step": ":",
    "DualSup-Matched": "--",
}


def read_csv(name):
    path = os.path.join(BASE, name)
    with open(path, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def force_float(value):
    if value is None or value == "" or value == "NA":
        return np.nan
    return float(value)


def f04_curves():
    rows = read_csv("p01_fig4_curves_160k.csv")
    order = ["Clear-Only", "Oracle-Median", "Random-Erase", "DualSup", "CAC"]
    fig = plt.figure(figsize=(7.2, 7.55))
    gs = fig.add_gridspec(2, 2, hspace=0.42, wspace=0.28)
    axa = fig.add_subplot(gs[0, 0])
    axb = fig.add_subplot(gs[0, 1])
    axc = fig.add_subplot(gs[1, 0])
    axd = fig.add_subplot(gs[1, 1])

    # (a) coverage sweep, two-season overlapping cloud
    for name in order:
        sub = sorted([r for r in rows if r["panel"] == "a" and r["display_name"] == name],
                     key=lambda r: float(r["coverage"]))
        if not sub:
            continue
        x = np.array([float(r["coverage"]) * 100.0 for r in sub])
        y = np.array([float(r["mean_pct"]) for r in sub])
        sd = np.array([float(r["sd_pp"]) for r in sub])
        axa.plot(x, y, ls=LINESTYLES[name], marker=MARKERS[name], ms=4.0,
                 lw=1.35, color=COLORS[name], label=name)
        axa.fill_between(x, y - sd, y + sd, color=COLORS[name], alpha=0.11, lw=0)
    axa.axvline(65, color="#555555", ls="--", lw=0.75)
    axa.text(66, 22, "training\ncoverage limit", fontsize=6.4, color="#444444", va="bottom")
    axa.set_xlabel("Cloud coverage (%)")
    axa.set_ylabel("Forest-type macro-F1 (%)")
    axa.set_title("(a) Two-season overlapping cloud, opacity 0.60", loc="left")
    axa.set_xlim(15, 85)
    axa.set_ylim(10, 78)
    axa.grid(axis="y", color="#DDDDDD", lw=0.5)
    axa.legend(loc="lower left", frameon=False, handlelength=2.0, borderaxespad=0.2)

    # (b) opacity sweep at 40% coverage
    for name in order:
        sub = sorted([r for r in rows if r["panel"] == "b" and r["display_name"] == name],
                     key=lambda r: float(r["alpha_op"]))
        if not sub:
            continue
        x = np.array([float(r["alpha_op"]) for r in sub])
        y = np.array([float(r["mean_pct"]) for r in sub])
        sd = np.array([float(r["sd_pp"]) for r in sub])
        axb.plot(x, y, ls=LINESTYLES[name], marker=MARKERS[name], ms=3.6,
                 lw=1.25, color=COLORS[name])
        axb.fill_between(x, y - sd, y + sd, color=COLORS[name], alpha=0.10, lw=0)
    for a in (0.35, 0.60, 0.85):
        axb.axvline(a, color="#777777", ls=":", lw=0.7)
    axb.text(0.36, 11.5, "training opacities", fontsize=6.3, color="#555555")
    axb.set_xlabel("Cloud opacity")
    axb.set_ylabel("Mean simulated-cloud macro-F1 (%)")
    axb.set_title("(b) Opacity sweep, coverage 40%", loc="left")
    axb.set_xlim(0.22, 0.93)
    axb.set_ylim(10, 78)
    axb.grid(axis="y", color="#DDDDDD", lw=0.5)

    # (c) coverage-opacity grid for CAC (single fixed cloud realization per checkpoint)
    grid = read_csv("p01_fig4_grid_160k.csv")
    covs = sorted({float(r["coverage"]) for r in grid})
    alphas = sorted({float(r["alpha_op"]) for r in grid})
    mat = np.full((len(covs), len(alphas)), np.nan)
    for r in grid:
        i = covs.index(float(r["coverage"]))
        j = alphas.index(float(r["alpha_op"]))
        mat[i, j] = float(r["S3_mean_pct"])
    im = axc.imshow(mat, origin="lower", aspect="auto", cmap="magma_r", vmin=60, vmax=72)
    axc.set_xticks(range(len(alphas)))
    axc.set_xticklabels([f"{a:.2f}" for a in alphas], rotation=35, ha="right")
    axc.set_yticks(range(len(covs)))
    axc.set_yticklabels([f"{int(round(c * 100))}%" for c in covs])
    axc.set_xlabel("Cloud opacity")
    axc.set_ylabel("Cloud coverage")
    axc.set_title("(c) CAC on coverage–opacity grid", loc="left")
    for i in range(len(covs)):
        for j in range(len(alphas)):
            v = mat[i, j]
            r, g, b, _ = im.cmap(im.norm(v))
            lum = 0.2126 * r + 0.7152 * g + 0.0722 * b
            axc.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=6.0,
                     color="white" if lum < 0.42 else "black")
    cbar = fig.colorbar(im, ax=axc, fraction=0.046, pad=0.035)
    cbar.set_label("CAC macro-F1 (%)", fontsize=7.2)
    cbar.ax.tick_params(labelsize=6.6)

    # (d) mask-intensity bins
    bins = read_csv("p01_fig4_bins_160k.csv")
    bin_order = ["M <= 0.1", "0.1 < M <= 0.5", "0.5 < M <= 0.9", "M > 0.9"]
    bin_labels = ["≤0.1", "0.1–0.5", "0.5–0.9", ">0.9"]
    map_name = {
        "DualSup+FT": "DualSup-Matched",
        "CAC": "CAC",
        "Cloud-DualBN": "Dual-BN",
        "OCM-R+A": "OCM-Median + Clear-Only",
        "OCM-R+CAC": "OCM-Median + CAC",
        "BN-only+A": "BN-Recal",
        "TENT+A": "TENT-1step",
    }
    bin_methods = ["DualSup-Matched", "CAC", "Dual-BN", "OCM-Median + CAC",
                   "OCM-Median + Clear-Only", "BN-Recal", "TENT-1step"]
    for name in bin_methods:
        sub = sorted([r for r in bins if map_name.get(r["method_id"], r["display_name"]) == name],
                     key=lambda r: bin_order.index(r["bin"]))
        if not sub:
            continue
        x = np.array([bin_order.index(r["bin"]) for r in sub])
        y = np.array([float(r["mean_pct"]) for r in sub])
        sd = np.array([float(r["sd_pp"]) if r["sd_pp"] not in ("", "NA") else np.nan for r in sub])
        axd.plot(x, y, ls=LINESTYLES[name], marker=MARKERS[name], ms=4.0,
                 lw=1.25, color=COLORS[name], label=name)
        if not np.all(np.isnan(sd)):
            axd.fill_between(x, y - sd, y + sd, color=COLORS[name], alpha=0.10, lw=0)
    axd.set_xticks(range(len(bin_labels)))
    axd.set_xticklabels(bin_labels)
    axd.set_xlabel("Simulated mask intensity bin ($M$)")
    axd.set_ylabel("Forest-type macro-F1 (%)")
    axd.set_title("(d) Accuracy by simulated mask intensity", loc="left")
    axd.set_ylim(18, 74)
    axd.grid(axis="y", color="#DDDDDD", lw=0.5)
    axd.legend(loc="upper center", bbox_to_anchor=(0.50, -0.23), ncol=4,
               frameon=False, fontsize=6.2, columnspacing=1.0, handlelength=2.0,
               labelspacing=0.3, borderaxespad=0.2)

    fig.subplots_adjust(left=0.08, right=0.97, top=0.96, bottom=0.17)
    out = os.path.join(OUT, "fig04_cloud_stress_160k.pdf")
    fig.savefig(out)
    plt.close(fig)


def f05_class_and_efficiency():
    rows = read_csv("p03_test20148_class_scores.csv")
    fp = read_csv("p03_test20148_fp_sources.csv")
    lat = read_csv("p01_fig5_latency_160k.csv")
    focal = ["Clear-Only", "DualSup", "CAC"]
    classes = [("natural", "Natural"), ("planted", "Planted"), ("tree_crops", "Tree crops")]

    fig = plt.figure(figsize=(7.2, 3.25))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.55, 1.0, 1.15], wspace=0.42)
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])
    ax3 = fig.add_subplot(gs[0, 2])

    # (a1) per-class forest F1, clear vs simulated cloud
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
                    edgecolor=COLORS[model], linewidth=0.7, hatch=hatch,
                    label=f"{model} ({'clear' if scene == 'S0' else 'sim. cloud'})")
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
    # concise two-part legend (model colors + hatch meaning)
    handles = [plt.Rectangle((0, 0), 1, 1, facecolor=COLORS[m], edgecolor=COLORS[m], alpha=0.85)
               for m in focal]
    handles += [plt.Rectangle((0, 0), 1, 1, facecolor="white", edgecolor="#333333",
                              hatch="///")]
    ax1.legend(handles, ["Clear-Only", "DualSup", "CAC", "Clear ref. (hatched)"],
               loc="upper center", bbox_to_anchor=(0.50, -0.22), ncol=2, frameon=False,
               fontsize=6.0, columnspacing=0.8, handlelength=1.2, labelspacing=0.25)

    # (a2) non-forest false-positive source rates under simulated cloud
    nf_order = ["other_veg", "built", "water", "ice", "bare"]
    nf_labels = ["Other\nvegetation", "Built", "Water", "Ice", "Bare\nground"]
    nf_colors = {"Clear-Only": COLORS["Clear-Only"], "DualSup": COLORS["DualSup"], "CAC": COLORS["CAC"]}
    w = 0.25
    x = np.arange(len(nf_order))
    for k, model in enumerate(focal):
        vals = []
        for cid in nf_order:
            hit = [r for r in fp if r["row_type"] == "negative_class_fp"
                   and r["display_name"] == model and r["truth_name"] == cid]
            vals.append(float(hit[0]["source_rate_pct"]) if hit else np.nan)
        ax2.bar(x + (k - 1) * w, vals, width=w, color=nf_colors[model],
                edgecolor=nf_colors[model], alpha=0.86)
    ax2.set_yscale("log")
    ax2.set_ylim(0.05, 10)
    ax2.set_xticks(x)
    ax2.set_xticklabels(nf_labels, fontsize=6.2)
    ax2.set_ylabel("Non-forest→forest source rate (%)")
    ax2.grid(axis="y", which="both", color="#DDDDDD", lw=0.45)
    ax2.set_axisbelow(True)
    ax2.set_title("Non-forest FP source rate", fontsize=8.0, loc="left")

    # (b) latency-accuracy trade-off
    lat_map = {
        "A": "Clear-Only", "CAC": "CAC", "Oracle-R+A": "Oracle-Median",
        "OCM-R+A": "OCM-Median + Clear-Only", "OCM-R+CAC": "OCM-Median + CAC",
    }
    label_offsets = {
        "Clear-Only": (6, -10, "left"),
        "CAC": (8, 8, "left"),
        "Oracle-Median": (4, -13, "left"),
        "OCM-Median + Clear-Only": (-7, -16, "right"),
        "OCM-Median + CAC": (-8, 7, "right"),
    }
    for r in lat:
        name = lat_map.get(r["model_id"], r["display_name"])
        xval = float(r["latency_batch1_p50_ms"])
        yval = float(r["F_cloud_pct"])
        col = COLORS.get(name, "#333333")
        ax3.scatter([xval], [yval], s=32, color=col, edgecolor="white", linewidth=0.6, zorder=3)
        dx, dy, ha = label_offsets.get(name, (3, 3, "left"))
        ax3.annotate(name, xy=(xval, yval), xytext=(dx, dy), textcoords="offset points",
                     fontsize=5.8, color="#222222", ha=ha,
                     arrowprops=dict(arrowstyle="-", lw=0.4, color="#777777")
                     if abs(dx) > 20 else None)
    ax3.set_xscale("log")
    ax3.set_xlim(1.35, 78)
    ax3.set_xticks([2, 5, 10, 20, 50])
    ax3.set_xticklabels(["2", "5", "10", "20", "50"])
    ax3.xaxis.set_minor_formatter(mticker.NullFormatter())
    ax3.set_ylim(40, 75)
    ax3.set_xlabel("Single-tile latency (ms, log scale)")
    ax3.set_ylabel("Validation macro-F1 (%)")
    ax3.grid(True, which="major", color="#E2E2E2", lw=0.5)
    ax3.set_axisbelow(True)
    ax3.set_title("Accuracy vs. latency", fontsize=8.0, loc="left")

    fig.text(0.085, 0.985, "(a)", fontsize=9.2, fontweight="bold", ha="left", va="top")
    fig.text(0.665, 0.985, "(b)", fontsize=9.2, fontweight="bold", ha="left", va="top")
    fig.subplots_adjust(left=0.075, right=0.985, top=0.87, bottom=0.28, wspace=0.45)
    out = os.path.join(OUT, "fig05_class_and_efficiency_160k.pdf")
    fig.savefig(out)
    plt.close(fig)


def f09_persistent_cloud():
    rows = read_csv("p08_france_16combo_levels.csv")
    methods = ["Clear-Only", "DualSup", "CAC"]
    fig = plt.figure(figsize=(7.2, 7.9))
    gs = fig.add_gridspec(2, 1, height_ratios=[1.0, 1.65], hspace=0.38)
    ax = fig.add_subplot(gs[0, 0])
    axh = fig.add_subplot(gs[1, 0])

    # (a) zero to four replacements
    for name in methods:
        sub = sorted([r for r in rows if r["row_type"] == "level"
                      and r["display_name"] == name], key=lambda r: int(r["n_cloudy"]))
        x = np.array([int(r["n_cloudy"]) for r in sub])
        y = np.array([float(r["F1_pct"]) for r in sub])
        lo = np.array([float(r["lo95_pct"]) for r in sub])
        hi = np.array([float(r["hi95_pct"]) for r in sub])
        ax.plot(x, y, marker=MARKERS[name], ms=4.6, lw=1.5, color=COLORS[name], label=name)
        ax.fill_between(x, lo, hi, color=COLORS[name], alpha=0.15, lw=0)
    cac = sorted([r for r in rows if r["row_type"] == "level" and r["display_name"] == "CAC"],
                 key=lambda r: int(r["n_cloudy"]))
    for i, r in enumerate(cac):
        yv = float(r["F1_pct"])
        ax.annotate(f"{yv:.2f}", (int(r["n_cloudy"]), yv), xytext=(0, 7 if i % 2 == 0 else -13),
                    textcoords="offset points", ha="center", fontsize=6.6, color=COLORS["CAC"])
    ax.set_xlabel("Seasons replaced by real cloudy observations")
    ax.set_ylabel("Binary forest F1 (%)")
    ax.set_xticks(range(5))
    ax.set_xlim(-0.25, 4.25)
    ax.set_ylim(0, 100)
    ax.grid(axis="y", color="#DDDDDD", lw=0.5)
    ax.legend(loc="upper right", frameon=False, ncol=3, columnspacing=1.0, handlelength=1.8)
    ax.set_title("(a) Persistent-cloud failure curve (420 French regions, 2,080,204 locations)", loc="left")

    # (b) 16 combinations heatmap, ordered Clear, singles, pairs, triples, all
    combo = [r for r in rows if r["row_type"] == "combination"]
    season_order = ["DJF", "MAM", "JJA", "SON"]
    info = {}
    for r in combo:
        code = int(r["code"])
        ncloudy = int(r["n_cloudy"])
        seasons = [] if r["seasons"].strip() == "Clear" else r["seasons"].split(",")
        info[code] = (ncloudy, r["seasons"].strip(), seasons)
    codes = sorted(info, key=lambda c: (info[c][0],
                    tuple(season_order.index(s) for s in info[c][2])))
    labels = {}
    mat = np.full((len(codes), len(methods)), np.nan)
    for code in codes:
        for name in methods:
            hit = [r for r in combo if int(r["code"]) == code and r["display_name"] == name]
            if hit:
                labels[code] = hit[0]["seasons"]
                mat[codes.index(code), methods.index(name)] = float(hit[0]["F1_pct"])
    row_labels = []
    for code in codes:
        s = labels.get(code, "").strip()
        row_labels.append("Clear" if s == "Clear" else s.replace(",", " + "))
    im = axh.imshow(mat, aspect="auto", cmap="YlOrRd", vmin=0, vmax=90)
    axh.set_xticks(range(len(methods)))
    axh.set_xticklabels(methods)
    axh.set_yticks(range(len(row_labels)))
    axh.set_yticklabels(row_labels, fontsize=7.2)
    axh.set_title("(b) All 16 seasonal combinations (JJA single-season highlighted)", loc="left")
    for i in range(len(codes)):
        for j in range(len(methods)):
            v = mat[i, j]
            axh.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=6.7,
                     color="white" if v > 58 else "black")
        if row_labels[i] == "JJA":
            axh.add_patch(Rectangle((-0.5, i - 0.5), len(methods), 1.0, fill=False,
                                    edgecolor="#1D3557", linewidth=1.8, zorder=5))
            axh.get_yticklabels()[i].set_color("#1D3557")
            axh.get_yticklabels()[i].set_fontweight("bold")
    cbar = fig.colorbar(im, ax=axh, fraction=0.035, pad=0.025)
    cbar.set_label("Binary forest F1 (%)", fontsize=7.4)
    cbar.ax.tick_params(labelsize=6.8)

    fig.subplots_adjust(left=0.11, right=0.97, top=0.96, bottom=0.055)
    out = os.path.join(OUT, "fig09_persistent_cloud_420roi.pdf")
    fig.savefig(out)
    plt.close(fig)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    f04_curves()
    f05_class_and_efficiency()
    f09_persistent_cloud()
    for fn in ["fig04_cloud_stress_160k.pdf", "fig05_class_and_efficiency_160k.pdf",
               "fig09_persistent_cloud_420roi.pdf"]:
        p = os.path.join(OUT, fn)
        print(fn, os.path.getsize(p), "bytes")
