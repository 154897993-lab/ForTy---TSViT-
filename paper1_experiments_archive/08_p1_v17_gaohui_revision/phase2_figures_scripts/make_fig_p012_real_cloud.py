#!/usr/bin/env python
"""Generate Fig. 6 (P0-12 real-cloud ForTy, 3,200 stratified probability sample).

Reads only the audited Stage B-3200 summary CSVs. Produces a vector PDF:
docs/paper/figures/fig06_forty_real_cloud_3200.pdf
with three panels: (a) design-weighted 2020-only macro-F1 by domain;
(b) SCL cloud-cover decay and three-forest-class F1 under SCL cloud+shadow;
(c) S/C geometry sensitivity forest plot.
"""
from __future__ import annotations

import csv
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np

BASE = r"D:\zzzzz\Chong\第二周\项目工作区\p1_v17_revision\experiments\p012_stageB_3200\summary"
OUT = r"D:\zzzzz\Chong\第二周\docs\paper\figures\fig06_forty_real_cloud_3200.pdf"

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
    "DualSup": "#1F77B4",
    "CAC": "#D9482B",
    "Oracle-Median": "#8C564B",
}
MARKERS = {"Clear-Only": "o", "DualSup": "o", "CAC": "s", "Oracle-Median": "D"}
LINESTYLES = {"Clear-Only": "-", "DualSup": "-", "CAC": "-", "Oracle-Median": "--"}
ORDER = ["Clear-Only", "DualSup", "CAC", "Oracle-Median"]

DOMAIN_LABELS = {
    "all_S_clear_in_cloudy": "Clear in cloudy",
    "all_S_valid": "Whole cloudy\nscene",
    "all_S_cloud": "SCL cloud+\nshadow",
    "all_S_ocm_cloud": "OCM cloud+\nshadow",
}
DOMAIN_ORDER = ["all_S_clear_in_cloudy", "all_S_valid", "all_S_cloud", "all_S_ocm_cloud"]
SUPPORT_SITES = {
    "all_S_clear_in_cloudy": "2,317 sites",
    "all_S_valid": "3,197 sites",
    "all_S_cloud": "3,197 sites",
    "all_S_ocm_cloud": "3,195 sites",
}


def read_csv(name):
    with open(os.path.join(BASE, name), newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def metric(rows, domain, binv, arm, method, weighting, col):
    for r in rows:
        if (r["row_type"] == "metric" and r["domain"] == domain and r["cloud_bin"] == binv
                and r["arm"] == arm and r["method_or_contrast"] == method
                and r["weighting"] == weighting):
            return float(r[col])
    raise KeyError((domain, binv, arm, method, weighting, col))


def contrast(rows, domain, binv, arm, name, weighting, col):
    for r in rows:
        if (r["row_type"] == "contrast" and r["domain"] == domain and r["cloud_bin"] == binv
                and r["arm"] == arm and r["method_or_contrast"] == name
                and r["weighting"] == weighting):
            return float(r[col])
    raise KeyError((domain, binv, arm, name, weighting, col))


def main():
    primary = read_csv("table_primary_2020_only.csv")
    geom = read_csv("table_geometry_sensitivity_SC.csv")
    assert len(primary) > 1000 and len(geom) == 36

    fig = plt.figure(figsize=(7.25, 8.35))
    outer = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.68], width_ratios=[1.42, 1.0],
                             hspace=0.46, wspace=0.44)
    axa = fig.add_subplot(outer[0, :])
    subb = outer[1, 0].subgridspec(2, 1, hspace=0.62)
    axb1 = fig.add_subplot(subb[0])
    axb2 = fig.add_subplot(subb[1])
    axc = fig.add_subplot(outer[1, 1])

    # ---------------- Panel (a) grouped bars: design-weighted macro-F1 ----------------
    x = np.arange(len(DOMAIN_ORDER), dtype=float)
    width = 0.185
    offsets = (np.arange(4) - 1.5) * width
    bar_handles = {}
    for mi, meth in enumerate(ORDER):
        means = [metric(primary, d, "all", "S", meth, "design_weighted", "macro3_f1_mean_pct")
                 for d in DOMAIN_ORDER]
        sds = [metric(primary, d, "all", "S", meth, "design_weighted", "macro3_f1_sd_pct")
               for d in DOMAIN_ORDER]
        bars = axa.bar(x + offsets[mi], means, width=width * 0.92, color=COLORS[meth],
                       edgecolor="white", linewidth=0.35,
                       yerr=sds, error_kw=dict(ecolor="#333333", lw=0.65, capsize=1.7),
                       label=meth, zorder=3)
        bar_handles[meth] = Patch(facecolor=COLORS[meth], edgecolor="white", label=meth)
        for xx, yy, sd in zip(x + offsets[mi], means, sds):
            # annotate only key method values lightly (avoid clutter): Clear-Only and CAC
            if meth in ("Clear-Only", "CAC"):
                axa.text(xx, yy + sd + 0.7, f"{yy:.1f}", ha="center", va="bottom",
                         fontsize=5.9, color="#303030", rotation=0)
    # key gain annotations on SCL cloud+shadow and OCM cloud+shadow
    gain_scl = contrast(primary, "all_S_cloud", "all", "S", "CAC-Clear-Only",
                        "design_weighted", "point_diff_pp")
    gain_ocm = contrast(primary, "all_S_ocm_cloud", "all", "S", "CAC-Clear-Only",
                        "design_weighted", "point_diff_pp")
    # brace-like horizontal arrows between Clear-Only and CAC tops on domains 3 and 4
    for di, dom, gval, ypos in [(2, "all_S_cloud", gain_scl, 86.5),
                               (3, "all_S_ocm_cloud", gain_ocm, 86.5)]:
        x0 = x[di] + offsets[0]
        x1 = x[di] + offsets[2]
        axa.annotate("", xy=(x1, ypos), xytext=(x0, ypos),
                     arrowprops=dict(arrowstyle="<->", lw=0.8, color="#164A5E",
                                     shrinkA=0, shrinkB=0))
        axa.text((x0 + x1) / 2, ypos + 0.8, f"+{gval:.2f} pp", ha="center", va="bottom",
                 fontsize=6.6, color="#164A5E", fontweight="bold")
    axa.set_xticks(x)
    axa.set_xticklabels([DOMAIN_LABELS[d] + "\n" + SUPPORT_SITES[d] for d in DOMAIN_ORDER],
                        fontsize=7.0)
    axa.set_ylabel("Forest-type macro-F1 (%)")
    axa.set_ylim(0, 101)
    axa.set_yticks(np.arange(0, 101, 20))
    axa.grid(axis="y", color="#DDDDDD", lw=0.5, zorder=0)
    axa.set_title("(a) 2020-only real-cloud macro-F1, design-weighted mean ± SD (n = 3 seeds)",
                  loc="left")
    axa.legend(handles=[bar_handles[m] for m in ORDER], ncol=4, frameon=False,
               loc="upper left", bbox_to_anchor=(0.0, 0.985), handlelength=1.35,
               columnspacing=1.35, borderaxespad=0.0)

    # ---------------- Panel (b1): SCL cloud-cover bins line plot ----------------
    bin_order = ["5_20", "20_50", "50_100"]
    bin_labels = ["5–20%", "20–50%", "≥50%"]
    bx = np.arange(len(bin_order))
    for meth in ORDER:
        ys = [metric(primary, "all_S_cloud", b, "S", meth, "design_weighted", "macro3_f1_mean_pct")
              for b in bin_order]
        sds = [metric(primary, "all_S_cloud", b, "S", meth, "design_weighted", "macro3_f1_sd_pct")
               for b in bin_order]
        axb1.errorbar(bx, ys, yerr=sds, color=COLORS[meth], marker=MARKERS[meth], ms=4.1,
                      lw=1.35, ls=LINESTYLES[meth], capsize=2.0, elinewidth=0.7,
                      label=meth, zorder=3)
    axb1.set_xticks(bx)
    axb1.set_xticklabels(bin_labels)
    axb1.set_xlim(-0.25, 2.25)
    axb1.set_ylim(15, 78)
    axb1.set_yticks(np.arange(20, 81, 20))
    axb1.grid(axis="y", color="#DDDDDD", lw=0.5)
    axb1.set_xlabel("SCL cloud-cover bin")
    axb1.set_ylabel("Macro-F1 (%)")
    axb1.set_title("(b) Cloud-cover decay in SCL cloud+shadow", loc="left")
    # compact legend inside lower-left (no overlap with lines high in 20-50/>=50)
    axb1.legend(ncol=2, frameon=False, loc="lower left", handlelength=1.5,
                columnspacing=1.0, borderaxespad=0.2)

    # ---------------- Panel (b2): three forest classes under all_S_cloud ----------------
    cls_names = ["Natural", "Planted", "Tree crops"]
    cls_cols = ["class1_F1_mean_pct", "class2_F1_mean_pct", "class3_F1_mean_pct"]
    cx = np.arange(3, dtype=float)
    cwidth = 0.19
    coff = (np.arange(4) - 1.5) * cwidth
    for mi, meth in enumerate(ORDER):
        ys = [metric(primary, "all_S_cloud", "all", "S", meth, "design_weighted", c)
              for c in cls_cols]
        axb2.bar(cx + coff[mi], ys, width=cwidth * 0.92, color=COLORS[meth],
                 edgecolor="white", linewidth=0.35, zorder=3)
    axb2.set_xticks(cx)
    axb2.set_xticklabels(cls_names)
    axb2.set_ylim(0, 100)
    axb2.set_yticks(np.arange(0, 101, 20))
    axb2.grid(axis="y", color="#DDDDDD", lw=0.5)
    axb2.set_ylabel("F1 (%)")
    axb2.set_title("(b, cont.) Forest-class F1 under SCL cloud+shadow", loc="left")
    # pointer to planted being weakest under real cloud
    axb2.annotate("Planted weakest\nall methods", xy=(cx[1], 50), xytext=(cx[1] + 0.02, 88),
                  ha="center", va="top", fontsize=6.0, color="#333333",
                  arrowprops=dict(arrowstyle="-|>", lw=0.65, color="#666666",
                                  shrinkA=1, shrinkB=2))
    # tiny method key using colored squares in panel b2 lower right? shared legend already in b1; use labels on b2? keep clean

    # ---------------- Panel (c): geometry sensitivity forest plot ----------------
    terms = [
        ("G_A", "G: Clear-Only"), ("G_A+R", "G: Oracle"),
        ("G_DualSup", "G: DualSup"), ("G_CAC", "G: CAC"),
        ("D_A+R-A", "D: Oracle - Clear"),
        ("D_DualSup-A", "D: DualSup - Clear"),
        ("D_CAC-A", "D: CAC - Clear"),
        ("D_CAC-DualSup", "D: CAC - DualSup"),
        ("D_DualSup-A+R", "D: DualSup - Oracle"),
    ]
    domains = ["common", "fixed_S_cloud"]
    dom_colors = {"common": "#1F77B4", "fixed_S_cloud": "#D9482B"}
    dom_markers = {"common": "o", "fixed_S_cloud": "s"}
    y_positions = {}
    y = 0.0
    rows_plot = []
    # group blocks: common G, common D, fixed G, fixed D
    for di, dom in enumerate(domains):
        for kind, terms_kind in [("G", terms[:4]), ("D", terms[4:])]:
            for term_key, term_label in terms_kind:
                rec = next(r for r in geom if r["sample"] == "all_3200"
                           and r["domain"] == dom and r["term"] == term_key)
                y_positions[(dom, term_key)] = y
                rows_plot.append((dom, kind, term_key, term_label, y, rec))
                y -= 1.0
            y -= 0.35
    axc.axvline(0.0, color="#222222", lw=0.85, zorder=1)
    axc.axvline(0.5, color="#777777", lw=0.75, ls=(0, (3, 2)), zorder=0)
    axc.axvline(-0.5, color="#777777", lw=0.75, ls=(0, (3, 2)), zorder=0)
    axc.axvspan(-0.5, 0.5, color="#F3F4F5", zorder=0)
    for dom, kind, term_key, term_label, ypos, rec in rows_plot:
        val = float(rec["value_pp"])
        lo = float(rec["simultaneous95_low_pp"])
        hi = float(rec["simultaneous95_high_pp"])
        col = dom_colors[dom]
        axc.errorbar(val, ypos,
                     xerr=[[val - lo], [hi - val]],
                     fmt=dom_markers[dom], color=col, ecolor=col, ms=3.2,
                     lw=0.85, capsize=1.7, elinewidth=0.75, zorder=3)
    # y tick labels: groups wording
    yt = []
    yl = []
    for dom, kind, term_key, term_label, ypos, rec in rows_plot:
        # only label each term once per domain block; clear group separation via blank rows
        prefix = "common" if dom == "common" else "fixed_S_cloud"
        yt.append(ypos)
        yl.append(f"{term_label}")
    axc.set_yticks(yt)
    axc.set_yticklabels(yl, fontsize=6.2)
    axc.set_ylim(y + 0.4, 0.8)
    axc.set_xlim(-0.55, 0.55)
    axc.set_xticks([-0.5, -0.25, 0.0, 0.25, 0.5])
    axc.set_xlabel("C - S / method-difference contrast (pp)")
    axc.set_title("(c) S/C geometry sensitivity, full 3,200 sample", loc="left", fontsize=8.2)
    # proper legend with canonical domain labels, placed inside axes with clear padding
    legend_handles = [
        Line2D([0], [0], color=dom_colors["common"], marker=dom_markers["common"],
               markersize=3.2, lw=0.85, label="Whole scene (common)"),
        Line2D([0], [0], color=dom_colors["fixed_S_cloud"], marker=dom_markers["fixed_S_cloud"],
               markersize=3.2, lw=0.85, label="Cloud+shadow (fixed S)"),
        Line2D([0], [0], color="#777777", lw=0.75, ls=(0, (3, 2)), label="±0.5 pp tolerance"),
    ]
    axc.set_ylim(y + 0.4, 2.9)
    axc.legend(handles=legend_handles, loc="upper right", bbox_to_anchor=(0.985, 0.985),
               frameon=True, facecolor="white", edgecolor="#D0D0D0", framealpha=0.96,
               borderpad=0.45, labelspacing=0.35, handlelength=1.6, fontsize=5.9,
               borderaxespad=0.6)
    # shade group separators lightly and annotate max values
    axc.axhline(y_positions[("common", "G_A")] + 0.5, color="#CCCCCC", lw=0.45)
    axc.axhline(y_positions[("fixed_S_cloud", "G_A")] + 0.5, color="#CCCCCC", lw=0.45)


    fig.subplots_adjust(left=0.115, right=0.985, top=0.965, bottom=0.075)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    fig.savefig(OUT, format="pdf")
    # optional preview when requested by environment variable
    if os.environ.get("FIG_PREVIEW"):
        fig.savefig(os.environ["FIG_PREVIEW"], format="png", dpi=220)
    plt.close(fig)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
