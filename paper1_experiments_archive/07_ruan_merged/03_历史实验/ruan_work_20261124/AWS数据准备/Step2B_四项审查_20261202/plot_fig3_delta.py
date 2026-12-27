"""Create the Fig. 3 paired-difference panel from the audited CSV."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import MultipleLocator
import numpy as np


def main():
    folder = Path(__file__).resolve().parent
    with (folder / "Fig3_配对DeltaNLL.csv").open(encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))
    seasons = [int(r["unaffected_seasons"]) for r in rows]
    assert seasons == [4, 3, 2]
    values = np.array([[float(r[k]) for k in ("CAC_minus_DualSup_mean_nll", "ci95_low", "ci95_high")]
                       for r in rows])
    point, low, high = values.T
    blocks = int(rows[0]["spatial_blocks"])
    reps = int(rows[0]["repeats"])
    assert (low <= point).all() and (point <= high).all() and blocks > 0 and reps == 2000

    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 8,
                         "axes.labelsize": 8, "axes.linewidth": .8,
                         "xtick.labelsize": 8, "ytick.labelsize": 8,
                         "svg.fonttype": "none", "pdf.fonttype": 42}):
        fig, ax = plt.subplots(figsize=(96/25.4, 69/25.4))
        fig.subplots_adjust(left=.22, right=.96, bottom=.29, top=.93)
        ax.axhline(0, color="#5C6670", linestyle=(0, (4, 3)), linewidth=.9)
        ax.errorbar(range(3), point, yerr=[point-low, high-point], fmt="o",
                    color="#A94212", markersize=4.5, linewidth=1.25, capsize=3,
                    markeredgecolor="#802C0A", markeredgewidth=.7)
        ax.set(xlim=(-.33, 2.33), ylim=(-.031, .005),
               xlabel="Unaffected seasons", ylabel="Δ mean true-class NLL\n(CAC − DualSup)")
        ax.set_xticks(range(3), [str(k) for k in seasons])
        ax.yaxis.set_major_locator(MultipleLocator(.01))
        ax.spines[["top", "right"]].set_visible(False)
        fig.text(.22, .055, f"95% paired spatial-block CI\n{blocks:,} blocks · {reps:,} resamples",
                 fontsize=7.2, color="#383F45")
        for ext in ("png", "pdf", "svg"):
            fig.savefig(folder / f"Fig3_DeltaNLL_panel.{ext}", dpi=300, facecolor="white")
        plt.close(fig)


if __name__ == "__main__":
    main()
