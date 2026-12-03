"""Export the per-class effective-pixel weight histogram from a v7.2 run.

Reads ``run_summary.json`` (written by train_v72.py since Step 2C) and emits:
  - ``weight_hist.json`` : bins, per-class counts, per-class mean weight, selected epoch
  - ``weight_hist.csv``  : long-format ``class,bin_left,bin_right,count`` rows
  - ``weight_hist.png``  : grouped per-class bar chart (matplotlib, Agg backend)

Only the last-epoch / selected-epoch statistics are exported; pass ``--epoch`` to
pick a specific recorded epoch instead. Auxiliary groups (CAC/U-CAC/M-CAC/P-CAC/
VF-CAC/Mask-CE) carry non-trivial weights; A/G/DualSup have no auxiliary term and
therefore no histogram, which this script reports as ``supported: false``.

Usage:
  python export_weight_hist.py --run-summary PATH/run_summary.json --output DIR
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

CLASS_NAMES = ("natural", "planted", "tree_crops", "other_veg", "built", "water", "ice", "bare")
HIST_GROUPS = ("CAC", "U-CAC", "M-CAC", "P-CAC", "VF-CAC", "Mask-CE")


def pick_epoch(summary, epoch):
    history = summary.get("history") or []
    if not history:
        raise ValueError("run_summary.json has no training history")
    if epoch is None:
        selected = summary.get("selected_last3_epoch")
        if selected is not None:
            matches = [row for row in history if row.get("epoch") == selected]
            if matches:
                return matches[0]
        return history[-1]
    matches = [row for row in history if row.get("epoch") == epoch]
    if not matches:
        raise ValueError(f"Epoch {epoch} is not present in the history")
    return matches[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-summary", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epoch", type=int, default=None, help="Defaults to the selected/last epoch")
    parser.add_argument("--no-png", action="store_true", help="Skip the PNG when matplotlib is absent")
    args = parser.parse_args()

    summary = json.loads(args.run_summary.read_text(encoding="utf8"))
    group = summary.get("group")
    row = pick_epoch(summary, args.epoch)
    bins = row.get("weight_hist_bins") or summary.get("weight_hist_bins")
    hist = row.get("per_class_weight_hist")
    means = row.get("per_class_mean_weight")
    supported = group in HIST_GROUPS and isinstance(hist, dict) and bins is not None

    payload = {
        "group": group, "seed": summary.get("seed"), "epoch": row.get("epoch"),
        "git_commit": summary.get("git_commit"), "supported": supported,
        "hist_bins": bins, "class_names": list(CLASS_NAMES),
        "per_class_weight_hist": hist if supported else None,
        "per_class_mean_weight": means,
        "definition": ("Counts of V==1 pixels whose stop-gradient auxiliary weight w_i falls in each "
                       "fixed bin [0.0,0.1),...,[0.9,1.0]; w_i==1.0 counted in the last bin."),
    }
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "weight_hist.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf8")

    with (args.output / "weight_hist.csv").open("w", encoding="utf8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(("class_id", "class_name", "bin_index", "bin_left", "bin_right", "count"))
        if supported:
            for cls in range(8):
                counts = (hist.get(str(cls)) or hist.get(cls) or [0] * (len(bins) - 1))
                for i in range(len(bins) - 1):
                    writer.writerow((cls + 1, CLASS_NAMES[cls], i, bins[i], bins[i + 1], int(counts[i])))

    if not args.no_png and supported:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np

        matrix = np.asarray(
            [(hist.get(str(cls)) or hist.get(cls) or [0] * (len(bins) - 1)) for cls in range(8)],
            dtype=np.float64)
        totals = matrix.sum(axis=1, keepdims=True)
        share = np.divide(matrix, totals, out=np.zeros_like(matrix), where=totals > 0)
        fig, ax = plt.subplots(figsize=(11, 5.2), dpi=150)
        bottoms = np.zeros(8)
        colors = plt.get_cmap("viridis")(np.linspace(0.08, 0.92, len(bins) - 1))
        for i in range(len(bins) - 1):
            ax.bar(range(8), share[:, i], bottom=bottoms, color=colors[i], width=0.72,
                   label=f"[{bins[i]:.1f}, {bins[i+1]:.1f}{']' if i == len(bins) - 2 else ')'}")
            bottoms += share[:, i]
        ax.set_xticks(range(8))
        ax.set_xticklabels([f"{n}\n(n={int(t)})" for n, t in zip(CLASS_NAMES, totals[:, 0])], fontsize=8)
        ax.set_ylabel("share of V==1 pixels")
        ax.set_ylim(0, 1)
        ax.set_title(f"{group} effective pixel-weight distribution, epoch {row.get('epoch')} "
                     f"(seed {summary.get('seed')})", fontsize=10)
        ax.legend(fontsize=7, ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.16), frameon=False)
        fig.tight_layout()
        fig.savefig(args.output / "weight_hist.png", bbox_inches="tight")
        plt.close(fig)

    print(json.dumps({"group": group, "epoch": row.get("epoch"), "supported": supported,
                      "output": str(args.output)}))


if __name__ == "__main__":
    main()
