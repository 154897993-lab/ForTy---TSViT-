"""Export per-class weight histograms for a finished Step 2C seed root.

For each group it calls export_weight_hist.py twice:
  - ``selected/`` : the last-three-epoch selected checkpoint's epoch
  - ``all_epochs/`` : one sub-folder per epoch (full 25-epoch sweep)

Also writes ``weight_hist_index.json`` summarising which epochs were exported and
the per-class mean weights at the selected epoch.

Usage:
  python export_2c_weight_hists.py --root /home/ubuntu/paper1-v72/step2c_seed20261113 \
      --groups M-CAC P-CAC VF-CAC --output <root>/weight_hists
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

# Overridable for cross-machine handoff; defaults to the receipt-producing layout.
DEFAULT_EXPORT = Path(os.environ.get(
    "STEP2C_EXPORT_SCRIPT", "/home/ubuntu/paper1-v72/step2c_dev/repo/export_weight_hist.py"))


def load(path):
    return json.loads(Path(path).read_text(encoding="utf8"))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--groups", nargs="+", required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--export-script", type=Path, default=DEFAULT_EXPORT,
                   help="Path to export_weight_hist.py (defaults to the frozen repo copy)")
    args = p.parse_args()

    if not args.export_script.is_file():
        raise FileNotFoundError(f"export_weight_hist.py not found: {args.export_script}")
    index = {"root": str(args.root), "export_script": str(args.export_script), "groups": {}}
    for group in args.groups:
        run_path = args.root / "train" / group / "run_summary.json"
        run = load(run_path)
        selected = run.get("selected_last3_epoch")
        if selected is None:
            raise ValueError(f"{group}: run_summary has no selected_last3_epoch")
        epochs = [row["epoch"] for row in run["history"]]
        if len(epochs) != 25:
            raise ValueError(f"{group}: expected 25 history epochs, got {len(epochs)}")
        out_group = args.output / group
        subprocess.run([sys.executable, str(args.export_script),
                        "--run-summary", str(run_path),
                        "--output", str(out_group / "selected"), "--epoch", str(selected)],
                       check=True, capture_output=True, text=True)
        for epoch in epochs:
            subprocess.run([sys.executable, str(args.export_script),
                            "--run-summary", str(run_path),
                            "--output", str(out_group / "all_epochs" / f"epoch_{epoch:02d}"),
                            "--epoch", str(epoch), "--no-png"],
                           check=True, capture_output=True, text=True)
        selected_payload = load(out_group / "selected" / "weight_hist.json")
        index["groups"][group] = {
            "selected_epoch": selected,
            "epochs_exported": epochs,
            "selected_mean_weight": selected_payload["per_class_mean_weight"],
            "selected_hist": selected_payload["per_class_weight_hist"],
            "hist_bins": selected_payload["hist_bins"],
            "files": {
                "selected": "selected/weight_hist.{json,csv,png}",
                "all_epochs": "all_epochs/epoch_XX/weight_hist.{json,csv}",
            },
        }
        print(json.dumps({"group": group, "selected_epoch": selected, "epochs": len(epochs)}))

    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "weight_hist_index.json").write_text(
        json.dumps(index, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf8")
    print(json.dumps({"index": str(args.output / "weight_hist_index.json")}))


if __name__ == "__main__":
    main()
