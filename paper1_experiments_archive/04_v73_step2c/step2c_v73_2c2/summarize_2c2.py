"""Compute exact 3-seed Step 2C-2 summary (CSV + JSON) and 4-gate verdict."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(r"D:\zzzzz\Chong\第二周\项目工作区\step2c_v73_2c2")
SEEDS = (20261113, 20261114, 20261115)


def main() -> None:
    rows = []
    for s in SEEDS:
        ev = json.loads((ROOT / "eval" / f"CACstar_seed{s}_ep5" / "eval_summary.json").read_text(encoding="utf-8"))
        sc = json.loads((ROOT / "scg" / f"CACstar_seed{s}_ep5" / "scg_interface_check.json").read_text(encoding="utf-8"))
        assert ev["split"] == "validation" and ev["official_test_accessed"] is False
        assert sc["split"] == "validation" and sc["official_test_accessed"] is False and sc["block_count"] == 4989
        assert ev["cloud_haze_v2_sha256"] == "19b34161d244cd5c29e669d09a9b7f1e434d1cd7355f6edcad882312cccb81da"

        s0 = ev["scenarios"]["S0"]
        cm = np.zeros((9, 9), dtype=np.int64)
        for k, v in ev["scenarios"].items():
            if k != "S0":
                cm += np.asarray(v["confusion"], dtype=np.int64)
        tp = cm[2, 2]
        fp = cm[:, 2].sum() - tp
        fn = cm[2, :].sum() - tp
        fcloud_plt = 2 * tp / (2 * tp + fp + fn) * 100.0

        row = {
            "seed": s,
            "epoch": 5,
            "S0": round(s0["forest_macro_f1"] * 100.0, 3),
            "S1": round(ev["forest_macro_f1_by_scene"]["S1"] * 100.0, 3),
            "S2": round(ev["forest_macro_f1_by_scene"]["S2"] * 100.0, 3),
            "S3": round(ev["forest_macro_f1_by_scene"]["S3"] * 100.0, 3),
            "F_cloud": round(ev["F_cloud"] * 100.0, 3),
            "SCG": round(sc["mean_forest_macro_f1_across_cloud_seeds"] * 100.0, 3),
            "S0_natural": round(s0["classes"]["natural"]["f1"] * 100.0, 3),
            "S0_planted": round(s0["classes"]["planted"]["f1"] * 100.0, 3),
            "S0_tree_crops": round(s0["classes"]["tree_crops"]["f1"] * 100.0, 3),
            "Fcloud_planted": round(fcloud_plt, 3),
            "checkpoint_sha256": ev["checkpoint_sha256"],
            "cloud_haze_v2_sha256": ev["cloud_haze_v2_sha256"],
        }
        rows.append(row)
        print(f"seed {s}: S0={row['S0']:.3f} | S1={row['S1']:.3f} S2={row['S2']:.3f} S3={row['S3']:.3f} | "
              f"F_cloud={row['F_cloud']:.3f} | SCG={row['SCG']:.3f} | "
              f"S0_plt={row['S0_planted']:.3f} Fcloud_plt={row['Fcloud_planted']:.3f}")

    agg = {}
    print("--- 3-SEED MEAN +/- SAMPLE SD (ddof=1) ---")
    for k in ("S0", "S1", "S2", "S3", "F_cloud", "SCG", "S0_natural", "S0_planted", "S0_tree_crops", "Fcloud_planted"):
        vals = [r[k] for r in rows]
        m = float(np.mean(vals))
        sd = float(np.std(vals, ddof=1))
        agg[k] = {"mean": round(m, 3), "sd": round(sd, 3)}
        print(f"{k:15s}: {m:.3f} +/- {sd:.3f}")

    gates = {
        "S0_mean_ge_63_33": agg["S0"]["mean"] >= 63.33,
        "F_cloud_mean_ge_58_5": agg["F_cloud"]["mean"] >= 58.5,
        "F_cloud_sd_le_0_50": agg["F_cloud"]["sd"] <= 0.50,
        "SCG_mean_ge_52_0": agg["SCG"]["mean"] >= 52.0,
    }
    all_pass = all(gates.values())
    verdict = {
        "protocol": "step2c2_cacstar_3seed_v1",
        "recipe": "Stage1: Clean-BN + alpha=0.2, lambda=1.0 (25ep) -> Stage2: Clean-Anchored FT (g=0.5, a=0.1, l=1.0, mu=0.0, lr=5e-5->1e-5, Clean-BN, fixed epoch 5, no BN recal)",
        "split": "validation",
        "official_test_accessed": False,
        "cloud_haze_v2_sha256": "19b34161d244cd5c29e669d09a9b7f1e434d1cd7355f6edcad882312cccb81da",
        "per_seed": rows,
        "aggregate_mean_sd": agg,
        "gates": gates,
        "all_four_gates_pass": all_pass,
    }
    (ROOT / "step2c2_verdict.json").write_text(json.dumps(verdict, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    with (ROOT / "step2c2_summary.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print("GATES:", json.dumps(gates), "ALL_PASS:", all_pass)


if __name__ == "__main__":
    main()
