#!/usr/bin/env python3
"""Audit supplemental full-F re-eval outputs (A13-15, G13-15) vs legacy/Q01e."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

EXTRA = Path(__file__).resolve().parent.parent
ROOT = EXTRA.parent
Q01E = ROOT / "Q01e"


def jload(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def main():
    # legacy Q01e by-seed rows
    qrows = {}
    with (Q01E / "q01e_block_abc_validation_by_seed.csv").open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            qrows[r["method_id"]] = r
    out = {"models": {}}
    for name in ("A13", "A14", "A15", "G13", "G14", "G15"):
        d = EXTRA / "fullf_eval" / name
        s = jload(d / "eval_summary.json")
        bj = jload(d / "cloud_mask_binned_metrics.json")
        ref = EXTRA / "eval" / name / "cloud_mask_binned_metrics.json"
        diffs = []
        if ref.is_file():
            rj = jload(ref)
            for b in rj["bins"]:
                for m in ("forest_macro_f1", "miou"):
                    diffs.append(abs(bj["bins"][b][m] - rj["bins"][b][m]))
                for c in rj["bins"][b]["f1"]:
                    diffs.append(abs(bj["bins"][b]["f1"][c] - rj["bins"][b]["f1"][c]))
        # compare full metrics with legacy Q01e row
        legacy_id = "Legacy_" + name
        legacy = qrows.get(legacy_id)
        h = s["headline"]
        if legacy:
            diffs_leg = {}
            for k in ("S0", "S1", "S2", "S3", "F_cloud"):
                diffs_leg[k] = 100 * float(h[k]) - float(legacy[k])
            if legacy.get("SCG"):
                diffs_leg["SCG"] = 100 * float(h["SCG"]) - float(legacy["SCG"])
            diffs_leg["planted_F_cloud"] = 100 * float(s["planted_f1_by_scene"]["F_cloud"]) - float(legacy["planted_F_cloud"])
        else:
            diffs_leg = None
        nrows = sum(1 for _ in (d / "block_confusions.csv").open(encoding="utf-8")) - 1
        nscg = sum(1 for _ in (d / "scg_block_summary.csv").open(encoding="utf-8")) - 1
        out["models"][name] = {
            "headline": h,
            "planted_F_cloud": s["planted_f1_by_scene"]["F_cloud"],
            "checkpoint_sha256": s.get("checkpoint_sha256"),
            "split": s.get("split"), "official_test_accessed": s.get("official_test_accessed"),
            "block_rows": nrows, "scg_rows": nscg,
            "bins_max_abs_diff_vs_task1": float(max(diffs)) if diffs else None,
            "ours_minus_legacy_pp": diffs_leg,
            "elapsed_seconds": s.get("elapsed_seconds"),
        }
        print(name, "headline", {k: round(100 * v, 4) for k, v in h.items()},
              "bins_diff", out["models"][name]["bins_max_abs_diff_vs_task1"],
              "vs_legacy_max", None if not diffs_leg else round(max(abs(v) for k, v in diffs_leg.items() if k != "planted_F_cloud"), 5),
              "rows", nrows, nscg)
    (EXTRA / "fullf_eval_audit.json").write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
