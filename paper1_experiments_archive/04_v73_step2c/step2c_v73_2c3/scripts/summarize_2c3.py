#!/usr/bin/env python
"""Summarize Step 2C-3 evaluation artefacts (validation-only).

Usage:
  python summarize_2c3.py --run "LABEL|EVAL_DIR|SCG_DIR" [--run ...] --out-prefix PATH

Each --run entry reads EVAL_DIR/eval_summary.json (stock write_evaluation
output, plus gate_stats) and, when supplied, SCG_DIR/scg_interface_check.json.
Writes <out-prefix>.csv and <out-prefix>_verdict.json.
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
from pathlib import Path

CLOUD_SHA = "19b34161d244cd5c29e669d09a9b7f1e434d1cd7355f6edcad882312cccb81da"
CLOUD_SCENES = ("S1", "S2", "S3")


def _pct(value):
    return None if value is None else round(float(value) * 100.0, 3)


def _mean(values):
    values = [v for v in values if v is not None]
    return sum(values) / len(values) if values else None


def load_eval(eval_dir: Path) -> dict:
    payload = json.loads((eval_dir / "eval_summary.json").read_text(encoding="utf-8"))
    scenarios = payload["scenarios"]
    by_scene = payload["forest_macro_f1_by_scene"]
    s0 = scenarios["S0"]
    cloud_planted = []
    for scene in CLOUD_SCENES:
        for key, report in scenarios.items():
            if key.startswith(scene + ":"):
                cloud_planted.append(report["classes"]["planted"]["f1"])
    gate = payload.get("gate_stats", {})
    return {
        "eval_dir": str(eval_dir),
        "split": payload.get("split"),
        "official_test_accessed": payload.get("official_test_accessed"),
        "cloud_haze_v2_sha256": payload.get("cloud_haze_v2_sha256"),
        "checkpoint_sha256": payload.get("checkpoint_sha256"),
        "train_seed": payload.get("train_seed"),
        "training_provenance": payload.get("training_provenance", {}),
        "samples": payload.get("samples"),
        "S0": _pct(by_scene["S0"]),
        "S1": _pct(by_scene["S1"]),
        "S2": _pct(by_scene["S2"]),
        "S3": _pct(by_scene["S3"]),
        "F_cloud": _pct(payload["F_cloud"]),
        "S0_natural": _pct(s0["classes"]["natural"]["f1"]),
        "S0_planted": _pct(s0["classes"]["planted"]["f1"]),
        "S0_tree_crops": _pct(s0["classes"]["tree_crops"]["f1"]),
        "F_cloud_planted": _pct(_mean(cloud_planted)),
        "g_clean_mean": gate.get("g_clean", {}).get("mean"),
        "g_clean_p95": gate.get("g_clean", {}).get("p95"),
        "g_clean_max": gate.get("g_clean", {}).get("max"),
        "g_cloud_mean": gate.get("g_cloud", {}).get("mean"),
        "g_cloud_p05": gate.get("g_cloud", {}).get("p05"),
        "g_cloud_min": gate.get("g_cloud", {}).get("min"),
        "gate_threshold": gate.get("gate_threshold"),
        "adapter_config": gate.get("adapter_config") or payload.get("training_provenance", {}),
    }


def load_scg(scg_dir: Path) -> dict:
    payload = json.loads((scg_dir / "scg_interface_check.json").read_text(encoding="utf-8"))
    return {
        "SCG": _pct(payload.get("mean_forest_macro_f1_across_cloud_seeds")),
        "SCG_blocks": payload.get("block_count"),
        "SCG_passed": payload.get("passed"),
        "SCG_split": payload.get("split"),
        "SCG_official_test_accessed": payload.get("official_test_accessed"),
        "SCG_cloud_sha_ok": payload.get("cloud_haze_v2_sha256") == CLOUD_SHA,
        "SCG_rejects_44": payload.get("rejects_44_channel_input"),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", action="append", default=[], required=True,
                    help="LABEL|EVAL_DIR|SCG_DIR (pipe-separated so Windows paths survive)")
    ap.add_argument("--out-prefix", type=Path, required=True)
    args = ap.parse_args()

    rows = []
    for spec in args.run:
        parts = spec.split("|")
        if len(parts) < 2:
            raise SystemExit(f"Bad --run spec: {spec}")
        label = parts[0]
        evaldir = Path(parts[1])
        scgdir = Path(parts[2]) if len(parts) > 2 and parts[2] else None
        row = {"run": label, **load_eval(evaldir)}
        if scgdir is not None:
            row.update(load_scg(scgdir))
        else:
            row.update({"SCG": None, "SCG_blocks": None, "SCG_passed": None,
                        "SCG_split": None, "SCG_official_test_accessed": None,
                        "SCG_cloud_sha_ok": None, "SCG_rejects_44": None})
        rows.append(row)

    fields = ["run", "train_seed", "split", "official_test_accessed", "samples",
              "S0", "S1", "S2", "S3", "F_cloud",
              "S0_natural", "S0_planted", "S0_tree_crops", "F_cloud_planted",
              "g_clean_mean", "g_clean_p95", "g_clean_max",
              "g_cloud_mean", "g_cloud_p05", "g_cloud_min",
              "gate_threshold", "SCG", "SCG_blocks", "SCG_passed",
              "SCG_split", "SCG_official_test_accessed", "SCG_cloud_sha_ok",
              "SCG_rejects_44", "checkpoint_sha256", "eval_dir"]
    args.out_prefix.parent.mkdir(parents=True, exist_ok=True)
    with args.out_prefix.with_suffix(".csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

    seeds = sorted({r["train_seed"] for r in rows})
    verdict = {
        "split": "validation",
        "official_test_accessed": False,
        "cloud_haze_v2_sha256": CLOUD_SHA,
        "runs": rows,
        "compliance": {
            "split_validation": all(r["split"] == "validation" for r in rows),
            "official_test_accessed_false": all(r["official_test_accessed"] is False for r in rows),
            "cloud_haze_v2_sha256": CLOUD_SHA,
            "cloud_hash_ok": all(r["cloud_haze_v2_sha256"] == CLOUD_SHA for r in rows),
        },
        "seed_count": len(seeds),
    }
    if len(seeds) > 1:
        def stats(key):
            vals = [r[key] for r in rows if r.get(key) is not None]
            if not vals:
                return None, None
            return round(statistics.mean(vals), 3), round(statistics.stdev(vals), 3) if len(vals) > 1 else 0.0
        summary = {}
        for key in ("S0", "F_cloud", "SCG"):
            mean_v, sd_v = stats(key)
            if mean_v is not None:
                summary[key] = {"mean": mean_v, "sd": sd_v, "n": len([r for r in rows if r.get(key) is not None])}
        verdict["mean_sd"] = summary
        if summary.get("S0") and summary.get("F_cloud"):
            verdict["acceptance"] = {
                "S0_mean_ge_63.23": summary["S0"]["mean"] >= 63.23,
                "F_cloud_mean_ge_58.5": summary["F_cloud"]["mean"] >= 58.5,
                "F_cloud_sd_le_0.50": summary["F_cloud"]["sd"] <= 0.50,
                "SCG_mean_ge_52.0": (summary.get("SCG") or {}).get("mean", 0.0) >= 52.0
                if summary.get("SCG") else None,
            }
    else:
        # One seed but possibly several architectures: give every run its own verdict.
        for row in rows:
            row["acceptance_seed13"] = {
                "S0_ge_63.91": row["S0"] is not None and row["S0"] >= 63.91,
                "F_cloud_ge_58.5": row["F_cloud"] is not None and row["F_cloud"] >= 58.5,
                "S0_delta_vs_A": None if row["S0"] is None else round(row["S0"] - 64.01, 3),
            }
        verdict["seed13_acceptance"] = {r["run"]: r["acceptance_seed13"] for r in rows}
    args.out_prefix.with_suffix(".json").write_text(
        json.dumps(verdict, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(verdict, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
