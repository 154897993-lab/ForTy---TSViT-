#!/usr/bin/env python3
"""Independent recomputation of the CAC tables using exact Fractions.

Uses a separate arithmetic path from build_tables.py (Fraction vs Decimal) and
checks every summary, derived summary, paired-difference and gate value.
"""
from __future__ import annotations

import json
import math
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "评估运行_20261121"
RAW = json.loads((RUN / "raw_metrics.json").read_text(encoding="utf-8"))
ANALYSIS = json.loads((RUN / "tables" / "analysis.json").read_text(encoding="utf-8"))
SEEDS = ("20261113", "20261114", "20261115")
ROLES = ("CAC", "A", "B_ind_30pct", "B_ind_50pct")
MAIN_SCENES = ("S0", "S1", "S2", "S3")
REGIONS = ("whole", "boundary", "cloud", "noncloud")
METRICS = ("forest_macro_f1", "planted_f1", "macro_f1", "miou")
DERIVED_SCENES = ("S2", "S3")
DERIVED_SETTINGS = ("coverage_0.2", "coverage_0.4", "coverage_0.7",
                    "intensity_heavy", "intensity_light", "intensity_medium", "strict")
COMPARISONS = (("CAC-A", "A"), ("CAC-B_ind_30pct", "B_ind_30pct"),
               ("CAC-B_ind_50pct", "B_ind_50pct"))
THRESHOLDS = {"S0": Fraction(-1), "S1": Fraction(2), "S2": Fraction(2), "S3": Fraction(2)}
TOL = 1e-9


def f(value):
    return None if value is None or value == "" else Fraction(DecimalText(value))


def DecimalText(value):
    # Fraction(str) accepts decimal strings exactly.
    return str(value)


def mean(values):
    values = [v for v in values if v is not None]
    return sum(values, Fraction(0)) / len(values) if values else None


def sample_sd(values):
    values = [v for v in values if v is not None]
    if len(values) < 2:
        return None
    m = mean(values)
    var = sum((v - m) ** 2 for v in values) / (len(values) - 1)
    return math.sqrt(float(var))


def main_value(role, seed, scene, region, metric):
    return f(RAW["main"][role][seed]["scenes"][scene][region][metric])


def derived_value(role, seed, setting, scene, region, metric):
    return f(RAW["derived"][role][seed]["scenes"][f"{setting}|{scene}|{region}"][metric])


def pp(value):
    return None if value is None else value * 100


def check_row(key, reported, independent, errors):
    if reported == "":
        if independent is not None:
            errors.append({"key": key, "issue": "reported blank but independent non-null"})
        return
    try:
        rep = float(reported)
    except ValueError:
        errors.append({"key": key, "issue": f"unparseable reported value {reported!r}"})
        return
    if independent is None:
        errors.append({"key": key, "issue": "independent null"})
        return
    diff = abs(rep - float(independent))
    if diff > TOL:
        errors.append({"key": key, "reported": rep, "independent": float(independent), "abs_diff": diff})


def main() -> int:
    errors = []
    checked = 0
    max_diff = 0.0

    def note(key, reported, independent):
        nonlocal checked, max_diff
        checked += 1
        if reported != "" and independent is not None:
            max_diff = max(max_diff, abs(float(reported) - float(independent)))
        check_row(key, reported, independent, errors)

    summary_by_key = {(r["group"], r["scene"], r["region"], r["metric"]): r
                      for r in ANALYSIS["summary"]}
    for role in ROLES:
        for scene in MAIN_SCENES:
            for region in REGIONS:
                for metric in METRICS:
                    vals = [main_value(role, seed, scene, region, metric) for seed in SEEDS]
                    row = summary_by_key[(role, scene, region, metric)]
                    note(f"summary/{role}/{scene}/{region}/{metric}/mean",
                         row["mean_percent"], pp(mean(vals)))
                    note(f"summary/{role}/{scene}/{region}/{metric}/sd",
                         row["std_ddof1_percent"], pp(sample_sd(vals)))
                    if int(row["n_valid_seeds"]) != sum(v is not None for v in vals):
                        errors.append({"key": f"summary/{role}/{scene}/{region}/{metric}/n", "issue": "n_valid mismatch"})

    derived_by_key = {(r["group"], r["setting"], r["scene"], r["region"], r["metric"]): r
                      for r in ANALYSIS["derived_summary"]}
    for role in ROLES:
        for setting in DERIVED_SETTINGS:
            for scene in DERIVED_SCENES:
                for region in REGIONS:
                    for metric in METRICS:
                        vals = [derived_value(role, seed, setting, scene, region, metric) for seed in SEEDS]
                        row = derived_by_key[(role, setting, scene, region, metric)]
                        note(f"derived/{role}/{setting}/{scene}/{region}/{metric}/mean",
                             row["mean_percent"], pp(mean(vals)))
                        note(f"derived/{role}/{setting}/{scene}/{region}/{metric}/sd",
                             row["std_ddof1_percent"], pp(sample_sd(vals)))

    pair_by_key = {(r["comparison"], r["setting"], r["scene"], r["region"], r["metric"]): r
                   for r in ANALYSIS["pairs"]}
    for comparison, comparator in COMPARISONS:
        for scene in MAIN_SCENES:
            for region in REGIONS:
                for metric in METRICS:
                    cac = [main_value("CAC", seed, scene, region, metric) for seed in SEEDS]
                    base = [main_value(comparator, seed, scene, region, metric) for seed in SEEDS]
                    deltas = [None if a is None or b is None else (a - b) * 100 for a, b in zip(cac, base)]
                    row = pair_by_key[(comparison, "main", scene, region, metric)]
                    for idx, seed in enumerate(SEEDS):
                        note(f"pair/{comparison}/main/{scene}/{region}/{metric}/{seed}",
                             row[f"seed{idx+13}_pp"], deltas[idx])
                    note(f"pair/{comparison}/main/{scene}/{region}/{metric}/mean",
                         row["mean_pp"], mean(deltas))
                    note(f"pair/{comparison}/main/{scene}/{region}/{metric}/sd",
                         row["std_ddof1_pp"], sample_sd(deltas))
        for setting in DERIVED_SETTINGS:
            for scene in DERIVED_SCENES:
                for region in REGIONS:
                    for metric in METRICS:
                        cac = [derived_value("CAC", seed, setting, scene, region, metric) for seed in SEEDS]
                        base = [derived_value(comparator, seed, setting, scene, region, metric) for seed in SEEDS]
                        deltas = [None if a is None or b is None else (a - b) * 100 for a, b in zip(cac, base)]
                        row = pair_by_key[(comparison, setting, scene, region, metric)]
                        for idx, seed in enumerate(SEEDS):
                            note(f"pair/{comparison}/{setting}/{scene}/{region}/{metric}/{seed}",
                                 row[f"seed{idx+13}_pp"], deltas[idx])
                        note(f"pair/{comparison}/{setting}/{scene}/{region}/{metric}/mean",
                             row["mean_pp"], mean(deltas))
                        note(f"pair/{comparison}/{setting}/{scene}/{region}/{metric}/sd",
                             row["std_ddof1_pp"], sample_sd(deltas))

    gate = {"scenes": {}, "overall_pass": True}
    for scene in MAIN_SCENES:
        cac = [main_value("CAC", seed, scene, "whole", "forest_macro_f1") for seed in SEEDS]
        base = [main_value("A", seed, scene, "whole", "forest_macro_f1") for seed in SEEDS]
        deltas = [None if a is None or b is None else (a - b) * 100 for a, b in zip(cac, base)]
        if any(v is None for v in deltas):
            passed = False
        else:
            passed = mean(deltas) >= THRESHOLDS[scene] and (scene == "S0" or all(v > 0 for v in deltas))
        gate["scenes"][scene] = {
            "mean_pp": float(mean(deltas)) if all(v is not None for v in deltas) else None,
            "all_positive": all(v is not None and v > 0 for v in deltas),
            "pass": bool(passed),
        }
        gate["overall_pass"] = gate["overall_pass"] and bool(passed)
    reported_gate = ANALYSIS["gate"]
    if gate["overall_pass"] != reported_gate["overall_pass"]:
        errors.append({"key": "gate/overall_pass", "independent": gate["overall_pass"],
                       "reported": reported_gate["overall_pass"]})
    for scene in MAIN_SCENES:
        rep = reported_gate["scenes"][scene]
        ind = gate["scenes"][scene]
        if rep["pass"] != ind["pass"]:
            errors.append({"key": f"gate/{scene}/pass", "reported": rep["pass"], "independent": ind["pass"]})
        if ind["mean_pp"] is not None:
            note(f"gate/{scene}/mean", rep["mean_pp"], ind["mean_pp"])

    result = {
        "status": "PASS" if not errors else "FAIL",
        "checked_values": checked,
        "max_abs_difference": max_diff,
        "tolerance": TOL,
        "gate_independent": gate,
        "gate_reported": {"overall_pass": reported_gate["overall_pass"],
                          "scenes": {s: reported_gate["scenes"][s]["pass"] for s in MAIN_SCENES}},
        "errors": errors[:50],
        "error_count": len(errors),
        "method": "exact Fraction arithmetic for ratios/differences/means; math.sqrt on exact variance for sd",
    }
    (RUN / "tables" / "05_独立算式复核.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({k: result[k] for k in ("status", "checked_values", "max_abs_difference", "error_count")},
                     ensure_ascii=False, indent=2))
    return 0 if result["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
