#!/usr/bin/env python3
"""Build CAC final evaluation tables from the extracted per-seed metrics.

Gate rules (CAC contract): CAC minus archived A, forest_macro_f1, whole region,
percentage points, unrounded; S0 mean >= -1; S1-S3 mean >= +2 and every seed
strictly positive. Missing/NA -> NO_PASS.
"""
from __future__ import annotations

import csv
import datetime as dt
import json
from decimal import Decimal, localcontext
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "评估运行_20261121"
RAW = RUN / "raw_metrics.json"
OUT = RUN / "tables"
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
THRESHOLDS = {"S0": Decimal("-1"), "S1": Decimal("2"), "S2": Decimal("2"), "S3": Decimal("2")}


def dec(value):
    if value is None or value == "":
        return None
    return Decimal(str(value))


def mean(values):
    values = [v for v in values if v is not None]
    if not values:
        return None
    return sum(values, Decimal(0)) / Decimal(len(values))


def sample_sd(values):
    values = [v for v in values if v is not None]
    if len(values) < 2:
        return None
    m = mean(values)
    variance = sum((v - m) ** 2 for v in values) / Decimal(len(values) - 1)
    return variance.sqrt()


def pp(value):
    return None if value is None else value * 100


def fmt(value, places=12):
    if value is None:
        return ""
    with localcontext() as ctx:
        ctx.prec = 40
        quant = Decimal(1).scaleb(-places)
        text = format(value.quantize(quant), "f")
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return "0" if text in ("-0", "") else text


def fmt_ratio(value):
    if value is None:
        return ""
    with localcontext() as ctx:
        ctx.prec = 40
        text = format(value, "f")
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return text


def main_value(raw, role, seed, scene, region, metric):
    return dec(raw["main"][role][seed]["scenes"][scene][region][metric])


def main_support(raw, role, seed, scene, region):
    return int(raw["main"][role][seed]["scenes"][scene][region]["support"][1])


def derived_value(raw, role, seed, setting, scene, region, metric):
    key = f"{setting}|{scene}|{region}"
    return dec(raw["derived"][role][seed]["scenes"][key][metric])


def derived_support(raw, role, seed, setting, scene, region):
    key = f"{setting}|{scene}|{region}"
    return raw["derived"][role][seed]["scenes"][key].get("planted_support")


def summary_rows(raw):
    rows = []
    for role in ROLES:
        for scene in MAIN_SCENES:
            for region in REGIONS:
                for metric in METRICS:
                    values = [main_value(raw, role, seed, scene, region, metric) for seed in SEEDS]
                    valid = [v for v in values if v is not None]
                    rows.append({
                        "group": role, "setting": "main", "scene": scene, "region": region,
                        "metric": metric, "n_seeds": len(SEEDS), "n_valid_seeds": len(valid),
                        "mean_percent": fmt(pp(mean(values))), "std_ddof1_percent": fmt(pp(sample_sd(values))),
                    })
    return rows


def derived_summary_rows(raw):
    rows = []
    for role in ROLES:
        for setting in DERIVED_SETTINGS:
            for scene in DERIVED_SCENES:
                for region in REGIONS:
                    for metric in METRICS:
                        values = [derived_value(raw, role, seed, setting, scene, region, metric) for seed in SEEDS]
                        valid = [v for v in values if v is not None]
                        rows.append({
                            "group": role, "setting": setting, "scene": scene, "region": region,
                            "metric": metric, "n_seeds": len(SEEDS), "n_valid_seeds": len(valid),
                            "mean_percent": fmt(pp(mean(values))),
                            "std_ddof1_percent": fmt(pp(sample_sd(values))),
                        })
    return rows


def pair_rows(raw):
    rows = []
    for comparison, comparator in COMPARISONS:
        for scene in MAIN_SCENES:
            for region in REGIONS:
                for metric in METRICS:
                    cac = [main_value(raw, "CAC", seed, scene, region, metric) for seed in SEEDS]
                    base = [main_value(raw, comparator, seed, scene, region, metric) for seed in SEEDS]
                    deltas = [None if a is None or b is None else (a - b) * 100 for a, b in zip(cac, base)]
                    valid = [v for v in deltas if v is not None]
                    rows.append({
                        "comparison": comparison, "setting": "main", "scene": scene,
                        "region": region, "metric": metric,
                        "seed13_pp": fmt(deltas[0]), "seed14_pp": fmt(deltas[1]), "seed15_pp": fmt(deltas[2]),
                        "n_valid": len(valid), "mean_pp": fmt(mean(valid)),
                        "std_ddof1_pp": fmt(sample_sd(valid)),
                        "same_nonzero_direction": same_direction(valid),
                    })
        for setting in DERIVED_SETTINGS:
            for scene in DERIVED_SCENES:
                for region in REGIONS:
                    for metric in METRICS:
                        cac = [derived_value(raw, "CAC", seed, setting, scene, region, metric) for seed in SEEDS]
                        base = [derived_value(raw, comparator, seed, setting, scene, region, metric) for seed in SEEDS]
                        deltas = [None if a is None or b is None else (a - b) * 100 for a, b in zip(cac, base)]
                        valid = [v for v in deltas if v is not None]
                        rows.append({
                            "comparison": comparison, "setting": setting, "scene": scene,
                            "region": region, "metric": metric,
                            "seed13_pp": fmt(deltas[0]), "seed14_pp": fmt(deltas[1]), "seed15_pp": fmt(deltas[2]),
                            "n_valid": len(valid), "mean_pp": fmt(mean(valid)),
                            "std_ddof1_pp": fmt(sample_sd(valid)),
                            "same_nonzero_direction": same_direction(valid),
                        })
    return rows


def same_direction(values):
    if len(values) != 3 or any(v is None for v in values):
        return False
    return all(v > 0 for v in values) or all(v < 0 for v in values)


def planted_rows(raw):
    rows = []
    for comparison, comparator in COMPARISONS:
        for scene in MAIN_SCENES:
            for seed in SEEDS:
                cac = main_value(raw, "CAC", seed, scene, "whole", "planted_f1")
                base = main_value(raw, comparator, seed, scene, "whole", "planted_f1")
                delta = None if cac is None or base is None else (cac - base) * 100
                rows.append({
                    "comparison": comparison, "setting": "main", "scene": scene, "region": "whole",
                    "metric": "planted_f1", "seed": seed,
                    "cac_planted_f1": fmt_ratio(cac), "comparator_planted_f1": fmt_ratio(base),
                    "delta_pp": fmt(delta), "support": main_support(raw, "CAC", seed, scene, "whole"),
                })
        for setting in ("strict",):
            for scene in DERIVED_SCENES:
                for seed in SEEDS:
                    cac = derived_value(raw, "CAC", seed, setting, scene, "whole", "planted_f1")
                    base = derived_value(raw, comparator, seed, setting, scene, "whole", "planted_f1")
                    delta = None if cac is None or base is None else (cac - base) * 100
                    rows.append({
                        "comparison": comparison, "setting": setting, "scene": scene, "region": "whole",
                        "metric": "planted_f1", "seed": seed,
                        "cac_planted_f1": fmt_ratio(cac), "comparator_planted_f1": fmt_ratio(base),
                        "delta_pp": fmt(delta), "support": derived_support(raw, "CAC", seed, setting, scene, "whole"),
                    })
    return rows


def gate_block(raw):
    scenes = {}
    overall = True
    for scene in MAIN_SCENES:
        cac = [main_value(raw, "CAC", seed, scene, "whole", "forest_macro_f1") for seed in SEEDS]
        base = [main_value(raw, "A", seed, scene, "whole", "forest_macro_f1") for seed in SEEDS]
        deltas = [None if a is None or b is None else (a - b) * 100 for a, b in zip(cac, base)]
        valid = [v for v in deltas if v is not None]
        if len(valid) != 3:
            passed = False
            reason = "MISSING_OR_NA"
        else:
            mean_ok = mean(valid) >= THRESHOLDS[scene]
            direction_ok = scene == "S0" or all(v > 0 for v in valid)
            passed = bool(mean_ok and direction_ok)
            reason = None if passed else ("MEAN_BELOW_THRESHOLD" if not mean_ok else "NOT_ALL_SEEDS_POSITIVE")
        overall = overall and passed
        scenes[scene] = {
            "threshold_pp": str(THRESHOLDS[scene]),
            "seeds": {seed: {"cac": fmt_ratio(cac[i]), "a": fmt_ratio(base[i]), "delta_pp": fmt(deltas[i])}
                      for i, seed in enumerate(SEEDS)},
            "mean_pp": fmt(mean(valid)), "sample_sd_pp": fmt(sample_sd(valid)),
            "all_strictly_positive": bool(len(valid) == 3 and all(v > 0 for v in valid)),
            "all_same_nonzero_direction": same_direction(valid),
            "all_strictly_positive_required": scene != "S0",
            "pass": passed, "failure_reason": reason,
        }
    return {
        "comparison": "CAC_minus_archived_A", "metric": "forest_macro_f1", "region": "whole",
        "units": "percentage_points", "rounding_before_decision": False,
        "thresholds": {k: str(v) for k, v in THRESHOLDS.items()}, "scenes": scenes,
        "overall_pass": overall,
        "decision": "PASS_CONTINUE_CAC" if overall else "FAIL_TERMINATE_CAC_KEEP_THREE_SEEDS_AND_NEGATIVE_RESULT",
    }


def write_csv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    raw = json.loads(RAW.read_text(encoding="utf-8"))
    OUT.mkdir(parents=True, exist_ok=True)
    summary = summary_rows(raw)
    derived_summary = derived_summary_rows(raw)
    pairs = pair_rows(raw)
    planted = planted_rows(raw)
    gate = gate_block(raw)
    write_csv(OUT / "01_三种子主场景汇总.csv", summary,
              ["group", "setting", "scene", "region", "metric", "n_seeds", "n_valid_seeds",
               "mean_percent", "std_ddof1_percent"])
    write_csv(OUT / "08_派生场景汇总.csv", derived_summary,
              ["group", "setting", "scene", "region", "metric", "n_seeds", "n_valid_seeds",
               "mean_percent", "std_ddof1_percent"])
    write_csv(OUT / "03_配对差统计.csv", pairs,
              ["comparison", "setting", "scene", "region", "metric", "seed13_pp", "seed14_pp",
               "seed15_pp", "n_valid", "mean_pp", "std_ddof1_pp", "same_nonzero_direction"])
    write_csv(OUT / "04_人工林F1.csv", planted,
              ["comparison", "setting", "scene", "region", "metric", "seed",
               "cac_planted_f1", "comparator_planted_f1", "delta_pp", "support"])
    gate_rows = []
    for scene in MAIN_SCENES:
        item = gate["scenes"][scene]
        gate_rows.append({
            "gate": "CAC有效性", "comparison": "CAC-A", "scene": scene, "region": "whole",
            "metric": "forest_macro_f1", "operator": ">=", "threshold_pp": item["threshold_pp"],
            "seed13_pp": item["seeds"]["20261113"]["delta_pp"],
            "seed14_pp": item["seeds"]["20261114"]["delta_pp"],
            "seed15_pp": item["seeds"]["20261115"]["delta_pp"],
            "mean_pp": item["mean_pp"], "std_ddof1_pp": item["sample_sd_pp"],
            "same_nonzero_direction": item.get("all_same_nonzero_direction", item["all_strictly_positive"]),
            "passed": item["pass"],
        })
        if scene != "S0":
            gate_rows.append({
                "gate": "CAC种子稳定性", "comparison": "CAC-A", "scene": scene, "region": "whole",
                "metric": "forest_macro_f1", "operator": "same strict nonzero sign in all 3 seeds",
                "threshold_pp": "", "seed13_pp": item["seeds"]["20261113"]["delta_pp"],
                "seed14_pp": item["seeds"]["20261114"]["delta_pp"],
                "seed15_pp": item["seeds"]["20261115"]["delta_pp"],
                "mean_pp": item["mean_pp"], "std_ddof1_pp": item["sample_sd_pp"],
                "same_nonzero_direction": item["all_strictly_positive"],
                "passed": item["all_strictly_positive"],
            })
    write_csv(OUT / "02_逐项门槛判定.csv", gate_rows,
              ["gate", "comparison", "scene", "region", "metric", "operator", "threshold_pp",
               "seed13_pp", "seed14_pp", "seed15_pp", "mean_pp", "std_ddof1_pp",
               "same_nonzero_direction", "passed"])
    (OUT / "06_门槛结论.json").write_text(
        json.dumps(gate, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    analysis = {
        "generated_at": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        "gate": gate,
        "counts": {"summary_rows": len(summary), "derived_summary_rows": len(derived_summary),
                   "pair_rows": len(pairs), "planted_rows": len(planted)},
        "summary": summary, "derived_summary": derived_summary,
        "pairs": pairs, "planted": planted,
    }
    (OUT / "analysis.json").write_text(
        json.dumps(analysis, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({"gate": gate["overall_pass"], "decision": gate["decision"],
                      "counts": analysis["counts"], "out": str(OUT)}, ensure_ascii=False, indent=2))
    return 0 if gate["overall_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
