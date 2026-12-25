"""Check 43 gates on precomputed whole-scene forest macro F1 (0–1).
Input JSON: {"S0": {"A": {"20261113": 0.5, ...}, "B_ind": {...}}, ...}.
A is archived; B_ind is the new retry. Missing/invalid entries cannot pass.
This tool does not train, load weights, or read data. Exit codes 0=pass, 1=no pass.
"""
import json
import sys
from decimal import Decimal, localcontext
from fractions import Fraction
from pathlib import Path

SEEDS = ("20261113", "20261114", "20261115")
THRESHOLDS = {"S0": -1, "S1": 2, "S2": 2, "S3": 2}


def score(table, scene, group, seed):
    try:
        value = table[scene][group][seed]
    except (KeyError, TypeError):
        return None
    if type(value) not in (int, Decimal):
        return None
    value = Decimal(value)
    return Fraction(value) if value.is_finite() and 0 <= value <= 1 else None


def display(value):
    with localcontext() as ctx:
        ctx.prec = 28
        return str(Decimal(value.numerator) / Decimal(value.denominator))


def check(table):
    scenes = {}
    for scene, threshold in THRESHOLDS.items():
        pairs = {seed: (score(table, scene, "A", seed), score(table, scene, "B_ind", seed)) for seed in SEEDS}
        missing = [f"{group}:{seed}" for seed, pair in pairs.items() for group, value in zip(("A", "B_ind"), pair) if value is None]
        diff = {seed: (b - a) * 100 for seed, (a, b) in pairs.items() if a is not None and b is not None}
        result = {"minimum_mean_pp": threshold, "require_all_strictly_positive": scene != "S0", "missing_or_invalid": missing, "delta_pp_display": {seed: display(x) for seed, x in diff.items()}, "mean_pp_display": None, "status": "NO_PASS"}
        if not missing:
            total = sum(diff.values())
            result["mean_pp_display"] = display(total / len(SEEDS))
            if total >= threshold * len(SEEDS) and (scene == "S0" or all(x > 0 for x in diff.values())):
                result["status"] = "PASS"
        scenes[scene] = result
    return {"status": "PASS" if all(x["status"] == "PASS" for x in scenes.values()) else "NO_PASS", "scenes": scenes}


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("Usage: python <this_script.py> <precomputed_scores.json>")
    data = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8-sig"), parse_float=Decimal, parse_constant=lambda _: None)
    result = check(data)
    print(json.dumps(result, indent=2))
    sys.exit(0 if result["status"] == "PASS" else 1)
