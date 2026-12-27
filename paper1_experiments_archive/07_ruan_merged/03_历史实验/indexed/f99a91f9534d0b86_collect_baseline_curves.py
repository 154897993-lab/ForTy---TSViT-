"""Verify and aggregate the A and A+R concentration curves."""
import argparse
import csv
import gzip
import hashlib
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

import numpy as np

from eval_baseline_curves import CHECKPOINTS, GRID_SHA, NORM_SHA, ROOT, SAMPLES, VAL_SHA, read_grid

ENGINE_SHA = "19b34161d244cd5c29e669d09a9b7f1e434d1cd7355f6edcad882312cccb81da"
ANCHOR = (0.4, 0.6)
SEEDS = (20261201, 20261202, 20261203)
METRICS = ("S1", "S2", "S3", "F_cloud")


def sha(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def forest_f1(cm):
    forest = slice(1, 4)
    true_positive = np.diag(cm)[forest]
    actual = cm.sum(axis=1)[forest]
    predicted = cm.sum(axis=0)[forest]
    if np.any(actual == 0):
        raise ValueError("A forest class has no reference pixels")
    return float((2.0 * true_positive / (actual + predicted)).mean())


def close(actual, expected, field):
    if actual is None or not math.isclose(actual, expected, rel_tol=0.0, abs_tol=1e-12):
        raise ValueError(f"{field} differs from recomputation: {actual} vs {expected}")


def validate_report(path, family, models, weights, coverage, seed, grid_rows):
    with gzip.open(path, "rt", encoding="utf-8") as source:
        report = json.load(source)
    expected = dict(split="validation", official_test_accessed=False, samples=SAMPLES,
                    smoke=False, family=family, coverage=coverage, cloud_seed=seed,
                    val_manifest_sha256=VAL_SHA, norm_sha256=NORM_SHA, grid_sha256=GRID_SHA,
                    engine_sha256=ENGINE_SHA, models=models, weights=weights,
                    recovery_sha256=sha(ROOT / "repo" / "eval_ar_v72.py") if family == "AR" else None)
    if report["script_sha256"] != sha(Path(__file__).parent / "eval_baseline_curves.py"):
        raise ValueError(f"{path.name}: evaluator fingerprint is unknown")
    for key, value in expected.items():
        if report[key] != value:
            raise ValueError(f"{path.name}: {key} does not match the locked run")
    conditions = [[scene, float(row["alpha_op"])] for row in grid_rows
                  for scene in METRICS[:3] if row[scene] == "evaluate"]
    if report["conditions"] != conditions:
        raise ValueError(f"{path.name}: unexpected scene-opacity combinations")
    blocks = report["blocks"]
    if len(blocks) != 1663 or len(set(blocks)) != len(blocks):
        raise ValueError(f"{path.name}: expected 1663 unique spatial blocks")
    matrices = np.asarray(report["confusion"])
    if (matrices.shape != (len(models), len(conditions), len(blocks), 9, 9)
            or matrices.dtype.kind not in "iu" or (matrices < 0).any()
            or matrices[..., 0, :].any() or matrices[..., :, 0].any()):
        raise ValueError(f"{path.name}: invalid confusion matrices")
    totals = matrices.sum(axis=2)
    target = totals.sum(axis=-1)
    if not np.all(target == target[0, 0]):
        raise ValueError(f"{path.name}: changed ground-truth support between conditions")
    lookup = {(row["model"], float(row["alpha_op"])): row for row in report["scores"]}
    if len(lookup) != len(models) * len(grid_rows) or len(lookup) != len(report["scores"]):
        raise ValueError(f"{path.name}: incomplete or duplicate result rows")

    verified = []
    for model_index, model in enumerate(models):
        for row in grid_rows:
            alpha = float(row["alpha_op"])
            result = lookup[model, alpha]
            if (float(result["coverage"]) != coverage or int(result["cloud_seed"]) != seed
                    or result["part"] != row["part"]):
                raise ValueError(f"{path.name}: result row metadata changed")
            recomputed = {}
            for scene in METRICS[:3]:
                if row[scene] == "evaluate":
                    recomputed[scene] = forest_f1(totals[model_index, conditions.index([scene, alpha])])
                    close(result[scene], recomputed[scene], scene)
                else:
                    if result[scene] is not None:
                        raise ValueError(f"{path.name}: ineligible {scene} has a score")
                    recomputed[scene] = None
            if row["F_cloud"] == "N/A":
                if result["F_cloud"] is not None:
                    raise ValueError(f"{path.name}: ineligible F_cloud has a score")
                recomputed["F_cloud"] = None
            else:
                recomputed["F_cloud"] = statistics.mean(recomputed.values())
                close(result["F_cloud"], recomputed["F_cloud"], "F_cloud")
            verified.append(dict(model=model, part=row["part"], coverage=coverage, alpha_op=alpha,
                                 cloud_seed=seed, **recomputed))
    return verified, blocks


def anchor_rows(anchors, model, expected_sha):
    data = json.loads((anchors / model / "eval_summary.json").read_text(encoding="utf-8"))
    fields = dict(split="validation", official_test_accessed=False, samples=SAMPLES, val_manifest_sha256=VAL_SHA,
                  norm_stats_sha256=NORM_SHA, cloud_haze_v2_sha256=ENGINE_SHA, checkpoint_sha256=expected_sha,
                  target_coverage=ANCHOR[0], alpha_op=ANCHOR[1], eval_cloud_seeds=list(SEEDS))
    fields["group"] = "A+R" if model.startswith("AR") else "A"
    fields["train_seed"] = 20261100 + int(model[-2:])
    if any(data[key] != value for key, value in fields.items()):
        raise ValueError(f"{model}: locked anchor provenance mismatch")
    result = []
    for seed in SEEDS:
        scenes = {scene: data["scenarios"][f"{scene}:{seed}"]["forest_macro_f1"] for scene in METRICS[:3]}
        result.append(dict(model=model, part="anchor", coverage=ANCHOR[0], alpha_op=ANCHOR[1], cloud_seed=seed,
                           **scenes, F_cloud=statistics.mean(scenes.values())))
    close(data["F_cloud"], statistics.mean(row["F_cloud"] for row in result), f"{model} anchor F_cloud")
    return result


def curves(rows):
    groups = defaultdict(list)
    for row in rows:
        if row["part"] in ("anchor", "curve"):
            groups[row["model"], row["coverage"], row["alpha_op"]].append(row)
    result = []
    for (model, coverage, alpha), bucket in sorted(groups.items()):
        if sorted(row["cloud_seed"] for row in bucket) != list(SEEDS):
            raise ValueError(f"Curve point missing a cloud seed for {model} {coverage}/{alpha}")
        scores = {}
        for metric in METRICS:
            values = [row[metric] for row in bucket]
            scores[metric] = None if values == [None] * len(SEEDS) else statistics.mean(values)
        result.append(dict(model=model, coverage=coverage, alpha_op=alpha, cloud_seeds=len(SEEDS), **scores))
    return result


def train_seed_summary(curve_points, family):
    groups = defaultdict(list)
    for row in curve_points:
        groups[row["coverage"], row["alpha_op"]].append(row)
    result = []
    for (coverage, alpha), bucket in sorted(groups.items()):
        if len(bucket) != 3:
            raise ValueError("Expected three training seeds at each curve point")
        averages = {}
        for metric in METRICS:
            values = [row[metric] for row in bucket]
            eligible = values != [None] * 3
            averages[metric] = statistics.mean(values) if eligible else None
            averages[metric + "_sample_sd"] = statistics.stdev(values) if eligible else None
        result.append(dict(family=family, coverage=coverage, alpha_op=alpha, train_seeds=3, **averages))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=CHECKPOINTS, required=True)
    parser.add_argument("--grid", type=Path, required=True)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--anchors", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--check-available", action="store_true")
    args = parser.parse_args()

    grid = read_grid(args.grid)
    models = [f"{args.family}{seed}" for seed in (13, 14, 15)]
    weights = dict(zip(models, CHECKPOINTS[args.family], strict=True))
    scores = []
    source_hashes = {}
    expected_blocks = None
    for (coverage, seed), rows in sorted(grid.items()):
        path = args.raw / f"coverage{round(coverage * 100):02d}_{seed}.json.gz"
        if not path.exists() and args.check_available:
            continue
        verified, blocks = validate_report(path, args.family, models, weights, coverage, seed, rows)
        if expected_blocks is not None and expected_blocks != blocks:
            raise ValueError("Spatial-block ordering changed")
        expected_blocks = blocks
        scores += verified
        source_hashes[path.name] = sha(path)
        print(f"VERIFIED {path.name} rows={len(verified)}", flush=True)
    if args.check_available:
        if not source_hashes:
            raise ValueError("No reports available")
        return

    if len(scores) != 27 * len(models) or args.anchors is None:
        raise ValueError("Expected a complete sweep and a locked anchor for each model")
    for model in models:
        scores += anchor_rows(args.anchors, model, weights[model])
    mean_curves = curves(scores)
    if len(mean_curves) != 30:
        raise ValueError("Unexpected curve row count")

    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output / "all_points_by_cloud_seed.csv", scores)
    write_csv(args.output / "curves_by_training_seed.csv", mean_curves)
    write_csv(args.output / "curves_three_seed_summary.csv", train_seed_summary(mean_curves, args.family))
    receipt = dict(family=args.family, split="validation", samples=SAMPLES, official_test_accessed=False,
                   scan_points_per_model=27, anchor_points_per_model=len(SEEDS), models=weights,
                   anchor_sha256={model: sha(args.anchors / model / "eval_summary.json") for model in models},
                   scanner_sha256=sha(Path(__file__).parent / "eval_baseline_curves.py"),
                   grid_sha256=GRID_SHA, val_manifest_sha256=VAL_SHA, engine_sha256=ENGINE_SHA,
                   raw_reports=source_hashes)
    receipt["output_sha256"] = {path.name: sha(path) for path in sorted(args.output.glob("*.csv"))}
    stage = args.output / "receipt.json.tmp"
    stage.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    stage.replace(args.output / "receipt.json")
    print(f"SWEEP_VERIFIED {args.family} {len(source_hashes)} reports", flush=True)


if __name__ == "__main__":
    main()
