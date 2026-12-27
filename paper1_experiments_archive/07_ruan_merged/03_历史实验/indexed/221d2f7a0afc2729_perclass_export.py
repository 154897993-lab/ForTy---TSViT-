"""Export validation class metrics from a saved v7.2 evaluation summary."""

import argparse
import json
from pathlib import Path
import re


FOREST = ("natural", "planted", "tree_crops")
RAW_IDS = (1, 2, 3)
GROUPS = {"A": "A", "G": "G", "DualSup": "DualSup", "CAC": "CAC", "A+R": "A_plus_R"}
CLOUD_SEEDS = ("20261201", "20261202", "20261203")
CASES = {"S0", *(f"S{scene}:{cloud}" for scene in (1, 2, 3) for cloud in CLOUD_SEEDS)}
TOLERANCE = 1e-6


def build_records(summary):
    if summary["split"] != "validation" or summary["official_test_accessed"] is not False:
        raise ValueError("Only sealed-test, validation-only v7.2 receipts are accepted")
    if (summary["group"] not in GROUPS or summary["samples"] != 19661
            or set(summary["scenarios"]) != CASES):
        raise ValueError("Expected a complete val_19661 Step 2 receipt")
    for name, report in summary["scenarios"].items():
        scene, _, cloud = name.partition(":")
        classes = report["classes"]
        full = report["confusion"]
        if (len(full) != 9 or any(len(row) != 9 for row in full)
                or any(type(value) is not int or value < 0 for row in full for value in row)
                or any(full[0]) or any(row[0] for row in full)):
            raise ValueError(f"Invalid raw 9x9 confusion matrix: {name}")
        three = [[full[i][j] for j in RAW_IDS] for i in RAW_IDS]
        outside = [sum(full[i][4:]) for i in RAW_IDS]
        metrics = {}
        for idx, label in enumerate(FOREST):
            values = classes[label]
            class_id = RAW_IDS[idx]
            tp = full[class_id][class_id]
            support = sum(full[class_id])
            predictions = sum(row[class_id] for row in full)
            precision = tp / predictions if predictions else None
            recall = tp / support if support else None
            f1 = 2 * tp / (support + predictions) if support + predictions else None
            if (values["support"] != support
                    or support != sum(three[idx]) + outside[idx]):
                raise ValueError(f"Support mismatch for {name}: {label}")
            for actual, expected in ((precision, values["ua"]), (recall, values["pa"]), (f1, values["f1"])):
                if actual is None or expected is None:
                    if actual != expected:
                        raise ValueError(f"Unexpected undefined metric for {name}: {label}")
                elif abs(actual - expected) > TOLERANCE:
                    raise ValueError(f"Class metric mismatch for {name}: {label}")
            metrics[label] = {"precision": values["ua"], "recall": values["pa"],
                              "f1": values["f1"], "support": support}
        macro = sum(metrics[label]["f1"] for label in FOREST) / len(FOREST)
        error = abs(macro - report["forest_macro_f1"])
        if error > TOLERANCE:
            raise ValueError(f"Equal-weight Macro F1 mismatch for {name}: {error}")
        yield {
            "group": summary["group"], "train_seed": summary["train_seed"],
            "split": "validation", "scene": scene, "cloud_seed": int(cloud) if cloud else None,
            "val_manifest_sha256": summary["val_manifest_sha256"],
            "checkpoint_sha256": summary["checkpoint_sha256"], "classes": metrics,
            "forest_macro_f1_original": report["forest_macro_f1"],
            "forest_macro_f1_equal_weight": macro, "abs_error": error,
            "forest_confusion_3x3": {"class_order": FOREST, "counts": three},
            "forest_rows_with_other_prediction": {
                "truth_order": FOREST, "prediction_order": (*FOREST, "other_valid_classes"),
                "counts": [row + [other] for row, other in zip(three, outside)],
            },
            "raw_confusion_9x9": {"raw_class_order": list(range(9)), "counts": full},
            "official_test_accessed": False,
        }


def export(source, runs, step):
    summary = json.loads(source.read_text(encoding="utf-8"))
    records = list(build_records(summary))
    directory = runs / f"{step}_{GROUPS[summary['group']]}_s{summary['train_seed']}"
    directory.mkdir(parents=True, exist_ok=True)
    for record in records:
        cloud = record["cloud_seed"] if record["cloud_seed"] is not None else "NA"
        dest = directory / f"eval_perclass_validation_{record['scene']}_c{cloud}.json"
        data = json.dumps(record, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
        if dest.exists() and dest.read_text(encoding="utf-8") != data:
            raise ValueError(f"Output already exists with different content: {dest}")
        if not dest.exists():
            dest.write_text(data, encoding="utf-8")
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--step", choices=("2A", "2B"), required=True)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("summaries", type=Path, nargs="+")
    args = parser.parse_args()
    total = sum(len(export(path, args.runs, args.step)) for path in args.summaries)
    print(f"Validated and exported {total} validation scenario records.")


if __name__ == "__main__":
    main()
