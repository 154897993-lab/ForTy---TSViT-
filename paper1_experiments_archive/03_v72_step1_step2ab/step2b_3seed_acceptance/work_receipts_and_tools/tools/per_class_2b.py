"""Step 2B per-class evidence extractor.

Reads the native eval artifacts (eval_summary.json / scg_interface_check.json) and
flattens per-class P/R/F1 + confusion + support into tidy CSV/JSON. No inference.

Usage:
  python per_class_2b.py --roots ROOT [ROOT ...] --output OUT_DIR

Each ROOT is a seed root containing eval/<GROUP>/eval_summary.json and/or
eval/SCG/<GROUP>/scg_interface_check.json (e.g. step2a_seed20261113,
step2b_seed20261114, ...).
"""
import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

CLASS_NAMES = ("unknown", "natural", "planted", "tree_crops", "other_veg", "built", "water", "ice", "bare")
FOREST_CLASSES = ("natural", "planted", "tree_crops")


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_scenario(key):
    if ":" in key:
        scene, seed = key.split(":", 1)
        return scene, seed
    return key, ""


def check_confusion(matrix, support_sum, valid_pixels, where):
    if len(matrix) != 9 or any(len(row) != 9 for row in matrix):
        raise SystemExit(f"{where}: confusion is not 9x9")
    if int(sum(sum(row) for row in matrix)) != int(valid_pixels):
        raise SystemExit(f"{where}: confusion total != valid_pixels")
    if int(sum(support_sum)) != int(valid_pixels):
        raise SystemExit(f"{where}: class supports != valid_pixels")


def extract_eval(summary_path, rows, confusions):
    summary = json.loads(summary_path.read_text(encoding="utf8"))
    group = summary["group"]
    seed = summary["train_seed"]
    ckpt = summary.get("checkpoint_sha256", "")
    scenarios = summary.get("scenarios")
    if not isinstance(scenarios, dict) or len(scenarios) != 10:
        raise SystemExit(f"{summary_path}: expected 10 scenarios, got {len(scenarios) if scenarios else None}")
    for key in ("S0", *[f"S{i}:{c}" for i in (1, 2, 3) for c in
                       [f"{s}" for s in summary.get("eval_cloud_seeds", [])]]):
        if key not in scenarios:
            raise SystemExit(f"{summary_path}: missing scenario {key}")
    for key, row in scenarios.items():
        scene, cloud_seed = parse_scenario(key)
        classes = row.get("classes")
        if not isinstance(classes, dict) or set(classes) != set(CLASS_NAMES[1:]):
            raise SystemExit(f"{summary_path}: scenario {key} class set mismatch")
        for name in CLASS_NAMES[1:]:
            cls = classes[name]
            for field in ("f1", "iou", "pa", "ua", "support", "bf1"):
                if field not in cls:
                    raise SystemExit(f"{summary_path}: {key}/{name} missing {field}")
            rows.append({
                "source": "cloud_haze_v2", "group": group, "train_seed": seed,
                "scene": scene, "cloud_seed": cloud_seed, "class": name,
                "precision_ua": cls["ua"], "recall_pa": cls["pa"], "f1": cls["f1"],
                "iou": cls["iou"], "support": cls["support"], "bf1": cls["bf1"],
                "forest_macro_f1": row.get("forest_macro_f1"), "miou": row.get("miou"),
                "ece": row.get("ece"), "valid_pixels": row.get("valid_pixels"),
                "checkpoint_sha256": ckpt, "source_file": str(summary_path),
            })
        check_confusion(row["confusion"], [classes[n]["support"] for n in CLASS_NAMES[1:]],
                        row["valid_pixels"], f"{summary_path}:{key}")
        confusions[f"{group}|{seed}|{scene}|{cloud_seed or 'none'}"] = {
            "class_order": list(CLASS_NAMES), "rows": "truth", "columns": "prediction",
            "matrix": row["confusion"], "checkpoint_sha256": ckpt,
        }
    return len(scenarios)


def extract_scg(scg_path, rows, confusions):
    summary = json.loads(scg_path.read_text(encoding="utf8"))
    group = summary["group"]
    seed = summary["train_seed"]
    ckpt = summary.get("checkpoint_sha256", "")
    metrics = summary.get("metrics")
    if not isinstance(metrics, dict) or not metrics:
        raise SystemExit(f"{scg_path}: missing metrics")
    for cloud_seed, row in metrics.items():
        classes = row.get("classes")
        if not isinstance(classes, dict) or set(classes) != set(CLASS_NAMES[1:]):
            raise SystemExit(f"{scg_path}: cloud seed {cloud_seed} class set mismatch")
        for name in CLASS_NAMES[1:]:
            cls = classes[name]
            rows.append({
                "source": "SatelliteCloudGenerator", "group": group, "train_seed": seed,
                "scene": "SCG", "cloud_seed": str(cloud_seed), "class": name,
                "precision_ua": cls["ua"], "recall_pa": cls["pa"], "f1": cls["f1"],
                "iou": cls["iou"], "support": cls["support"], "bf1": cls["bf1"],
                "forest_macro_f1": row.get("forest_macro_f1"), "miou": row.get("miou"),
                "ece": row.get("ece"), "valid_pixels": row.get("valid_pixels"),
                "checkpoint_sha256": ckpt, "source_file": str(scg_path),
            })
        check_confusion(row["confusion"], [classes[n]["support"] for n in CLASS_NAMES[1:]],
                        row["valid_pixels"], f"{scg_path}:{cloud_seed}")
        confusions[f"{group}|{seed}|SCG|{cloud_seed}"] = {
            "class_order": list(CLASS_NAMES), "rows": "truth", "columns": "prediction",
            "matrix": row["confusion"], "checkpoint_sha256": ckpt,
        }
    return len(metrics)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--roots", nargs="+", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows, confusions, inputs = [], {}, []
    eval_count = scg_count = 0
    for root in args.roots:
        for summary_path in sorted(root.glob("eval/*/eval_summary.json")):
            eval_count += extract_eval(summary_path, rows, confusions)
            inputs.append({"path": str(summary_path), "sha256": sha256(summary_path)})
        for scg_path in sorted(root.glob("eval/SCG/*/scg_interface_check.json")):
            scg_count += extract_scg(scg_path, rows, confusions)
            inputs.append({"path": str(scg_path), "sha256": sha256(scg_path)})
    if not rows:
        sys.exit("No eval artifacts found")
    args.output.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0].keys())
    with (args.output / "per_class_metrics.csv").open("w", encoding="utf8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    (args.output / "per_class_confusions.json").write_text(
        json.dumps(confusions, ensure_ascii=False, indent=1) + "\n", encoding="utf8")
    manifest = {
        "purpose": "Step 2B per-class evidence; extracted from native eval artifacts, no inference",
        "class_order": list(CLASS_NAMES), "forest_classes": list(FOREST_CLASSES),
        "rows": len(rows), "scenarios": eval_count, "scg_cloud_seeds": scg_count,
        "groups": sorted({row["group"] for row in rows}),
        "train_seeds": sorted({row["train_seed"] for row in rows}),
        "inputs": inputs,
        "outputs": {"per_class_metrics.csv": sha256(args.output / "per_class_metrics.csv"),
                    "per_class_confusions.json": sha256(args.output / "per_class_confusions.json")},
    }
    (args.output / "per_class_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=1) + "\n", encoding="utf8")
    print(json.dumps({k: manifest[k] for k in ("rows", "scenarios", "groups", "train_seeds")}))


if __name__ == "__main__":
    main()
