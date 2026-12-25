"""Audit A/CAC three seeds: config hashes, 9x9 confusion integrity, non-forest collapse.

Reads existing run/eval artifacts only. Used for the Step 2B acceptance package.
"""
import argparse
import hashlib
import json
from pathlib import Path

import torch

CLASSES = ("natural", "planted", "tree_crops", "other_veg", "built", "water", "ice", "bare")
FOREST = (1, 2, 3)   # raw class ids; natural/planted/tree_crops
NONFOREST = (4, 5, 6, 7, 8)
SCENES = ("S1", "S2", "S3")


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def canon(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()


def h(obj):
    return hashlib.sha256(canon(obj)).hexdigest()


def load(path):
    return json.loads(Path(path).read_text(encoding="utf8"))


def matrix_rates(cm):
    total = sum(sum(row) for row in cm)
    forest_support = sum(sum(cm[i][1:]) for i in FOREST)
    nonforest_support = sum(sum(cm[i][1:]) for i in NONFOREST)
    forest_to_nonforest = sum(cm[i][j] for i in FOREST for j in NONFOREST)
    nonforest_to_forest = sum(cm[i][j] for i in NONFOREST for j in FOREST)
    forest_to_otherveg = sum(cm[i][4] for i in FOREST)
    forest_to_built = sum(cm[i][5] for i in FOREST)
    return {
        "forest_support": forest_support,
        "nonforest_support": nonforest_support,
        "forest_to_nonforest_rate": forest_to_nonforest / forest_support if forest_support else None,
        "nonforest_to_forest_rate": nonforest_to_forest / nonforest_support if nonforest_support else None,
        "forest_to_otherveg_rate": forest_to_otherveg / forest_support if forest_support else None,
        "forest_to_built_rate": forest_to_built / forest_support if forest_support else None,
        "predicted_forest_rate": sum(cm[i][j] for i in range(9) for j in FOREST) / total if total else None,
        "predicted_otherveg_rate": sum(cm[i][4] for i in range(9)) / total if total else None,
    }


def scene_metrics(summary, scene):
    rows = [v for k, v in summary["scenarios"].items() if k == scene or k.startswith(scene + ":")]
    out = {"forest_macro_f1": sum(r["forest_macro_f1"] for r in rows) / len(rows)}
    forest_f1 = [sum(r["classes"][c]["f1"] for r in rows) / len(rows) for c in ("natural", "planted", "tree_crops")]
    nonforest_f1 = [sum(r["classes"][c]["f1"] for r in rows) / len(rows) for c in ("other_veg", "built", "water", "ice", "bare")]
    out["forest_macro_f1_by_class"] = dict(zip(("natural", "planted", "tree_crops"), forest_f1))
    out["nonforest_macro_f1"] = sum(nonforest_f1) / len(nonforest_f1)
    out["nonforest_f1_by_class"] = dict(zip(("other_veg", "built", "water", "ice", "bare"), nonforest_f1))
    rates = [matrix_rates(r["confusion"]) for r in rows]
    for key in rates[0]:
        out[key] = sum(r[key] for r in rates) / len(rates)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--root-prefix", type=Path, default=Path("/home/ubuntu/paper1-v72"))
    args = parser.parse_args()
    roots = {20261113: "step2a_seed20261113", 20261114: "step2b_seed20261114", 20261115: "step2b_seed20261115"}
    report = {"config": {}, "confusion_integrity_seed20261114_A": {}, "scenes": {}}

    # 1) config hashes from run_summary and checkpoint provenance
    config_hash = None
    for seed, name in roots.items():
        root = args.root_prefix / name
        for group in ("A", "CAC"):
            run = load(root / "train" / group / "run_summary.json")
            ckpt_path = root / "train" / group / "best.pt"
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
            run_hash = h(run["training_config"])
            prov_hash = h(ckpt["provenance"]["training_config"])
            assert run_hash == prov_hash, f"{seed} {group}: run/config provenance hash differs"
            assert sha256(ckpt_path) == run["best_pt_sha256"], f"{seed} {group}: checkpoint SHA differs"
            if config_hash is None:
                config_hash = run_hash
            assert run_hash == config_hash, f"{seed} {group}: config hash differs"
            report["config"][f"{seed}_{group}"] = {
                "training_config_sha256": run_hash,
                "checkpoint_sha256": run["best_pt_sha256"],
                "config": run["training_config"],
            }
    report["config_sha256_common"] = config_hash

    # 2) 9x9 confusion integrity for seed14 A (and all A/CAC for completeness)
    for seed, name in roots.items():
        root = args.root_prefix / name
        for group in ("A", "CAC"):
            summary = load(root / "eval" / group / "eval_summary.json")
            block_rows = {}
            with (root / "eval" / group / "block_confusions.csv").open(encoding="utf8", newline="") as fh:
                import csv
                for row in csv.DictReader(fh):
                    key = (row["scene"], row["cloud_seed"] or None)
                    block_rows.setdefault(key, []).append(json.loads(row["confusion"]))
            for key, rows in block_rows.items():
                scene, cloud_seed = key
                scenario_key = scene if cloud_seed is None else f"{scene}:{cloud_seed}"
                total = [[0] * 9 for _ in range(9)]
                for cm in rows:
                    for i in range(9):
                        for j in range(9):
                            total[i][j] += cm[i][j]
                assert total == summary["scenarios"][scenario_key]["confusion"], f"{seed} {group} {key}: block sum mismatch"
                cm = summary["scenarios"][scenario_key]["confusion"]
                assert sum(cm[0]) == 0 and sum(cm[i][0] for i in range(9)) == 0, f"{seed} {group} {key}: class 0 nonzero"
                assert sum(sum(r) for r in cm) == summary["scenarios"][scenario_key]["valid_pixels"], f"{seed} {group} {key}: total"
                supports = [sum(cm[i]) for i in range(1, 9)]
                expected = [summary["scenarios"][scenario_key]["classes"][c]["support"] for c in CLASSES]
                assert supports == expected, f"{seed} {group} {key}: support mismatch"
                report["confusion_integrity_seed20261114_A"].setdefault(f"{seed}_{group}", 0)
                report["confusion_integrity_seed20261114_A"][f"{seed}_{group}"] += 1

    # 3) non-forest collapse diagnostics per scene for A seeds
    for seed, name in roots.items():
        root = args.root_prefix / name
        for group in ("A", "CAC"):
            summary = load(root / "eval" / group / "eval_summary.json")
            report["scenes"][f"{seed}_{group}"] = {scene: scene_metrics(summary, scene) for scene in SCENES}
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf8")
    print(json.dumps({"config_sha256": config_hash,
                      "integrity": report["confusion_integrity_seed20261114_A"]}, indent=1))


if __name__ == "__main__":
    main()
