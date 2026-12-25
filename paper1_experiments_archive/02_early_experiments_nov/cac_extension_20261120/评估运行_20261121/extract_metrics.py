#!/usr/bin/env python3
"""Extract per-seed validation metrics for CAC, A, B_ind 30% and B_ind 50%.

Runs on the server. Reads only metrics already produced by the frozen evaluator;
does not load models, data or predictions. Values are stored as the original
decimal strings to avoid any rounding before the gate decision.
"""
from __future__ import annotations

import csv
import datetime as dt
import hashlib
import json
from decimal import Decimal
from pathlib import Path

R = Path("/root/autodl-tmp/paper1_forty_unet")
SEEDS = (20261113, 20261114, 20261115)
MAIN_FIELDS = ("forest_macro_f1", "planted_f1", "macro_f1", "miou")
DERIVED_FIELDS = MAIN_FIELDS

MAIN_DIRS = {
    "A": {
        20261113: R / "results/P2_formal_validation_20261118_v1/main_four_scenes/A_seed20261113",
        20261114: R / "results/P2_formal_validation_supplement17_20261118_v1/main_four_scenes/A_seed20261114",
        20261115: R / "results/P2_formal_validation_supplement17_20261118_v1/main_four_scenes/A_seed20261115",
    },
    "B_ind_50pct": {
        20261113: R / "results/P2_formal_validation_20261118_v1/main_four_scenes/B_ind_seed20261113",
        20261114: R / "results/P2_formal_validation_supplement17_20261118_v1/main_four_scenes/B_ind_seed20261114",
        20261115: R / "results/P2_formal_validation_supplement17_20261118_v1/main_four_scenes/B_ind_seed20261115",
    },
    "B_ind_30pct": {
        20261113: R / "results/mainB_retry_20261119_v1/ruan_validation_s0_s3_20261120T025258Z/B_ind_seed20261113",
        20261114: R / "results/mainB_retry_20261119_v1/ruan_validation_s0_s3_20261120T025258Z/B_ind_seed20261114",
        20261115: R / "results/mainB_retry_20261119_v1/ruan_validation_s0_s3_20261120T025258Z/B_ind_seed20261115",
    },
    "CAC": {
        seed: R / f"results/cac_20261120_v1/validation/main/CAC_seed{seed}" for seed in SEEDS
    },
}

DERIVED_DIRS = {
    "A": {
        20261113: R / "results/P2_formal_validation_20261118_v1/derived_scenes/A_seed20261113",
        20261114: R / "results/P2_formal_validation_supplement17_20261118_v1/derived_scenes/A_seed20261114",
        20261115: R / "results/P2_formal_validation_supplement17_20261118_v1/derived_scenes/A_seed20261115",
    },
    "B_ind_50pct": {
        20261113: R / "results/P2_formal_validation_20261118_v1/derived_scenes/B_ind_seed20261113",
        20261114: R / "results/P2_formal_validation_supplement17_20261118_v1/derived_scenes/B_ind_seed20261114",
        20261115: R / "results/P2_formal_validation_supplement17_20261118_v1/derived_scenes/B_ind_seed20261115",
    },
    "B_ind_30pct": {
        seed: R / f"results/mainB_retry_20261119_v1/validation/derived/B_ind_seed{seed}" for seed in SEEDS
    },
    "CAC": {
        seed: R / f"results/cac_20261120_v1/validation/derived/CAC_seed{seed}" for seed in SEEDS
    },
}

STATUS_FILES = {
    "CAC_main": R / "results/cac_20261120_v1/validation/main/completion.json",
    "CAC_derived": R / "results/cac_20261120_v1/validation/derived/completion.json",
    "B30_derived": R / "results/mainB_retry_20261119_v1/validation/derived/completion.json",
    "B30_main": R / "results/mainB_retry_20261119_v1/ruan_validation_s0_s3_20261120T025258Z/completion.json",
}

OUT = R / "results/cac_20261120_v1/eval_run_20261121/raw_metrics.json"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read_main(directory: Path) -> dict:
    path = directory / "metrics.json"
    data = json.loads(path.read_text(encoding="utf-8-sig"), parse_float=Decimal)
    out = {}
    for scene, regions in data["scenes"].items():
        out[scene] = {}
        for region, summary in regions.items():
            out[scene][region] = {
                field: (None if summary.get(field) is None else str(summary[field]))
                for field in MAIN_FIELDS
            }
            out[scene][region]["support"] = [int(x) for x in summary["support"]]
            out[scene][region]["valid_classes"] = int(summary["valid_classes"])
            out[scene][region]["valid_pixels"] = int(summary["valid_pixels"])
            out[scene][region]["na_reason"] = summary.get("na_reason")
    return {"path": str(directory), "metrics_path": str(path), "metrics_sha256": sha256(path),
            "checkpoint_epoch": None, "scenes": out}


def read_derived(directory: Path) -> dict:
    metrics_path = directory / "scene_metrics.csv"
    per_class_path = directory / "per_class.csv"
    rows = {}
    with metrics_path.open(encoding="utf-8-sig", newline="") as fh:
        for row in csv.DictReader(fh):
            setting = row["setting"]
            scene = row["scene"]
            region = row["region"]
            key = (setting, scene, region)
            if key in rows:
                raise ValueError(f"Duplicate derived metric row {key} in {metrics_path}")
            rows[key] = {
                field: (None if row[field] == "" else row[field]) for field in DERIVED_FIELDS
            }
            rows[key]["valid_classes"] = int(row["valid_classes"])
            rows[key]["valid_pixels"] = int(row["valid_pixels"])
            rows[key]["na_reason"] = row["na_reason"] or None
    planted_support = {}
    with per_class_path.open(encoding="utf-8-sig", newline="") as fh:
        for row in csv.DictReader(fh):
            if row["class_name"] == "planted" and row["region"] == "whole":
                planted_support[(row["setting"], row["scene"], row["region"])] = int(row["support"])
    for key, value in rows.items():
        value["support"] = None
        value["planted_support"] = planted_support.get(key)
    return {"path": str(directory), "metrics_path": str(metrics_path),
            "metrics_sha256": sha256(metrics_path), "per_class_sha256": sha256(per_class_path),
            "scenes": {f"{s}|{q}|{r}": v for (s, q, r), v in sorted(rows.items())}}


def main() -> int:
    data = {
        "generated_at": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        "units": "ratio_0_1; paired differences are multiplied by 100 only at reporting",
        "main": {}, "derived": {}, "sources": {}, "status": {},
    }
    for role, by_seed in MAIN_DIRS.items():
        data["main"][role] = {}
        data["sources"].setdefault(role, {})["main"] = {}
        for seed, directory in by_seed.items():
            if not (directory / "metrics.json").is_file():
                raise SystemExit(f"Missing main metrics: {directory}")
            data["main"][role][str(seed)] = read_main(directory)
            data["sources"][role]["main"][str(seed)] = str(directory)
    for role, by_seed in DERIVED_DIRS.items():
        data["derived"][role] = {}
        data["sources"].setdefault(role, {})["derived"] = {}
        for seed, directory in by_seed.items():
            if not (directory / "scene_metrics.csv").is_file():
                raise SystemExit(f"Missing derived metrics: {directory}")
            data["derived"][role][str(seed)] = read_derived(directory)
            data["sources"][role]["derived"][str(seed)] = str(directory)
    for name, path in STATUS_FILES.items():
        if path.is_file():
            status = json.loads(path.read_text(encoding="utf-8-sig"))
            data["status"][name] = {"path": str(path), "sha256": sha256(path),
                                    "status": status.get("status"),
                                    "contract_sha256": status.get("contract_sha256")}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n",
                   encoding="utf-8", newline="\n")
    print(json.dumps({"out": str(OUT), "sha256": sha256(OUT),
                      "main_roles": list(data["main"]), "derived_roles": list(data["derived"])},
                     ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
