#!/usr/bin/env python3
"""Verify every prediction file against its manifest SHA256 for all four roles.

Runs on the server after evaluations. Read-only: hashes files, never rewrites.
"""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

R = Path("/root/autodl-tmp/paper1_forty_unet")
SEEDS = (20261113, 20261114, 20261115)
OUT = R / "results/cac_20261120_v1/eval_run_20261121/prediction_verification.json"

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
    "CAC": {seed: R / f"results/cac_20261120_v1/validation/main/CAC_seed{seed}" for seed in SEEDS},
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
    "B_ind_30pct": {seed: R / f"results/mainB_retry_20261119_v1/validation/derived/B_ind_seed{seed}" for seed in SEEDS},
    "CAC": {seed: R / f"results/cac_20261120_v1/validation/derived/CAC_seed{seed}" for seed in SEEDS},
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def verify(directory: Path, kind: str) -> dict:
    manifest = directory / "prediction_manifest.csv"
    failures = []
    count = 0
    seen = set()
    with manifest.open(encoding="utf-8-sig", newline="") as fh:
        for row in csv.DictReader(fh):
            count += 1
            key = (row.get("setting"), row["sample_id"], row["scene"])
            if key in seen:
                failures.append({"file": row["prediction"], "issue": "duplicate key"})
            seen.add(key)
            path = directory / row["prediction"]
            if not path.is_file():
                failures.append({"file": row["prediction"], "issue": "missing"})
                continue
            actual = sha256(path)
            if actual != row["sha256"]:
                failures.append({"file": row["prediction"], "expected": row["sha256"], "actual": actual})
    expected = 2000 if kind == "main" else 7000
    return {"kind": kind, "directory": str(directory), "manifest_sha256": sha256(manifest),
            "predictions": count, "expected": expected, "unique_keys": len(seen),
            "verified": count - len(failures), "failures": failures[:20],
            "failure_count": len(failures), "ok": count == expected and not failures}


def main() -> int:
    results = []
    for role, by_seed in MAIN_DIRS.items():
        for seed, directory in by_seed.items():
            results.append({"role": role, "seed": seed, **verify(directory, "main")})
    for role, by_seed in DERIVED_DIRS.items():
        for seed, directory in by_seed.items():
            results.append({"role": role, "seed": seed, **verify(directory, "derived")})
    payload = {"status": "PASS" if all(x["ok"] for x in results) else "FAIL",
               "runs_checked": len(results), "predictions_checked": sum(x["predictions"] for x in results),
               "failure_count": sum(x["failure_count"] for x in results), "runs": results}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                   encoding="utf-8", newline="\n")
    print(json.dumps({k: payload[k] for k in ("status", "runs_checked", "predictions_checked", "failure_count")},
                     ensure_ascii=False, indent=2))
    return 0 if payload["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
