"""Assemble the lightweight Step 2C-0 result package and SHA256SUMS.

Copies every CSV/JSON/report/figure produced by Step 2C-0 (never the 36
recalibrated .pt weights) into 06_summary/package/ and writes a hash manifest.
"""
from __future__ import annotations

import csv
import hashlib
import json
import shutil
from pathlib import Path

WORK = Path("/home/ubuntu/paper1-v72/step2c_v73_2c0")
OUT = WORK / "06_summary" / "package"


def sha256(path: Path) -> str:
    with path.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def add_file(source: Path, rel: Path, records: list[dict]) -> None:
    target = OUT / rel
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, target)
    records.append({"path": str(rel), "sha256": sha256(target), "bytes": target.stat().st_size})


def main() -> None:
    records: list[dict] = []
    fixed = [
        "00_stage/weights_manifest_2c0.csv",
        "00_stage/stage_verify_2c0.json",
        "01_recal/recalibration_log.csv",
        "01_recal/recalibration_summary.json",
        "01_recal/parameter_audit.csv",
        "01_recal/parameter_audit.json",
        "01_recal/cross_check_live.json",
        "02_s0_scan/last3_recal_s0.csv",
        "02_s0_scan/selection_2c0.json",
        "05_beta/ucac_beta_scan.csv",
        "05_beta/ucac_beta_scan.json",
        "06_summary/step2c0_summary.csv",
        "06_summary/step2c0_metrics.json",
        "06_summary/step2c0_paired_ci.csv",
        "06_summary/step2c0_paired_ci.json",
        "06_summary/step2c0_verdict.json",
        "06_summary/00_Step2C0_BN重校准验收报告.md",
        "06_summary/Fig_S1_2c0_pareto.pdf",
        "06_summary/Fig_S1_2c0_pareto.svg",
        "06_summary/Fig_S1_2c0_pareto.png",
    ]
    for relative in fixed:
        source = WORK / relative
        if source.is_file():
            add_file(source, Path(relative), records)
    for path in sorted((WORK / "01_recal" / "records").glob("*.json")):
        add_file(path, Path("01_recal/records") / path.name, records)
    for folder in sorted((WORK / "03_eval").glob("*")):
        if not folder.is_dir():
            continue
        for name in ("eval_summary.json", "scene_summary.csv", "metrics.csv", "block_confusions.csv"):
            path = folder / name
            if path.is_file():
                add_file(path, Path("03_eval") / folder.name / name, records)
    for folder in sorted((WORK / "04_scg").glob("*")):
        if not folder.is_dir():
            continue
        for name in ("scg_interface_check.json", "scg_block_summary.csv"):
            path = folder / name
            if path.is_file():
                add_file(path, Path("04_scg") / folder.name / name, records)

    recal_rows = []
    with (WORK / "01_recal" / "recalibration_log.csv").open(encoding="utf8") as fh:
        for row in csv.DictReader(fh):
            recal_rows.append({key: row[key] for key in
                               ("run_id", "group", "seed", "epoch", "recalibrated_checkpoint",
                                "recalibrated_sha256")}
                              | {"bytes": Path(row["recalibrated_checkpoint"]).stat().st_size})
    weights_csv = OUT / "recalibrated_weights_sha256.csv"
    weights_csv.parent.mkdir(parents=True, exist_ok=True)
    with weights_csv.open("w", encoding="utf8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=("run_id", "group", "seed", "epoch",
                                                "recalibrated_checkpoint", "recalibrated_sha256", "bytes"))
        writer.writeheader()
        writer.writerows(recal_rows)
    records.append({"path": "recalibrated_weights_sha256.csv", "sha256": sha256(weights_csv),
                    "bytes": weights_csv.stat().st_size})

    sums = OUT / "SHA256SUMS"
    with sums.open("w", encoding="utf8") as fh:
        for record in sorted(records, key=lambda row: row["path"]):
            fh.write(f"{record['sha256']}  {record['path']}\n")
    total = sum(record["bytes"] for record in records) + sums.stat().st_size
    print(json.dumps({"files": len(records) + 1, "bytes": total, "package": str(OUT),
                      "sha256sums_sha256": sha256(sums)}))


if __name__ == "__main__":
    main()
