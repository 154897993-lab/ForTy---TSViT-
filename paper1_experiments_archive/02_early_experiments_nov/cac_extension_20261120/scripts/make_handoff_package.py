#!/usr/bin/env python3
"""Assemble the CAC training handoff folder and zip for Ruan."""
from __future__ import annotations

import hashlib
import json
import shutil
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EVID = ROOT / "evidence" / "training_complete_20261121"
OUT = ROOT / "给阮_CAC训练完成交接_20261121"
ZIP = ROOT / "给阮_CAC训练完成交接_20261121.zip"
TOP = "CAC训练完成交接_20261121"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def copy(src: Path, rel: str) -> None:
    if not src.is_file():
        raise SystemExit(f"Missing {src}")
    dest = OUT / rel
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dest)


def main() -> int:
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True)

    copy(ROOT / "09_训练完成与交接记录_20261121.md", "09_训练完成与交接记录_20261121.md")
    copy(ROOT / "protocol_draft" / "给阮_交接说明_先读.md", "00_交接说明_先读.md")
    copy(ROOT / "04_身份索引_CAC对照_20261120.csv", "identity/04_身份索引_CAC对照_20261120.csv")
    copy(ROOT / "deploy" / "preflight_report.json" if (ROOT / "deploy" / "preflight_report.json").is_file()
         else ROOT / "evidence" / "production_preflight_20261120" / "preflight_report.json",
         "preflight/preflight_report.json")

    for name, rel in (
        ("handoff_checkpoints.json", "handoff_checkpoints.json"),
        ("training_verification.json", "training_verification.json"),
        ("SHA256SUMS_training.txt", "SHA256SUMS_training.txt"),
        ("train.start.txt", "train.start.txt"),
        ("train.end.txt", "train.end.txt"),
        ("train.gpu.txt", "train.gpu.txt"),
        ("train.completion.json", "train.completion.json"),
        ("cac_first_step.json", "cac_first_step_seed20261113.json"),
    ):
        copy(EVID / name, rel)

    for seed in ("20261113", "20261114", "20261115"):
        copy(EVID / f"seed{seed}" / "history.json", f"histories/history_seed{seed}.json")

    contracts = ROOT / "final"
    contract_hashes = {}
    for name, rel in (
        ("pre3000_protocol_cac_20261120.json", "contracts/pre3000_protocol_cac_20261120.json"),
        ("P2_eval_wrapper_cac_20261120.json", "contracts/P2_eval_wrapper_cac_20261120.json"),
        ("joint_ack_SIGNED.json", "contracts/joint_ack_SIGNED.json"),
        ("P2_eval_contract_cac_20261120_v1.json", "contracts/P2_eval_contract_cac_20261120_v1.json"),
        ("P2_derived_contract_cac_20261120_v1.json", "contracts/P2_derived_contract_cac_20261120_v1.json"),
    ):
        copy(contracts / name, rel)
        contract_hashes[name] = sha256(contracts / name)
    (OUT / "contracts" / "contract_hashes.json").write_text(
        json.dumps(contract_hashes, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    lines = []
    for path in sorted(OUT.rglob("*")):
        if path.is_file():
            lines.append(f"{sha256(path)}  {path.relative_to(OUT).as_posix()}")
    (OUT / "SHA256SUMS.txt").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")

    if ZIP.exists():
        ZIP.unlink()
    with zipfile.ZipFile(ZIP, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for path in sorted(OUT.rglob("*")):
            if path.is_file():
                archive.write(path, f"{TOP}/{path.relative_to(OUT).as_posix()}")
    zhash = sha256(ZIP)
    ZIP.with_suffix(".zip.sha256").write_text(f"{zhash}  {ZIP.name}\n", encoding="utf-8", newline="\n")
    print(json.dumps({"files": len(lines), "zip": str(ZIP), "zip_sha256": zhash,
                      "zip_size": ZIP.stat().st_size, "contracts": contract_hashes},
                     ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
