#!/usr/bin/env python3
"""Build the leader review package for CAC steps 1-2.

The package is intentionally read-only evidence: no training output, no test
data, no credentials, no scratch tooling.  A SHA256SUMS file covers every file
except itself, and the zip carries a top-level folder for clean extraction.
"""
from __future__ import annotations

import hashlib
import shutil
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STAGE = ROOT / "组长审阅包_20261120"
ZIP = ROOT / "给组长_CAC第一二步材料_20261120.zip"
TOP = "CAC_组长审阅包_20261120"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def copy(src: Path, rel: str) -> None:
    if not src.is_file():
        raise SystemExit(f"Missing source file: {src}")
    dest = STAGE / rel
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dest)


def main() -> int:
    if STAGE.exists():
        shutil.rmtree(STAGE)
    STAGE.mkdir(parents=True)

    root_docs = [
        ("00_CAC方法扩展执行计划与交接清单_20261120.md", "00_CAC方法扩展执行计划与交接清单_20261120.md"),
        ("01_材料绑定与缺项_20261120.md", "01_材料绑定与缺项_20261120.md"),
        ("02_超参与掩码核对意见_20261120.md", "02_超参与掩码核对意见_20261120.md"),
        ("03_G9_G10签前证据_20261120.md", "03_G9_G10签前证据_20261120.md"),
        ("04_身份索引_CAC对照_20261120.csv", "04_身份索引_CAC对照_20261120.csv"),
        ("04_身份索引_CAC对照_20261120.json", "04_身份索引_CAC对照_20261120.json"),
        ("05_定稿部署与生产预检报告_20261120.md", "05_定稿部署与生产预检报告_20261120.md"),
        ("06_test封存核对_20261120.md", "06_test封存核对_20261120.md"),
        ("07_提请组长放行_20261120.md", "07_提请组长放行_20261120.md"),
        ("08_执行总结与下一步_20261120.md", "08_执行总结与下一步_20261120.md"),
        ("给组长_一页结论与放行请求_20261120.md", "00_给组长_一页结论与放行请求_20261120.md"),
        ("README_解压先看.md", "README_解压先看.md"),
        ("sign_pre_manifest_20261120.json", "sign_pre_manifest_20261120.json"),
    ]
    for src, rel in root_docs:
        copy(ROOT / src, rel)

    contracts = [
        ("final/pre3000_protocol_cac_20261120.json", "合同/pre3000_protocol_cac_20261120.json"),
        ("final/P2_eval_wrapper_cac_20261120.json", "合同/P2_eval_wrapper_cac_20261120.json"),
        ("final/joint_ack_SIGNED.json", "合同/joint_ack_SIGNED.json"),
        ("final/P2_eval_contract_cac_20261120_v1.json", "合同/P2_eval_contract_cac_20261120_v1.json"),
        ("final/P2_derived_contract_cac_20261120_v1.json", "合同/P2_derived_contract_cac_20261120_v1.json"),
        ("final/finalization_meta.json", "合同/finalization_meta.json"),
        ("final/contracts_meta.json", "合同/contracts_meta.json"),
        ("final/14_阮侧代填授权记录_CAC_20261120.json", "合同/14_阮侧代填授权记录_CAC_20261120.json"),
        ("final/SHA256SUMS_PW.txt", "合同/SHA256SUMS_PW.txt"),
        ("final/SHA256SUMS_CONTRACTS.txt", "合同/SHA256SUMS_CONTRACTS.txt"),
        ("final/joint_ack_SIGNED.json.sha256", "合同/joint_ack_SIGNED.json.sha256"),
        ("protocol_draft/leader_release_TEMPLATE.json", "合同/leader_release_TEMPLATE.json"),
        ("deploy/run_cac.sh", "合同/run_cac.sh"),
        ("protocol_draft/pre3000_protocol_cac_20261120_REVIEW.json", "合同/REVIEW草案_非执行/pre3000_protocol_cac_20261120_REVIEW.json"),
        ("protocol_draft/P2_eval_wrapper_cac_20261120_REVIEW.json", "合同/REVIEW草案_非执行/P2_eval_wrapper_cac_20261120_REVIEW.json"),
        ("protocol_draft/P2_eval_contract_cac_20261120_v1_REVIEW.json", "合同/REVIEW草案_非执行/P2_eval_contract_cac_20261120_v1_REVIEW.json"),
        ("protocol_draft/P2_derived_contract_cac_20261120_v1_REVIEW.json", "合同/REVIEW草案_非执行/P2_derived_contract_cac_20261120_v1_REVIEW.json"),
    ]
    for src, rel in contracts:
        copy(ROOT / src, rel)

    preflight = [
        ("evidence/production_preflight_20261120/preflight_report.json", "预检/preflight_report.json"),
        ("evidence/production_preflight_20261120/preflight_run.log", "预检/preflight_run.log"),
        ("deploy/DEPLOY_MANIFEST.json", "预检/DEPLOY_MANIFEST.json"),
        ("deploy/SHA256SUMS.txt", "预检/服务器部署_SHA256SUMS.txt"),
        ("protocol_draft/adapter_diff.md", "预检/adapter_diff.md"),
        ("protocol_draft/source_manifest_cac_20261120.json", "预检/source_manifest_cac_20261120.json"),
    ]
    for src, rel in preflight:
        copy(ROOT / src, rel)

    sign_pre = [
        ("evidence/server_probe_20261120/magnitude_20261120.json", "证据/签前/magnitude_20261120.json"),
        ("evidence/server_probe_20261120/g9_unit_check_20261120.json", "证据/签前/g9_unit_check_20261120.json"),
        ("evidence/server_probe_20261120/g9_true_path.json", "证据/签前/g9_true_path.json"),
        ("evidence/server_probe_20261120/g10_contract_probe.json", "证据/签前/g10_contract_probe.json"),
        ("evidence/server_probe_20261120/pre3000_protocol_cac_20261120_PROBE.json", "证据/签前/探针协议_PROBE.json"),
    ]
    for src, rel in sign_pre:
        copy(ROOT / src, rel)

    production = [
        ("evidence/production_preflight_20261120/g9_true_path.json", "证据/生产预检/g9_true_path.json"),
        ("evidence/production_preflight_20261120/cac_first_step.json", "证据/生产预检/cac_first_step.json"),
        ("evidence/production_preflight_20261120/cac_audit.jsonl", "证据/生产预检/cac_audit.jsonl"),
        ("evidence/production_preflight_20261120/history.json", "证据/生产预检/history.json"),
        ("evidence/production_preflight_20261120/g10_contract_probe.json", "证据/生产预检/g10_contract_probe.json"),
    ]
    for src, rel in production:
        copy(ROOT / src, rel)

    scripts = [
        ("scripts/preflight_cac.py", "脚本/preflight_cac.py"),
        ("scripts/g9_true_path.py", "脚本/g9_true_path.py"),
        ("scripts/g9_unit_check.py", "脚本/g9_unit_check.py"),
        ("scripts/g10_contract_probe.py", "脚本/g10_contract_probe.py"),
        ("scripts/make_launch_receipt_cac.py", "脚本/make_launch_receipt_cac.py"),
        ("scripts/build_cac_drafts.py", "脚本/build_cac_drafts.py"),
        ("scripts/finalize_cac_pw.py", "脚本/finalize_cac_pw.py"),
        ("scripts/sign_cac_ack.py", "脚本/sign_cac_ack.py"),
        ("scripts/finalize_cac_contracts.py", "脚本/finalize_cac_contracts.py"),
        ("scripts/assemble_cac_deploy.py", "脚本/assemble_cac_deploy.py"),
        ("adapter_code/contracts_v2.py", "脚本/CAC评估适配器_contracts_v2.py"),
    ]
    for src, rel in scripts:
        copy(ROOT / src, rel)

    lines = []
    for path in sorted(STAGE.rglob("*")):
        if path.is_file():
            lines.append(f"{sha256(path)}  {path.relative_to(STAGE).as_posix()}")
    (STAGE / "SHA256SUMS.txt").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")

    if ZIP.exists():
        ZIP.unlink()
    with zipfile.ZipFile(ZIP, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for path in sorted(STAGE.rglob("*")):
            if path.is_file():
                archive.write(path, f"{TOP}/{path.relative_to(STAGE).as_posix()}")
    zip_hash = sha256(ZIP)
    (ZIP.with_suffix(".zip.sha256")).write_text(f"{zip_hash}  {ZIP.name}\n", encoding="utf-8", newline="\n")
    print(f"files={len(lines)}")
    print(f"zip={ZIP}")
    print(f"zip_sha256={zip_hash}")
    print(f"zip_size={ZIP.stat().st_size}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
