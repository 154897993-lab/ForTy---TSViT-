#!/usr/bin/env python3
"""Assemble the leader-facing CAC final-result package and ZIP."""
from __future__ import annotations

import hashlib
import json
import shutil
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "评估运行_20261121"
EVID = RUN / "server_evidence"
OUT = ROOT / "给组长_CAC最终结果_20261121"
ZIP = ROOT / "给组长_CAC最终结果_20261121.zip"
TOP = "CAC最终结果_20261121"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def copy(src: Path, rel: str) -> None:
    if not src.is_file():
        raise SystemExit(f"Missing required file: {src}")
    dest = OUT / rel
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dest)


def main() -> int:
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True)

    copy(ROOT / "10_CAC统一评估与最终结果_20261121.md", "10_CAC统一评估与最终结果_20261121.md")
    copy(ROOT / "11_给组长_CAC最终结果_20261121.md", "11_给组长_CAC最终结果_20261121.md")
    for name in ("给组长_CAC最终结果_20261121.pdf", "给组长_CAC最终结果_20261121.docx"):
        src = ROOT / name
        if src.is_file():
            copy(src, name)
    copy(ROOT / "12_最终身份索引_CAC对照_20261121.csv", "12_最终身份索引_CAC对照_20261121.csv")
    copy(ROOT / "12_最终身份索引_CAC对照_20261121.json", "12_最终身份索引_CAC对照_20261121.json")
    copy(RUN / "00_授权与执行记录.md", "执行记录/00_授权与执行记录.md")
    copy(RUN / "leader_relay_authorization_20261121.json", "执行记录/leader_relay_authorization_20261121.json")
    copy(RUN / "PARAM_DIFF.patch", "执行记录/PARAM_DIFF.patch")
    copy(RUN / "tables" / "analysis.json", "tables/analysis.json")
    for name in ("01_三种子主场景汇总.csv", "02_逐项门槛判定.csv", "03_配对差统计.csv",
                 "04_人工林F1.csv", "05_独立算式复核.json", "06_门槛结论.json",
                 "08_派生场景汇总.csv"):
        copy(RUN / "tables" / name, f"tables/{name}")
    copy(RUN / "raw_metrics.json", "数据/raw_metrics.json")

    if (RUN / "prediction_verification.json").is_file():
        copy(RUN / "prediction_verification.json", "证据/prediction_verification.json")
    if EVID.is_dir():
        for path in sorted(EVID.rglob("*")):
            if path.is_file():
                rel = path.relative_to(EVID)
                dest = OUT / "证据" / rel
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(path, dest)

    contracts = OUT / "合同"
    contracts.mkdir(parents=True, exist_ok=True)
    for src, name in (
        (ROOT / "final" / "P2_eval_contract_cac_20261120_v1.json", "P2_eval_contract_cac_20261120_v1.json"),
        (ROOT / "final" / "P2_derived_contract_cac_20261120_v1.json", "P2_derived_contract_cac_20261120_v1.json"),
        (EVID / "contracts" / "mainB_retry_20261119_v1" / "P2_derived_contract_mainB_retry_v3.json",
         "P2_derived_contract_mainB_retry_v3.json"),
    ):
        if src.is_file():
            shutil.copy2(src, contracts / name)
    contract_hashes = {p.name: sha256(p) for p in sorted(contracts.glob("*.json"))}
    (contracts / "contract_hashes.json").write_text(
        json.dumps(contract_hashes, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")

    readme = """# 给组长：CAC 最终结果包（2026-11-21）

先看 `11_给组长_CAC最终结果_20261121.md`（一页结论），再看 `10_CAC统一评估与最终结果_20261121.md`（完整报告）。

## 包内

| 目录/文件 | 内容 |
|---|---|
| `11_给组长_CAC最终结果_20261121.md` | 一页结论 |
| `10_CAC统一评估与最终结果_20261121.md` | 完整评估与判定 |
| `tables/` | 主场景汇总、逐项门槛、配对差、人工林 F1、派生汇总、独立复算 |
| `数据/raw_metrics.json` | 四个组的逐 seed 原始指标（十进制字符串，未舍入） |
| `证据/` | completion、provenance、日志、prediction 校验、合同副本 |
| `合同/` | CAC 主/派生合同、B_ind 30% 派生合同与哈希 |
| `12_最终身份索引_CAC对照_20261121.csv` | 四个组九条身份与评估路径 |
| `执行记录/` | 组长转达授权、操作披露、派生驱动差异 |

## 边界

- 官方 test 未访问；本包不解锁 test。
- 本轮未重新训练；A 与 B_ind 50% 复用归档结果，B_ind 30% 派生为本轮补评。
- 原计划由阮执行统一评估，本轮按组长转达由高辉侧代办；报告已披露 `operator=GAOHUI_SIDE`。
- 预测本体留在服务器独立根，包内保留路径、manifest 哈希和逐文件校验结果。
"""
    (OUT / "README_解压先看.md").write_text(readme, encoding="utf-8", newline="\n")

    lines = []
    for path in sorted(OUT.rglob("*")):
        if path.is_file() and path.name != "SHA256SUMS.txt":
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
                      "zip_size": ZIP.stat().st_size, "contract_hashes": contract_hashes},
                     ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
