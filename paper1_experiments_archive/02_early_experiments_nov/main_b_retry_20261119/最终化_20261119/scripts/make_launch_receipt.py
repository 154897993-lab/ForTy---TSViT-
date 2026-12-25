#!/usr/bin/env python3
"""Generate the launch receipt required by leader approval 43 section 4.

Refuses unless the production preflight report is a clean pass and the ack is a
real two-party signature.  It records hashes/machine/seed order/time but does
not start training.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path

P = "pre3000_protocol_mainB_retry_30pct.json"
W = "P2_eval_wrapper_mainB_retry.json"
A = "joint_ack_SIGNED.json"
CM = "P2_eval_contract_mainB_retry_v3.json"
CD = "P2_derived_contract_mainB_retry_v3.json"
LEADER = "43_主B开发重试组长批复_20261119.md"
CONSENT = "CONFIRMED_FOR_THE_TWO_REFERENCED_DOCUMENT_BYTE_VERSIONS"

DEFAULT_CONTRACT_DIR = Path("/root/autodl-tmp/paper1_forty_unet/contracts/mainB_retry_20261119_v1")
DEFAULT_REPORT = DEFAULT_CONTRACT_DIR / "preflight_report.json"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--contract-dir", type=Path, default=DEFAULT_CONTRACT_DIR)
    parser.add_argument("--preflight-report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--launch-time", required=True)
    parser.add_argument("--machine", default=None)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    d = args.contract_dir
    report = load(args.preflight_report)
    if report.get("rehearsal"):
        raise SystemExit("Preflight report is a rehearsal, not a production pass")
    if Path(report.get("contract_dir", "")).resolve() != d.resolve():
        raise SystemExit("Preflight report belongs to a different contract directory")
    if report.get("fail_count") != 0:
        raise SystemExit(f"Preflight has {report.get('fail_count')} failures")
    if report.get("pass_count", 0) < 30:
        raise SystemExit("Preflight report looks incomplete")

    ack = load(d / A)
    if ack.get("signature_status") != "SIGNED_BY_BOTH_PARTIES" or ack.get("DRYRUN_NOT_A_SIGNATURE"):
        raise SystemExit("Ack is not a real two-party signature")
    if ack.get("ruan_consent") != CONSENT or ack.get("gaohui_consent") != CONSENT:
        raise SystemExit("Ack consent strings are not exact")
    if not ack.get("ruan_signed_at") or not ack.get("gaohui_signed_at"):
        raise SystemExit("Ack signature times are missing")

    launch = datetime.fromisoformat(args.launch_time)
    if launch.tzinfo is None:
        raise SystemExit("--launch-time must include a timezone")
    for key in ("ruan_signed_at", "gaohui_signed_at"):
        signed = datetime.fromisoformat(ack[key])
        if signed > launch:
            raise SystemExit(f"{key} is later than launch time")

    p_hash, w_hash, a_hash = sha256(d / P), sha256(d / W), sha256(d / A)
    cm_hash, cd_hash = sha256(d / CM), sha256(d / CD)
    leader_hash = sha256(d / LEADER)
    if load(d / CM)["training_delivery"]["confirmation_sha256"] != a_hash:
        raise SystemExit("Main contract does not bind the current ack")
    if load(d / CD)["training_delivery"]["confirmation_sha256"] != a_hash:
        raise SystemExit("Derived contract does not bind the current ack")

    output_root = "/root/autodl-tmp/paper1_forty_unet/results/mainB_retry_20261119_v1/train"
    if Path(output_root).exists():
        raise SystemExit(f"Training output root already exists: {output_root}")

    machine = args.machine
    if machine is None:
        try:
            import subprocess
            machine = subprocess.run(
                ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
                text=True, capture_output=True, timeout=30,
            ).stdout.strip()
        except Exception:
            machine = "UNKNOWN"

    out = args.out or (d / "开跑回执.md")
    if out.exists() and not args.force:
        raise SystemExit(f"{out} exists; use --force only after an explicit decision")

    markdown = f"""# 主 B 开发重试开跑回执

开跑时间：{args.launch_time}
机器：{machine}
依据：43号批复 §四；本回执只记录预检通过后的开跑事实，不构成新的规则变更。

## 最终文件与 SHA256

| 文件 | SHA256 |
|---|---|
| `{P}` | `{p_hash}` |
| `{W}` | `{w_hash}` |
| `{A}` | `{a_hash}` |
| `{CM}` | `{cm_hash}` |
| `{CD}` | `{cd_hash}` |
| `{LEADER}` | `{leader_hash}` |

## 签署时间

- 阮业诚：{ack['ruan_signed_at']}
- 高辉：{ack['gaohui_signed_at']}

## 预检

- 报告：`{args.preflight_report}`
- 失败数：0；通过数：{report.get('pass_count')}；跳过数：{report.get('skip_count')}
- `read_contract` 主/派生：通过
- A1–A8：通过
- G1–G8：通过
- 官方 test：继续封存

## 开跑

- 组：仅 `B_ind`
- 种子顺序：20261113 → 20261114 → 20261115
- 输出根：`{output_root}`
- 设备：`cuda`
- 不覆盖首轮 `P2_core_*` 结果；不同步访问官方 test；不追加第三轮。

## 声明

本回执由高辉侧在预检通过后生成。开跑命令只能是 `run_mainB_retry.sh` 中的固定命令；任何组/种子/协议变更都必须重新走最终化与签署流程。
"""
    out.write_text(markdown, encoding="utf-8", newline="\n")
    receipt = {
        "launch_time": args.launch_time,
        "machine": machine,
        "protocol_sha256": p_hash,
        "wrapper_sha256": w_hash,
        "ack_sha256": a_hash,
        "main_contract_sha256": cm_hash,
        "derived_contract_sha256": cd_hash,
        "leader_43_sha256": leader_hash,
        "ruan_signed_at": ack["ruan_signed_at"],
        "gaohui_signed_at": ack["gaohui_signed_at"],
        "preflight_report": str(args.preflight_report),
        "preflight_fail_count": 0,
        "groups": ["B_ind"],
        "seeds": [20261113, 20261114, 20261115],
        "output_root": output_root,
        "official_test": "SEALED",
    }
    json_path = out.with_suffix(".json")
    json_path.write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"receipt": str(out), "receipt_sha256": sha256(out), "json": str(json_path),
                      "json_sha256": sha256(json_path)}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
