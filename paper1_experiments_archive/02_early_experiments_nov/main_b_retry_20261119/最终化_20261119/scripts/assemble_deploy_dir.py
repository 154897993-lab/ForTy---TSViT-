#!/usr/bin/env python3
"""Assemble the exact deploy directory for contracts/mainB_retry_20261119_v1/.

Input is the signed finalization set (P/W/A/C).  The script refuses unsigned or
DRYRUN acks unless --rehearsal is explicitly given, verifies the full static
chain, copies 39/43 and the threshold checker, and writes SHA256SUMS.txt,
DEPLOY_MANIFEST.json, the deployment README and the launch wrapper.

It does not deploy and does not train.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

P = "pre3000_protocol_mainB_retry_30pct.json"
W = "P2_eval_wrapper_mainB_retry.json"
A = "joint_ack_SIGNED.json"
CM = "P2_eval_contract_mainB_retry_v3.json"
CD = "P2_derived_contract_mainB_retry_v3.json"
LEADER = "43_主B开发重试组长批复_20261119.md"
DIAG = "39_主B干净场景退化诊断与重试建议_20261119.md"

DEFAULT_CANDIDATE = Path(r"D:\zzzzz\Chong\第二周\项目工作区\计划\主B开发重试_20261119\最终化_20261119\candidate")
DEFAULT_EVIDENCE = Path(r"D:\zzzzz\Chong\第二周\阮\第三批交付\给高辉_主B重试43号确认包_20261119_v2")
DEFAULT_OUT = Path(r"D:\zzzzz\Chong\第二周\项目工作区\计划\主B开发重试_20261119\最终化_20261119\final")
DEFAULT_REMOTE = "/root/autodl-tmp/paper1_forty_unet/contracts/mainB_retry_20261119_v1"
DEFAULT_TRAINING_ROOT = "/root/autodl-tmp/paper1_forty_unet/ruan_delivery_20261117/training_494ebd3"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", type=Path, default=DEFAULT_CANDIDATE)
    parser.add_argument("--evidence", type=Path, default=DEFAULT_EVIDENCE)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--remote-root", default=DEFAULT_REMOTE)
    parser.add_argument("--training-root", default=DEFAULT_TRAINING_ROOT)
    parser.add_argument("--rehearsal", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    cdir = args.candidate
    for name in (P, W, A, CM, CD, "SHA256SUMS_CONTRACTS.txt"):
        if not (cdir / name).is_file():
            raise SystemExit(f"Missing finalization file: {cdir / name}")

    ack = load(cdir / A)
    if args.rehearsal:
        if not ack.get("DRYRUN_NOT_A_SIGNATURE"):
            raise SystemExit("Rehearsal requires a marked DRYRUN ack")
        if "rehearsal" not in str(args.out).lower():
            raise SystemExit("Rehearsal output path must contain 'rehearsal'")
    else:
        if ack.get("signature_status") != "SIGNED_BY_BOTH_PARTIES" or ack.get("DRYRUN_NOT_A_SIGNATURE"):
            raise SystemExit("Ack is not a real two-party signature")

    verify = Path(__file__).with_name("verify_chain.py")
    command = [sys.executable, str(verify), "--dir", str(cdir), "--stage", "full",
               "--sums", "SHA256SUMS_CONTRACTS.txt"]
    if args.rehearsal:
        command.append("--allow-rehearsal")
    completed = subprocess.run(command, text=True, capture_output=True)
    if completed.returncode != 0:
        sys.stderr.write(completed.stdout + completed.stderr)
        raise SystemExit("Static chain verification failed")

    out = args.out
    if out.exists() and any(out.iterdir()) and not args.force:
        raise SystemExit(f"{out} is not empty; use --force only after an explicit decision")
    out.mkdir(parents=True, exist_ok=True)

    copied = []
    for name in (P, W, A, CM, CD):
        shutil.copy2(cdir / name, out / name)
        copied.append(name)
    if (cdir / "joint_ack_SIGNED.sha256").is_file():
        shutil.copy2(cdir / "joint_ack_SIGNED.sha256", out / "joint_ack_SIGNED.sha256")

    evidence_files = [
        (args.evidence / DIAG, out / DIAG),
        (args.evidence / "合同" / LEADER, out / LEADER),
        (args.evidence / "合同" / (LEADER + ".sha256"), out / (LEADER + ".sha256")),
    ]
    for source, target in evidence_files:
        if not source.is_file():
            raise SystemExit(f"Missing evidence file: {source}")
        shutil.copy2(source, target)
        copied.append(target.name)

    verification = out / "verification"
    verification.mkdir(exist_ok=True)
    for source, target_name in (
        (args.evidence / "验收" / "主B门槛离线核对.py", "主B门槛离线核对.py"),
        (args.evidence / "验收" / "本地核对记录.md", "本地核对记录.md"),
    ):
        if source.is_file():
            shutil.copy2(source, verification / target_name)
            copied.append(f"verification/{target_name}")

    for optional in ("finalization_meta.json", "contracts_meta.json"):
        if (cdir / optional).is_file():
            shutil.copy2(cdir / optional, out / optional)
            copied.append(optional)

    for script_name in ("preflight_mainB_retry.py", "make_launch_receipt.py"):
        script_source = Path(__file__).with_name(script_name)
        if script_source.is_file():
            shutil.copy2(script_source, out / script_name)
            copied.append(script_name)

    p_hash, w_hash, a_hash = sha256(out / P), sha256(out / W), sha256(out / A)
    cm_hash, cd_hash = sha256(out / CM), sha256(out / CD)
    derived = load(out / CD)
    code_hashes = dict(derived["evaluator_sources"])

    launch_script = f"""#!/bin/bash
set -euo pipefail

CONTRACT_DIR="{args.remote_root.rstrip('/')}"
PROTOCOL="$CONTRACT_DIR/{P}"
OUTPUT="/root/autodl-tmp/paper1_forty_unet/results/mainB_retry_20261119_v1/train"
TRAINING_ROOT="{args.training_root}"
PYTHON="/root/miniconda3/bin/python"
EXPECTED_PROTOCOL_SHA="{p_hash}"
EXPECTED_WRAPPER_SHA="{w_hash}"
EXPECTED_MAIN_SHA="{cm_hash}"
EXPECTED_DERIVED_SHA="{cd_hash}"
PREFLIGHT_REPORT="$CONTRACT_DIR/preflight_report.json"
LAUNCH_RECEIPT="$CONTRACT_DIR/开跑回执.md"

check_sha() {{
  local file="$1" expected="$2" label="$3"
  local actual
  actual="$(sha256sum "$file" | awk '{{print $1}}')"
  if [ "$actual" != "$expected" ]; then
    echo "SHA256 mismatch: $label ($file)" >&2
    echo "  expected: $expected" >&2
    echo "  actual:   $actual" >&2
    exit 2
  fi
}}

check_sha "$PROTOCOL" "$EXPECTED_PROTOCOL_SHA" protocol
check_sha "$CONTRACT_DIR/{W}" "$EXPECTED_WRAPPER_SHA" wrapper
check_sha "$CONTRACT_DIR/{CM}" "$EXPECTED_MAIN_SHA" main_contract
check_sha "$CONTRACT_DIR/{CD}" "$EXPECTED_DERIVED_SHA" derived_contract

if [ ! -f "$PREFLIGHT_REPORT" ]; then
  echo "Missing preflight report: $PREFLIGHT_REPORT" >&2
  exit 3
fi
"$PYTHON" - "$PREFLIGHT_REPORT" <<'PY'
import json, sys
report = json.load(open(sys.argv[1], encoding="utf-8"))
if report.get("fail_count") != 0 or report.get("rehearsal"):
    raise SystemExit("Preflight report is not a clean production pass")
PY
if [ ! -f "$LAUNCH_RECEIPT" ]; then
  echo "Missing launch receipt: $LAUNCH_RECEIPT" >&2
  exit 4
fi
if [ -e "$OUTPUT" ]; then
  echo "Output root already exists; refusing to overwrite: $OUTPUT" >&2
  exit 5
fi

mkdir -p "$(dirname "$OUTPUT")"
echo "START $(date --iso-8601=seconds)" | tee "$OUTPUT.start.txt"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader | tee "$OUTPUT.gpu.txt"
cd "$TRAINING_ROOT"
set +e
"$PYTHON" run_experiments.py --config "$PROTOCOL" --output "$OUTPUT" \\
  --groups B_ind --seeds 20261113 20261114 20261115 --device cuda
code=$?
set -e
echo "END $(date --iso-8601=seconds) EXIT=$code" | tee "$OUTPUT.end.txt"
"$PYTHON" - "$OUTPUT" "$code" <<'PY'
import json, sys
from pathlib import Path
root = Path(sys.argv[1])
status = {{"exit_code": int(sys.argv[2]), "output_root": str(root),
          "start": (root.parent / (root.name + ".start.txt")).read_text().strip() if (root.parent / (root.name + ".start.txt")).is_file() else None,
          "end": (root.parent / (root.name + ".end.txt")).read_text().strip() if (root.parent / (root.name + ".end.txt")).is_file() else None}}
Path(str(root) + ".completion.json").write_text(json.dumps(status, ensure_ascii=False, indent=2) + "\\n", encoding="utf-8")
PY
exit "$code"
"""

    (out / "run_mainB_retry.sh").write_text(launch_script, encoding="utf-8", newline="\n")
    copied.append("run_mainB_retry.sh")

    readme = f"""# 主 B 重试最终合同部署说明

生成时间：{datetime.now().astimezone().isoformat(timespec='seconds')}
部署目标：`{args.remote_root}`

**在 read_contract/G1–G8 预检通过并发出开跑回执前，禁止训练。**
**禁止以任何 REVIEW 草案训练。本目录中的 P/W/合同均为最终化文件，绑定关系见 SHA256SUMS.txt。**

## 文件

| 文件 | SHA256 |
|---|---|
| `{P}` | `{p_hash}` |
| `{W}` | `{w_hash}` |
| `{A}` | `{a_hash}` |
| `{CM}` | `{cm_hash}` |
| `{CD}` | `{cd_hash}` |
| `{LEADER}` | `{sha256(out / LEADER)}` |
| `{DIAG}` | `{sha256(out / DIAG)}` |

## 部署

1. 确认服务器 `{args.remote_root}` 不存在；本脚本拒绝覆盖。
2. 从旧评估器目录复制 10 个源码到新目录 `code/`：
   `/root/autodl-tmp/paper1_forty_unet/contracts/P2_formal_eval_20261118_v2/code/`
3. 上传本目录全部文件（不含 `code/`），保留 `verification/`。
4. 在服务器执行 `sha256sum -c SHA256SUMS.txt`。
5. 运行 `preflight_mainB_retry.py`（生产模式，不加 `--rehearsal`），确认 `fail_count=0`。
6. 生成 `开跑回执.md`，写入 P/W/合同 SHA、机器、种子顺序 13→14→15、开跑时间：
   `python make_launch_receipt.py --contract-dir <contract_dir> --preflight-report <contract_dir>/preflight_report.json --launch-time <ISO>`
7. 仅执行 `run_mainB_retry.sh` 启动训练；脚本会检查回执、预检报告、P/W/合同哈希和输出根，不要手工拼接其他组/种子。

## 不允许

- 不允许改 P/W/合同字节后继续用旧哈希；
- 不允许在预检失败时训练；
- 不允许覆盖首轮 `P2_core_*` 结果；
- 不允许访问官方 test；
- 不允许追加第三轮或换种子。
"""
    (out / "README_部署说明.md").write_text(readme, encoding="utf-8", newline="\n")
    copied.append("README_部署说明.md")

    manifest = {
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "remote_dir": args.remote_root.rstrip("/"),
        "training_root": args.training_root,
        "rehearsal": bool(args.rehearsal),
        "signature_status": ack.get("signature_status"),
        "contracts": {
            "protocol": {"file": P, "sha256": p_hash},
            "wrapper": {"file": W, "sha256": w_hash},
            "ack": {"file": A, "sha256": a_hash},
            "main_contract": {"file": CM, "sha256": cm_hash},
            "derived_contract": {"file": CD, "sha256": cd_hash},
        },
        "evidence": {
            "leader_43": {"file": LEADER, "sha256": sha256(out / LEADER)},
            "diagnosis_39": {"file": DIAG, "sha256": sha256(out / DIAG)},
        },
        "code": code_hashes,
        "launch": {
            "script": "run_mainB_retry.sh",
            "groups": ["B_ind"],
            "seeds": [20261113, 20261114, 20261115],
            "device": "cuda",
            "output_root": "/root/autodl-tmp/paper1_forty_unet/results/mainB_retry_20261119_v1/train",
        },
        "gate": "Do not deploy or train before both signatures, read_contract, G1-G8 and launch receipt.",
    }
    write_json(out / "DEPLOY_MANIFEST.json", manifest)

    lines = []
    for path in sorted(out.rglob("*")):
        if path.is_file() and path.name not in {"SHA256SUMS.txt", "DEPLOY_MANIFEST.json"}:
            rel = path.relative_to(out).as_posix()
            lines.append(f"{sha256(path)}  {rel}")
    (out / "SHA256SUMS.txt").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")

    print(json.dumps({
        "out": str(out),
        "remote_dir": args.remote_root,
        "files": copied,
        "protocol_sha256": p_hash,
        "wrapper_sha256": w_hash,
        "ack_sha256": a_hash,
        "main_contract_sha256": cm_hash,
        "derived_contract_sha256": cd_hash,
        "sums": str(out / "SHA256SUMS.txt"),
        "rehearsal": bool(args.rehearsal),
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
