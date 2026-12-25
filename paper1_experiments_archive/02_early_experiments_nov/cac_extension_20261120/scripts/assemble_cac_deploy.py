#!/usr/bin/env python3
"""Assemble the CAC production deploy directory and SHA256SUMS.

Refuses unsigned P/W/A.  Does not deploy and does not train.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FINAL = ROOT / "final"
OUT = ROOT / "deploy"
REMOTE = "/root/autodl-tmp/paper1_forty_unet/contracts/cac_20261120_v1"
TRAINING_ROOT = "/root/autodl-tmp/paper1_forty_unet/cac_20261120/training_cac_v1"

P = "pre3000_protocol_cac_20261120.json"
W = "P2_eval_wrapper_cac_20261120.json"
A = "joint_ack_SIGNED.json"
CM = "P2_eval_contract_cac_20261120_v1.json"
CD = "P2_derived_contract_cac_20261120_v1.json"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    if OUT.exists() and any(OUT.iterdir()) and not args.force:
        raise SystemExit("deploy dir not empty; use --force after an explicit decision")
    OUT.mkdir(parents=True, exist_ok=True)

    for name in (P, W, A, CM, CD):
        source = FINAL / name
        if not source.is_file():
            raise SystemExit(f"Missing final file: {source}")
        shutil.copy2(source, OUT / name)
    ack = json.loads((OUT / A).read_text(encoding="utf-8"))
    if ack.get("signature_status") != "SIGNED_BY_PARTIES_CAC" and ack.get("signature_status") != "SIGNED_BY_BOTH_PARTIES":
        raise SystemExit("Ack is not signed")

    for extra in ("finalization_meta.json", "contracts_meta.json",
                  "14_阮侧代填授权记录_CAC_20261120.json", "joint_ack_SIGNED.json.sha256"):
        if (FINAL / extra).is_file():
            shutil.copy2(FINAL / extra, OUT / extra)

    # Adapter code (the only evaluator source change is contracts_v2.py).
    code_out = OUT / "code"
    shutil.copytree(ROOT / "adapter_code", code_out, dirs_exist_ok=True)

    # Preflight and probe scripts.
    for name in ("preflight_cac.py", "g9_true_path.py", "g9_unit_check.py", "g10_contract_probe.py",
                 "make_launch_receipt_cac.py"):
        shutil.copy2(ROOT / "scripts" / name, OUT / name)
    shutil.copy2(ROOT / "probe" / "pre3000_protocol_cac_20261120_PROBE.json", OUT / "pre3000_protocol_cac_20261120_PROBE.json")
    shutil.copy2(ROOT / "protocol_draft" / "leader_release_TEMPLATE.json", OUT / "leader_release_TEMPLATE.json")

    # Supporting records (paths must exist; missing optional files are listed).
    docs = [
        (ROOT / "00_CAC方法扩展执行计划与交接清单_20261120.md", "00_CAC方法扩展执行计划与交接清单_20261120.md"),
        (ROOT / "01_材料绑定与缺项_20261120.md", "01_材料绑定与缺项_20261120.md"),
        (ROOT / "02_超参与掩码核对意见_20261120.md", "02_超参与掩码核对意见_20261120.md"),
        (ROOT / "03_G9_G10签前证据_20261120.md", "03_G9_G10签前证据_20261120.md"),
        (ROOT / "04_身份索引_CAC对照_20261120.csv", "04_身份索引_CAC对照_20261120.csv"),
        (ROOT / "04_身份索引_CAC对照_20261120.json", "04_身份索引_CAC对照_20261120.json"),
        (ROOT / "06_test封存核对_20261120.md", "06_test封存核对_20261120.md"),
        (ROOT / "05_定稿部署与生产预检报告_20261120.md", "05_定稿部署与生产预检报告_20261120.md"),
        (ROOT / "07_提请组长放行_20261120.md", "07_提请组长放行_20261120.md"),
        (ROOT / "08_执行总结与下一步_20261120.md", "08_执行总结与下一步_20261120.md"),
        (ROOT / "sign_pre_manifest_20261120.json", "sign_pre_manifest_20261120.json"),
        (ROOT / "protocol_draft" / "adapter_diff.md", "adapter_diff.md"),
        (ROOT / "protocol_draft" / "source_manifest_cac_20261120.json", "source_manifest_cac_20261120.json"),
    ]
    for source, name in docs:
        if not source.is_file():
            raise SystemExit(f"Missing supporting file: {source}")
        shutil.copy2(source, OUT / name)

    run_script = f"""#!/bin/bash
set -euo pipefail
CONTRACT_DIR="{REMOTE}"
OUTPUT="/root/autodl-tmp/paper1_forty_unet/results/cac_20261120_v1/train"
TRAINING_ROOT="{TRAINING_ROOT}"
PYTHON="/root/miniconda3/bin/python"
RELEASE="$CONTRACT_DIR/leader_release.json"
PREFLIGHT="$CONTRACT_DIR/preflight_report.json"

[ -f "$RELEASE" ] || {{ echo "Missing leader_release.json; training is not released" >&2; exit 10; }}
[ -f "$PREFLIGHT" ] || {{ echo "Missing preflight_report.json" >&2; exit 11; }}
"$PYTHON" - "$RELEASE" "$PREFLIGHT" <<'PY'
import json,sys
release=json.load(open(sys.argv[1],encoding="utf-8"))
report=json.load(open(sys.argv[2],encoding="utf-8"))
if release.get("release") is not True or release.get("scope") != "P2_PRE3000_CAC_20261120_V1":
    raise SystemExit("Leader release is absent or out of scope")
if report.get("fail_count") != 0:
    raise SystemExit("Preflight is not clean")
PY
if [ -e "$OUTPUT" ]; then echo "Output root exists; refusing overwrite" >&2; exit 12; fi
mkdir -p "$(dirname "$OUTPUT")"
echo "START $(date --iso-8601=seconds)" | tee "$OUTPUT.start.txt"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader | tee "$OUTPUT.gpu.txt"
cd "$TRAINING_ROOT"
set +e
"$PYTHON" run_experiments.py --config "$CONTRACT_DIR/{P}" --output "$OUTPUT" \\
  --groups CAC --seeds 20261113 20261114 20261115 --device cuda
code=$?
set -e
echo "END $(date --iso-8601=seconds) EXIT=$code" | tee "$OUTPUT.end.txt"
exit "$code"
"""
    (OUT / "run_cac.sh").write_text(run_script, encoding="utf-8", newline="\n")

    readme = f"""# CAC 最终合同部署说明

生成时间：{datetime.now().astimezone().isoformat(timespec='seconds')}
部署目标：`{REMOTE}`

**禁止在组长书面放行前训练。** `run_cac.sh` 会拒绝缺少 `leader_release.json` 的调用。
**禁止用任何 REVIEW 草案训练。** 本目录 P/W/A/合同均为最终化文件。

## 文件

| 文件 | SHA256 |
|---|---|
| `{P}` | `{sha256(OUT / P)}` |
| `{W}` | `{sha256(OUT / W)}` |
| `{A}` | `{sha256(OUT / A)}` |
| `{CM}` | `{sha256(OUT / CM)}` |
| `{CD}` | `{sha256(OUT / CD)}` |

评估适配器只改 `code/contracts_v2.py`：版本号、`GROUPS` 增加 `CAC`、`TRAINING_FILES` 增加 `cac.py`；其余评估器文件与主 B 部署版逐字节一致。差异见 `adapter_diff.md`。

## 部署与预检

1. 确认服务器 `{REMOTE}` 不存在；拒绝覆盖。
2. 上传本目录全部文件，保留 `code/`。
3. `sha256sum -c SHA256SUMS.txt`。
4. `python preflight_cac.py`（生产模式）。要求 `fail_count=0`；`G8.leader_release` 与 `G8.launch_receipt` 应为 `PENDING`，这不是失败，但也不能当放行证据。
5. 组长书面放行后写入 `leader_release.json`（含 `release=true`、`scope`、`release_time`、`approver`、`preflight_sha256`）。
6. 按实际时间生成开跑回执后，才执行 `run_cac.sh`。

## 不允许

- 不允许改 P/W/合同字节后继续用旧哈希；
- 不允许在预检失败或未放行时训练；
- 不允许覆盖 A/B_ind 历史结果；
- 不允许访问官方 test；
- 不允许追加第四颗种子或换种子。
"""
    (OUT / "README_部署说明.md").write_text(readme, encoding="utf-8", newline="\n")

    code_hashes = {path.relative_to(code_out).as_posix(): sha256(path)
                   for path in sorted(code_out.rglob("*")) if path.is_file()}
    manifest = {
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "remote_dir": REMOTE,
        "training_root": TRAINING_ROOT,
        "contracts": {
            "protocol": {"file": P, "sha256": sha256(OUT / P)},
            "wrapper": {"file": W, "sha256": sha256(OUT / W)},
            "ack": {"file": A, "sha256": sha256(OUT / A)},
            "main_contract": {"file": CM, "sha256": sha256(OUT / CM)},
            "derived_contract": {"file": CD, "sha256": sha256(OUT / CD)},
        },
        "code": code_hashes,
        "launch": {
            "script": "run_cac.sh",
            "groups": ["CAC"],
            "seeds": [20261113, 20261114, 20261115],
            "output_root": "/root/autodl-tmp/paper1_forty_unet/results/cac_20261120_v1/train",
            "requires_leader_release": True,
        },
        "gate": "Do not train before the written leader release; preflight alone is not release.",
    }
    (OUT / "DEPLOY_MANIFEST.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    lines = []
    for path in sorted(OUT.rglob("*")):
        if path.is_file() and path.name != "SHA256SUMS.txt":
            lines.append(f"{sha256(path)}  {path.relative_to(OUT).as_posix()}")
    (OUT / "SHA256SUMS.txt").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({"out": str(OUT), "files": len(lines), **manifest["contracts"]}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
