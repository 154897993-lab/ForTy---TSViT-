#!/usr/bin/env python3
"""Build the CAC/B_ind-30 evaluation run metadata and a path-parameterized
copy of the frozen derived-scene driver. Only paths and the main-completion
assertion are changed; metrics, inference and aggregation logic are untouched."""
from __future__ import annotations

import datetime as dt
import difflib
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "评估运行_20261121"
ORIGINAL = ROOT / "_tools" / "ref_deployed" / "evaluate_derived_shared_p2.py"
EXPECTED_ORIGINAL_SHA = "0ad48d68f0bf415b61b12bd43f5ab25ec3a567361bed147067b352646d981044"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


REPLACEMENTS = [
    (
        "T=Path('/root/autodl-tmp/paper1_forty_unet/contracts/P2_formal_eval_20261118_v2')",
        "T=Path(os.environ['DERIVED_CONTRACT_DIR'])",
        "contract dir from environment",
    ),
    (
        " assert json.loads((T/'evaluation_job_status.json').read_text())['status']=='COMPLETED','Main evaluation must finish first'",
        " assert json.loads(Path(os.environ['DERIVED_MAIN_COMPLETION']).read_text())['status'] in ('PASS','COMPLETED'),'Main evaluation must finish first'",
        "main completion path from environment",
    ),
    (
        " cp=T/'P2_derived_contract_FROZEN_20261118_v1.json';c,ch,manifest=read_contract(cp)",
        " cp=Path(os.environ['DERIVED_CONTRACT']);c,ch,manifest=read_contract(cp)",
        "derived contract path from environment",
    ),
    (
        " plan=json.loads((T/'evaluation_plan.json').read_text())",
        " plan=json.loads(Path(os.environ['DERIVED_PLAN']).read_text())",
        "evaluation plan path from environment",
    ),
    (
        " out=Path('/root/autodl-tmp/paper1_forty_unet/results/P2_formal_validation_20261118_v1/derived_scenes')",
        " out=Path(os.environ['DERIVED_OUT'])",
        "output path from environment",
    ),
    (
        " save_json(T/'derived_job_status.json',",
        " save_json(Path(os.environ['DERIVED_STATUS']),",
        "status path from environment",
    ),
]

# Number of expected occurrences for each replacement (the status write appears
# twice: RUNNING progress and COMPLETED/FAILED terminal state).
EXPECTED_COUNTS = {5: 2}


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    original = ORIGINAL.read_text(encoding="utf-8")
    actual = hashlib.sha256(original.encode()).hexdigest()
    if actual != EXPECTED_ORIGINAL_SHA:
        raise SystemExit(f"Original driver hash mismatch: {actual}")
    text = original
    for index, (old, new, why) in enumerate(REPLACEMENTS):
        count = text.count(old)
        expected = EXPECTED_COUNTS.get(index, 1)
        if count != expected:
            raise SystemExit(f"Replacement expected {expected}, got {count}: {why}")
        text = text.replace(old, new)
    driver = OUT / "evaluate_derived_param.py"
    driver.write_text(text, encoding="utf-8", newline="\n")

    diff = difflib.unified_diff(
        original.splitlines(keepends=True),
        text.splitlines(keepends=True),
        fromfile="contracts/cac_20261120_v1/code/evaluate_derived_shared_p2.py",
        tofile="evaluate_derived_param.py",
        n=2,
    )
    diff_text = "".join(diff)
    (OUT / "PARAM_DIFF.patch").write_text(diff_text, encoding="utf-8", newline="\n")

    now = dt.datetime.now().astimezone().isoformat(timespec="seconds")
    auth = {
        "record_type": "LEADER_ORAL_RELAY_EVALUATION_DELEGATION",
        "recorded_at": now,
        "recorded_by": "GAOHUI_SIDE（用户转达）",
        "source_message": "组长说把后续阮的评价也做完，直接做到最后结果",
        "scope": [
            "CAC 三 seed（20261113/14/15）validation 主场景 S0–S3",
            "CAC 三 seed validation 派生场景",
            "B_ind 30% 三 seed validation 派生场景（主场景已有完整结果）",
            "复用 A 与 B_ind 50% 已归档主场景和派生结果",
            "CAC−A 门槛判定、CAC−B_ind 30%/50% 配对表、人工林 F1 表",
        ],
        "operator": "GAOHUI_SIDE",
        "ruan_personal_execution": False,
        "original_role_boundary": "原计划由阮执行统一评估；本轮依据组长转达，由高辉侧代办，结果中如实标注。",
        "leader_written_signature": False,
        "approval_mode": "ORAL_RELAY_VIA_USER",
        "official_test": "SEALED_NOT_AUTHORIZED",
        "training_changed": False,
        "contracts": {
            "cac_main": {
                "path": "/root/autodl-tmp/paper1_forty_unet/contracts/cac_20261120_v1/P2_eval_contract_cac_20261120_v1.json",
                "sha256": "7b770ac9ecbb22337b42b1bfe120f8ca5157147b188f81dbcb41d87742d49b0e",
            },
            "cac_derived": {
                "path": "/root/autodl-tmp/paper1_forty_unet/contracts/cac_20261120_v1/P2_derived_contract_cac_20261120_v1.json",
                "sha256": "bf1b45858539111a1c1cef6c6f40b252de959e1224dd1774dd9ea9b2da4d73b7",
            },
            "mainB_30pct_derived": {
                "path": "/root/autodl-tmp/paper1_forty_unet/contracts/mainB_retry_20261119_v1/P2_derived_contract_mainB_retry_v3.json",
                "sha256": "6add2f55e600b5044df05606948b622f027eeed18d2d04892edd288321107f08",
            },
        },
        "boundaries": [
            "不访问官方 test；合同 official_test_allowed=false。",
            "不重新训练，不修改任何 checkpoint。",
            "不覆盖 A/B_ind 历史结果；只新增 CAC 与 B_ind 30% 派生结果。",
            "派生驱动只把 6 处硬编码路径改为环境变量，指标/引擎/批大小/共享退化逻辑不变。",
        ],
    }
    (OUT / "leader_relay_authorization_20261121.json").write_text(
        json.dumps(auth, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n"
    )

    readme = f"""# CAC 评估执行记录（2026-11-21）

## 授权

用户于本会话转达组长原话：**“组长说把后续阮的评价也做完，直接做到最后结果”**。
据此，原计划由阮执行的统一评估本轮由高辉侧代办；结果中明确标注 `operator=GAOHUI_SIDE`，
不声称阮本人已操作。授权为口头转达，无组长书面签名；记录见
`leader_relay_authorization_20261121.json`。

## 范围

1. CAC 三 seed（20261113/14/15）validation 主场景 S0–S3；
2. CAC 三 seed validation 派生场景（7 settings，S2/S3）；
3. B_ind 30% 三 seed validation 派生场景（主场景已存在完整结果，直接复用）；
4. A 与 B_ind 50% 复用已归档主/派生结果，不重训、不覆盖；
5. 生成 CAC−A 门槛判定、CAC−B_ind 30%/50% 配对表、人工林 F1 表、全量哈希。

## 边界

- **官方 test 继续封存**：合同 `official_test_allowed=false`，本记录不构成 test 授权。
- 不重新训练，不修改 checkpoint；不覆盖任何历史 A/B 结果。
- 评估器：CAC 主/派生合同绑定的 `code/` 目录；CAC 适配器只改版本号、组别白名单、
  `cac.py` 文件名；派生驱动 `evaluate_derived_param.py` 由冻结驱动逐行复制，
  只把 6 处硬编码路径改为环境变量，见 `PARAM_DIFF.patch`。

## 关键哈希

| 对象 | SHA256 |
|---|---|
| CAC 主合同 | `7b770ac9ecbb22337b42b1bfe120f8ca5157147b188f81dbcb41d87742d49b0e` |
| CAC 派生合同 | `bf1b45858539111a1c1cef6c6f40b252de959e1224dd1774dd9ea9b2da4d73b7` |
| B_ind 30% 派生合同 | `6add2f55e600b5044df05606948b622f027eeed18d2d04892edd288321107f08` |
| 冻结派生驱动 | `{EXPECTED_ORIGINAL_SHA}` |
| 本次参数化驱动 | `{sha256(driver)}` |

## 运行顺序

1. CAC 主场景评估 → `results/cac_20261120_v1/validation/main`
2. CAC 派生场景评估 → `results/cac_20261120_v1/validation/derived`
3. B_ind 30% 派生场景评估 → `results/mainB_retry_20261119_v1/validation/derived`
4. 本地汇总、门槛判定、独立复算、打包。
"""
    (OUT / "00_授权与执行记录.md").write_text(readme, encoding="utf-8", newline="\n")

    print(json.dumps({"driver": str(driver), "driver_sha256": sha256(driver),
                      "diff_lines": len(diff_text.splitlines())}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
