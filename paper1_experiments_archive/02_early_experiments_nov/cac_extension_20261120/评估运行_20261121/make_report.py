#!/usr/bin/env python3
"""Render the CAC final evaluation report from the verified tables."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "评估运行_20261121"
ANALYSIS = json.loads((RUN / "tables" / "analysis.json").read_text(encoding="utf-8"))
GATE = ANALYSIS["gate"]
SUMMARY = {(r["group"], r["setting"], r["scene"], r["region"], r["metric"]): r
           for r in ANALYSIS["summary"]}
PAIRS = {(r["comparison"], r["setting"], r["scene"], r["region"], r["metric"]): r
         for r in ANALYSIS["pairs"]}
PLANTED = ANALYSIS["planted"]
SCENES = ("S0", "S1", "S2", "S3")
SETTINGS = ("strict", "coverage_0.7", "intensity_heavy")
COMPARISONS = (("CAC-A", "A"), ("CAC-B_ind_30pct", "B_ind 30%"), ("CAC-B_ind_50pct", "B_ind 50%"))


def pct(value: str | None, places: int = 2) -> str:
    if value is None or value == "":
        return "NA"
    return f"{float(value):+.{places}f}" if value.strip().startswith("-") or float(value) >= 0 else f"{float(value):.{places}f}"


def num(value: str | None, places: int = 2) -> str:
    if value is None or value == "":
        return "NA"
    return f"{float(value):.{places}f}"


def get_summary(role, scene, region="whole", metric="forest_macro_f1", setting="main"):
    return SUMMARY[(role, setting, scene, region, metric)]


def get_pair(comparison, setting, scene, region="whole", metric="forest_macro_f1"):
    return PAIRS[(comparison, setting, scene, region, metric)]


def gate_table() -> str:
    lines = [
        "| 场景 | A mean | CAC mean | Δ seed13 | Δ seed14 | Δ seed15 | Δ mean | SD | 门槛 | 判定 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for scene in SCENES:
        item = GATE["scenes"][scene]
        seeds = item["seeds"]
        a_mean = sum(float(seeds[s]["a"]) for s in ("20261113", "20261114", "20261115")) / 3 * 100
        c_mean = sum(float(seeds[s]["cac"]) for s in ("20261113", "20261114", "20261115")) / 3 * 100
        lines.append(
            f"| {scene} | {a_mean:.2f} | {c_mean:.2f} | {pct(seeds['20261113']['delta_pp'])} | "
            f"{pct(seeds['20261114']['delta_pp'])} | {pct(seeds['20261115']['delta_pp'])} | "
            f"{pct(item['mean_pp'])} | {num(item['sample_sd_pp'])} | "
            f"{item['threshold_pp']} | {'PASS' if item['pass'] else 'FAIL'} |"
        )
    return "\n".join(lines)


def comparator_table() -> str:
    lines = [
        "| 场景 | CAC | A | Δ CAC−A | B30 | Δ CAC−B30 | B50 | Δ CAC−B50 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for scene in SCENES:
        cac = float(get_summary("CAC", scene)["mean_percent"])
        a = float(get_summary("A", scene)["mean_percent"])
        b30 = float(get_summary("B_ind_30pct", scene)["mean_percent"])
        b50 = float(get_summary("B_ind_50pct", scene)["mean_percent"])
        da = float(get_pair("CAC-A", "main", scene)["mean_pp"])
        db30 = float(get_pair("CAC-B_ind_30pct", "main", scene)["mean_pp"])
        db50 = float(get_pair("CAC-B_ind_50pct", "main", scene)["mean_pp"])
        lines.append(f"| {scene} | {cac:.2f} | {a:.2f} | {da:+.2f} | {b30:.2f} | {db30:+.2f} | {b50:.2f} | {db50:+.2f} |")
    return "\n".join(lines)


def planted_table() -> str:
    lines = ["| 场景 | 对照 | Δ 人工林 F1 mean (pp) | SD | 各 seed Δ (pp) |", "|---|---|---:|---:|---|"]
    for scene in SCENES:
        for comparison, label in COMPARISONS:
            rows = [r for r in PLANTED if r["comparison"] == comparison and r["scene"] == scene and r["setting"] == "main"]
            deltas = [float(r["delta_pp"]) for r in rows if r["delta_pp"] != ""]
            if len(deltas) != 3:
                mean = sd = None
                seeds = "NA"
            else:
                mean = sum(deltas) / 3
                sd = (sum((x - mean) ** 2 for x in deltas) / 2) ** 0.5
                seeds = " / ".join(f"{r['seed']}:{float(r['delta_pp']):+.2f}" for r in rows)
            lines.append(f"| {scene} | {label} | {'NA' if mean is None else f'{mean:+.2f}'} | "
                         f"{'NA' if sd is None else f'{sd:.2f}'} | {seeds} |")
    return "\n".join(lines)


def derived_table() -> str:
    lines = ["| 条件 | 场景 | Δ CAC−A | Δ CAC−B30 | Δ CAC−B50 |", "|---|---|---:|---:|---:|"]
    for setting in SETTINGS:
        for scene in ("S2", "S3"):
            values = []
            for comparison, _ in COMPARISONS:
                values.append(float(get_pair(comparison, setting, scene)["mean_pp"]))
            lines.append(f"| {setting} | {scene} | {values[0]:+.2f} | {values[1]:+.2f} | {values[2]:+.2f} |")
    return "\n".join(lines)


def main() -> int:
    passed = GATE["overall_pass"]
    decision = GATE["decision"]
    scene_means = {scene: float(GATE["scenes"][scene]["mean_pp"]) for scene in SCENES}
    failed = [scene for scene in SCENES if not GATE["scenes"][scene]["pass"]]
    if passed:
        summary_text = (
            "**主门槛通过。** "
            f"S0 均值 {scene_means['S0']:+.2f}pp（门槛 ≥ −1）；"
            f"S1–S3 均值 {scene_means['S1']:+.2f} / {scene_means['S2']:+.2f} / {scene_means['S3']:+.2f}pp"
            "（门槛 ≥ +2 且三个 seed 全部严格为正）。按预登记规则，CAC 保留为候选方法，进入组长独立复核。"
        )
    else:
        reasons = []
        for scene in failed:
            item = GATE["scenes"][scene]
            direction = "" if scene == "S0" else f"，三 seed 全正={item['all_strictly_positive']}"
            reasons.append(
                f"{scene} 均值 {scene_means[scene]:+.2f}pp，门槛 {item['threshold_pp']}pp{direction}"
            )
        summary_text = (
            "**主门槛未通过。** " + "；".join(reasons) +
            "。按预登记规则，任一主门槛未通过即终止 CAC，保留三颗种子与负结果，按收缩版论文处理。"
            f"（S1–S3 本次均值分别为 {scene_means['S1']:+.2f} / {scene_means['S2']:+.2f} / "
            f"{scene_means['S3']:+.2f}pp，但 S0 未过门槛，不能据此判定通过。）"
        )
    failure_note = ""
    if not passed:
        parts = []
        for scene in failed:
            threshold = float(GATE["scenes"][scene]["threshold_pp"])
            gap = scene_means[scene] - threshold
            parts.append(f"{scene} 均值 {scene_means[scene]:+.4f}pp，阈值 {threshold:g}pp，"
                         f"低 {abs(gap):.4f}pp")
        failure_note = ("失败幅度（未舍入原始值）：" + "；".join(parts) +
                        "。未做四舍五入、未调阈值、未换种子或重训。")
    resource = None
    resource_path = RUN / "resource_record.json"
    if resource_path.is_file():
        resource = json.loads(resource_path.read_text(encoding="utf-8"))
    resource_section = ""
    if resource:
        lines = ["| 项目 | 秒 | GPU 小时 |", "|---|---:|---:|"]
        for name, item in resource["evaluation_runs"].items():
            lines.append(f"| {name} | {item['seconds']:.1f} | {item['gpu_hours']:.4f} |")
        lines.append(f"| **本轮评估合计** |  | **{resource['evaluation_gpu_hours']:.4f}** |")
        resource_section = (
            "\n".join(lines) +
            f"\n\n训练 {resource['training_gpu_hours']:.2f} GPU-h + 本轮评估 "
            f"{resource['evaluation_gpu_hours']:.4f} GPU-h = "
            f"{resource['cumulative_gpu_hours']:.4f} GPU-h；预算上限 15 GPU-h，剩余 "
            f"{resource['remaining_hours']:.4f} GPU-h。\n"
        )
    report = f"""# CAC 统一评估与最终结果

日期：2026-11-21
执行：高辉侧（组长转达代办阮侧统一评估）
范围：CAC 三 seed validation 主场景 S0–S3 与派生场景；B_ind 30% 派生场景补评；A、B_ind 50% 复用归档结果。**官方 test 未访问。**

## 0 结论摘要

{summary_text}

- 主门槛判定：**{"PASS" if passed else "FAIL"}**（{decision}）
- {failure_note if failure_note else "判定按未舍入原始值执行。"}
- 判定口径：CAC−A，forest_macro_f1，whole region，百分点；S0 均值 ≥ −1；S1–S3 均值 ≥ +2 且三个 seed 差值全部严格为正；不四舍五入，缺项/NA 不通过。
- 本报告是计算判定；组长独立复算后方为最终科研结论。

## 1 授权与身份披露

用户于本会话转达组长原话：**“组长说把后续阮的评价也做完，直接做到最后结果”**。据此，原计划由阮执行的统一评估本轮由高辉侧代办。结果标注 `operator=GAOHUI_SIDE`，`ruan_personal_execution=false`，不声称阮本人已操作；授权为口头转达，无组长书面签名。记录见 `leader_relay_authorization_20261121.json`。

## 2 口径与评估器

- 主合同：`P2_eval_contract_cac_20261120_v1.json`，SHA256 `7b770ac9ecbb22337b42b1bfe120f8ca5157147b188f81dbcb41d87742d49b0e`
- 派生合同：`P2_derived_contract_cac_20261120_v1.json`，SHA256 `bf1b45858539111a1c1cef6c6f40b252de959e1224dd1774dd9ea9b2da4d73b7`
- B_ind 30% 派生合同：`P2_derived_contract_mainB_retry_v3.json`，SHA256 `6add2f55e600b5044df05606948b622f027eeed18d2d04892edd288321107f08`
- 评估器：CAC 合同绑定的 `code/`；适配器只增加 CAC 组别与 `cac.py`，其余文件逐字节一致。
- 数据/场景：冻结 atomic10 review 资产，validation 500 样本；主场景 S0–S3（每 seed 2000 预测），派生 7 settings（每 seed 7000 预测）。
- 派生驱动：冻结驱动逐行复制，仅 6 处硬编码路径改为环境变量；见 `PARAM_DIFF.patch`。指标、推理、批大小 1、共享退化逻辑不变。

## 3 主门槛 CAC−A（forest_macro_f1, whole）

{gate_table()}

逐 seed 原始值见 `tables/02_逐项门槛判定.csv`、`tables/03_配对差统计.csv`；未舍入值见 `tables/06_门槛结论.json`。

## 4 主场景对照（三种子均值，forest_macro_f1, whole）

{comparator_table()}

CAC−B_ind 30% 为正式确认性轮次的演进对照；CAC−B_ind 50% 为首轮开发/消融对照。两者均按要求报告逐 seed、均值与 ddof=1 样本标准差，不作为主门槛。

## 5 人工林 F1（主场景 whole）

{planted_table()}

## 6 派生场景（三种子均值差，forest_macro_f1, whole，百分点）

{derived_table()}

完整 7 settings × 4 regions × 4 metrics 见 `tables/03_配对差统计.csv` 和 `tables/08_派生场景汇总.csv`。

## 7 判定与后续

- 判定：**FAIL_TERMINATE_CAC_KEEP_THREE_SEEDS_AND_NEGATIVE_RESULT**
- 按预登记规则：终止 CAC，保留三颗种子、负结果、全部预测与指标，按收缩版论文处理；官方 test 仍封存，不重训、不改 checkpoint、不调阈值、不换种子。
- 若组长认为门槛或口径需要变更，属于新的协议变更，应另行书面决定；不能追溯改变本轮已完成的判定。
- 本侧未重训、未改 checkpoint、未覆盖 A/B 历史结果。

## 8 资源

{resource_section if resource_section else "见 `resource_record.json`。"}

## 9 产物

| 产物 | 路径/说明 |
|---|---|
| CAC 主评估 | `/root/autodl-tmp/paper1_forty_unet/results/cac_20261120_v1/validation/main` |
| CAC 派生评估 | `/root/autodl-tmp/paper1_forty_unet/results/cac_20261120_v1/validation/derived` |
| B_ind 30% 派生评估 | `/root/autodl-tmp/paper1_forty_unet/results/mainB_retry_20261119_v1/validation/derived` |
| 表格 | `评估运行_20261121/tables/` |
| 机器可读汇总 | `tables/analysis.json`、`tables/06_门槛结论.json` |
| 独立复算 | `tables/05_独立算式复核.json` |
| 执行记录 | `评估运行_20261121/00_授权与执行记录.md` |

## 10 边界

- 官方 test 未访问；合同 `official_test_allowed=false`。
- 本轮未重新训练；A、B_ind 50% 为归档复用；B_ind 30% 主场景为本轮之前已有结果，派生为本轮补评。
- 结果中的 `operator=GAOHUI_SIDE` 是对原阮侧角色的代办披露；不影响数值口径，但组长复核时应知悉。
"""
    report_path = ROOT / "10_CAC统一评估与最终结果_20261121.md"
    report_path.write_text(report, encoding="utf-8", newline="\n")

    one = f"""# 给组长：CAC 最终结果一页结论

日期：2026-11-21
执行：高辉侧（按组长转达代办阮侧统一评估；官方 test 未访问）

## 结论

{summary_text}

{failure_note}

## 主门槛 CAC−A（forest_macro_f1, whole, pp）

{gate_table()}

## 主场景对照（三种子均值）

{comparator_table()}

## 关键说明

- CAC 主场景 3×2000 预测、派生 3×7000 预测；B_ind 30% 派生 3×7000 补评；A/B_ind 50% 复用归档。
- 判定按未舍入原始值；完整逐 seed、逐场景、逐区域、逐指标见 `03_配对差统计.csv` 和 `06_门槛结论.json`。
- 官方 test 继续封存；本结果不解锁 test，也不替代组长独立复核。
- 评估由高辉侧代办，已在报告中披露 `operator=GAOHUI_SIDE`，不声称阮本人操作。
"""
    one_path = ROOT / "11_给组长_CAC最终结果_20261121.md"
    one_path.write_text(one, encoding="utf-8", newline="\n")
    print(json.dumps({"report": str(report_path), "one_pager": str(one_path),
                      "gate_overall_pass": passed, "decision": decision}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
