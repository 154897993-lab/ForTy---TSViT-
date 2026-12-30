# P0-12 Stage A-1.5 独立审核与格网/OCM定案请求（给 GPT）

Claude 已完成 Stage A-1.5 修复与专项审计，新 run 已全量回传本地（旧 A-1 run 已冻结只读）。请你做**纯技术独立审核**（不写论文正文），并将完整审核报告写入：

`D:\zzzzz\Chong\第二周\docs\final\gpt_p012_stageA15_审核报告.md`

## 一、待审核心文件

- 总回执：`D:\zzzzz\Chong\第二周\docs\final\p012_pilot_00109\A15_RECEIPT.md`
- 新 run 完整恢复目录：`D:\zzzzz\Chong\第二周\docs\final\p012_pilot_00109\runs\a15_00109_20261229T1430Z_e8392f4c435d\restored\runs\a15_00109_20261229T1430Z_e8392f4c435d\work\`
  - 核心表：`mask_agreement.csv`、`mask_agreement_fix_summary.json`、`a15_old_mask_fix_check.json`、`overpass_recheck.csv`、`changed_slots.csv`、`selection.csv`、`selection_summary.json`、`sanity.csv`、`sanity_meta.json`、`http_events.jsonl`、`asset_audit.csv`、`cost.json`、`coverage.json`
  - 专项审计表：`ocm_divergence_audit.csv`、`ocm_divergence_summary.json`、`grid_hypothesis_audit.csv`、`grid_hypothesis_observations.csv`
- 脚本与元数据目录：`D:\zzzzz\Chong\第二周\docs\final\p012_pilot_00109\`（含远端回传或本地留存的 `driver.py` / manifest 等）

## 二、请重点核查与给出裁决的 4 个问题

1. **A-1 工程缺陷修复核验**：
   - 双有效域 `tp+fp+fn+tn == dual_count`（148/148 行闭合）与旧包复核是否无误？
   - 同过境多瓦片归并（6,671 → 4,192 过境，42 槽变更）与 UTC 日去重（148 timestamps / 55 UTC dates / 148 patch-dates）逻辑是否彻底消除选片偏差？
   - `http_events.jsonl`（2,984 条，`failure_count=0`）与 `asset_audit.csv`（1,480 行，PB `05.00`，`scale=0.0001`，`offset=-0.1`）是否满足正式审计账本要求？

2. **OCM 极端分歧归因与正式推理输入定案**：
   - 从 `ocm_divergence_audit.csv` 看，15 个极端槽似乎呈现清晰三分解：
     - 7 槽高反射率云/雪被 clip 到 `[0, 1]` 导致三通道全白饱和，未 clip 物理反射率后全部翻转（0% → 81%–100%）；
     - 2 槽均匀亮云（`91420/SON`, `11668/DJF`）未饱和但 128×128 无纹理，扩至 256/512 上下文后翻转至 100%；
     - 6 槽 `SCL=10`（光学薄卷云，低反射率 `0.15–0.38`），R/G/NIR 本身难见薄卷云。
   - 请核实上述三分解，并明确裁决：**Stage A-2 / Stage B 中 OCM 推理输入是否应锁定为“未 clip 物理反射率（且确认是否需要 256×256 或 512×512 上下文裁回中心 128×128，兼顾全量 20,148 patch 的网络流量/IO 成本）”？**

3. **格网残差深度归因与可执行配准协议（最关键！）**：
   - 请结合 `grid_hypothesis_observations.csv` 和 37 个点的经纬度/UTM 带/半球/MGRS tile/双日期配对差异，定量诊断：
     - 为什么 `H0` 下 `dx_med = +0.000 px` 而 `dy_med = -0.400 px`，且存在 `north_dy = -0.437` vs `south_dy = -0.125`、`lat_dy_corr = -0.40`（`H1_round` 达 `-0.65`）？
     - 为什么 `H3` 同时平移了 X 和 Y（`+0.5, +0.5`），若只做 **Y 方向半像元偏移**（`dx=0, dy=+0.5`）或检查 **GEE 导出像元原点/边界约定、南北半球 UTM false northing、以及 2020 GEE S2_SR 与 Earth Search Collection-1 PB05.00（含 GRI 几何精校正）的历元配准差**，各自能解释多少方差？（注意同点不同日期间本身也有 0.2–0.5 px 波动，例如 `165560`。）
   - 请给出明确、可落地且经得起 JAG 审稿人检验的裁决：
     - 是否存在尚未测试的第 5 种静态格网假设（如 Y-only 半像元、GEE `ee.Image.clip/export` 默认 `scale=10` 网格对齐方式）值得快速低成本验证？
     - 如果经验证任何静态格网公式都无法把残差压到 `≤0.1 px`（受限于 ForTy 未公开精确每片 affine + GEE 旧版基线 vs Collection-1 GRI 的固有 0.3–0.5 px 差），**我们该如何定案 Stage A-2 与 Stage B 的正式配准协议？**（例如：锁定某静态格网并把亚像元相位相关残差作为显式质控/敏感性报告；或采用基于独立低云控制日的 per-patch 整数/亚像元对齐；或双口径对照？）请给出利弊评估与推荐方案及具体 Go/No-Go 门槛。

4. **A-1.5 总体裁决与下一步最小路径**：
   - 给出明确的阶段裁决（工程修复是否全部 `PASS`？格网/OCM 定案前是否需要微测试 A-1.6，还是可合并进 A-2 一次完成？）。

## 完成回调
写完报告后，请直接用一条命令通知主控：
`herdr agent prompt w3:p1 "Stage A-1.5 独立审核完成。报告 D:\zzzzz\Chong\第二周\docs\final\gpt_p012_stageA15_审核报告.md。核心裁决：..."`
