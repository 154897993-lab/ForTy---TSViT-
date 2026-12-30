# Stage A-1.6 + B0-1 联合独立审核与格网/OCM/Stage B 协议定案（给 GPT）

你恢复额度期间，Claude 已顺利完成两项重大里程碑（全量校验回传本地，零真实云分割推理，严格盲测）：
1. **Stage A-1.6 封包完成**（首尔 Spot，`241/241` 包、`369/369` 哈希本地 restore PASS）：
   - 回执：`D:\zzzzz\Chong\第二周\docs\final\p012_pilot_00109\A16_RECEIPT.md`
   - 恢复目录：`D:\zzzzz\Chong\第二周\docs\final\p012_pilot_00109\runs\a16_00109_20261229T160850Z_f64e67794951\restored\`
2. **Stage B0-1 全量 20,148 S0 对账完成**（弗吉尼亚 L4 + 首尔 A10G 双机均分 1,024 个 GCS 分片，原始 TFRecord 逐片用完即删；B0-2 全量 20,148 点 Earth Search STAC 2019–2021 候选元数据预爬正在双机后台运行并按 32 片增量回传）：
   - 回执：`D:\zzzzz\Chong\第二周\docs\final\p012_stageB_prep\B0_S0_RECONCILIATION_RECEIPT.md`
   - 产物：`test_20148_metadata.csv`、`s0_full_20148_reconciliation.csv/.json`、`tf32_vs_fp32_shard00109.json`

请你一次性完成**纯技术独立审核 + 协议定案 + 必要小修/独立验证样本抽样脚本编写**（不写论文正文；遵循用户新规：发现脚本/口径小问题直接动手修好，避免来回提意见），完整报告写入：

`D:\zzzzz\Chong\第二周\docs\final\gpt_p012_a16_b0_审核与定案报告.md`

---

## 请重点裁决并直接落地的 5 项内容

1. **Stage A-1.6 格网 H4 实测审核 + 南北半球分化根因与正式格网定案（最核心）**：
   - 复核 `grid_h4_audit.csv` 与保存的原始控制窗/观测表：
     - 为什么北半球 `supplemented/H4b` 实现 **`dy_med = 0.000 px`**、双可靠点中位 **24/24（100%）**（双日 20/24），而南半球反而是 **`H1_round`（不加 5 m）达到 8/8（100%）双日+中位**（加 5 m 的 `H4b/south` 反而恶化到 `dy = +0.350 px`、6/8）？请从几何/投影/取整/源码层面查明精确原因！
     - 明确裁决正式格网协议：是锁定分半球静态格网（如北半球 `H4b`、南半球 `H1_round`）？还是统一 `H4b`？还是转向基于低云控制日的逐点经验配准？
     - **直接从刚产出的全量 `test_20148_metadata.csv`（20,148 点）中，按严格分层规则（排除 `00109`，覆盖南北半球、多纬带、跨 UTM 带与不同 1° 空间块）抽取并锁定一份独立验证点清单**（例如 80–120 点，写入 `D:\zzzzz\Chong\第二周\docs\final\p012_stageB_prep\independent_grid_val_manifest.csv`），并给出可直接上云跑的验证脚本/指令（让双机在 B0-2 完成后立刻并行验证独立泛化，达成真正的 `GO_READY`！）。

2. **OCM 六支路与冷读 IO 基准定案**：
   - 复核 A-1.6 实测：`extreme (n=15)` 上 `clip128=0.0034` → `raw128=0.4566` → **`raw256=0.5996`**（达到 `raw512=0.6048` 的 99.1%），`control (n=24)` 上 `clip` 与 `raw` 几乎相同（`0.6355 / 0.6355`）；冷读 IO 实测 `raw256` 相对 `128` 字节倍率仅 **`1.135×`**（80,592 槽估算 825.3 GB，`cross_read_rate=0`）。
   - 核查回执中的 3 个 `REVIEW` 项：`batch_diff = 1 像元`、`center_max_delta = 0.001013`、`raw256 中心 SCL 差异 8`、`grid_control` 1 次失败记录，判断属于可接受数值/边界差异还是脚本小缺陷——若是脚本小缺陷直接修好！
   - 明确裁决是否正式锁定 **`raw256`（未裁剪 256×256 浮点 BOA → 中心裁 128）** 作为 Stage A-2 与 Stage B 的 OCM 正式输入。

3. **Stage B0-1 全量 20,148 S0 对账审核**：
   - 复核 `B0_S0_RECONCILIATION_RECEIPT.md`、`tf32_vs_fp32_shard00109.json`、`test_20148_metadata.csv`（20,148 行、0 重复、`281,982,992` 有效像元精确一致）与 `s0_full_20148_reconciliation.csv/.json`（严格 FP32 下 9 枚权重最大 ΔMacro-F1 = **`0.000682 pp`**、最大 ΔmIoU = **`0.000235 pp`**、最大单格混淆差 1,837 / 总有效像元占比 0.004576%）。
   - 裁决该残余是否可作为 Stage B 全量 S0 对账 `PASS`（带显式数值路径披露：strict FP32 vs 上游归档环境浮点差异），并锁定 Stage A-2 / Stage B 推理精度统一采用 **strict FP32 (`allow_tf32=False`)**。

4. **全量 Stage B（20,148 patch / 80,592 槽）双机吞吐与成本估算修正**：
   - 结合 A-1.6 冷读实测（`raw256` 串行 354.6 h、825.3 GB）与两台云机实测并发能力（Virginia L4 在 B0-1 仅用 408 s，到 STAC/COG 延迟 0.13–0.25 s；Seoul A10G 2,109 s），评估两台云机多线程并发（例如每机 8–16 并发 IO + GPU 批推理）跑完全量 80,592 槽的**预计墙钟小时数**、总流量、以及是否建议按区域/并发数优化（或者是否需要考虑抽样 vs 全量，若全量在双机并发下能在 ~10–15 小时内完成则坚决跑全量 20,148！）。

5. **明确下一步最小执行路径**：
   - 给出从独立格网验证 → Stage A-2（`00109` 完整推理门控）→ Stage B（全量 20,148 双机并行）的最短无返工路径与脚本交付清单。

## 完成回调
完成后直接通知主控：
`herdr agent prompt w3:p1 "Stage A-1.6 与 B0-1 联合审核与定案完成。报告 D:\zzzzz\Chong\第二周\docs\final\gpt_p012_a16_b0_审核与定案报告.md。核心裁决：..."`
