# Phase 5E 任务指令（GPU #1 收官链）：Stage B-3200 真实云补跑 `DualSup-Matched (E05)` & `Random-Erase (G)`，完成后立即终止 GPU #1

## 1. 目标与背景
用户已拍板方案 A：
1. 等 **GPU #1（`i-0e69e75f0d1f7c4a1`，`184.198.220.99`，L4 Spot）** 跑完当前 **Phase 5C（`E05 s14/s15` + 流式 `test_20148` 评测）** 并将全部产物校验回传本地（产出 `PHASE5C_RECEIPT.md`）后；
2. 立即在 GPU #1 上执行 **Stage B-3200 冻结选片重放（~1.5–2.5 h）**：在完全相同的 3,200 全球分层概率样本 / 12,771 选定真实云槽位上，补齐 **`DualSup-Matched (E05)`（3 种子：`s13` 抢救原版 + `s14/s15` 5C 新训）** 与 **`Random-Erase (G13–15)`（3 种子）**，彻底堵死 Table 5 审稿漏洞（与 `CAC` 25+5 轮完全公平对齐！）；
3. 全部 50 批校验回传本地且汇总完成、确认 0 错后，**立刻 `aws ec2 terminate-instances` 终止 GPU #1（`i-0e69e75f0d1f7c4a1`）停止计费！**

> **红线提醒**：
> - **严禁干扰 GPU #2 / #3 / #4（`oregon-1`、`oregon-2`、`va-g5-29-120`）正在运行的 Phase 5D（`E01 Dual-BN` 3 种子）！** 严禁终止或触碰除 `i-0e69e75f0d1f7c4a1` 外的任何 EC2 实例！
> - **严禁上传 AWS 凭证到远端实例**。
> - **严禁在 Phase 5C 未校验落盘本地前清理 GPU #1 数据或终止实例！**

## 2. 冻结选片快速重放协议（免 STAC / 免校准搜索 / 免候选 SCL 扫描）
直接复用本地已冻结且经 GPT 终审的 `D:\zzzzz\Chong\第二周\项目工作区\p1_v17_revision\experiments\p012_stageB_3200\`：
- **输入冻结清单**：从 `p012_stageB_3200/batches/batch_000..049.tar.gz` 内的 `slot_records.csv` 提取全部 12,771 个 `status=selected` 槽位的精确冻结记录：
  - `slot, patch_id, season, shard, stratum, design_weight, block_1deg, calibration_status, dx1, dy1, year, fallback, date, item_id, item_ids, scl_num, scl_den, q_scl, scl_bin, ocm_cloud_count`
  - 同时从 `p012_stageB_prep/stac/`（或用 `item_id` 直接向 Earth Search STAC 按 ID 批量查资产 href）精确拿到每个选定 `item_ids` 的 COG href，**完全跳过 STAC 区间搜索、跳过控制日配准搜索、跳过多候选 SCL 扫描！**
- **精确复用原有 Stage B-3200 读图、OCM 与推理代码**：
  - 严格复用 `p012_stageB_3200/code/` 中的双臂裁窗（S 臂：北 H4b / 南 H1_round；C 臂：冻结 `dx1, dy1`）、10 波段反射率转换、Z-score（`norm_stats.json` SHA `bbe9370b…`）、OCM 1.8.1 `raw256` `single_fallback` 掩膜生成（仅对这 1 个选定景运行一次！）以及 5 域掩膜定义（`all_S_valid`, `all_S_cloud`, `all_S_clear_in_cloudy`, `all_S_ocm_cloud`, `fixed_S_cloud` + `common` / `fixed_S_cloud` S/C 敏感性）。
  - 原始 ForTy 3,200 patch 的 S0 影像与标签：从 S3 `forty-test-20148-20261215/staging/shards/` 经本地临时预签名 URL 仅拉取这 3,200 点涉及的 `.tar` 分片（Phase 5C 完并安全回传本地后，可先清理 GPU #1 NVMe 上不再需要的 `train/` 176 GiB，腾出 200+ GiB 空间！）。
- **同程评估的 7 枚权重（严格 FP32 `allow_tf32=False`）**：
  1. **`A13`**（守门哨兵！仅用于逐批与原 `p012_stageB_3200/batches/batch_XXX.tar.gz` 里的 `confusions.npz` 核对 **逐格精确 0 差**，证明读图/裁窗/SCL/OCM 与原 Stage B-3200 100.000% 等价！）
  2. **`E05_s13`**（抢救原版 SHA `5b46a54c…`）、**`E05_s14`**（5C 新训）、**`E05_s15`**（5C 新训）→ `DualSup-Matched` (`n=3`)
  3. **`G13`**（SHA `8883df59…`）、**`G14`**（SHA `1a50c5ae…`）、**`G15`**（SHA `0ee4405a…`）→ `Random-Erase` (`n=3`)
- **硬性逐批对账门禁**：
  - Batch 000 跑完立即检查：`A13` 在所有域（`all_S_valid`, `all_S_cloud`, `all_S_clear_in_cloudy`, `all_S_ocm_cloud`, `fixed_S_cloud`）及 S/C 臂的 9×9 混淆矩阵与原 Stage B-3200 `batch_000/confusions.npz` **最大差必须 = 0（或极少数 OCM 1px 边界差异 < 10 像元并如实记录）**，确认 `scl_num / scl_den / valid_intersection` 精确相等后自动放行全 50 批！
  - 每完成 1 批立即增量回传本地 `D:\zzzzz\Chong\第二周\项目工作区\p1_v17_revision\experiments\phase5e_stageB3200_e05_g\batches\` 防 Spot 回收！

## 3. 统计汇总（与 Stage B-3200 完全一致的估计量）
将新产出的 `DualSup-Matched (E05)`（3 种子）与 `Random-Erase (G)`（3 种子）与原 `p012_stageB_3200`（`Clear-Only`, `DualSup`, `CAC`, `Oracle-Median`）按**完全一致的汇总口径**合并计算：
- `2020-only` 主表（Design-weighted + Unweighted，3 种子 Mean ± SD，五域 + 3 档 SCL）：重点补充：
  - `DualSup-Matched − Clear-Only`
  - **`CAC − DualSup-Matched`**（同时给出 Design-weighted 分层 FPC Taylor 95% CI 与 Unweighted 配对 1° 空间块自助法 95% CI！）
  - `DualSup-Matched − DualSup`（检验 +5 轮微调在真实云上的净效应！）
  - `Random-Erase − Clear-Only`
- Paired `S/C` 几何敏感性（补齐 `G_E05`、`G_G`、`D_CAC-E05`、`D_E05-A`、`D_E05-DualSup` 的同时 95% 区间，核验均落入 `±1.0 / ±0.5 pp`）。
- 遵循 GPT 终审红线：不计算 `pixel_2x2_derived`，稀疏补年分档 Macro3 标 `---`，明确正支持地点数 vs 登记数。

## 4. 校验与 GPU #1 自动终止停计费（强制清单）
在本地完成以下 **全部 5 项核验** 后，立即终止 GPU #1 Spot 实例：
1. **Phase 5C** 全部权重（`E05 s14/s15` `epoch_5.pt`）、`test_20148` 评测、`PHASE5C_RECEIPT.md`、`SHA256SUMS.txt` 已 100% 本地落盘校验 PASS；
2. **Phase 5E** 50/50 批 `batches/`、`summary/`（含合并 6 方法完整主表与配对 CI CSV/JSON）、`STAGEB3200_E05_G_RECEIPT.md`、`SHA256SUMS.txt` 已 100% 本地落盘校验 PASS；
3. `A13` 守门对账 PASS（写入回执）；
4. 仅对 **`i-0e69e75f0d1f7c4a1`**（`us-east-1`）执行 `aws ec2 terminate-instances --region us-east-1 --instance-ids i-0e69e75f0d1f7c4a1` 并 `describe-instances` 确认进入 `shutting-down` / `terminated`；
5. 确认三台 On-Demand A10G（`oregon-1` / `oregon-2` / `va-g5-29-120`）继续安全运行中。

## 5. 执行节奏
- 现在即可在本地**提前写好并本地冒烟测试** Stage B-3200 重放脚本（从 `p012_stageB_3200/batches/` 提取 12,771 选定槽位清单与 STAC href 映射表，**不影响 GPU #1 当前 Phase 5C 训练**）；
- 监控 Phase 5C 完成后，第一时间产出 `PHASE5C_RECEIPT.md` 并先向 `w3:p1` 简报一次 Phase 5C 成果；随后自动无缝在 GPU #1 跑完 Phase 5E，校验落盘并终止 GPU #1，最后发完整收官通知给 `w3:p1`！
