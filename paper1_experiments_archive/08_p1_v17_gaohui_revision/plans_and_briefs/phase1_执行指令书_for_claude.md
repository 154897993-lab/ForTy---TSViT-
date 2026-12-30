# Phase 1 离线复算与数据核验执行指令书（交付 Claude 执行）

- **执行者**：Claude（`w3:p7`）
- **方案制定与审核**：Antigravity（总框架与验收统筹）+ GPT `codex`（实验细则与数值复审）
- **核心技术细则来源**：`D:\zzzzz\Chong\第二周\docs\final\gpt_实验详细方案_2026-12-29.md`（§0–§4 与 §6，**必须逐字遵循**）
- **运行环境**：`D:\Anaconda\envs\chong-paper1\python.exe`（Python 3.12.16，已装 `numpy 2.5.4`、`matplotlib 3.11.2`；**未装 `pandas`**，请直接用 Python 标准库 `csv`/`gzip`/`json`/`hashlib`/`datetime`/`math` + `numpy`，不要额外 pip install）。
- **输出根目录**：`D:\zzzzz\Chong\第二周\docs\final\phase1_offline_recalc\`
  - 脚本目录：`scripts/`
  - 产出数据：`tables/`（全精度 CSV，所有数值保留全精度，分数用 `%`，差值与 SD 用 `pp`）
  - 图表数据与重绘图件：`figures/`（如更新纯 160K 绘图数据与 PDF/PNG）
  - 自检报告与哈希清单：`PHASE1_RECEIPT.md` 与 `SHA256SUMS.json`
- **铁律约束**：
  1. **严禁修改** `ForTy---TSViT-`、`阮`、`docs/paper` 下任何原始归档或论文原稿（Phase 1 仅做只读复算，论文改写留待 Phase 2）；
  2. 严禁混入任何 20K 子集或 TSViT 数据进入正式 160K 测试/对比表；
  3. 严禁把 `val_19661` 与 `test_20148` 拼表，两者必须物理分表；
  4. 严禁推算缺失值：凡本地缺资产的项（如 `DualSup-Matched` 在 test/法美迁移、美国 1° 块联合计数表、ForTy 官方 100 km 块定义），明确标为 `NA / MISSING_UPSTREAM` 并写入缺口说明；
  5. 若编写临时测试脚本验证逻辑，验证通过后请删除临时测试文件，只保留正式可复现脚本与产物。

---

## 任务清单（必须按顺序全部完成并逐项自检）

### Task 1.1（P0-1）：160K 正式测试层与验证层物理分表 + 纯 160K 图数据
严格按 `gpt_实验详细方案_2026-12-29.md` §1 执行：
1. **正式 `test_20148` 主表**（`tables/p01_test20148_160k_by_seed.csv` 与 `tables/p01_test20148_160k_summary.csv`）：
   - 入口：`ForTy---TSViT-/paper1_experiments_archive/07_ruan_merged/04_论文数据与补证/P1_JAG_LaTeX_v16/data/table02_by_seed.csv` 与 `table02_receipt_index.csv`；
   - 通过 `阮/第四批交付/P1_Ruan_Merged/01_索引/文件来源.csv` 定位 27 份 JSON 回执并逐一核验完整 SHA-256；
   - 仅保留 5 个 160K 全量模型，在表中同时保留 `internal_id`（`A`/`A+R`/`G`/`DualSup`/`CAC`）与规范学术名 `display_name`（`Clear-Only`/`Oracle-Median`/`Random-Erase`/`DualSup`/`CAC`）；
   - 按 `gpt_实验详细方案` §1.1 核对 `S0/S1/S2/S3/F_cloud/SCG` 均值与样本 SD（ddof=1），确认与 `table02_aggregate.csv` 全精度吻合（误差 `< 1e-10`），且 20K 行数为 `0`。
2. **验证层 `val_19661` 160K 控制组表**（`tables/p01_val19661_160k_controls.csv`）：
   - 严格按 `gpt_实验详细方案` §1.2 从 `val_summary.csv`（筛 `budget=160k`）、`B/scg`（补 A/CAC 的 SCG）、`val_bins.csv`（`M > 0.9`）汇总 11 个 160K 控制组（含 `DualSup-Matched`、单种子 `Cloud Dual-BN` [SD 留空]、`OCM-R+A/CAC`、`BN-only/TENT+A`），严禁混入任何 `20k` 或 `TSViT` 行。
3. **纯 160K 图件数据表**（`tables/p01_fig4_curves_160k.csv`、`tables/p01_fig4_grid_160k.csv`、`tables/p01_fig4_bins_160k.csv`、`tables/p01_fig5_latency_160k.csv`）：
   - 严格按 §1.2 规则导出：Fig 4a/b（`ForTy_curves.csv`）、Fig 4c（`ForTy_grid.csv` 全部 84 行，限定 `cloud_seed=20261201` 对 3 种子求均）、Fig 4d（`bins_160k.csv` 7 法×4 档）、Fig 5 效率数据（`latency_160k.csv` 仅 5 行 160K 模型，**完全剔除原 Fig 5a 的 20K TSViT**）。

### Task 1.2（P0-3）：ForTy 8 类→3 类森林逐类 P/R/F1 与 5 类非林误报来源拆解
严格按 `gpt_实验详细方案_2026-12-29.md` §2 执行：
1. 读取 27 份 `test_20148` JSON 回执中的 **150 个 S0–S3 + 36 个 SCG = 186 个原始 9×9 混淆矩阵**，逐个断言第 0 行与第 0 列全为 0，切片 `[1:9, 1:9]`，并核验八类真值行和与 `test_20148_manifest.csv` 逐类总和（`281,982,992`）完全一致，三类 macro-F1 与回执差 `< 1e-10`。
2. 同步复算 `val_19661` 160K 主模型（`A`/`A+R`/`G`/`DualSup`/`DualSup+FT`/`CAC` 等可核回执）的 8×8 混淆矩阵（物理分表，不与 test 合并）。
3. 输出三张规范长表 + 一张论文摘要宽表：
   - `tables/p03_test20148_confusion_long.csv`（保留全部 64 格含 0 计数）；
   - `tables/p03_test20148_class_scores.csv`（逐场景/云种子及汇总的 3 类森林 P/R/F1、macro3、support、SD，先求 F1 再跨种子平均）；
   - `tables/p03_test20148_fp_sources.csv`（按真值类别 j=1..8 → 预测森林类 c=1..3 拆解 `count`、`share_all_fp`、`share_nonforest_fp`、`source_rate`，并核验 7 项错误源之和严格等于 `FP_c`，另附 5 负类总体误报率与 3 类漏报去向）；
   - `tables/p03_val19661_class_scores.csv`（验证集逐类对照表）。
4. 对照 `gpt_实验详细方案` §2 的对账值（如 test `F_cloud` 下 CAC 天然林 `78.979`、人工林 `56.535`、树作物 `74.396`）验证零偏差。

### Task 1.3（P0-8）：法国 520→424→420 筛选漏斗、420 vs 100 特征对比与 16 组合主图数据
严格按 `gpt_实验详细方案_2026-12-29.md` §3 执行：
1. 关联 `T/screening/france/roi_audit.csv`（筛 `group=test_seen`）、`F/FR_centers.csv`、`U/02_迁移与探索/indexed` 下 520 份 `night/plans/` JSON（通过 `文件来源.csv` 定位）以及 `F/FR_grouped_counts.csv.gz`（核验 520/520 索引映射）。
2. 输出四张表：
   - `tables/p08_france_exclusion_520.csv`（520 行唯一，`roi, domain, base_seasons, k_pairs, missing_seasons, missing_ref_flags, common_pixels, keep, reason_primary, reason_detail`，核验 `420 keep + 100 excluded`，互斥主因 `13 + 83 + 4 = 100`，列出 4 个 `pairs4=1` 但共同交集为空的 ROI）；
   - `tables/p08_france_420_vs_100_summary.csv`（ROI 等权森林占比均值/中位数、像元池化森林占比、部门年数、观测数、multi 季对数、日期间隔均值/Q1/中位/Q3/先 ROI 平均再组均、分季节缺失率与 >15 天比例）；
   - `tables/p08_france_department_breakdown.csv`（16 个部门年各自的 420 保留数、100 排除数、保留率与两组占比差）；
   - `tables/p08_france_16combo_levels.csv`（0–4 季替换 5 档与 16 组合全精度 F1、位置评测次数、420 ROI 同步重抽 5,000 次配对 95% CI，核对 `F/T3_FR_levels.csv` 与 `F/T3_FR_combinations.csv`）。

### Task 1.4（P0-9）：Table 5 完整统计量、法国配对 95% CI 与敏感性、ForTy 空间划分审计
严格按 `gpt_实验详细方案_2026-12-29.md` §4 执行：
1. **Table 5 全部 39 行 `n=3` SD 复算与对账**（`tables/p09_table05_complete_stats.csv`）：
   - 核验法国 4 视图（`Clear`、`Cloudy scene`、`Clear in cloudy`、`Cloud pixels`）与美国 1045 / 560（含探索性 SCL 3 法）全部 39 行均值与 `ddof=1` 样本 SD（与 `table05_full_precision.csv` 残差 `< 1e-12`）。
2. **法国四视图完整配对 95% CI 与空间敏感性**（`tables/p09_france_intervals_and_sensitivity.csv`）：
   - 严格按 `recheck_fr.py` 口径：每视图只抽有效支持 ROI（常规 520，`Clear in cloudy` 为 **518**），`default_rng(13)`、`B=5000` 多项分布重抽，空分母记 NA 并统计 `n_valid`；
   - 输出三方法绝对 95% CI、`DualSup − Clear-Only`、`CAC − Clear-Only` 以及 **`CAC − DualSup`** 的点差与配对 95% CI；
   - 输出**地点等权敏感性**（每 ROI 计数除本 ROI `pixels` 后求和算 F1，附同重抽矩阵的配对 95% CI）以及 **16 部门整组留一（LOO-domain）范围**。
3. **美国统计现状记录**：整理美国现有 1045/560 的 SD、`vs Clear-Only` 95% CI 与 `CAC − DualSup` 点差，明确标注美国 `CAC − DualSup` 95% CI 因缺少 1° 空间块联合计数表暂记 `MISSING_UPSTREAM`。
4. **ForTy 空间划分审计**（`tables/p09_forty_spatial_audit.csv`）：
   - 核验 `train_manifest.csv`（160,191）、`validation_manifest.csv`（19,661）、`test_20148_manifest.csv`（20,148）的 `sample_id` 与 `(lat, lon)` 零重叠，验证本地 `block_id == floor(lat):floor(lon)`，导出 `train–test` 共享的唯一 1° 格 `54:115` 的全部 5 条冲突样本明细（4 train + 1 test），并明确记录“官方 100 km 分块未在本地独立验证”。

---

## 交付与自检要求
1. 所有脚本放在 `docs/final/phase1_offline_recalc/scripts/`，支持用 `D:\Anaconda\envs\chong-paper1\python.exe` 一键顺序复现；
2. 生成 `docs/final/phase1_offline_recalc/PHASE1_RECEIPT.md`：汇总每个任务的输出文件路径、行数、核心对账数值、与 `gpt_实验详细方案_2026-12-29.md` 对账值的最大残差、所有断言检查状态（PASS/FAIL）以及全部 `MISSING_UPSTREAM` 缺口列表；
3. 生成 `docs/final/phase1_offline_recalc/SHA256SUMS.json` 记录全部产出 CSV 的校验和；
4. 完成后在终端只输出简短汇总（文件路径与 PASS/FAIL 结果），不要刷屏打印整张大表。
