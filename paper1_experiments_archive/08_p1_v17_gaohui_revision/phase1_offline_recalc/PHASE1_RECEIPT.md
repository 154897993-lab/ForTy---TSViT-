# Phase 1 离线复算与数据核验自检回执（PHASE1_RECEIPT）

- 生成时间：2026-12-29T16:25:13+08:00
- 运行环境：`D:\Anaconda\envs\chong-paper1\python.exe`；Python 3.12.16；numpy 2.5.4；仅标准库 + numpy（无 pandas / matplotlib / pip install）
- 工作区根目录：`D:\zzzzz\Chong\第二周`
- 输出根目录：`D:\zzzzz\Chong\第二周\docs\final\phase1_offline_recalc`
- 依据文档：`docs/final/phase1_执行指令书_for_claude.md`；`docs/final/gpt_实验详细方案_2026-12-29.md` §0–§4、§6
- 断言检查：**192/192 PASS**，FAIL=0

## 一、铁律与边界自检

- 只读复算：所有输入均按只读方式读取并核验来源索引 SHA-256（27 份 test 回执、763 份 France plan JSON、15 份 test block_confusions）；未修改 `ForTy---TSViT-`、`阮`、`docs/paper` 下任何原始归档或论文原稿。
- 160K 纯净性：正式 test 表、验证控制表、Fig 4/5 数据表均仅含 160K 行；20K 行数为 0；`TSViT` / `20K` 方法为 0 行。
- 物理分表：`test_20148` 表（`split=test_20148`、`samples=20148`）与 `val_19661` 表（`split=val_19661`、`samples=19661`）分文件存放，未拼表；test 与 val 的混淆矩阵各自独立复算。
- 禁止推算：缺失资产一律标 `NA` 或 `MISSING_UPSTREAM`（见第五节缺口清单），未填任何估计值。
- 临时测试脚本：未创建；`scripts/` 仅保留正式可复现脚本；可一键复现（`scripts/run_all.py`）。

## 二、产出文件清单

### 2.1 数据表（全精度 CSV，位于 `tables/`）

| 相对路径 | 数据行 | 字节 | SHA-256（前 16 位） |
|---|---:|---:|---|
| `tables/p01_fig4_bins_160k.csv` | 28 | 6485 | `82ee2e31814d17bb` |
| `tables/p01_fig4_curves_160k.csv` | 55 | 8649 | `0f762e05db3646d6` |
| `tables/p01_fig4_grid_160k.csv` | 28 | 5355 | `e9e65bccdbbdda69` |
| `tables/p01_fig5_latency_160k.csv` | 5 | 758 | `ad1f017d0f3c3376` |
| `tables/p01_test20148_160k_by_seed.csv` | 15 | 9648 | `501a7190c115ee37` |
| `tables/p01_test20148_160k_summary.csv` | 5 | 1757 | `4305ab4400b942e0` |
| `tables/p01_val19661_160k_controls.csv` | 11 | 4394 | `567225d70889848d` |
| `tables/p03_test20148_class_scores.csv` | 918 | 207342 | `3729a750fad84b64` |
| `tables/p03_test20148_confusion_long.csv` | 11904 | 825161 | `1c9f6f5a48bdcaf2` |
| `tables/p03_test20148_fp_sources.csv` | 270 | 62268 | `225fc95df6327564` |
| `tables/p03_val19661_class_scores.csv` | 1938 | 441533 | `b263df9c633a9999` |
| `tables/p08_france_16combo_levels.csv` | 63 | 12806 | `4c9d12a7ed0c6f07` |
| `tables/p08_france_420_vs_100_summary.csv` | 119 | 7429 | `2c60d9b8fafe8781` |
| `tables/p08_france_department_breakdown.csv` | 16 | 2316 | `ebb494c69427e058` |
| `tables/p08_france_exclusion_520.csv` | 520 | 71358 | `65dcdeda47c5fd74` |
| `tables/p08_france_multi_pairs.csv` | 1973 | 202042 | `8061ff6cd629c9c6` |
| `tables/p09_forty_spatial_audit.csv` | 5 | 2007 | `b56c1ab61abfdbd4` |
| `tables/p09_france_intervals_and_sensitivity.csv` | 72 | 18119 | `65e2ee9ee447a0b1` |
| `tables/p09_france_loo_domain_detail.csv` | 384 | 25233 | `703196ee51a05860` |
| `tables/p09_table05_complete_stats.csv` | 39 | 16240 | `5fd817757fb63309` |
| `tables/p09_us_statistics_status.csv` | 33 | 9761 | `6ccda627c40d6937` |

完整校验和见 `SHA256SUMS.json`。

### 2.2 脚本（`scripts/`）

| 脚本 | 作用 |
|---|---|
| `scripts/build_receipt.py` | 生成 PHASE1_RECEIPT.md 与 SHA256SUMS.json |
| `scripts/common.py` | 路径、CSV 全精度写出、校验和、断言收集公共函数 |
| `scripts/p01_test_val_controls_fig.py` | Task 1.1：27 回执核验、160K 正式 test 主表/汇总、val 11 控制组、Fig4/5 纯 160K 数据表 |
| `scripts/p03_confusion_metrics.py` | Task 1.2：186 test 矩阵 + 394 val 矩阵复算、逐类 P/R/F1、FP 来源、val 逐类表 |
| `scripts/p08_france_screening.py` | Task 1.3：法国 520 筛选漏斗、420 vs 100 特征、部门年分解、16 组合/5 档与重抽 CI |
| `scripts/p09_table05_intervals_spatial.py` | Task 1.4：Table 5 39 行统计、法国配对区间与地点等权/LOO 敏感性、美国现状、ForTy 空间审计 |
| `scripts/run_all.py` | 按顺序一键复现全部脚本与回执 |

### 2.3 自检明细与图件目录

- `checks/p01_checks.json`、`checks/p03_checks.json`、`checks/p08_checks.json`、`checks/p09_checks.json`：机器可读断言与对账明细。
- `figures/README_FIGURES.md`：说明纯 160K 图件数据对应关系；按“仅标准库 + numpy”限制未调用 matplotlib 重绘 PDF/PNG，图件数据已全精度落在 `tables/p01_fig4_*.csv`、`tables/p01_fig5_latency_160k.csv`。

## 三、各任务核心对账结果

### 3.1 Task 1.1（P0-1）

- `p01_test20148_160k_by_seed.csv`：15 行 = 5 模型（A/A+R/G/DualSup/CAC）×3 训练种子；全部数值由 27 份 JSON 回执原始混淆矩阵重新计算；27/27 回执完整 SHA-256、bytes、samples=20148、test_manifest/norm 哈希、权重哈希均核验通过。
- 全精度对账：按 seed 复算 vs `table02_by_seed.csv` 最大绝对残差 **1.421e-14 pp**（< 1e-10）；5 方法均值/SD(ddof=1) vs `table02_aggregate.csv` 最大绝对残差 **1.421e-14 pp**。
- 20K 行数：0；`TSViT`/`20k` 行数：0；`internal_id` 与 `display_name`（Clear-Only/Oracle-Median/Random-Erase/DualSup/CAC）均保留。
- `p01_val19661_160k_controls.csv`：11 行 160K 控制组（A、A+R、G、DualSup[非 FT]、DualSup+FT、CAC、Cloud Dual-BN[单种子 SD 留空]、OCM-R+A、OCM-R+CAC、BN-only+A、TENT+A），仅 `val_19661`；无 20K/TSViT。
- 验证控制组与 gpt §1.2 表 3 位小数对账残差 0.000467（舍入容差 0.0006）；A/CAC 的 SCG 由 `B/scg` 三次汇总补入；DualSup 非 FT 由 V0 汇总与回执重算；与 `historical_validation.csv` 160k 行对账通过。
- Fig 4a/b：`p01_fig4_curves_160k.csv` 55 行（5 家族×4 coverage + 5 家族×7 alpha），与 `T/forty/coverage/*/curves_by_training_seed.csv` 及 `all_points_by_cloud_seed.csv` 原始回查最大差 **0.0**；Fig 4c：`p01_fig4_grid_160k.csv` 由 `ForTy_grid.csv` 全部 84 行（anchor/curve/heatmap）对 3 个 CACstar 的 S3 求均值得到 28 个 4×7 格。
- Fig 4d：`p01_fig4_bins_160k.csv` 28 行（7 法×4 档），由 `bins_by_seed.csv` 76 行重算 均值/SD 最大差 1.421e-14 pp；n_pixels 四档完全一致（930,515,088 / 322,683,241 / 335,799,325 / 906,364,639）；EXTRA combined A/G 与 val_bins 对账差 0。
- Fig 5：`p01_fig5_latency_160k.csv` 仅 5 行 160K 模型（A、CAC、Oracle-R+A、OCM-R+A、OCM-R+CAC），原 20K TSViT 整组剔除；F_cloud 与 val_summary 160k 一致。

### 3.2 Task 1.2（P0-3）

- test 矩阵：150（S0–S3）+ 36（SCG）= **186** 个 9×9 原始矩阵；逐个断言第 0 行/第 0 列全零后切片 [1:9,1:9]；八类真值行和逐类等于 test manifest 合计（63,747,189 / 25,648,117 / 36,632,326 / 86,669,362 / 20,861,127 / 19,283,487 / 1,442,177 / 27,699,207；总 281,982,992）；三类 macro-F1 与回执最大残差 **1.42e-14 pp**。
- test `block_confusions.csv` 15 份×16,900 行按 (scene,cloud_seed,block_id) 去重求和，150/150 个场景矩阵与 JSON 逐格一致（SHA-256 15/15）。
- 论文对账核心（test F_cloud，CAC）：天然林 P/R/F1 = 77.862914 / 80.138098 / 78.978564；人工林 = 65.818049 / 49.605458 / 56.534908；树作物 = 78.958111 / 70.343107 / 74.395976（对应 78.979、56.535、74.396 零偏差）。
- `p03_test20148_confusion_long.csv` 11,904 行（186×64，含 0 计数）；`p03_test20148_class_scores.csv` 918 行（eval 558 + train_seed 270 + model_summary 90），先逐矩阵求 F1 再平均，再跨种子求均值与 ddof=1 SD。
- `p03_test20148_fp_sources.csv` 270 行：每个模型每个森林类 7 项 FP 来源之和与 FP_c 相等（405 个 F_cloud 原始矩阵逐格整数严格相等；均值矩阵浮点残差 ≤9.3e-9）；7 项漏报去向之和等于 FN_c；5 负类总体误报率与逐类率均附。
- 非林误报均值核对（ID 4–8，27 次评测均值）：CAC = 3,528,802, 1,012,679, 147,402, 3,005, 275,224；DualSup = 4,181,407, 1,145,988, 160,199, 3,976, 324,315（与 gpt 约值最大偏差 0.444）。
- val 矩阵：394 个（11 控制组×种子×场景/SCG），19,661 samples、277,262,477 valid pixels 全部核对；27 份 metrics.csv 2,568 行逐类 f1/pa(R)/ua(P)/support 最大残差 2.22e-16；`p03_val19661_class_scores.csv` 1,938 行，模型汇总与 p01 控制表最大残差 2.84e-14。
- 注：G13 验证采用 `EXTRA_20261219/eval/G13`（与 val_summary 精确一致）；legacy `V0 G13-restart` 回执存在极小数值差（S0 69.092969→69.092903 pp；SCG 43.064502→43.066945 pp），权重哈希相同（8883df…）。

### 3.3 Task 1.3（P0-8）

- `p08_france_exclusion_520.csv`：520 行唯一 ROI；420 keep + 100 excluded；互斥主因 13（BASE_INCOMPLETE_NO_REFERENCE）+ 83（NO_QUALIFYING_PAIR）+ 4（EMPTY_COMMON_SUPPORT）= 100；base 不全 13 个中 11 个三季、2 个两季。
- 4 个 pairs4=1 但共同交集为空的 ROI：D026-2020_UA-S1-6、D061-2020_AU-S1-19、D071-2020_UA-S1-3、D084-2021_AA-S1-47（多组合计表无共同像元）。
- 漏斗与缺季：multi 季对数分布 4:424 / 3:86 / 2:9 / 1:1；DJF/MAM/JJA/SON 缺配对 30/23/20/34 共 107；其中无参考 3/3/7/2 共 15；计划 763 路径 SHA-256 全部核验且 test_seen 恰 520。
- `p08_france_420_vs_100_summary.csv` 119 行：420 keep 森林比例均值/中位 29.249/15.948%，池化 29.826%，16 部门年、16,087 obs、1,680 季对，间隔均值/Q1/中位/Q3 = 4.538、2/3/5 天，先 ROI 再组均 4.538；100 excluded 为 20.988/15.032%，20.809%，14 部门年、3,557 obs、293 季对，7.297、3/5/10 天，7.525；两组范围均 2–30 天；与 gpt §3.2 最大舍入残差 5.0e-4。
- `p08_france_department_breakdown.csv`：16 个部门年保留/排除数逐一与 gpt §3.2 列表完全相等（合计 420/100），并给出保留率、两组占比差（及部门内森林占比差）。
- `p08_france_16combo_levels.csv` 63 行（5 档 15 行 + 16 组合 48 行）；F1 与 `T3_FR_combinations.csv`/`T3_FR_levels.csv` 残差 **0.0**，420 ROI 同步重抽 5,000 次（default_rng(13)）95% CI 与 T3 残差 **0.0**，n_valid=5000；hits 33 行支撑/掩膜/一次+重复=任一、任一+无=全部均通过；k=4 ≥2 次命中位置 2,044,237。
- 补充 `p08_france_multi_pairs.csv` 1,973 行（signed_gap、season、两日期、分母完整保留）。

### 3.4 Task 1.4（P0-9）

- `p09_table05_complete_stats.csv` 39 行：F1 均值、ddof=1 SD、Delta_vs_A 全部由原始计数复算；最大绝对残差 均值 **0.0**、SD **0.0**、Delta **0.0** pp（< 1e-12）。法国四视图像素数 63,584,114 / 73,392,035 / 13,384,257 / 42,824,779 精确；美国 1045/560 支持与 TP+FN 跨方法种子一致。
- `p09_france_intervals_and_sensitivity.csv` 72 行（4 视图 × 18 行）；三方法绝对 CI、DualSup−Clear-Only、CAC−Clear-Only、CAC−DualSup 点差与配对 95% CI 均给出。主分析仅抽有支持 ROI（Clear/Cloudy scene/Cloud pixels=520，Clear in cloudy=**518**）；每视图重置 `default_rng(13)`，B=5000，n_valid=5000。
- 对账：与 `table05`/`T1_scores` 全精度点值与 DualSup/CAC 相对 A 的 CI 最大残差 **0.0**；与 gpt §4.2 表舍入残差 0.000477；地点等权点值与 gpt 散文值舍入残差 0.000439。
- 地点等权敏感性（每 ROI 计数除本 ROI pixels 后求和）配对 95% CI 与同重抽矩阵给出；16 部门整组留一（LOO-domain）范围见主表 `loo_domain_range` 行与明细 `p09_france_loo_domain_detail.csv`（384 行）。
- `p09_us_statistics_status.csv` 33 行：整理 US1045/US560 各视图 SD、vs Clear-Only 95% CI 与 CAC−DualSup 点差；6 个 CAC−DualSup 95% CI 行均标 **MISSING_UPSTREAM**（缺 1° 空间块联合计数表）。
- `p09_forty_spatial_audit.csv` 5 行：manifest 160,191 / 19,661 / 20,148，度格 13,727 / 1,663 / 1,690；本地 block_id == floor(lat):floor(lon) 全部成立；sample_id 与精确 (lat,lon) 两两零重叠；度格重叠 train–val=0、val–test=0、train–test=1（54:115），导出全部 5 条冲突样本（4 train：176028/135996/132987/64247；1 test：55137，lat=54.0，lon≈115.442932）；每行记录“官方 100 km 分块未在本地独立验证（MISSING_UPSTREAM）”。

## 四、断言检查逐项状态

### Task 1.1（P0-1）160K 正式测试层与验证层物理分表 + 纯 160K 图数据 — 52/52 PASS

| 检查 ID | 状态 | 说明 | 实测/阈值 |
|---|---|---|---|
| `T11.byseed_rows` | PASS | table02_by_seed has 15 rows | {"actual": 15, "expected": 15} |
| `T11.receipt_index_rows` | PASS | table02_receipt_index has 27 rows | {"actual": 27, "expected": 27} |
| `T11.receipts_sha256_full` | PASS | 27 receipt JSON full SHA-256 match source index | {"actual": 27, "expected": 27} |
| `T11.receipts_bytes` | PASS | 27 receipt bytes match summary_bytes | {"actual": 27, "expected": 27} |
| `T11.receipts_fields` | PASS | 27 receipts samples/split/manifest/norm/weights match | {"actual": 27, "expected": 27} |
| `T11.byseed_table_residual` | PASS | S0/S1/S2/S3/F_cloud/SCG recomputed from 27 JSON receipts vs table02_by_seed (<1e-10 pp) | {"residual": 1.4210854715202004e-14, "extra": {"rows": 15, "scg_receipts_verified": 12}} (thr=1e-10) |
| `T11.two_69_970_full_precision_distinct` | PASS | DualSup vs CAC F_cloud stored at full precision are distinct (both round to 69.970) | {"actual": true, "expected": true} |
| `T11.summary_vs_aggregate` | PASS | 5 method mean/SD(ddof=1) vs table02_aggregate.csv (<1e-10 pp) | {"residual": 1.4210854715202004e-14, "extra": null} (thr=1e-10) |
| `T11.no_20k_rows_test` | PASS | formal test tables contain 0 rows with budget != 160k | {"actual": 0, "expected": 0} |
| `T11.no_tsvit_test` | PASS | formal test tables contain no TSViT/20k tokens | {"actual": false, "expected": false} |
| `T11.only_5_models_test` | PASS | formal test table contains exactly 5 160K full models | {"actual": ["A", "A+R", "CAC", "DualSup", "G"], "expected": ["A", "A+R", "CAC", "DualSup", "G"]} |
| `T11.val_summary_160k_rows` | PASS | val_summary budget=160k gives 10 rows | {"actual": 10, "expected": 10} |
| `T11.val_summary_no_20k_or_tsvit_in_160k` | PASS | no TSViT or 20k row in selected val_summary 160k rows | {"actual": false, "expected": false} |
| `T11.val_bins_Mgt09_160k_rows` | PASS | val_bins M>0.9 forest_macro_f1 budget=160k gives 9 rows | {"actual": 9, "expected": 9} |
| `T11.val_bins_no_20k` | PASS | selected val_bins rows all budget=160k | {"actual": false, "expected": false} |
| `T11.val_bins_no_tsvit` | PASS | selected val_bins rows contain no TSViT | {"actual": false, "expected": false} |
| `T11.dualsup_v0_summary_vs_receipts` | PASS | V0 ForTy全量验证汇总.csv DualSup13-15 matches V0 receipts | {"residual": 0.0, "extra": null} (thr=1e-09) |
| `T11.dualsup_nft_Fcloud_doc` | PASS | DualSup non-FT per-seed F_cloud rounds to 69.5631/69.2415/69.8908 (4 dp) | {"residual": 0.0, "extra": {"values": [69.56313499292709, 69.2415414861775, 69.89082636730886]}} (thr=1e-09) |
| `T11.g_scg_val_summary_vs_receipts` | PASS | val_summary G SCG mean/SD equals EXTRA G13 + B/scg G14/G15 | {"residual": 4.440892098500626e-15, "extra": null} (thr=1e-09) |
| `T11.val_controls_doc_rounding` | PASS | 11 validation controls match gpt §1.2 table values (3-decimal rounding tolerance) | {"residual": 0.0004672006495951564, "extra": {"max_abs_resid": 0.0004672006495951564}} (thr=0.0006) |
| `T11.val_controls_historical_validation` | PASS | A/CAC 160k validation controls match H/historical_validation.csv (3-decimal) | {"residual": 0.0004662986777645983, "extra": {"max_abs_resid": 0.0004662986777645983}} (thr=0.0006) |
| `T11.val_controls_rows` | PASS | 11 validation control rows | {"actual": 11, "expected": 11} |
| `T11.val_controls_budget_160k` | PASS | all validation control rows budget=160k | {"actual": true, "expected": true} |
| `T11.val_controls_no_tsvit_20k` | PASS | validation controls contain no TSViT/20k rows | {"actual": false, "expected": false} |
| `T11.val_controls_split` | PASS | validation controls all split=val_19661 (physical separation from test) | {"actual": ["val_19661"], "expected": ["val_19661"]} |
| `T11.val_controls_n1_sd_blank` | PASS | Cloud Dual-BN single seed SD left blank | {"actual": [null, null, null, null], "expected": [null, null, null, null]} |
| `T11.forty_curves_rows` | PASS | F/ForTy_curves.csv has 50 rows | {"actual": 50, "expected": 50} |
| `T11.fig4_curves_rows` | PASS | Fig4a/b pure-160K rows: 5x4 + 5x7 = 55 | {"actual": 55, "expected": 55} |
| `T11.fig4_curves_raw_crosscheck` | PASS | ForTy_curves curves match raw T/forty/coverage curves_by_training_seed & all_points_by_cloud_seed | {"residual": 0.0, "extra": {"max_abs_diff": 0.0}} (thr=1e-09) |
| `T11.fig4_curves_no_20k_tsvit` | PASS | Fig4 curves table has no TSViT/20k rows (source path excluded) | {"actual": false, "expected": false} |
| `T11.forty_grid_rows` | PASS | F/ForTy_grid.csv has 84 rows (all parts) | {"actual": 84, "expected": 84} |
| `T11.forty_grid_cloud_seed` | PASS | ForTy_grid all rows cloud_seed=20261201 | {"actual": ["20261201"], "expected": ["20261201"]} |
| `T11.forty_grid_models` | PASS | ForTy_grid has 3 CACstar models | {"actual": ["CACstar13", "CACstar14", "CACstar15"], "expected": ["CACstar13", "CACstar14", "CACstar15"]} |
| `T11.forty_grid_equals_raw_CAC_heatmap` | PASS | F/ForTy_grid.csv byte-content equals raw CAC heatmap_seed20261201.csv | {"actual": true, "expected": true} |
| `T11.forty_grid_unique_cells` | PASS | ForTy_grid covers all 4x7=28 cells | {"actual": 28, "expected": 28} |
| `T11.forty_grid_3_models_per_cell` | PASS | each grid cell has all 3 CACstar models | {"actual": true, "expected": true} |
| `T11.fig4_grid_rows` | PASS | Fig4c pure-160K grid has 28 cells | {"actual": 28, "expected": 28} |
| `T11.bins_160k_rows` | PASS | F/bins_160k.csv has 7 methods x 4 bins = 28 rows | {"actual": 28, "expected": 28} |
| `T11.bins_by_seed_rows` | PASS | F/bins_by_seed.csv has 76 rows | {"actual": 76, "expected": 76} |
| `T11.bins_160k_budget` | PASS | bins_160k all budget=160k | {"actual": ["160k"], "expected": ["160k"]} |
| `T11.bins_160k_metric` | PASS | bins_160k all metric=forest_macro_f1 | {"actual": ["forest_macro_f1"], "expected": ["forest_macro_f1"]} |
| `T11.bins_by_seed_budget` | PASS | bins_by_seed all budget=160k | {"actual": ["160k"], "expected": ["160k"]} |
| `T11.bins_160k_methods` | PASS | bins_160k has 7 methods | {"actual": 7, "expected": 7} |
| `T11.fig4_bins_rows` | PASS | Fig4d pure-160K bins table has 28 rows | {"actual": 28, "expected": 28} |
| `T11.fig4_bins_recalc` | PASS | bins_160k mean/SD reproduced from bins_by_seed 76 rows (<1e-10 pp) | {"residual": 1.4210854715202004e-14, "extra": null} (thr=1e-10) |
| `T11.fig4_bins_n_pixels_consistent` | PASS | bins_by_seed n_pixels consistent per bin and equals expected | {"actual": true, "expected": true} |
| `T11.extra_combined_vs_val_bins` | PASS | EXTRA combined_q01e_plus_ABG_binned_summary matches val_bins (including A/G 160k bins) | {"residual": 0.0, "extra": {"matched_rows": 36}} (thr=1e-12) |
| `T11.fig4_bins_no_20k_tsvit` | PASS | Fig4d bins table contains no TSViT/20k rows (source path excluded) | {"actual": false, "expected": false} |
| `T11.latency_rows` | PASS | H/latency_160k.csv has exactly 5 160K rows | {"actual": 5, "expected": 5} |
| `T11.fig5_latency_Fcloud_vs_val_summary` | PASS | latency_160k F_cloud_pct equals val_summary 160k values (validation diagnostic) | {"residual": 0.0, "extra": null} (thr=1e-09) |
| `T11.fig5_latency_no_tsvit_20k` | PASS | Fig5 latency table contains no TSViT/20k rows | {"actual": false, "expected": false} |
| `T11.fig5_latency_only_5_160k_models` | PASS | Fig5 latency table contains only the five 160K models | {"actual": ["A", "CAC", "Oracle-R+A", "OCM-R+A", "OCM-R+CAC"], "expected": ["A", "CAC", "Oracle-R+A", "OCM-R+A", "OCM-R+CAC"]} |

### Task 1.2（P0-3）ForTy 8 类→3 类森林逐类 P/R/F1 与 5 类非林误报来源拆解 — 40/40 PASS

| 检查 ID | 状态 | 说明 | 实测/阈值 |
|---|---|---|---|
| `T12.test_manifest_rows` | PASS | test_20148 manifest rows | {"actual": 20148, "expected": 20148} |
| `T12.test_manifest_totals` | PASS | test manifest per-class totals match gpt §2 | {"actual": [63747189, 25648117, 36632326, 86669362, 20861127, 19283487, 1442177, 27699207], "expected": [63747189, 25648117, 36632326, 86669362, 20861127, 19283487, 1442177, 276... |
| `T12.test_manifest_valid_total` | PASS | test valid pixels total 281,982,992 | {"actual": 281982992, "expected": 281982992} |
| `T12.val_manifest_rows` | PASS | val_19661 manifest rows | {"actual": 19661, "expected": 19661} |
| `T12.val_manifest_totals` | PASS | val manifest per-class totals | {"actual": [60003687, 24573477, 34848747, 88713238, 19424758, 19258167, 1521061, 28919342], "expected": [60003687, 24573477, 34848747, 88713238, 19424758, 19258167, 1521061, 289... |
| `T12.val_manifest_valid_total` | PASS | val valid pixels total 277,262,477 | {"actual": 277262477, "expected": 277262477} |
| `T12.test_matrix_count_total` | PASS | 186 test matrices (150 S0-S3 + 36 SCG) | {"actual": 186, "expected": 186} |
| `T12.test_matrix_count_S0S3` | PASS | 150 S0-S3 matrices | {"actual": 150, "expected": 150} |
| `T12.test_matrix_count_SCG` | PASS | 36 SCG matrices | {"actual": 36, "expected": 36} |
| `T12.test_matrix_row0_col0_zero` | PASS | all 186 matrices have row 0 and col 0 zero | {"actual": 186, "expected": 186} |
| `T12.test_macro3_vs_receipt` | PASS | 3-class macro-F1 recomputed from 8x8 slice vs receipt forest_macro_f1 (<1e-10 pp) | {"residual": 1.4210854715202004e-14, "extra": null} (thr=1e-10) |
| `T12.test_confusion_long_rows` | PASS | confusion_long has 186x64=11904 rows (zeros retained) | {"actual": 11904, "expected": 11904} |
| `T12.test_confusion_long_matrices` | PASS | confusion_long covers 186 matrices | {"actual": 186, "expected": 186} |
| `T12.test_confusion_has_zero_cells` | PASS | confusion_long retains zero-count cells | {"actual": true, "expected": true} |
| `T12.test_class_scores_rows` | PASS | class_scores rows written: 558 eval + 270 train_seed + 90 model_summary = 918 | {"actual": 918, "expected": 918} |
| `T12.test_class_scores_Fcloud_doc` | PASS | test F_cloud 3-class P/R/F1 match gpt §2 table (15 cells x 3 metrics, 3-decimal) | {"residual": 0.0004825908687280389, "extra": {"max_abs_resid": 0.0004825908687280389}} (thr=0.0006) |
| `T12.cac_Fcloud_natural_F1_78.979` | PASS | test CAC natural forest F1 matches 78.979 | {"residual": 0.0004364105841716537, "extra": null} (thr=0.0006) |
| `T12.cac_Fcloud_planted_F1_56.535` | PASS | test CAC planted forest F1 matches 56.535 | {"residual": 9.156545569766195e-05, "extra": null} (thr=0.0006) |
| `T12.cac_Fcloud_treecrops_F1_74.396` | PASS | test CAC tree crops F1 matches 74.396 | {"residual": 2.4246131431482354e-05, "extra": null} (thr=0.0006) |
| `T12.fp_sources_rows` | PASS | fp_sources 5 models x 54 rows | {"actual": 270, "expected": 270} |
| `T12.fp_matrix_exact_checks` | PASS | per-matrix exact integer check: 7 FP sources sum to FP_c and 7 omission dests sum to FN_c (5 models x27 F_cloud matrices x3 classes = 405) | {"actual": 405, "expected": 405} |
| `T12.fp_sources_7sum_vs_FPc` | PASS | aggregate 7 FP sources sum equals FP_c (all models/classes; float mean rounding ~1e-8 pp-scale counts) | {"residual": 9.313225746154785e-09, "extra": null} (thr=1e-06) |
| `T12.fp_omissions_7sum_vs_FNc` | PASS | aggregate 7 omission destinations sum equals FN_c (all models/classes; float mean rounding) | {"residual": 7.450580596923828e-09, "extra": null} (thr=1e-06) |
| `T12.fp_total_check_status` | PASS | all fp_total_check/fn_total_check rows PASS | {"actual": true, "expected": true} |
| `T12.nonforest_mean_counts_doc` | PASS | CAC/DualSup five non-forest -> forest mean pixel counts match gpt §2 approx values (tol 0.5) | {"residual": 0.4444444444961846, "extra": {"CAC": [3528801.925925926, 1012679.0, 147402.11111111112, 3005.037037037037, 275223.7037037037], "DualSup": [4181407.4444444445, 11459... (thr=0.5) |
| `T12.block_confusions_files` | PASS | 15 test block_confusions files located in source index | {"actual": 15, "expected": 15} |
| `T12.block_confusions_sha` | PASS | 15 block_confusions SHA-256 match source index | {"actual": 15, "expected": 15} |
| `T12.block_confusions_rows` | PASS | 15 block_confusions files x 16,900 rows | {"actual": 253500, "expected": 253500} |
| `T12.block_confusions_sum_match` | PASS | deduplicated block confusion sums match all 150 JSON matrices | {"actual": 150, "expected": 150} |
| `T12.block_confusions_max_cell_diff` | PASS | block confusion sum max cell diff vs JSON = 0 | {"actual": 0, "expected": 0} |
| `T12.val_matrix_count` | PASS | 394 validation confusion matrices processed | {"actual": 394, "expected": 394} |
| `T12.val_valid_pixels` | PASS | all validation receipts valid_pixels=277,262,477 | {"actual": [277262477], "expected": [277262477]} |
| `T12.val_macro3_vs_receipt` | PASS | validation 3-class macro-F1 vs receipt forest_macro_f1 (<1e-10 pp) | {"residual": 1.4210854715202004e-14, "extra": null} (thr=1e-10) |
| `T12.val_scg_mean_receipt` | PASS | validation SCG mean of 3 cloud seeds matches scg receipt fields | {"residual": 2.842170943040401e-14, "extra": null} (thr=1e-09) |
| `T12.val_metrics_files` | PASS | metrics.csv files verified: 27, rows checked: 2568 | {"actual": true, "expected": true} |
| `T12.val_metrics_csv_match` | PASS | validation metrics.csv class f1/pa(R)/ua(P)/support/macro/valid_pixels match matrices | {"residual": 2.220446049250313e-16, "extra": {"files": 27, "rows": 2568}} (thr=1e-09) |
| `T12.g13_extra_vs_legacy_note` | PASS | G13 validation uses EXTRA_20261219/eval/G13 (matches val_summary); legacy V0 G13-restart differs slightly (~1e-4 pp S0, ~2.5e-3 pp SCG), same checkpoint | {"legacy_S0_pct": 69.09296908501092, "extra_S0_pct": 69.09290328398929, "legacy_SCG_pct": 43.064501846359086, "extra_SCG_pct": 43.066944557833615, "same_checkpoint": true} |
| `T12.val_class_scores_split` | PASS | val class scores physically separated (split=val_19661 only) | {"actual": ["val_19661"], "expected": ["val_19661"]} |
| `T12.val_class_scores_rows` | PASS | val class scores rows written | {"actual": 1938, "expected": 1938} |
| `T12.val_class_scores_vs_p01_controls` | PASS | val class-score model summaries match p01_val19661_160k_controls (mean & SD) | {"residual": 2.842170943040401e-14, "extra": null} (thr=1e-09) |

### Task 1.3（P0-8）法国 520→424→420 筛选漏斗、420 vs 100 特征对比与 16 组合主图数据 — 58/58 PASS

| 检查 ID | 状态 | 说明 | 实测/阈值 |
|---|---|---|---|
| `T13.roi_audit_rows_total` | PASS | roi_audit.csv has 14,832 rows | {"actual": 14832, "expected": 14832} |
| `T13.roi_audit_test_seen_rows` | PASS | test_seen rows = 14,040 | {"actual": 14040, "expected": 14040} |
| `T13.roi_audit_test_other_unique` | PASS | test_other excluded (30 unique ROIs) | {"actual": 30, "expected": 30} |
| `T13.roi_audit_constancy` | PASS | fields constant across duplicate rows per ROI | {"actual": 0, "expected": 0} |
| `T13.roi_audit_unique_rois` | PASS | 520 unique test_seen ROIs | {"actual": 520, "expected": 520} |
| `T13.roi_audit_observations_total` | PASS | total observations across 520 test_seen ROIs = 19,644 | {"actual": 19644, "expected": 19644} |
| `T13.fr_centers_rows` | PASS | FR_centers.csv 520 rows | {"actual": 520, "expected": 520} |
| `T13.fr_centers_order_equals_sorted` | PASS | FR_centers order equals plan ROI string sort | {"actual": true, "expected": true} |
| `T13.fr_centers_same_set` | PASS | FR_centers ROI set matches roi_audit | {"actual": true, "expected": true} |
| `T13.fr_centers_pairs4_counts` | PASS | FR_centers pairs4: 96 zeros, 424 ones | {"actual": {"pairs4=0": 96, "pairs4=1": 424}, "expected": {"pairs4=0": 96, "pairs4=1": 424}} |
| `T13.plan_source_rows` | PASS | 1,526 source-index rows match night/plans/ | {"actual": 1526, "expected": 1526} |
| `T13.plan_unique_paths` | PASS | 763 unique package paths for night/plans JSONs | {"actual": 763, "expected": 763} |
| `T13.plan_sha_ok` | PASS | all 763 plan JSON SHA-256 match source index | {"actual": 763, "expected": 763} |
| `T13.plan_groups` | PASS | plan group counts | {"actual": {"test_seen": 520, "extra_train": 172, "extra_valid": 41, "test_other": 30}, "expected": {"test_seen": 520, "extra_train": 172, "extra_valid": 41, "test_other": 30}} |
| `T13.plans_test_seen` | PASS | 520 test_seen plan JSONs | {"actual": 520, "expected": 520} |
| `T13.plans_same_set_as_audit` | PASS | plan ROI set equals roi_audit test_seen set | {"actual": true, "expected": true} |
| `T13.plans_domain_match` | PASS | plan domain matches roi_audit domain | {"actual": 0, "expected": 0} |
| `T13.plans_status_ok` | PASS | all 520 plans status=ok | {"actual": {"ok": 520}, "expected": {"ok": 520}} |
| `T13.plans_base_seasons_match` | PASS | plan base count matches roi_audit base_seasons | {"actual": 0, "expected": 0} |
| `T13.pairs4_equals_four_pairs` | PASS | pairs4 == (all 4 seasons have multi pair) for 520 ROIs | {"actual": 0, "expected": 0} |
| `T13.grouped_counts_rows` | PASS | FR_grouped_counts has 200,826 data rows | {"actual": 200826, "expected": 200826} |
| `T13.roi_index_mapping` | PASS | 520/520 ROI index mapping verified (overall/cloudy/all A/13 vs roi_audit A13) | {"actual": 520, "expected": 520} |
| `T13.audit_a13_rows` | PASS | roi_audit A13 overall/cloudy/all has 520 ROI rows | {"actual": 520, "expected": 520} |
| `T13.common_support_rois` | PASS | 420 ROIs have common evaluation support > 0 | {"actual": 420, "expected": 420} |
| `T13.common_positions_total` | PASS | common evaluation positions total = 2,080,204 | {"actual": 2080204, "expected": 2080204} |
| `T13.common_pixels_same_all_16_combos` | PASS | per-ROI common pixels identical across all 16 combination codes | {"actual": 16, "expected": 16} |
| `T13.multi_level_positions` | PASS | multi k=0..4 supports 420 ROI and pixels 2080204*C(4,k) | {"actual": true, "expected": true} |
| `T13.exclusion_rows` | PASS | exclusion table 520 unique rows | {"actual": 520, "expected": 520} |
| `T13.exclusion_unique_rois` | PASS | 520 unique ROI in exclusion table | {"actual": 520, "expected": 520} |
| `T13.keep_excluded_counts` | PASS | 420 keep + 100 excluded | {"actual": {"keep": 420, "excluded": 100}, "expected": {"keep": 420, "excluded": 100}} |
| `T13.reason_primary_counts` | PASS | excluded primary reasons 13 + 83 + 4 = 100 | {"actual": {"NO_QUALIFYING_PAIR": 83, "BASE_INCOMPLETE_NO_REFERENCE": 13, "EMPTY_COMMON_SUPPORT": 4}, "expected": {"BASE_INCOMPLETE_NO_REFERENCE": 13, "NO_QUALIFYING_PAIR": 83, ... |
| `T13.empty_common_roi_list` | PASS | 4 pairs4=1 but empty common intersection ROIs match gpt §3.1 | {"actual": ["D026-2020_UA-S1-6", "D061-2020_AU-S1-19", "D071-2020_UA-S1-3", "D084-2021_AA-S1-47"], "expected": ["D026-2020_UA-S1-6", "D061-2020_AU-S1-19", "D071-2020_UA-S1-3", "... |
| `T13.excluded_base_seasons_dist` | PASS | 13 base-incomplete excluded ROIs: 11 with 3 seasons, 2 with 2 seasons | {"actual": {"3": 11, "2": 2}, "expected": {"3": 11, "2": 2}} |
| `T13.missing_pair_per_season` | PASS | missing pair counts per season 30/23/20/34 | {"actual": {"MAM": 23, "DJF": 30, "JJA": 20, "SON": 34}, "expected": {"DJF": 30, "MAM": 23, "JJA": 20, "SON": 34}} |
| `T13.missing_no_reference_per_season` | PASS | missing because no reference per season 3/3/7/2 | {"actual": {"DJF": 3, "JJA": 7, "MAM": 3, "SON": 2}, "expected": {"DJF": 3, "MAM": 3, "JJA": 7, "SON": 2}} |
| `T13.base_none_per_season` | PASS | base None per season 3/3/7/2 | {"actual": {"DJF": 3, "JJA": 7, "MAM": 3, "SON": 2}, "expected": {"DJF": 3, "MAM": 3, "JJA": 7, "SON": 2}} |
| `T13.multi_pairs_rows` | PASS | all non-null multi pairs = 1,973 (1680 keep + 293 excluded) | {"actual": 1973, "expected": 1973} |
| `T13.multi_pairs_by_group` | PASS | multi season pairs 1,680 keep / 293 excluded | {"actual": {"420_keep": 1680, "100_excluded": 293}, "expected": {"420_keep": 1680, "100_excluded": 293}} |
| `T13.summary_vs_doc_rounding` | PASS | 420 vs 100 summary values match gpt §3.2 table (3-decimal rounding tolerance) | {"residual": 0.0005000000000006111, "extra": {"max_abs_resid": 0.0005000000000006111}} (thr=0.0006) |
| `T13.summary_fixed_counts` | PASS | department-years/observations/multi pairs: 16,16087,1680 / 14,3557,293 | {"actual": [16.0, 16087.0, 1680.0, 14.0, 3557.0, 293.0], "expected": [16.0, 16087.0, 1680.0, 14.0, 3557.0, 293.0]} |
| `T13.summary_gap_range` | PASS | both groups gap range 2-30 days | {"actual": [2.0, 30.0, 2.0, 30.0], "expected": [2.0, 30.0, 2.0, 30.0]} |
| `T13.summary_season_missing_counts` | PASS | excluded missing pair per season DJF/MAM/JJA/SON = 30/23/20/34 | {"actual": [30.0, 23.0, 20.0, 34.0], "expected": [30.0, 23.0, 20.0, 34.0]} |
| `T13.summary_keep_season_missing_zero` | PASS | 420 keep group has 0 missing pairs in every season | {"actual": [0.0, 0.0, 0.0, 0.0], "expected": [0.0, 0.0, 0.0, 0.0]} |
| `T13.forest_mean_gap_8.26pp` | PASS | ROI-equal-weight forest mean difference ~8.26 pp (gpt §3.2) | {"residual": 0.0012752114503324918, "extra": null} (thr=0.01) |
| `T13.department_count` | PASS | 16 department-years | {"actual": 16, "expected": 16} |
| `T13.department_counts_exact` | PASS | 16 department-year keep/excluded counts match gpt §3.2 exact list | {"actual": {"D012-2019": [24, 10], "D015-2020": [29, 5], "D022-2021": [24, 0], "D026-2020": [44, 11], "D036-2020": [17, 4], "D061-2020": [18, 6], "D064-2021": [25, 7], "D068-202... |
| `T13.department_sums` | PASS | department breakdown sums to 420 keep / 100 excluded | {"actual": [420, 100], "expected": [420, 100]} |
| `T13.hits_rows_checked` | PASS | T3_FR_hits 33 rows: support, anchor masks, F1 verified | {"actual": 33, "expected": 33} |
| `T13.combo_sum_equals_multi_level` | PASS | sum of 16 multi_combo codes by bit_count equals multi k all matrix (all k) | {"actual": true, "expected": true} |
| `T13.hits_algebra` | PASS | once+repeat=any and any+none=all hold for all k | {"actual": true, "expected": true} |
| `T13.k4_ge2_hits_positions` | PASS | k=4 positions with >=2 hits = 2,044,237 (gpt §3.3) | {"actual": 2044237, "expected": 2044237} |
| `T13.combination_F1_vs_T3` | PASS | 16-combination F1 recomputed from FR_grouped_counts matches T3_FR_combinations | {"residual": 0.0, "extra": null} (thr=1e-09) |
| `T13.bootstrap_shape` | PASS | ROI bootstrap weights 5000 x 420 | {"actual": "(5000, 420)", "expected": "(5000, 420)"} |
| `T13.combo_table_rows` | PASS | 16-combo/levels table: 15 level rows + 48 combo rows = 63 | {"actual": 63, "expected": 63} |
| `T13.level_F1_vs_T3` | PASS | 5-level F1 matches T3_FR_levels | {"residual": 0.0, "extra": null} (thr=1e-09) |
| `T13.level_CI_vs_T3` | PASS | 5-level 420-ROI bootstrap 95% CI matches T3_FR_levels lo95/hi95 | {"residual": 0.0, "extra": null} (thr=1e-09) |
| `T13.combo_ci_nvalid_all` | PASS | all bootstrap CIs have n_valid=5000 (>=4750) | {"actual": true, "expected": true} |
| `T13.combo_status_all_pass` | PASS | all combo/level status PASS | {"actual": true, "expected": true} |

### Task 1.4（P0-9）Table 5 完整统计量、法国配对 95% CI 与敏感性、ForTy 空间划分审计 — 42/42 PASS

| 检查 ID | 状态 | 说明 | 实测/阈值 |
|---|---|---|---|
| `T14.fr_grouped_rows` | PASS | FR_grouped_counts 200,826 rows loaded | {"actual": 200826, "expected": 200826} |
| `T14.fr_counts_consistency` | PASS | France grouped counts: nonneg, tp+fp+fn<=pixels, pixels and tp+fn identical across methods/seeds per ROI | {"actual": true, "expected": true} |
| `T14.us_counts_rows` | PASS | us_counts.csv has 108 rows | {"actual": 108, "expected": 108} |
| `T14.us_support_consistency` | PASS | US same region: pixel support and TP+FN identical across methods and seeds | {"actual": true, "expected": true} |
| `T14.table05_rows` | PASS | table05_full_precision.csv has 39 rows | {"actual": 39, "expected": 39} |
| `T14.table05_unique_keys` | PASS | 39 unique Dataset/Protocol/Method/Region keys | {"actual": 39, "expected": 39} |
| `T14.us_table_rows_expected` | PASS | US Table 5 rows expected: 9 + 9 + 9 = 27 | {"actual": 27, "expected": 27} |
| `T14.table05_F1_mean_residual` | PASS | 39 rows F1 mean recomputed from counts vs table05_full_precision (<1e-12 pp) | {"residual": 0.0, "extra": null} (thr=1e-12) |
| `T14.table05_SD_residual` | PASS | 39 rows SD ddof=1 recomputed vs table05_full_precision (<1e-12 pp) | {"residual": 0.0, "extra": null} (thr=1e-12) |
| `T14.table05_delta_residual` | PASS | 39 rows Delta_vs_A recomputed vs table05_full_precision (<1e-12 pp) | {"residual": 0.0, "extra": null} (thr=1e-12) |
| `T14.fr_four_views_pixels` | PASS | France four view supports/pixels match gpt §4.1 | {"actual": {"Clear": {"n_sup": 520, "pixels": 63584114}, "Cloudy scene": {"n_sup": 520, "pixels": 73392035}, "Clear in cloudy": {"n_sup": 518, "pixels": 13384257}, "Cloud pixels... |
| `T14.fr_metrics_overall_crosscheck` | PASS | F/fr_metrics.csv experiment=overall rows match recomputed forest_F1 | {"residual": 0.0, "extra": {"rows": 54}} (thr=1e-09) |
| `T14.fr_intervals_vs_table05_T1` | PASS | France primary absolute points & DualSup/CAC vs A CIs match table05/T1 full precision (<1e-9) | {"residual": 0.0, "extra": null} (thr=1e-09) |
| `T14.fr_intervals_doc_rounding` | PASS | France primary intervals match gpt §4.2 table (3-decimal rounding tolerance) | {"residual": 0.00047738359558129745, "extra": null} (thr=0.0006) |
| `T14.fr_equal_weight_doc_rounding` | PASS | France site-equal-weight point values match gpt §4.2 prose (3-decimal) | {"residual": 0.0004391722201475545, "extra": null} (thr=0.0006) |
| `T14.fr_intervals_nvalid` | PASS | all 5000 bootstrap draws valid (NA-free; >=4750 required) | {"actual": true, "expected": true} |
| `T14.fr_intervals_rows` | PASS | France intervals table: 4 views x 18 rows = 72 | {"actual": 72, "expected": 72} |
| `T14.T1_scores_rows` | PASS | T1_scores 27 rows | {"actual": 27, "expected": 27} |
| `T14.T1_seeds_rows` | PASS | T1_seeds 81 rows | {"actual": 81, "expected": 81} |
| `T14.T1_scores_match` | PASS | T1_scores F1/SD/precision/recall/delta match recomputed counts | {"residual": 2.842170943040401e-14, "extra": null} (thr=1e-09) |
| `T14.T1_FR_diff_CI_match` | PASS | T1_scores FR520 diff CI matches our France bootstrap exactly | {"residual": 0.0, "extra": null} (thr=1e-09) |
| `T14.T1_US_CI_vs_table05` | PASS | T1_scores US primary diff CI equals table05 full precision | {"residual": 0.0, "extra": null} (thr=1e-12) |
| `T14.T1_seeds_match` | PASS | T1_seeds 81 per-seed rows match recomputed F1/precision/recall/delta | {"residual": 1.4210854715202004e-14, "extra": null} (thr=1e-09) |
| `T14.us_status_rows` | PASS | US status table: US1045 3x(6 methods+1 contrast)=21 + US560 3x(3 methods+1 contrast)=12 = 33 rows | {"actual": 33, "expected": 33} |
| `T14.us_cac_minus_dualsup_ci_missing` | PASS | all 6 US CAC-DualSup contrast rows mark CI MISSING_UPSTREAM | {"actual": 6, "expected": 6} |
| `T14.us_cloudy_CI_doc_rounding` | PASS | US cloudy-scene DualSup/CAC vs Clear-Only 95% CI matches gpt §4.2 quoted intervals | {"residual": 0.0004338745941074862, "extra": null} (thr=0.0006) |
| `T14.us_cloudy_cac_dualsup_point_doc` | PASS | US cloudy-scene CAC-DualSup point diff matches gpt approx +0.814 / +0.741 | {"residual": 0.00036270333900778606, "extra": null} (thr=0.0006) |
| `T14.us_inventory_cohorts` | PASS | US inventory: 1045 sites/130 groups/8373 pairs; 560/105/5172 | {"actual": [1045, 130, 8373, 1045, 130, 8373, 560, 105, 5172], "expected": [1045, 130, 8373, 1045, 130, 8373, 560, 105, 5172]} |
| `T14.us_fusion_by_seed_rows_matched` | PASS | all 108 us_counts rows cross-checked against us_ablation/fusion/by_seed.csv | {"actual": 108, "expected": 108} |
| `T14.us_fusion_by_seed_diff` | PASS | us_counts vs fusion/by_seed identical (tp/fp/fn/pixels/F1) | {"residual": 0.0, "extra": null} (thr=0.0) |
| `T14.spatial_counts` | PASS | manifest sizes 160,191 / 19,661 / 20,148 | {"actual": [160191, 19661, 20148], "expected": [160191, 19661, 20148]} |
| `T14.spatial_unique_ids` | PASS | sample_id unique within each manifest | {"actual": [160191, 19661, 20148], "expected": [160191, 19661, 20148]} |
| `T14.spatial_unique_blocks` | PASS | degree-grid block counts 13,727 / 1,663 / 1,690 | {"actual": [13727, 1663, 1690], "expected": [13727, 1663, 1690]} |
| `T14.spatial_floor_rule` | PASS | local block_id == floor(lat):floor(lon) for all 3 manifests | {"actual": [0, 0, 0], "expected": [0, 0, 0]} |
| `T14.spatial_id_overlap` | PASS | sample_id pairwise overlaps are zero | {"actual": [0, 0, 0], "expected": [0, 0, 0]} |
| `T14.spatial_coord_overlap` | PASS | exact (lat,lon) pairwise overlaps are zero | {"actual": [0, 0, 0], "expected": [0, 0, 0]} |
| `T14.spatial_cell_overlap` | PASS | degree-cell overlaps: train-val 0, val-test 0, train-test 1 block 54:115 | {"actual": [[], [], ["54:115"]], "expected": [[], [], ["54:115"]]} |
| `T14.spatial_manifest_sha` | PASS | manifest file SHA-256 match: train aa0adf.., validation 9e9f41.. (=val receipt val_manifest_sha256, not monitor_val 171198..), test d2424.. | {"actual": {"train": true, "validation": true, "test": true}, "expected": {"train": true, "validation": true, "test": true}} |
| `T14.spatial_conflict_rows` | PASS | 5 conflict samples exported (4 train + 1 test) | {"actual": 5, "expected": 5} |
| `T14.spatial_conflict_ids` | PASS | conflict sample IDs match gpt §4.3 (176028,135996,132987,64247 train; 55137 test) | {"actual": [["test", "55137"], ["train", "132987"], ["train", "135996"], ["train", "176028"], ["train", "64247"]], "expected": [["test", "55137"], ["train", "132987"], ["train",... |
| `T14.spatial_test_conflict_55237_meta` | PASS | test conflict 55137 lat=54.0 lon~115.442932 block 54:115 | {"actual": ["54.0", 115.442932, "54:115"], "expected": ["54.0", 115.442932, "54:115"]} |
| `T14.spatial_official_100km_status` | PASS | official 100 km blocking explicitly recorded as not independently verified locally | {"actual": true, "expected": true} |

## 五、MISSING_UPSTREAM / NA 缺口与边界清单

| # | 缺口项 | 标记 | 影响范围 | 说明 |
|---:|---|---|---|---|
| 1 | DualSup-Matched（FT）test / 法美迁移 / US 结果 | NA / MISSING_UPSTREAM | 任务 1.1 正式 test 表不含 FT 行；p01 汇总/论文表不推算 | 本地仅 E05 验证层回执（protocol=dualsup_matched_160k_v1，3 枚权重 SHA 前缀 5b46a54c3cd7/b33a7894c61d/0aa48f40d9f4，已核）；test_20148 回执、法美 T1、weight_sha_256 九模型均无 FT 结果；未用普通 DualSup/CAC 代填，不重训。 |
| 2 | A+R 的 SCG（test 与 val） | NA | p01_test20148_160k_by_seed.csv / summary SCG=NA；val controls A+R SCG=NA；p03 val class scores 显式 NA_MISSING_ARCHIVE 行 | table02_by_seed A+R SCG 为空；本地无 A+R SCG 回执（test 27 回执中 AR 仅 S0-S3）；未推算。 |
| 3 | 验证层 DualSup（非 FT）的 M>0.9 分档 / A+R 的 M>0.9 分档 | NA | p01_val19661_160k_controls.csv 对应 M_gt_0.9_* 为 NA | F/val_bins.csv 的 160K forest_macro_f1 M>0.9 仅 9 法（缺 A+R 与非 FT DualSup）；不可从其他分档或 test 补算。 |
| 4 | 美国 CAC−DualSup 的配对 95% CI | MISSING_UPSTREAM | p09_us_statistics_status.csv 6 个 contrast 行 CI_low/high = MISSING_UPSTREAM | 缺匹配正式美国队列的 1° 空间块联合计数表（cohort,slice,site_id,group,method,seed,tp,fp,fn,pixels）；只保留 us_counts/table05 的点差（US1045 cloudy +0.813900 pp，US560 cloudy +0.740637 pp），未用边缘区间相减。 |
| 5 | ForTy 官方 100 km 分块与官方逐样本块 ID/投影定义 | MISSING_UPSTREAM | p09_forty_spatial_audit.csv official_100km_block_status；回执仅报告本地 1° 度格审计 | 本地只能验证 block_id == floor(lat):floor(lon)（13727/1663/1690 格）并发现 train–test 共享度格 54:115 的 5 个样本；官方 100 km×100 km 设计与实际块重叠未在本地独立验证，未称其为官方块号。 |
| 6 | 法国筛选的像素级重演输入（six/{roi}.npz 等逐日期质量记录） | MISSING_UPSTREAM | 任务 1.3 exclusion reason_detail 仅到计划级（no_reference / no_pair / empty_common_support） | 原始 y,x,c,s,dates 齐备输入未找到，无法把 no_pair 再拆为无云日/超 30 天窗/雪/有效率不足；4 个空交集由 FR_grouped_counts 共同支持缺失确认，但非像元独立复演。 |
| 7 | 美国 Clear in cloudy 视图 | NA | p09_table05 / us status 无该视图行；未以其他量替代 | 美国协议无同定义 Clear in cloudy 列（gpt §4.1）；保持 NA，未把非 covered 当作晴空。 |
| 8 | Fig 5a 原 20K TSViT 区间与 DualSup 单片计时 | NA（整组剔除） | p01_fig5_latency_160k.csv 仅 5 行 160K 模型 | 原 Fig 5a 的 20K TSViT 区间整组退出，不用验证集冒充测试；无 DualSup 单片计时，未混入 batch32；latency 表 F_cloud 属 val_19661 诊断数值并标注 split_scope。 |
| 9 | 官方 ForTy val block_confusions 中 S0 分块文件 | NA（附带核查注记） | T/forty/val19661/CACstar13-15/block_confusions.csv.gz 仅覆盖 9 个云场景 | 与 B/eval eval_summary 的 9 个 S1–S3 云场景逐格一致；S0 不在此分块文件中（总矩阵 JSON 已另行核对），未推算。 |

## 六、审计注记

- **G13 验证回执两版本**：`V0/评测回执/G13-restart`（legacy）与 `C/ext_v31_all/EXTRA_20261219/eval/G13`（用于 val_summary 的 G 行）权重哈希相同 `8883df593dca...`，但数值极小差异（S0: 69.092969 vs 69.092903 pp；SCG: 43.064502 vs 43.066945 pp）。Task 1.1 验证控制表直接取 `val_summary`；Task 1.2 验证逐类表采用 EXTRA G13 以与 val_summary 精确一致，两版本差异已登记在 `checks/p03_checks.json`。
- **Manifest 哈希**：`M/validation_manifest.csv` 实测 SHA-256 = `9e9f41aa...`，等于验证回执的 `val_manifest_sha256`（select 版本）；test 回执 training_provenance 中的 `17119879...` 为 `monitor_val_manifest_sha256`，非本地 staging 校验文件。`train_manifest.csv`=`aa0adf99...`、test manifest=`d2424f23...` 与回执一致。
- **FT 缺口核验**：本地 `E05/seed13-15/ft_summary.json` 的 protocol 均为 `dualsup_matched_160k_v1`，epoch_5_sha256 前缀与 gpt §1.2 所列 5b46a54c3cd7 / b33a7894c61d / 0aa48f40d9f4 一致；仅验证层。
- **bins 检验**：`F/bins_by_seed.csv` 76 行对应 7 法×4 档（Cloud Dual-BN n=1 仅 4 行）；`EXTRA_20261219/combined_q01e_plus_ABG_binned_summary.csv` 的 160K forest_macro_f1 行与 `F/val_bins.csv` 逐行相等（A/G 分档仅作补充核查，未把模拟强度 M 当作真实云占比）。
- **US 补充核验**：`us_ablation/fusion/by_seed.csv` 与 `us_counts.csv` 108 行逐格一致；`fusion/cohorts.csv` 的 1045/130/8373 与 560/105/5172 与 `US_inventory.json` 核对一致；表中 US 各方法 CI 为归档 table05 原值（相对 Clear-Only/A），未声称本次重算美国组级区间。
- **法国 fr_metrics 交叉核验**：`F/fr_metrics.csv` experiment=overall 的有效 seed 行（排除 mean 行，54 行）与原始分组计数逐行一致（残差 0）；`T1_scores` 27 行与 `T1_seeds` 81 行全部复核通过。
- **全精度格式**：所有分数列以 `_pct` 存 `%` 值，差值/区间/SD 列以 `_pp` 存百分点；浮点按 Python repr 全精度输出；`NA` 表示不适用/缺失，`MISSING_UPSTREAM` 表示上游资产缺失。

## 七、复现方式

```powershell
D:\Anaconda\envs\chong-paper1\python.exe D:\zzzzz\Chong\第二周\docs\final\phase1_offline_recalc\scripts\run_all.py
```

顺序执行 `p01` → `p03` → `p08` → `p09` → `build_receipt`；任一项 FAIL 时进程非零退出。
