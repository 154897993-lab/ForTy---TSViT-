# Paper 1 实验方法方案与全阶段实验数据归档（`paper1_experiments_archive`）

本目录集中归档 AI Earth-X 森林第一篇论文（ForTy 跨季节光学森林分割与云雾鲁棒学习）自 2026-11 至 2027-01-02 的全套**实验方法方案、执行计划、评测回执、实验指标数据与扩展脚本**（含阮业诚第四批合并交付 `07_ruan_merged/`、P1 v17 论文重构 + P0-12 真实云归档 `08_p1_v17_gaohui_revision/`，以及 P1 v18 终稿 + Phase 5B/5C/5D/5E 收尾归档 `09_p1_v18_phase5d_gaohui_revision/`）。

> **说明（不重复归档项）**：
> - 已可直接在仓库根目录原地更新的文件——[`train_v72.py`](../train_v72.py)、[`v72_data.py`](../v72_data.py)、[`README.md`](../README.md) 与 [`.gitignore`](../.gitignore)——已直接在主仓更新，未在本目录重复存放。
> - 冻结物理云退化引擎 [`cloud_haze_v2.py`](../cloud_haze_v2.py) 保持零修改（SHA-256：`19b34161d244cd5c29e669d09a9b7f1e434d1cd7355f6edcad882312cccb81da`）。
> - 早期 500 样本 pilot 证据保留在仓库原有路径 [`results/pilot500_20261116/`](../results/pilot500_20261116/)。
> - 为控制仓库体积并 100% 保留原始空间块 Bootstrap 复算能力，所有 ≥ 1 MB 的明细 CSV（164 份，含 `block_confusions.csv`、`scg_block_summary.csv`、`perm4_tiles.csv` 等，原始 721.5 MB）已无损 gzip 压缩为 `.csv.gz`（压缩后 162.6 MB，单文件均 ≤ 1.6 MB）；`09_p1_v18_phase5d_gaohui_revision/` 中 ≥1 MB 的明细 CSV/JSON 亦已无损 gzip（清单与校验见该目录 `ARCHIVE_NOTES.md`）。
> - 本归档严格排除模型权重（`*.pt`/`*.pth`）、原始影像缓存（`*.npz`/`*.tfrecord`）、超大原始全量 manifest（如 42 MB `train_manifest.csv`）、公开参考文献 PDF 与重复打包文件；`01`–`05` 早期归档结果严格限定验证集（`split=validation`，`official_test_accessed=false`），`08`/`09` 含正式 `test_20148` 评测，口径以各自 `ARCHIVE_NOTES.md` 为准。

---

## 目录索引

| 目录 | 文件数 | 体积 | 内容概述 |
|---|---:|---:|---|
| [`01_plans_and_methods/`](01_plans_and_methods/) | 71 | 2.46 MB | **全部实验方案与方法文档**：`final_v72_v73/`（v7.2 修订版总方案、队友执行手册 PDF、p1 最新方案、160k 双 GPU 分工）、`gaohui_docs/`（Step 2C/v7.3 执行计划、模型方法初稿、近邻文献对照）、`step3_160k_and_ext_v31_plans/`（`00–08` 全套 160k 与外部对比 v3.0/v3.1 方案与执行指令书、`PROGRESS.md`）、`early_nov_plans/`（11 月各版方案与项目清单）、`xie_reviews/`（审查回复清单与任务书）。 |
| [`02_early_experiments_nov/`](02_early_experiments_nov/) | 744 | 34.30 MB | **11 月前期开发实验与探索**：`d2_and_step2_dev/`（D2 方向筛选/深挖/边界修正实验与 step2a/2b 台账）、`ruan_batch3_30pct_retry/`（30% 云覆盖敏感性诊断复算）、`main_b_retry_20261119/`（主 B 开发重试结果）、`cac_extension_20261120/`（CAC 早期方法扩展与审阅包）、`early_verification_nov13_15/`（早期全链路/结构检查回执）。 |
| [`03_v72_step1_step2ab/`](03_v72_step1_step2ab/) | 288 | 25.02 MB | **v7.2 Step 1 / 2A / 2B 全套验收**：`step1_cloud_gate_and_gpu200/`（六项云门禁、图 A/B 300 dpi 验收图件、GPU 200 步联调）、`step2a_first_5groups_seed13/`（Phase 1 CPU 验收、首轮五组完整回执、跨操作员互核、阮侧复核）、`step2b_3seed_acceptance/`（Step 2B 三种子验收与 160k 放行判定交付、Fig. 3 图件、阮侧最终复算与配对 Bootstrap 证明）。 |
| [`04_v73_step2c/`](04_v73_step2c/) | 325 | 40.21 MB | **v7.3 Step 2C（2c0–2c3）全量数据与扩展脚本**：`step2c_v73_2c0/`（20k 基准复现）、`step2c_v73_2c1/`（Clean-BN / 权重配方探索）、`step2c_v73_2c2/`（Stage-2 锚定微调 `CAC*` 20k 验收）、`step2c_v73_2c3/`（20k 完整验收与 SCG）、`step2c_extra_scripts/`（仓库未含的 Step 2C 辅助执行脚本与环境锁定文件）、`ruan_step2c_handoff/`。 |
| [`05_step3_160k_gaohui/`](05_step3_160k_gaohui/) | 199 | 19.59 MB | **Step 3（160k）主实验完整数据**：`eval/`（`A13–15`、`G14–15`、`CAC*13–15`、`Adapter13`、`AR_160k` 全量 `val_19661` 评测）、`scg/`（4,989 块 SCG 评测）、`train/`（各模型 `run_summary.json` / `ft_summary.json`）、`handoff/`（全套交接单与 v8.1 门禁汇报）、`fastcheck/`（40k/80k 快检与 100-batch 分布单测）、`pipeline/`、`smoke/`、`scripts/`（含 `train_anchored_160k.py` 与 v8.1 单测脚本）、`ruan_forty_and_pastis_handoff/`（阮侧 ForTy 全量汇总、ForTy 扫参清单与 PASTIS 5 折接力）及 `norm_stats.json`。 |
| [`06_external_comparison_v31/`](06_external_comparison_v31/) | 626 | 112.10 MB | **外部对比实验 v3.1 全量成果**：`ext_v31_all/`（`E01–E14` 训练/评测数据、`Q01a–Q01e` 前置门禁与效率/分箱/Bootstrap 汇总、`EXTRA_20261219` 补测、`reports/`、`scripts/`、[`00_外部对比实验v3_1_全量验收总报告.md`](06_external_comparison_v31/ext_v31_all/00_外部对比实验v3_1_全量验收总报告.md)、[`01_对比实验汇报展示页.html`](06_external_comparison_v31/ext_v31_all/01_对比实验汇报展示页.html)、[`P1_09_第6节_实验配置核对单_高辉补证回执.md`](06_external_comparison_v31/ext_v31_all/P1_09_第6节_实验配置核对单_高辉补证回执.md)）与 `ext_v31_ocm_r/`（`E10`/`E11` OmniCloudMask 真实云检测中位数恢复全量评测、Q01d 审计、端到端时延基准与脚本）。 |
| [`07_ruan_merged/`](07_ruan_merged/) | 3,128 | 265.78 MB | **阮业诚第四批交付 `P1_Ruan_Merged/` 全量归档**：含字节级原样保留的 [`07_ruan_transfer/`](07_ruan_merged/07_ruan_transfer/)（506 文件，可直接运行 `scripts/check_data.py` 校验）、`01_索引/`、`02_迁移与探索/`（35,585 个小文件无损打包为 `indexed.tar.gz.part00/part01`）、`03_历史实验/`、`04_论文数据与补证/`、`05_历史图件/` 与 [`ARCHIVE_NOTES.md`](07_ruan_merged/ARCHIVE_NOTES.md)（排除 5 份超大原始/封存清单，58 份 ≥1 MB 文本/表格/日志/JSON 已 `.gz` 无损压缩）。 |
| [`08_p1_v17_gaohui_revision/`](08_p1_v17_gaohui_revision/) | 328 | 65.02 MB | **P1 v17 论文重构与 P0-12 同场景真实云 ForTy 实验全量轻量归档**：`paper_v17/` 终稿（`main.tex`、`sections/`、`figures/`、`references.bib`、`main.pdf`；无行号、表格最优值加粗）、`plans_and_briefs/` 23 份、`audits/` 6 份、`phase1_offline_recalc/`、`phase2_figures_scripts/`、`p012_stageB_3200/`（50 批 `tar.gz` + `.sha256`、全部 7 份 summary 表、tools/code）与 `p012_pilot_and_prep_summary/`（A1/A15/A16/A2/B0 回执与核心凭证、`test_20148_metadata.csv.gz`、iv100 核心文件、tools/src 代码）；重型原始 pilot 包/权重、STAC 缓存与 npz 保留本地，位置与 SHA-256 清单见 [`ARCHIVE_NOTES.md`](08_p1_v17_gaohui_revision/ARCHIVE_NOTES.md)。 |
| [`09_p1_v18_phase5d_gaohui_revision/`](09_p1_v18_phase5d_gaohui_revision/) | 80 | 15.36 MiB (16.11 MB) | **P1 v18 最终论文与 Phase 5B/5C/5D/5E 回执、数据汇总及验收归档**：`paper_v18_final/` 终稿源稿、18 个矢量图与 48 页 `main.pdf`（含 GPT 终审第一节全部修正，摘要 249 词）、`phase5_v18_scripts/`（`scan_v18.py`、`scan_v18_result.json` `PASS=true`、绘图/提取脚本与 `v18_all_numbers.json.gz`）、`phase5b_test20148_full/`、`phase5c_e05_retrain/`、`phase5d_e01_dualbn/`（`PHASE5D_RECEIPT.md`、`SHA256SUMS.txt`、三种子汇总与 PASTIS 单日诊断）、`phase5e_stageB3200_e05_g/`（回执、SHA 与 9 份汇总，大 CSV/JSON 已 gzip）、`phase5_us_rerun.csv`、`plans_and_briefs/`（8 份，含 `agy_rewrite_status.md` 第 6 节逐项修正对照）与 `audits/gpt_v18_final_audit_report.md`；权重、原始影像、批 tar.gz 与凭证排除，详见 [`ARCHIVE_NOTES.md`](09_p1_v18_phase5d_gaohui_revision/ARCHIVE_NOTES.md)。 |

---

## 读取 `.csv.gz` 明细文件示例

```python
import pandas as pd

df = pd.read_csv(
    "paper1_experiments_archive/05_step3_160k_gaohui/eval/A13/block_confusions.csv.gz",
    compression="gzip",
)
```
