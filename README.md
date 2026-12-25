# ForTy 森林分割实验（Paper 1: Cloud-Robust Forest Segmentation）

本仓库维护 AI Earth-X 森林第一篇论文（ForTy 多季节光学森林分割与云雾鲁棒学习）的核心训练/评测代码、冻结云退化引擎、配置模板、技术说明，以及全阶段实验方案与实验数据归档。

> **合规红线说明**：本仓库与归档目录中所有公开实验结果均严格限定在验证集（ForTy `val_19661` / `PASTIS 5-fold val`），官方测试集（ForTy `test_20148`、PASTIS test）全程封存未触碰（`official_test_accessed=false`）。大体积模型权重（`*.pt`/`*.pth`）与原始影像数据（`*.npz`/`*.tfrecord`）不纳入 Git 版本库。

---

## 一、核心代码入口

### 1. v7.2 / v7.3 / Step 3（160k）主实验链路（当前主线）
- `cloud_haze_v2.py`：冻结的连续云雾物理退化引擎（SHA-256 锁定 `19b34161d244cd5c29e669d09a9b7f1e434d1cd7355f6edcad882312cccb81da`，全程零修改）。
- `train_v72.py`：主训练入口（支持 `A` / `G` / `DualSup` / `U-CAC` / `M-CAC` / `Mask-CE` / `CAC*` 阶段一等；在 `55aa0d5` 基础上增量支持 `--clean-bn`、`--cloud-ce-weight`、`--kl-weight`、`--rand-cloud-v81`，默认关闭以与 `55aa0d5` 完全向后兼容），内置严格 epoch 边界 `--resume` 与末三轮全量选模。
- `v72_data.py`：staging tar/npz 数据加载器、确定性逐样本加云与观测掩膜校验（增量支持可选 `rand_cloud_v81` 采样，默认关闭）。
- `v72_losses.py` / `v72_losses_ref.py` / `v72_losses_2c_tests.py`：DualSup / U-CAC / M-CAC / Mask-CE 损失实现、逐类有效权重直方图统计与 Step 2C 损失单元测试门禁。
- `eval_v72.py`：正式四场景评测（`S0` 晴空 + `S1`/`S2`/`S3` 3 云种子固定 `(0.40, 0.60)`，`F_cloud` 为 S1–S3 等权均值）及配对空间块 Bootstrap 95% CI。
- `eval_scg_v72.py`：独立第二云生成器（SatelliteCloudGenerator, SCG）4,989 空间块评测与导出。
- `eval_ar_v72.py`：理想真值掩膜跨季中值恢复基线 `A+R (Oracle-R)` 评测与隔离性自检。
- `eval_perm4_v72.py`：跨季互补云配对（Perm4 / Fig. 3）评测与绘图。
- `verify_cloud_v2_gate.py`、`render_v72_acceptance_figures.py`、`render_v72_overlap.py`、`check_step2a_parity.py`、`export_weight_hist.py`、`stage_v72_subset_s3.py`：云六项门禁、验收图件渲染、跨操作员一致性核对与数据同步脚本。

### 2. 基础模型与早期 pilot500 独立链路（保留）
- `forest_unet.py`、`forty_adapter.py`、`model.py`：ForTy 40 通道（4 季 × 10 波段）、8 类 `ForestUNet`（`1,969,544` 参数）及输入/标签转换。
- `train.py`、`evaluate.py`、`run_experiments.py`、`summarize_runs.py`、`pipeline.py`、`data.py`、`record_io.py`、`check_data.py`、`g_erase.py`、`make_g_fill_stats.py`、`fit_train32.py`、`benchmark_training.py`、`benchmark_epoch.py`、`ruan_cloud_provider.py`、`ruan_cloud_provider_v1_2.py`：早期 500 样本 pilot 与 S1 接口链路。

---

## 二、技术说明与实验归档导航

- **技术接口文档**：
  - [全链路使用说明](docs/pipeline.md)
  - [U-Net 模型与输入约定](docs/unet.md)
  - [P1 v7.2 Step 2A 训练与评测接口说明](docs/step2a_validation_interfaces.md)
- **早期 500 样本 Pilot 证据**：[`results/pilot500_20261116/`](results/pilot500_20261116/)
- **全阶段实验方法方案与实验数据总归档**：[**`paper1_experiments_archive/`**](paper1_experiments_archive/README.md)
  - `01_plans_and_methods/`：v7.2/v7.3 总方案与队友执行手册、Step 2C / Step 3 160k / 外部对比 v3.0 & v3.1 全部实验方案与执行指令书、11 月早期规划文档、组长审查清单。
  - `02_early_experiments_nov/`：11 月 D2 方向筛选/深挖/边界修正实验、主 B 30% 敏感性诊断与 CAC 早期扩展记录。
  - `03_v72_step1_step2ab/`：v7.2 Step 1 六项云门禁与 GPU 200 步联调、Step 2A 首轮五组验收与互核、Step 2B 三种子验收与 160k 放行判定（含 Fig. 3 与阮侧复算）。
  - `04_v73_step2c/`：Step 2C（2c0–2c3）全量评测、Stage-2 锚定微调验收、额外执行脚本与环境锁定记录。
  - `05_step3_160k_gaohui/`：Step 3 160k 主实验完整评测（`A`、`G`、`CAC*`、`Adapter13`、`A+R_160k`）、SCG、训练摘要、40k/80k 快检、全套交接单、专用训练/监控脚本，以及阮侧 ForTy 全量验证汇总与 PASTIS 接力资料。
  - `06_external_comparison_v31/`：外部对比实验 v3.1 全量成果（`E01–E14`、`Q01a–Q01e`、`OCM-R`、`EXTRA_20261219` 补测、全部专用训练/评测脚本、全量验收总报告、交互式汇报展示页与投稿第 6 节实验配置核对单）。

> 注：为兼顾仓库体积与 100% 原始 Bootstrap 复算能力，归档中超过 1 MB 的逐块明细 CSV（如 `block_confusions.csv`、`scg_block_summary.csv`、`perm4_tiles.csv` 等）已无损压缩为 `.csv.gz`（可直接用 `gzip.open` / `pandas.read_csv(..., compression='gzip')` 读取）。

---

## 三、环境依赖

通用依赖见 `requirements.txt`、`requirements-project.lock.txt` 与 `environment.yml`。具体运行的 Python、PyTorch、CUDA 及硬件信息均记录在各阶段 `run_summary.json`、`latency_benchmark.json` 与 [`P1_09_第6节_实验配置核对单_高辉补证回执.md`](paper1_experiments_archive/06_external_comparison_v31/ext_v31_all/P1_09_第6节_实验配置核对单_高辉补证回执.md) 中。
