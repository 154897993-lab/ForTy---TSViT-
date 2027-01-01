# Phase 5B 执行回执：全量纯推理迁移至正式 ForTy `test_20148`

- 日期：2026-12-31（UTC 运行记录）
- 任务指令：`plans_and_briefs/phase5b_test20148_inference_brief.md`
- 本地结果根：`experiments/phase5b_test20148_full/`
- 分割/规模：`test_20148`，20,148 patches，1,690 个 1° blocks，有效像元 281,982,992；`test_manifest_sha256=d2424f23b4b79a92b355d451f55c5675ef190d1b97ac4281dd357ff39aa5ac44`

## 1. 结论摘要
- **Pre-flight 门禁通过**：A13 S0 `forest_macro_f1=71.07903%`（vs Phase1 71.07859%，差 **0.00044 pp**）；S1 seed 20261201 `54.68404%`（vs Phase1 54.68325%，差 **0.00079 pp**）；有效像元精确等于 **281,982,992**；两项差值均 < 0.001 pp。
- **Wave 1 全量完成**（原弗吉尼亚 Spot）：13 枚 160K 权重全场景（S0/S1–S3×3/SCG×3）+ Oracle-Median 3 种子 + E13 BN-only/TENT-post 3 种子；共 22 个模型/变体输出，全量 20,148 样本、13 场景、块级混淆与四档云厚分箱齐全。Wave1 5 组核心模型 S0–S3 对 Phase 1 Table 2 最大差 **0.002083 pp < 0.01 pp（PASS）**。
- **Wave 2 全量完成**（替代弗吉尼亚 Spot）：E10（OCM-Median + Clear-Only，A13–15）与 E11（OCM-Median + CAC，CACstar13–15）主口径 `class∈{1,2}` 与 `thick_only` `class==1` 敏感性全部完成；OCM 1.8.1 / model v4.0，唯一帧 **442,764** 帧；共 12 个模型/变体目录（6 主 + 6 thick_only）。
- **Wave 3 全量完成**（替代弗吉尼亚 Spot）：Fig. 4a/4b/4c 全部云压测网格在 test_20148 上完成：Fig.4a 180 行、Fig.4b 675 行、Fig.4c 60 行；与 Wave 1 重叠点（覆盖 0.40/不透明度 0.60 的 S3 等）最大数值差 **≈7.7×10⁻⁸（分数，约 0.000008 pp）**。
- **产出齐全**：`summary/` 下 7 个标准汇总文件 + `SHA256SUMS.txt` + 本回执；结果已全部增量回传本地。

## 2. 重要运行事件：弗吉尼亚原 Spot 被 AWS 回收与替代实例
- 原实例 `i-0ad275353414100d2`（IP 54.236.11.198，g6.xlarge L4 Spot，us-east-1b）在 Wave 1 完成并回传后、Wave 2/3 进行期间，于 **2026-12-30 20:50:39 UTC** 被 AWS 标记 Spot 请求 `sir-9fht4jhj` `instance-terminated-no-capacity`，并于 20:52:42 UTC 进入 `shutting-down`/`terminated`。Spot 终止导致 root EBS 删除、NVMe 上未完成的 Wave 2/3 中间状态丢失。
- Wave 1 全量与 Pre-flight 已在终止前落盘并回传本地，安全无损。Wave 2/3 随后在**用户确认（选择“新开同配置 L4 实例”）**后于替代实例重跑完成。
- **替代实例**：`i-0e69e75f0d1f7c4a1`，us-east-1b，`g6.xlarge`（NVIDIA L4 23,034 MiB），Spot，AMI `ami-0a2e0075be0b96e69`（Deep Learning Base AMI with Single CUDA Ubuntu 24.04），key `forest-key`，公网 IP `184.198.220.99`，root 80 GB，NVMe 229 GB。启动成功前 On-Demand 因账号 G 实例 4 vCPU 配额已满被拒、Spot 首次因容量不足失败；经多 AZ 重试后在 us-east-1b 获得容量成功启动。
- **替代实例从零重建环境**：Python 3.12 venv `/opt/dlami/nvme/p012_venv` 按 `runtime.freeze`（torch 2.7.1+cu126、torchvision 0.22.1+cu126、omnicloudmask 1.8.1、numpy 2.6.0 等）重建，并补装 matplotlib/kornia（SCG vendor 依赖）；torch CUDA 可用，L4 正常。
- **替代实例重新 staging 与校验**：`runtime.tar.gz` SHA `772d49751292ca53e6117b6dc8a020367aabc1abcb68a6021d14bf4d4f0e46a3`；1,024 个 `.tar` 分片（23 GB）从 S3 经本地预签名 URL 下载，逐片 SHA-256 与 `shard_checksums.json` **1,024/1,024 通过**，临时预签名 URL 文件随即删除；13 枚权重逐一 SHA-256 与清单一致；OCM 两个 safetensors 下载后 SHA 与 A2 回执一致（`d5fe67ad…` / `7f6e4202…`）。
- 替代实例保留 `/opt/dlami/nvme/phase5b_test20148/shards/`（1,024 分片，23 GB）与 `results/`，保持 Spot 运行中，并运行 `spotwatch_va`（heartbeat 正常）；未终止替代 Spot。所有其他 EC2 实例未触碰。

## 3. 协议与防泄漏合规
- 严格 FP32：`torch.backends.cudnn.allow_tf32=False`、`torch.backends.cuda.matmul.allow_tf32=False`、`torch.backends.cudnn.benchmark=False`（所有脚本在 CUDA 前设置）。
- 冻结资产哈希核验：`cloud_haze_v2.py` SHA `19b34161d244cd5c29e669d09a9b7f1e434d1cd7355f6edcad882312cccb81da`；`norm_stats.json` SHA `bbe9370b99efc208be45b0b609eacc99093e1a6d633f2d8caeeb7e158023d6a0`；`test_20148_manifest.csv` SHA `d2424f23b4b79a92b355d451f55c5675ef190d1b97ac4281dd357ff39aa5ac44`。
- 远端全程无 AWS 凭证：S3 分片拉取仅使用本地生成的 4 小时预签名 HTTPS URL（us-west-2 endpoint），下载完成后删除远端与本地 URL 文件；未上传 SSH 私钥、AWS Secret Key 或任何凭证到远端。
- 权重来源：9 枚核心 160K 权重（A13–15、DualSup13–15、CACstar13–15）+ 抢救的 G13–15 与 E05 seed13（`5b46a54c…`）；E05 s14/s15 仍缺失（不在本阶段范围，Table 4 中 E05 仅 seed13 单种子）。
- GPU 侧实现均与冻结 CPU 参考逐位比对：GPU cloud mixing、Z-score、`restore_cloudy_ref`（closed-form median）、严格 FP32 等验证 bit-exact（Wave1 在 32 样本 debug 上 22 个目录与 CPU 参考的 headline/bins/confusion 完全一致，仅 TENT 单像素级浮点非确定性除外）。
- 输出核对：34 个 `eval_summary.json`（Wave1 22 + Wave2 12），每个均 `samples=20148`、13 场景、每场景 `valid_pixels=281,982,992`；每个 `block_confusions.csv` 13×1,690=21,970 数据行，每个 `scg_block_summary.csv` 3×1,690=5,070 数据行；四档云厚 bins 像素和 = 9×281,982,992 = 2,537,846,928（main 口径）。

## 4. 分波次执行摘要

### 4.1 Pre-flight（原实例，已回传）
| 项目 | 结果 |
|---|---|
| samples | 20148 |
| valid_pixels | 281982992（期望 281982992；match=True） |
| A13 S0 forest_macro_f1 | 71.079030%（Phase1 71.078594%，diff +0.000435 pp） |
| A13 S1 seed 20261201 | 54.684042%（Phase1 54.683252%，diff +0.000790 pp） |
| 结论 | PASS（<0.001 pp） |

### 4.2 Wave 1（原实例，elapsed 4,207.4 s = 70.1 min）
- 输出目录：`results/wave1/models/<A13..15, G13..15, DualSup13..15, CACstar13..15, E05_s13, OracleMedian_A13..15>/`（19 个目录）+ `results/wave1/E13/<A13..15>/{bn_only,tent_post}/`（6 个目录）= 22 个模型/变体）。
- 覆盖：13 枚权重在 S0 + S1–S3×3 + SCG×3 全部场景（含 E05_s13）；Oracle-Median 对 S1–S3×3 + SCG×3 使用真值掩膜 M>=0.5 + `restore_cloudy_ref`；E13 A13–15 按 bs=32、steps=1、Adam lr=1e-4、episodic 逐批重置、18×BN（2,944 标量）协议，每场景独立。
- 每个输出含 `eval_summary.json`、`metrics.csv`、`scene_summary.csv`、`block_confusions.csv`、`scg_block_summary.csv`、`cloud_mask_binned_metrics.json`。
- **对 Phase 1 Table 2 对账**：5 组核心模型（Clear-Only/Oracle-Median/Random-Erase/DualSup/CAC）的 S0–S3 逐种子与 3 种子均值最大绝对差 **0.002083 pp**，<0.01 pp，**PASS**（详见 `summary/parity_check_vs_table2.json`）。
- 结果汇总（3 种子均值 %；完整含 S0/S1/S2/S3/F_cloud/SCG/4 档分箱见 `summary/table4_test20148_summary.csv/.json`）：

| 方法 | S0 | S1 | S2 | S3 | F_cloud | SCG |
|---|---:|---:|---:|---:|---:|---:|
| Clear-Only | 70.98 ± 0.12 | 54.61 ± 2.64 | 37.47 ± 5.33 | 48.22 ± 2.40 | 46.77 ± 3.43 | 40.79 ± 4.89 |
| Oracle-Median | 70.98 ± 0.12 | 67.23 ± 0.39 | 61.56 ± 1.35 | 64.20 ± 0.94 | 64.33 ± 0.89 | 48.63 ± 4.46 |
| Random-Erase | 70.77 ± 0.23 | 60.58 ± 2.42 | 47.67 ± 3.69 | 52.86 ± 1.30 | 53.70 ± 2.46 | 49.65 ± 4.03 |
| DualSup | 70.74 ± 0.27 | 70.32 ± 0.29 | 69.80 ± 0.33 | 69.79 ± 0.33 | 69.97 ± 0.32 | 66.27 ± 0.25 |
| CAC | 70.90 ± 0.40 | 70.42 ± 0.34 | 69.74 ± 0.27 | 69.75 ± 0.36 | 69.97 ± 0.32 | 65.65 ± 0.74 |
| DualSup-Matched (E05) | 70.81 | 70.43 | 69.95 | 69.97 | 70.11 | 66.14 |
| BN-Recal (E13 BN-only) | 69.34 ± 0.13 | 55.40 ± 2.02 | 44.67 ± 3.16 | 46.50 ± 1.61 | 48.86 ± 2.25 | 47.07 ± 3.40 |
| TENT-Episodic (E13 TENT-post) | 69.34 ± 0.13 | 55.39 ± 2.02 | 44.67 ± 3.15 | 46.50 ± 1.61 | 48.86 ± 2.25 | 47.08 ± 3.39 |
| OCM-Median + Clear-Only (E10) | 70.46 ± 0.14 | 58.38 ± 1.74 | 44.79 ± 3.50 | 53.09 ± 1.57 | 52.09 ± 2.24 | 59.89 ± 1.02 |
| OCM-Median + CAC (E11) | 70.31 ± 0.48 | 69.40 ± 0.55 | 67.88 ± 0.52 | 67.97 ± 0.55 | 68.42 ± 0.54 | 65.88 ± 0.86 |

（E05 仅 seed13，无 SD；E13 BN-only/TENT-post 各 3 种子；OCM thick_only 敏感性行见 CSV/JSON。）

### 4.3 Wave 2（替代实例，elapsed 4,024.0 s = 67.1 min）
- 输出目录：`results/wave2/E10/<A13..15>/` 与 `.../thick_only/`，`results/wave2/E11/<CACstar13..15>/` 与 `.../thick_only/`（共 12 个目录），含与 Wave1 相同 6 类标准文件。
- 协议：OmniCloudMask 1.8.1 / model v4.0；输入物理反射率通道 [2,1,6] (B4/B3/B8)，obs==False 填 -1.0，`no_data_value=-1.0` + `apply_no_data_mask=True`；每分片与 `run_ocm_cache.py` 相同帧序与去重（S0 4 季帧 + 各云场景修改季节帧），OCM 输出 4 季 class 图；主口径 `class∈{1,2}`、敏感性 `class==1`；`restore_cloudy_ref` + Z-score；S0 同样走 OCM 掩膜 + 恢复；唯一 OCM 帧 442,764；共 1024 分片顺序流式完成。
- 输出核对：12×`eval_summary.json` 均为 20148 样本、13 场景、每场景 281,982,992 有效像元；主口径 bins 像素和 2,537,846,928。

### 4.4 Wave 3（替代实例，elapsed 7,449.0 s = 124.2 min）
- 输出：`results/wave3/fig4a_coverage_sweep_test20148.csv`（180 数据行）、`fig4b_opacity_sweep_test20148.csv`（675 数据行）、`fig4c_cac_grid_test20148.csv`（60 数据行），并复制到 `summary/`。
- 网格：Fig.4a S3 opacity=0.60 coverage∈{0.20,0.40,0.60,0.80} ×3 云种子×15 模型（5 组×3 训练种子）；Fig.4b coverage=0.40 opacity∈{0.25,0.45,0.60,0.75,0.90} × S1/S2/S3×3 云种子×15 模型；Fig.4c S3 固定云种子 20261201，4 coverage×5 opacity ×3 CACstar 训练种子。coverage=0.80 的 S3 按原协议使用 `s2_max_iou=1.01` 解除不适用 S2 约束，anchor seed/S3 RNG/S3 IoU 阈值不变。
- 一致性：与 Wave1 重叠点（Fig4a/4b opacity=0.60 & coverage=0.40、Fig4c coverage=0.40 & opacity=0.60）最大差约 7.7×10⁻⁸（分数）；`summary/fig4d_binned_test20148.csv` 汇总全部 34 个模型-种子（136 行）的四档云厚分箱指标。

## 5. 本地交付文件
- `summary/table4_test20148_summary.csv` / `.json`：12 个方法键（含 E10/E11 thick_only 敏感性） × 10 指标（S0,S1,S2,S3,F_cloud,SCG,M<=0.1,0.1<M<=0.5,0.5<M<=0.9,M>0.9），Mean ± SD 与逐种子明细。
- `summary/fig4a_coverage_sweep_test20148.csv`、`summary/fig4b_opacity_sweep_test20148.csv`、`summary/fig4c_cac_grid_test20148.csv`、`summary/fig4d_binned_test20148.csv`。
- `summary/parity_check_vs_table2.json`（status=PASS，max abs diff 0.002083 pp）。
- `SHA256SUMS.txt`（根目录）、`PHASE5B_RECEIPT.md`（本文件）。
- `results/preflight_test20148.json`；`results/wave1/`（209 MB）；`results/wave2/`（136 MB）；`results/wave3/`（0.74 MB）。
- 本地临时同步的断点备份：`results/wave2_sync/`、`results/wave3_sync/`（checkpoint，非交付主结果；用于 Spot 中断恢复）。
- 可复现脚本：`work/phase5b_scripts/`（`phase5b_common.py`、`wave1_base.py`、`wave2_ocm.py`、`wave3_sweeps.py`、`preflight.py`、`build_summary.py`）。

## 6. 已知说明/限制
- Wave 1 在原始 Spot 实例完成；Wave 2/3 在 AWS 无容量回收后、用户确认启动的替代 Spot 实例（同 AMI、同 g6.xlarge L4、重新校验 S3 分片与权重）完成。所有结果均对同一 `test_20148_manifest.csv` 与同一 1,024 分片 SHA-256 校验后计算。
- E05 `seed14/15` 权重仍缺失（Phase 5A 已确认原实例不存在），故 Table 4 中 E05 列为 seed13 单种子结果；其它 10 个主方法均为 3 训练种子 Mean ± SD。
- E13 TENT 结果与 BN-only 差异极小（例如 A13 S0 均为 ~69.45%）；协议严格按 bs=32/steps=1/episodic/BN affine 2,944 标量执行。
- 替代 Spot 实例仍可能被 AWS 回收；1,024 分片仍在替代实例 NVMe `/opt/dlami/nvme/phase5b_test20148/shards/`，本地结果已完整落盘。

