# Step 2C-0 BN 重校准验收报告

生成时间（UTC）：2026-12-04T08:37:52+00:00  
协议：P1 v7.3 §4.5 Step 2C-0（零训练、纯晴空 BatchNorm 重校准）  
数据口径：`split=validation`，`official_test_accessed=false`；`test_20148` 未触碰。

## 0. 结论摘要

四条放行线逐条核对结果：**未完全满足**。
- line1_clean_s0: FAIL
- line2_cloud_retention: PASS
- line3_stability_cross_engine: PASS
- line4_mechanism_attribution: FAIL

核心数字（20k、三种子均值）：

| 指标 | Mean (%) | SD (pp) |
| :--- | :--- | :--- |
| U-CAC_recal S0 | 61.38 | 0.33 |
| original A S0 | 63.33 | 0.85 |
| recal A S0 | 63.64 | 0.64 |
| U-CAC_recal F_cloud | 59.69 | 0.42 |
| original A F_cloud | 39.60 | 4.44 |
| A+R F_cloud | 56.93 | 1.53 |
| U-CAC_recal SCG | 56.61 | 1.00 |
| U-CAC_recal S0 planted F1 | 40.11 | 0.39 |
| U-CAC_recal F_cloud planted F1 | 37.13 | 0.58 |

## 1. 止损归档与工作目录

- 旧 Step 2C VF-CAC（seed 20261113）训练进程与父进程 `run_2c_seed.py` 已优雅终止；GPU 空闲后再开始本轮。
- 保留 M-CAC、P-CAC 全部目录与产物，仅作历史归档，未删除、未改写。
- Step 2A/2B 原始目录、`c508076` 原仓库均未改动；新工作目录：`/home/ubuntu/paper1-v72/step2c_v73_2c0/`，代码基于 `step2c-dev` 55aa0d5。

## 2. 输入与 36 个权重核验

- train_20k.csv：`f854b2e2c65461cec2f043d57249310fae7cd681a6c70a12dd592a4e90af9229`（20,000 行）
- validation_manifest.csv：`9e9f41aa8b3777654bf44f20ea3abecd3e509706541ea4ed33e8caef7ed24ac3`（19,661 行）
- norm_stats.json：`bbe9370b99efc208be45b0b609eacc99093e1a6d633f2d8caeeb7e158023d6a0`
- cloud_haze_v2.py：`19b34161d244cd5c29e669d09a9b7f1e434d1cd7355f6edcad882312cccb81da`（36/36 checkpoint provenance 一致）
- 权重清单：`00_stage/weights_manifest_2c0.csv`，SHA-256 `04796e51479ec68b383e9e3ee2c92ecc03e29b476ed4420f32d8b4c159cd3271`
- 4 组（A/G/DualSup/U-CAC）× 3 种子 × 末三轮（23/24/25）= 36 个 checkpoint 全部存在、格式 v7.2、18 个 BatchNorm2d、参数字段与文件名一致。

## 3. BN 重校准协议与硬断言

对每个权重逐一执行：`model.eval()` → 仅将 18 个 `BatchNorm2d` 设为 `train()` → `reset_running_stats()` → `momentum=None` → 在 `@torch.inference_mode()` 下对 `train_20k.csv` 的纯晴空视图（`s2_clean`，无云、无随机增强、固定顺序、FP32、batch=32）完整前向 1 遍（20,000 tiles / 625 batches）→ 恢复 `momentum=0.1`、`model.eval()`。

硬断言（36/36 全部通过）：
- 每个 BN 的 `num_batches_tracked == 625`；`running_mean`/`running_var` 有限且相对旧统计量发生变化；
- 全部可学习参数逐张量 `max_abs_diff == 0.0`（按位不变）；
- 重校准 checkpoint 写入后重新加载，BN 统计量逐位一致。

- 36 个重校准 checkpoint 位于 `01_recal/<group>_seed<seed>/epoch_XX.pt`，逐文件 SHA-256 见 `01_recal/recalibration_log.csv`。
- 独立复核 `01_recal/parameter_audit.csv/json`：逐张量比对源权重与重校准权重，全部可学习参数按位相同，18 个 BN 的 `num_batches_tracked == 625`。

## 4. 末三轮重校准后重新选模

| 组 | 种子 | 2B 选中 epoch | 2C-0 选中 epoch | 选中 S0 (%) | 发生变化 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| A | 20261113 | 23 | 24 | 64.210 | 是 |
| A | 20261114 | 25 | 25 | 63.754 | 否 |
| A | 20261115 | 23 | 24 | 62.946 | 是 |
| G | 20261113 | 23 | 24 | 60.241 | 是 |
| G | 20261114 | 23 | 23 | 61.349 | 否 |
| G | 20261115 | 23 | 24 | 60.941 | 是 |
| DualSup | 20261113 | 23 | 24 | 61.645 | 是 |
| DualSup | 20261114 | 24 | 25 | 61.229 | 是 |
| DualSup | 20261115 | 24 | 24 | 61.909 | 否 |
| U-CAC | 20261113 | 23 | 25 | 61.714 | 是 |
| U-CAC | 20261114 | 25 | 25 | 61.060 | 否 |
| U-CAC | 20261115 | 24 | 24 | 61.373 | 否 |

完整 36 个候选的 S0 分数见 `02_s0_scan/last3_recal_s0.csv`。

## 5. 12 个选中权重全量评测（S0 / S1–S3 / F_cloud / planted / SCG）

| 组 | 阶段 | S0 | S0 SD | F_cloud | F_cloud SD | SCG | SCG SD | S0 planted F1 | F_cloud planted F1 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| A | 2B original | 63.33 | 0.85 | 39.60 | 4.44 | 31.08 | 7.58 | 43.74 | 23.73 |
| A | 2C-0 recal | 63.64 | 0.64 | 39.74 | 4.28 | 31.31 | 7.18 | 44.52 | 24.13 |
| G | 2B original | 61.07 | 0.45 | 45.40 | 1.03 | 42.64 | 1.20 | 39.54 | 24.65 |
| G | 2C-0 recal | 60.84 | 0.56 | 44.76 | 1.51 | 41.25 | 2.14 | 39.77 | 23.36 |
| DualSup | 2B original | 61.58 | 0.24 | 59.78 | 0.15 | 56.37 | 1.30 | 40.68 | 37.93 |
| DualSup | 2C-0 recal | 61.59 | 0.34 | 58.65 | 0.88 | 54.95 | 2.57 | 40.57 | 35.79 |
| U-CAC | 2B original | 61.55 | 0.06 | 60.39 | 0.14 | 57.31 | 0.87 | 40.47 | 38.78 |
| U-CAC | 2C-0 recal | 61.38 | 0.33 | 59.69 | 0.42 | 56.61 | 1.00 | 40.11 | 37.13 |
| A+R | 2B original | 63.33 | 0.85 | 56.93 | 1.53 | — | — | 43.74 | 41.32 |

逐 seed 明细与重校准恢复幅度见 `step2c0_summary.csv`。

### 5.1 重校准前后变化（同组同种子配对）

| 组 | ΔS0 (pp) | ΔS0 SD | ΔF_cloud (pp) | ΔF_cloud SD | ΔS0 planted (pp) | ΔF_cloud planted (pp) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| A | 0.31 | 0.21 | 0.14 | 0.25 | 0.78 | 0.40 |
| G | -0.22 | 0.27 | -0.64 | 0.51 | 0.23 | -1.29 |
| DualSup | 0.02 | 0.19 | -1.13 | 0.80 | -0.11 | -2.14 |
| U-CAC | -0.16 | 0.38 | -0.70 | 0.51 | -0.36 | -1.65 |

## 6. U-CAC β 插值扫描

| β | S0 (%) | F_cloud (%) | S0 planted F1 (%) | F_cloud planted F1 (%) |
| :--- | :--- | :--- | :--- | :--- |
| 0.0 | 61.444 | 60.309 | 39.796 | 37.871 |
| 0.25 | 61.418 | 60.179 | 39.732 | 37.570 |
| 0.5 | 61.377 | 60.010 | 39.726 | 37.314 |
| 0.75 | 61.355 | 59.838 | 39.840 | 37.151 |
| 1.0 | 61.382 | 59.688 | 40.109 | 37.127 |

原 2B 选中 epoch 的原始 baseline（同一协议重算的标注点）：

| 种子 | epoch | S0 (%) | F_cloud (%) | S0 planted F1 (%) | F_cloud planted F1 (%) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 20261113 | 23 | 61.494 | 60.463 | 40.505 | 39.392 |
| 20261114 | 25 | 61.609 | 60.478 | 40.976 | 39.377 |
| 20261115 | 24 | 61.536 | 60.220 | 39.931 | 37.567 |

完整逐 seed 结果见 `05_beta/ucac_beta_scan.csv`；图为 `Fig_S1_2c0_pareto.pdf/svg/png`。

## 7. 空间块配对 95% CI（2000 次、种子 20261113、1° 块）

| 对照 | 场景 | Δ (pp) | 95% CI |
| :--- | :--- | :--- | :--- |
| U-CAC_recal_vs_original_A | S0 | -1.967 | [-2.691, -1.318] |
| U-CAC_recal_vs_original_A | S3 | +17.252 | [+16.285, +18.112] |
| U-CAC_recal_vs_original_A | F_cloud | +19.876 | [+18.844, +20.805] |
| U-CAC_recal_vs_recal_A | S0 | -2.261 | [-2.996, -1.609] |
| U-CAC_recal_vs_recal_A | S3 | +17.113 | [+16.149, +17.968] |
| U-CAC_recal_vs_recal_A | F_cloud | +19.740 | [+18.716, +20.662] |
| U-CAC_recal_vs_original_DualSup | S0 | -0.198 | [-0.723, +0.297] |
| U-CAC_recal_vs_original_DualSup | S3 | +0.076 | [-0.475, +0.580] |
| U-CAC_recal_vs_original_DualSup | F_cloud | -0.106 | [-0.688, +0.425] |
| U-CAC_recal_vs_recal_DualSup | S0 | -0.210 | [-0.544, +0.130] |
| U-CAC_recal_vs_recal_DualSup | S3 | +1.058 | [+0.790, +1.338] |
| U-CAC_recal_vs_recal_DualSup | F_cloud | +1.020 | [+0.738, +1.319] |
| U-CAC_recal_vs_original_U-CAC | S0 | -0.166 | [-0.418, +0.089] |
| U-CAC_recal_vs_original_U-CAC | S3 | -0.792 | [-1.082, -0.489] |
| U-CAC_recal_vs_original_U-CAC | F_cloud | -0.708 | [-0.999, -0.400] |
| U-CAC_recal_vs_A_plus_R | S0 | -1.967 | [-2.691, -1.318] |
| U-CAC_recal_vs_A_plus_R | S3 | +2.544 | [+1.713, +3.342] |
| U-CAC_recal_vs_A_plus_R | F_cloud | +2.686 | [+1.811, +3.560] |

逐种子 CI 与 S1/S2 见 `step2c0_paired_ci.csv`。

## 8. 四条放行线逐条判定

### ① 晴空达标线 — FAIL
- 对 original A：ΔS0 = -1.949 pp（U-CAC_recal 61.382 vs A 63.331）
- 对 recal A：ΔS0 = -2.255 pp（baseline 63.637）

### ② 云下优势保留线 — PASS
- 对 original A：ΔF_cloud = +20.086 pp（门槛 ≥ +18.0）
- 对 A+R：ΔF_cloud = +2.757 pp（门槛 ≥ +1.5）

### ③ 稳定性与跨引擎线 — PASS
- U-CAC_recal F_cloud 跨种子 SD = 0.419 pp（门槛 ≤ 0.50）
- SCG 三种子均值 = 56.607（门槛 ≥ 52.0）

### ④ 机制归因闭环线 — FAIL
- vs original DualSup（U-CAC_recal_vs_original_DualSup）：S3 Δ = +0.076 pp CI [-0.475, +0.580]；S0 Δ = -0.198；F_cloud Δ = -0.106 CI [-0.688, +0.425]；S3 逐种子 +0.346, -0.420, +0.343
- vs recal DualSup（U-CAC_recal_vs_recal_DualSup）：S3 Δ = +1.058 pp CI [+0.790, +1.338]；S0 Δ = -0.210；F_cloud Δ = +1.020 CI [+0.738, +1.319]；S3 逐种子 +1.366, +1.258, +0.575

## 9. 产物与哈希

- `00_stage/`：输入哈希、36 权重清单与核验 JSON
- `01_recal/`：36 个重校准 checkpoint、逐权重记录、`recalibration_log.csv`
- `02_s0_scan/`：`last3_recal_s0.csv`、`selection_2c0.json`
- `03_eval/`、`04_scg/`：12 个选中权重的全量评测与 SCG 结果
- `05_beta/`：`ucac_beta_scan.csv`、`ucac_beta_scan.json`
- `06_summary/`：本报告、`step2c0_summary.csv`、`step2c0_paired_ci.csv/json`、`step2c0_verdict.json`、`Fig_S1_2c0_pareto.*`、`SHA256SUMS`

## 10. 风险、偏差与说明

- 本轮严格只做推理与 BN 重校准，**未启动 Step 2C-1 训练**。
- M-CAC、P-CAC 与旧 VF-CAC 目录按指令保留为历史归档，未参与本轮判定。
- 计算耗时与 v7.3 文档“约 30–40 分钟”存在量级偏差：36 次重校准约 2.9 GPU·时，12 次全量评测与 SCG 约 16 GPU·时；原因是大规模逐样本指标累积与 v2 云生成在 4 vCPU 上受 CPU 限制，而非 GPU 算力。
- 逐样本评测沿用冻结的 `eval_v72.py` / `eval_scg_v72.py`，未修改评测口径。

