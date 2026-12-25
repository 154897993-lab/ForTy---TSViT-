# ForTy 20k 单种子 A+CloudAug 对照报告

- 生成日期（UTC）：2026-12-19
- 合规：`split=validation`、`official_test_accessed=false`、`test_20148_accessed=false`、`pastis_test_accessed=false`
- 任务：用单视图云形态增强训练 `A`（ForestUNet，单前向、无 clean/cloud 双分支、无 KL、无双 BN），回应审稿人“为什么不直接单视图加云训 A”。

## 一、训练与评测协议（冻结、可复核）

- 架构：标准 `ForestUNet(in_channels=40, num_classes=8, base_channels=16, use_edge=False)`，参数 **1,969,544**（与 A/DualSup/CAC* 完全同构，单前向）。
- 云增强：Frozen `cloud_haze_v2.apply_training_cloud` 默认参数生成单个云形态视图：`apply_prob=1.0, min_seasons=1, max_seasons=3, coverage~U(0.20,0.65), alpha∈{0.35,0.60,0.85}, overlap_prob=0.5`；**只把该云视图作为模型输入**，损失为该视图上的 masked CE（无 clean 视图分支、无 KL/一致性项、无双 BN）。
- 训练协议：`train_20k.csv`（SHA `f854b2e2…`）20,000 样本；25 epochs、bs=32（625 steps/ep，共 15,625 steps）；Adam(lr=1e-3→1e-5, warmup 1ep + step-wise cosine, wd=0)，grad clip 10；严格 float32（TF32 关闭）；DataLoader `num_workers=2, prefetch_factor=1, persistent_workers=False, pin_memory=False`；固定 seed `20261113`；末三轮（23/24/25）按全量 `val_19661` clean S0 forest macro F1 选模（同分取较早轮次）。
- 复现环境：`cloud_haze_v2.py` SHA `19b34161…`、`norm_stats.json` SHA `bbe9370b…`、`validation_manifest.csv` SHA `9e9f41aa…`。
- 实际训练：**16,660.5 s ≈ 4.63 h**（每 epoch ~610–640 s；由于每个样本均需在 DataLoader worker 中合成云视图，CPU 受限，实际高于原估 ~2.5 h）；峰值显存 1,060.9 MB allocated / 2,044.0 MB reserved。
- 末三轮 S0：ep23 **60.0928%**、ep24 60.0477%、ep25 59.9720% → 选中 **epoch 23**；`best.pt` SHA-256 `002f5de9a4f44d5fe216ac2ed29cbb682bda704bf32fe05bc3c0c51c25894238`（本地/远端一致）。
- 全量 F 评测：统一 4-worker 并行评测（严格 fp32、TF32 关、bs=8），耗时 1,932.1 s ≈ 32.2 min；`block_confusions.csv` 21,619 数据行、`scg_block_summary.csv` 4,989 数据行、四分箱 JSON 完整。

## 二、验证集结果（val_19661，forest macro F1 %；seed 20261113 单种子）

| 指标 | S0 | S1 | S2 | S3 | **F_cloud** | **SCG** |
|---|---:|---:|---:|---:|---:|---:|
| Forest macro F1 | 60.0928 | 59.5637 | 58.7894 | 58.9491 | **59.1007** | **56.2264** |
| Planted F1 | 39.3255 | 38.9522 | 38.0846 | 38.3214 | 38.4527 | 37.4057 |

## 三、与 20k 历史基线对照（描述性，非配对；历史基线为 3 种子均值）

| 方法 | 预算/种子 | S0 | F_cloud | SCG | Planted F1 (F_cloud) |
|---|---|---:|---:|---:|---:|
| `A`（纯单视图，历史 2B） | 20k / 3s | 63.331 ± 0.855 | 39.602 ± 4.436 | 31.079 ± 7.583 | 23.726 ± 3.649 |
| `G`（矩形擦除，历史 2B） | 20k / 3s | 61.069 ± 0.450 | 45.400 ± 1.033 | 42.639 ± 1.200 | 24.654 ± 1.118 |
| `DualSup`（历史 2B） | 20k / 3s | 61.577 ± 0.242 | 59.781 ± 0.154 | 56.369 ± 1.303 | 37.928 ± 0.901 |
| `CAC*`（历史 Step 2C-2） | 20k / 3s | 62.666 ± 0.596 | 60.265 ± 1.103 | 55.583 ± 0.355 | 38.407 ± 3.001 |
| **`A+CloudAug`（本补充）** | **20k / 1s (s13)** | **60.093** | **59.101** | **56.226** | **38.453** |

关键观察（仅作描述，因 A+CloudAug 为单种子、历史基线为三种子均值，不给显著性 CI）：

- 单视图 CloudAug 相对纯 A 将 `F_cloud` 从 `39.602%` 提升到 `59.101%`（**+19.50 pp**），证明云形态增强本身是强增益来源；
- 但代价是晴空 `S0` 从 `63.331%` 掉到 `60.093%`（**−3.24 pp**），仍高于/低于 G 的历史 S0（−0.98 pp）并低于 DualSup（−1.48 pp）与 CAC*（−2.57 pp），复现了“单流注云晴-云拔河”现象；
- 云下 `F_cloud` 59.101% 仍略低于历史 DualSup（59.781%）与 CAC*（60.265%）（约 −0.68 / −1.16 pp，单种子描述），且 SCG 56.226% 与 DualSup 56.369% 接近、明显高于 A/G；
- 因此审稿人问题的直接证据是：**单视图云形态增强确实是强云下基线，但不能同时守住 S0，且两端均未超过双视图单向锚定（DualSup/CAC*）**；这支持采用双视图 + 单向锚定而非简单单视图加云训练。
