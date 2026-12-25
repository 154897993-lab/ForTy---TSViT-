# 160k 模型正式交接单：CACstar13（详细版）

> **机器可读回执**：`CACstar13_handoff.json`（SHA-256 `f319eae2a131ed9c671dd1b1cd9b0f64faa80fb31f1a02acd6df236c9351c15e`）。本 MD 为面向人工交接的详细版，权重与哈希以 JSON 为准。

## 0. 结论摘要

- **CACstar13（160k，seed 20261113，锁死 2C-2 配方）已完成**：阶段一 25 轮（Clean-BN + α=0.2, λ=1.0）+ 阶段二 5 轮 Clean-Anchored 微调（固定取 `epoch_5.pt`，不做 BN 重校准）。
- **阶段一末三轮全量选模**（`val_19661`、clean S0）：ep23 69.758%、ep24 70.090%、**ep25 70.202%（选中）**；`CACstar13_stage1/best.pt` SHA `040dd4cd…e94c34`。
- **阶段二末轮 `epoch_5.pt`**：SHA-256 `178b0f9de2708bd98949b9c8153018b4b2278cdcdbdb969220e4c8adeb0d2e85`，23.73 MB，epoch 5、global_step 25,030。
- **v1.2 终值（全量 `val_19661`）**：**S0 = 70.522%**（A13 = 70.032%，**ΔS0 = +0.49 pp**）、**F_cloud = 69.266%**（≥ 58.5%，通过）；附加门禁 `F_cloud ≥ A+R_160k + 1.5 pp` 待 A+R_160k 产出。
- **直接 SCG（v1.2 补测，2026-12-08 16:18–16:28 UTC）**：**65.226%**（≥ 52.0%，4,989 blocks 校验通过）。
- **40k / 80k 快检均高于 A13 同检查点**：S0 67.786% / 71.010%（Δ +1.426 / +0.698 pp）。
- **用途**：交付阮业诚，供其立即用 CPU 跑 Track 2 `seed 13` 路由评测（按计划 ~33 分钟）；我方主表已自动进入 **A14**。

---

## 1. 权重文件与校验

| 项 | 值 |
|---|---|
| 模型 ID | `CACstar13` |
| 负责人 | 高辉（GPU-A，`ubuntu@184.73.81.241`） |
| 训练组 / 种子 | `CAC` / `20261113` |
| 交接时间（UTC） | `2026-12-08T15:46:55+00:00` |
| 权重路径（GPU-A） | `/home/ubuntu/paper1-v72/step3_160k_gaohui/train/CACstar13_ft/epoch_5.pt` |
| **epoch_5.pt SHA-256** | `178b0f9de2708bd98949b9c8153018b4b2278cdcdbdb969220e4c8adeb0d2e85` |
| 文件大小 | 23,734,675 B（23.73 MB） |
| 固定 epoch / global_step | **5 / 25,030** |
| 阶段一选中权重 | `train/CACstar13_stage1/best.pt`，SHA-256 `040dd4cd13d9a6f4c371f0b8bfbfcf356c3293bd06252bec23658fc786e94c34`（epoch 25） |
| 锚点权重 | `train/A13/best.pt`，SHA-256 `85b61bb95665ae3a33ca4a67eb93a98fffc55611cbed0e9ac8061b642a100098` |
| 阶段一配方 | `Clean-BN`，`cloud_ce_weight=0.2`，`kl_weight=1.0`，25 轮 |
| 阶段二配方 | `alpha=0.1, lambda=1.0, gamma=0.5, mu=0.0`，lr `5e-5→1e-5`，5 轮 |

> 交接单 JSON 的 `final_epoch=5` 为阶段二固定末轮；按指令书**严禁挑模**，直接取 `epoch_5.pt`。

---

## 2. 训练配置与命令（锁死 2C-2 配方，未改动）

### 2.1 阶段一（25 轮，Clean-BN + α=0.2，λ=1.0）

| 参数 | 值 |
|---|---|
| group / seed | `CAC` / `20261113` |
| epochs | **25** |
| batch / eval batch / workers | 32 / 32 / 4（训练 `pin_memory=False`） |
| precision / base channels | `float32` / 16 |
| lr / lr_min / warmup | `1e-3` → `1e-5`，1.0 epoch |
| clean-bn / cloud-ce / kl | `true` / `0.2` / `1.0` |
| 数据 | `train_parent.csv`（160,191 行）、`storage=tar_npz`、`scale=reflectance` |
| 实际耗时 | 96,016.1 s ≈ **26 h 40 m**；平均 0.751 s/step |

```bash
PYTHONUNBUFFERED=1 $PY $W/repo/train_v72.py \
  --group CAC --seed 20261113 --output $W/train/CACstar13_stage1 \
  --device cuda:0 --precision float32 --base-channels 16 \
  --train-manifest $IN/train_parent.csv \
  --monitor-val-manifest $IN/val_2000.csv \
  --select-val-manifest $IN/validation_manifest.csv \
  --norm-stats $IN/norm_stats.json \
  --data-root $DATA --storage tar_npz --scale-mode reflectance --skip-sha256-check \
  --epochs 25 --batch-size 32 --eval-batch-size 32 --workers 4 \
  --lr 0.001 --lr-min 1e-5 --lr-warmup-epochs 1.0 --weight-decay 0.0 --grad-clip-norm 10.0 \
  --kl-warmup-epochs 2.0 --kl-warmup-mode epoch \
  --clean-bn --cloud-ce-weight 0.2 --kl-weight 1.0 --log-every 200
```

### 2.2 阶段二（5 轮 Clean-Anchored 微调，固定 `epoch_5.pt`）

| 参数 | 值 |
|---|---|
| init / anchor | 阶段一 `best.pt` / A13 `best.pt` |
| epochs / lr | **5** / `5e-5` → `1e-5` |
| alpha / lambda / gamma / mu | `0.1` / `1.0` / `0.5` / `0.0` |
| batch / workers | 32 / 4 |
| 实际耗时 | 16,986.4 s ≈ **4 h 43 m**；平均 0.679 s/step |

```bash
PYTHONUNBUFFERED=1 $PY $W/scripts/train_anchored_160k.py \
  --init-ckpt $W/train/CACstar13_stage1/best.pt \
  --anchor-ckpt $W/train/A13/best.pt \
  --output $W/train/CACstar13_ft \
  --seed 20261113 --epochs 5 --lr 5e-5 --lr-min 1e-5 \
  --alpha 0.1 --lam 1.0 --gamma 0.5 --mu 0.0 \
  --batch-size 32 --workers 4 --device cuda:0 --log-every 200
```

---

## 3. 数据与哈希（训练/评测全程只读）

| 文件 | 行数 | SHA-256 |
|---|---:|---|
| `train_parent.csv` | 160,191 | `aa0adf990bd9f1fed917202e781b996ac98451fa9da7d9463dc51f5abe79270e` |
| `val_2000.csv`（40k/80k 快检 + 监控） | 2,000 | `17119879c9bbc2975885c1f46a20334c1c6f90e6be0b7d284d350a39e212c2d8` |
| `validation_manifest.csv`（全量终值与选模） | 19,661 | `9e9f41aa8b3777654bf44f20ea3abecd3e509706541ea4ed33e8caef7ed24ac3` |
| `norm_stats.json` | — | `bbe9370b99efc208be45b0b609eacc99093e1a6d633f2d8caeeb7e158023d6a0` |
| `cloud_haze_v2.py` | — | `19b34161d244cd5c29e669d09a9b7f1e434d1cd7355f6edcad882312cccb81da` |

---

## 4. 阶段一：末三轮选模与 40k/80k 快检

### 4.1 末三轮全量选模（`val_19661`，clean S0）

| epoch | 全量 S0 (%) | 候选 `epoch_N.pt` SHA-256 |
|---:|---:|---|
| 23 | 69.758 | `9ba2cc43ec4fa62198678c6629dd93d26683fa0a58286248023aaf23504c3a47` |
| 24 | 70.090 | `0fb99ee9fa251c6cb03b73a76e4b4376d7b319921741258759092c881e99e7f3` |
| **25（选中）** | **70.202** | `07440a24bf1b839c24ecd74587511695f2e7b64296149167602ed778a4ff2c86` |

### 4.2 40k / 80k 快检（`val_2000`，CPU）

| 目标 | 检查点 | epoch / step | 检查点 SHA-256 | S0 (%) | A13 同检查点 | Δ | F_cloud (%) | S0_planted (%) | 耗时 |
|---|---|---|---:|---|---:|---:|---:|---:|---:|---:|
| 40k | `fastcheck/CACstar13_stage1_40k.pt` | 8 / 40,048 | `2661a0b340ff8f00eec19ebd9d8afcb2d3a25f18088f4bbc4884dcce3fc0b100` | **67.786** | 66.36 | **+1.426 pp** | 66.183 | 53.050 | 2,199.2 s |
| 80k | `fastcheck/CACstar13_stage1_80k.pt` | 16 / 80,096 | `a0e1078d5825bf6f1082c92022ac192558897d3df930408cac2c1880d14a8834` | **71.010** | 70.31 | **+0.698 pp** | 69.682 | 57.805 | 2,183.4 s |

> v1.1 停跑线为「比 A13 同检查点低 >1.5 pp」：40k `<64.86%`、80k `<68.81%`；两次均远高于阈值，未触发停跑。

---

## 5. 阶段二：5 轮 anchored 微调轨迹

| epoch | global_step | mean loss | `val_2000` S0 (%) | 累计耗时 (s) |
|---:|---:|---:|---:|---:|
| 1 | 5,006 | 0.6741 | 71.245 | 3,381.8 |
| 2 | 10,012 | 0.6720 | 70.716 | 6,766.0 |
| 3 | 15,018 | 0.6708 | 70.722 | 10,173.7 |
| 4 | 20,024 | 0.6693 | 71.005 | 13,576.7 |
| **5（固定交付）** | **25,030** | **0.6690** | **71.241** | **16,986.4** |

---

## 6. v1.2 终值评测（全量 `val_19661`，含直接 SCG）

**评测协议**：`eval_single_fast_2c1.py --data-root <160k>`；`split=validation`、`official_test_accessed=false`；耗时 1,715.35 s。

| 场景 | forest macro F1 (%) |
|---|---:|
| S0（clean） | **70.522** |
| S1 | 69.874 |
| S2 | 68.942 |
| S3 | 68.983 |
| **F_cloud（S1–S3 平均）** | **69.266** |

| v1.2 汇报项 | 结果 | 判定 |
|---|---:|---|
| **ΔS0 vs A13** | **+0.49 pp**（A13 70.032%） | CAC* standalone 高于 A13 |
| **F_cloud vs 58.5** | 69.266% | ✅ 通过 |
| **F_cloud vs A+R_160k + 1.5 pp** | — | ⏳ 待 A+R_160k |
| **SCG（直接，v1.2 补测）** | **65.226%**（4,989 blocks、19,661 samples、`passed=true`） | ✅ ≥ 52.0 |

> 说明：按 v1.2，`160k CAC* standalone` 定位为云专家/消融；终值允许 S0 低于 A，本次实际 **+0.49 pp**。直接 SCG 由 `eval_scg_single_2c2.py` 以 `epoch_5.pt` 在 GPU 上补测，对应 `scg/CACstar13_ep5/scg_interface_check.json`。

---

## 7. 下游用途

1. **阮业诚（Track 2 `seed 13` 路由评测）**：用本 `epoch_5.pt` + `A13/best.pt` 在 CPU 上跑 Track 2 路由评测（按计划 ~33 分钟），核对干净误路由率与云漏检率。
2. **我方主表**：CAC*13 完成后已自动进入 **A14**（2026-12-08 15:47 UTC 首次启动；16:27 UTC 按 v1.2 重启），随后 `CAC*14 → A15 → CAC*15`。
3. **对照用途**：CAC*13 为 2C-2 锁死配方的 160k 复现；与 A13、Adapter13 共同构成 seed 20261113 的三个主模型。

---

## 8. 合规声明

- 所有训练/评测清单均为 **`split=validation`**，`official_test_accessed=false`。
- **`test_20148` 全程未触碰、未读取**。
- 所有产物写入专属目录 `/home/ubuntu/paper1-v72/step3_160k_gaohui/`；`/opt/dlami/nvme` 仅作只读数据源。

---

## 9. 文件清单与同步状态

**GPU-A 远程**：
- `train/CACstar13_stage1/`：`best.pt`（`040dd4cd…`）、`epoch_{23,24,25}.pt`、`run_summary.json`
- `train/CACstar13_ft/`：`epoch_5.pt`（正式权重）、`last.pt`、`epoch_{1..5}.pt`、`ft_summary.json`
- `handoff/CACstar13_handoff.json`、`handoff/CACstar13_handoff.md`
- `eval/CACstar13_ep5/`：`eval_summary.json`、`scene_summary.csv`、`metrics.csv`、`block_confusions.csv`
- `scg/CACstar13_ep5/`：`scg_interface_check.json`（直接 SCG，65.226%）、block 结果
- `fastcheck/CACstar13_stage1_{40k,80k}.{pt,json}`
- `pipeline/reports/CACstar13_report.json`（含 SCG=65.226%）
