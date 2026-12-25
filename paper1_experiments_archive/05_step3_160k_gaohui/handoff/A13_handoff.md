# 160k 模型正式交接单：A13（详细版）

> **机器可读回执**：`A13_handoff.json`（SHA-256 `960ab50d695b0476e985a88f1aaf98e5f134f8ef38fdcdae125d4dca21d69ddc`）。本 MD 为面向人工交接的详细版，权重与哈希以 JSON 为准。

## 0. 结论摘要

- **A13（160k 纯 A，seed 20261113）已完成全部 25 轮训练**（125,150 步，5006 步/轮，总墙钟 73,328.3 s ≈ 20 小时 22 分）。
- **末三轮全量验证选模**（`val_19661`、clean S0）选中 **epoch 24**：S0 = **70.032%**（ep23 69.477%、ep25 69.933%）。
- **正式权重 `best.pt`**：SHA-256 `85b61bb95665ae3a33ca4a67eb93a98fffc55611cbed0e9ac8061b642a100098`，23.72 MB，payload epoch=24、global_step=120,144。
- 40k / 80k 中间快检均通过停跑线（S0 66.360% / 70.312%），无停跑、无异常。
- 该权重已被下游 **Adapter13（Track 1 `M2_plus`）** 于 2026-12-06 08:42 UTC 自动读取启动（启动日志核验基座 SHA 一致）；并将作为 **CAC*13 阶段二 anchored 微调的锚点**。

---

## 1. 权重文件与校验

| 项 | 值 |
|---|---|
| 模型 ID | `A13` |
| 负责人 | 高辉（GPU-A，`ubuntu@184.73.81.241`） |
| 训练组 / 种子 | `A` / `20261113` |
| 交接时间（UTC） | `2026-12-06T08:41:13+00:00` |
| 权重路径（GPU-A） | `/home/ubuntu/paper1-v72/step3_160k_gaohui/train/A13/best.pt` |
| **best.pt SHA-256** | `85b61bb95665ae3a33ca4a67eb93a98fffc55611cbed0e9ac8061b642a100098` |
| 文件大小 | 23,716,991 B（23.72 MB） |
| 选中 epoch / global_step | **24 / 120,144** |
| 训练实际完成 | 25 轮 / 125,150 步（`training_completed=true`） |
| 终端续跑检查点 | `train/A13/last.pt`（epoch 25，23,734,207 B） |

> **注意 1**：交接单 JSON 中的 `final_epoch=24` 指**被选中的权重 epoch**，不是训练轮数；训练本身完成了 25 轮。
> **注意 2**：`best.pt` 的 SHA 与 `epoch_24.pt` 的候选 SHA（`26fd7c50…`）不同——`best.pt` 是在选中 epoch 权重基础上重新签入选模 provenance 后的正式副本，这是预期行为。

---

## 2. 训练配置（锁定配方，未改动）

| 参数 | 值 |
|---|---|
| 协议 | `P1-v7.2`（`train_v72.py`，git `55aa0d5`） |
| group / seed | `A` / `20261113` |
| epochs | **25** |
| batch / eval batch | 32 / 32 |
| workers | 4（训练 loader `pin_memory=False`） |
| precision / base channels | `float32` / 16 |
| 优化器 | Adam，lr `1e-3` → `1e-5`，warmup 1.0 epoch，weight decay 0.0 |
| 梯度裁剪 | 10.0 |
| KL warmup | 2.0 epoch（纯 A 无云分支，实际不生效） |
| 数据 | `--storage tar_npz --scale-mode reflectance --skip-sha256-check` |
| 训练数据根 | `/opt/dlami/nvme/p1-v73-160k-baselines/data_npz` |
| 确定性 | `deterministic=true` |
| 峰值显存 | 1,060.94 MiB allocated / 1,760.00 MiB reserved |

**启动命令（原文照录）：**

```bash
PY=/opt/dlami/nvme/paper1-v72-step1/chong-paper1/bin/python
W=/home/ubuntu/paper1-v72/step3_160k_gaohui
IN=/home/ubuntu/paper1-v72/step2a_seed20261113/inputs
DATA=/opt/dlami/nvme/p1-v73-160k-baselines/data_npz
PYTHONUNBUFFERED=1 $PY $W/repo/train_v72.py \
  --group A --seed 20261113 --output $W/train/A13 \
  --device cuda:0 --precision float32 --base-channels 16 \
  --train-manifest $IN/train_parent.csv \
  --monitor-val-manifest $IN/val_2000.csv \
  --select-val-manifest $IN/validation_manifest.csv \
  --norm-stats $IN/norm_stats.json \
  --data-root $DATA --storage tar_npz --scale-mode reflectance --skip-sha256-check \
  --epochs 25 --batch-size 32 --eval-batch-size 32 --workers 4 \
  --lr 0.001 --lr-min 1e-5 --lr-warmup-epochs 1.0 --weight-decay 0.0 --grad-clip-norm 10.0 \
  --kl-warmup-epochs 2.0 --kl-warmup-mode epoch --log-every 200
```

---

## 3. 数据与哈希（训练/评测全程只读）

| 文件 | 行数 | SHA-256 |
|---|---:|---|
| `train_parent.csv`（训练清单） | 160,191 | `aa0adf990bd9f1fed917202e781b996ac98451fa9da7d9463dc51f5abe79270e` |
| `val_2000.csv`（逐轮监控 + 40k/80k 快检） | 2,000 | `17119879c9bbc2975885c1f46a20334c1c6f90e6be0b7d284d350a39e212c2d8` |
| `validation_manifest.csv`（末三轮选模，19,661） | 19,661 | `9e9f41aa8b3777654bf44f20ea3abecd3e509706541ea4ed33e8caef7ed24ac3` |
| `norm_stats.json` | — | `bbe9370b99efc208be45b0b609eacc99093e1a6d633f2d8caeeb7e158023d6a0` |
| `cloud_haze_v2.py`（冻结云引擎） | — | `19b34161d244cd5c29e669d09a9b7f1e434d1cd7355f6edcad882312cccb81da` |

---

## 4. 训练轨迹（关键 epoch）

| epoch | global_step | mean loss | `val_2000` S0 F1 (%) | 全量 `val_19661` 选模 S0 (%) |
|---:|---:|---:|---:|---:|
| 1 | 5,006 | 1.02 | 57.23 | — |
| 4 | 20,024 | 0.68 | 61.99 | — |
| 8 | 40,048 | 0.63 | 66.36 | — |
| 12 | 60,072 | 0.60 | 69.83 | — |
| 16 | 80,096 | 0.57 | 70.31 | — |
| 20 | 100,120 | 0.56 | 70.38 | — |
| 23 | 115,138 | 0.55 | 70.37 | 69.477 |
| **24（选中）** | **120,144** | **0.55** | **70.91** | **70.032** |
| 25 | 125,150 | 0.55 | 70.64 | 69.933 |

**选模规则**：末三轮（ep23/24/25）在完整 `validation_manifest.csv`（19,661 瓦片、clean S0、forest macro F1）上评测，取 S0 最高者；并列取更早 epoch。

| epoch | 全量 S0 (%) | 候选 `epoch_N.pt` SHA-256 |
|---:|---:|---|
| 23 | 69.477 | `ee83654506392153177a7c47add52ee56296e627fdcf518451e71fb7fddd7401` |
| **24（选中）** | **70.032** | `26fd7c50fe843d76ce700f15db10b456cd747a4a35ed6437b85b3a3ebb7c764a` |
| 25 | 69.933 | `1eb916da30b98ef41160a5d2843fbb02a38f8b9b85c0ce55d9f7ef7cc96232f3` |

**耗时拆分**：数据加载 53,611.2 s（73.1%）、前向/反传 17,110.9 s（23.3%）、validation 2,447.3 s、监控验证 972.7 s、选模 1,474.5 s、checkpoint 2.3 s；总墙钟 73,328.3 s；单步总耗时 0.565 s（纯计算 0.137 s）。

---

## 5. 40k / 80k 中间检查点（快检）

| 目标 | 快检时点 | 检查点（GPU-A） | epoch / step | 检查点 SHA-256 | S0 (%) | F_cloud (%) | S0_planted (%) | 评测耗时 | 结果 |
|---|---|---|---|---:|---|---:|---:|---:|---:|---|
| **40k** | 2026-12-05 18:23→18:53 UTC | `fastcheck/A13_40k.pt` | 8 / 40,048 | `a2b8b44ad65d7a5d42ccac331285adf4c3197d831a00b38a097c4afe129abd85` | **66.360** | 43.221 | 51.171 | 1,789.0 s | ✅ 通过停跑线 |
| **80k** | 2026-12-06 00:38→01:08 UTC | `fastcheck/A13_80k.pt` | 16 / 80,096 | `2680c276ba36ac230009de751863ac1b9a4a9ecfd655f1bcd726261da42f4f17` | **70.312** | 44.981 | 55.553 | 1,815.7 s | ✅ 通过停跑线 |

**快检说明：**
- 数据为 `val_2000.csv`（2,000 瓦片），`fastcheck_160k.py` 在训练同卡期间以 **CPU** 运行（与训练共用 4 核，实际约 30 分钟/次），不占 GPU、不影响训练。
- `S0`：clean S0 forest macro F1；`F_cloud`：S1/S2/S3 × 云种子的平均 forest macro F1；`S0_planted`：S0 planted 类 F1。
- **停跑规则**：相对 20k A13 基线 64.090% 掉超 0.5 pp，即 `S0 < 63.59%`；两次快检均远高于阈值，**未触发停跑**。纯 A 的 `F_cloud` 仅作信息记录，不适用 `<56` 停跑线。
- 40k/80k 的 `.pt` 副本仅保留在 GPU-A（未同步本地，避免大权重传输）；对应 JSON 已同步本地。

---

## 6. 下游用途与依赖

1. **Adapter13（Track 1 `M2_plus`，seed 20261113）**：以本 `best.pt` 为 A 基座。已于 **2026-12-06 08:42 UTC** 自动启动，启动日志中 `a_checkpoint_sha256` 与交接 SHA 完全一致；配置 24 轮、120,144 步。
2. **CAC*13 阶段二（5 轮 Clean-Anchored 微调）**：按 2C-2 锁死配方，以本 `best.pt` 作为 `--anchor-ckpt`。
3. **对照/基线用途**：A13 为 seed 20261113 的 160k 纯 A 参考，用于 Track 1/Track 2 的 S0 保底与相对增益对比（20k 参考值为 S0 64.090%）。

---

## 7. 合规声明

- 所有训练/评测清单均为 **`split=validation`**，`official_test_accessed=false`。
- **`test_20148` 全程未触碰、未读取**；开盒需阮业诚核对封存状态并由组长书面指令后统一进行。
- 所有产物写入专属目录 `/home/ubuntu/paper1-v72/step3_160k_gaohui/`；`/opt/dlami/nvme` 仅作只读数据源。

---

## 8. 文件清单与同步状态

**GPU-A 远程**（`/home/ubuntu/paper1-v72/step3_160k_gaohui/`）：
- `train/A13/best.pt`（正式权重）、`train/A13/last.pt`（epoch 25 续跑检查点）、`train/A13/epoch_{23,24,25}.pt`（选模候选）、`train/A13/run_summary.json`（完整训练报告）
- `handoff/A13_handoff.json`、`handoff/A13_handoff.md`
- `fastcheck/A13_40k.{pt,json}`、`fastcheck/A13_80k.{pt,json}`、`fastcheck/A13_watcher.log`
- `logs/A13.log`

**本地已同步**（`D:\zzzzz\Chong\第二周\项目工作区\step3_160k_gaohui\`）：
- `handoff/A13_handoff.json`、`handoff/A13_handoff.md`（本文件）
- `train/A13/run_summary.json`
- `fastcheck/A13_40k.json`、`fastcheck/A13_80k.json`
- `pipeline/PIPELINE_STATUS.json`

