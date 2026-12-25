# 160k 模型正式交接单：A15（详细版）

> **机器可读回执**：`A15_handoff.json`（SHA-256 `b2bd107cff3555ad96bfb90e16af84a0902c509e7ee4d548dd0bd3479953b229`）。本 MD 为面向人工交接的详细版，权重与哈希以 JSON 为准。

## 0. 结论摘要

- **A15（160k 纯 A，seed 20261115）已完成全部 25 轮训练**（125,150 步，5,006 步/轮）。墙钟 **69,172.3 s ≈ 19 小时 12 分 52 秒**（单步总耗时 0.535 s，纯计算 0.138 s）。
- **末三轮全量验证选模**（`val_19661`、clean S0）：ep23 **70.162%**、ep24 70.125%、ep25 70.129%，**选中 epoch 23**。
- **正式权重 `best.pt`**：SHA-256 `aa2c6d74cbfce9045035f0067aed244a20e20275c40e069dcd6654bad323c54d`，23,716,991 B（23.72 MB），payload epoch=23、global_step=115,138。
- **40k / 80k 快检按 A15 自身轨迹记录（record-only）**：S0 **65.464% / 70.397%**，F_cloud 40.426% / 42.736%；**不再与 A13/A14 比较，也不设自动停跑线**（2026-12-11 用户口径）。快检 JSON 无 `ref_model`/`delta` 字段。
- **下游用途**：作为 **CAC*15 阶段二 anchored 微调的锚点**（`--anchor-ckpt train/A15/best.pt`，即 epoch 23 权重）；`CACstar15_stage1` 的 `epoch_25.pt` 将按 v1.5 额外生成 `CACstar15_stage1_handoff.{json,md}` 交阮业诚（seed15 条件触发）。
- **v1.5 分工**：A15 的全量评测（S0/S1–S3/SCG）由阮业诚 GPU-B 负责；GPU-A 只做训练与 40k/80k 快检。`Adapter15` 保持暂停，严禁启动。

---

## 1. 权重文件与校验

| 项 | 值 |
|---|---|
| 模型 ID | `A15` |
| 负责人 | 高辉（GPU-A，`ubuntu@184.73.81.241`） |
| 训练组 / 种子 | `A` / `20261115` |
| 交接时间（UTC） | `2026-12-11T13:24:42+00:00` |
| 权重路径（GPU-A） | `/home/ubuntu/paper1-v72/step3_160k_gaohui/train/A15/best.pt` |
| **best.pt SHA-256** | `aa2c6d74cbfce9045035f0067aed244a20e20275c40e069dcd6654bad323c54d` |
| 文件大小 | 23,716,991 B（23.72 MB） |
| 选中 epoch / global_step | **23 / 115,138** |
| 训练实际完成 | 25 轮 / 125,150 步（`training_completed=true`） |
| 终端续跑检查点 | `train/A15/last.pt`（epoch 25，23,734,207 B） |
| 峰值显存 | 1,060.94 MiB allocated / 1,760.00 MiB reserved |

> **注意 1**：交接单 JSON 中的 `final_epoch=23` 指**被选中的权重 epoch**，不是训练轮数；训练本身完成了 25 轮。
> **注意 2**：`best.pt` 的 SHA 与 `epoch_23.pt` 的候选 SHA（`11247d2c…`）不同——`best.pt` 是在选中 epoch 权重基础上重新签入选模 provenance 后的正式副本，这是预期行为（与 A13/A14/CACstar13/CACstar14 一致）。
> **注意 3**：**CAC*15 的锚点是本 `best.pt`（epoch 23）**，不是 `epoch_25.pt`；阶段一 `epoch_25.pt` 另按 v1.5 单独交接。

---

## 2. 训练配置（锁定配方，未改动）

| 参数 | 值 |
|---|---|
| 协议 | `P1-v7.2`（`train_v72.py`，git `55aa0d5`） |
| group / seed | `A` / `20261115` |
| epochs | **25** |
| batch / eval batch | 32 / 32 |
| workers | 4（训练 loader `pin_memory=False`） |
| precision / base channels | `float32` / 16 |
| 优化器 | Adam，lr `1e-3` → `1e-5`，warmup 1.0 epoch，weight decay 0.0 |
| 梯度裁剪 | 10.0 |
| KL warmup | 2.0 epoch（纯 A 无云分支，实际不生效） |
| clean-bn / cloud-ce / kl | `false` / `1.0` / `1.0`（纯 A 配置） |
| 数据 | `--storage tar_npz --scale-mode reflectance --skip-sha256-check` |
| 训练数据根 | `/opt/dlami/nvme/p1-v73-160k-baselines/data_npz` |
| 确定性 | `deterministic=true` |

**启动命令（原文照录）：**

```bash
PY=/opt/dlami/nvme/paper1-v72-step1/chong-paper1/bin/python
W=/home/ubuntu/paper1-v72/step3_160k_gaohui
IN=/home/ubuntu/paper1-v72/step2a_seed20261113/inputs
DATA=/opt/dlami/nvme/p1-v73-160k-baselines/data_npz
PYTHONUNBUFFERED=1 $PY $W/repo/train_v72.py \
  --group A --seed 20261115 --output $W/train/A15 \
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

**启动时间线：**
- `2026-12-10T18:11:36Z` 启动训练（接续 CAC*14 完成后的 A15 阶段）。
- `2026-12-11T13:24:42Z` 训练完成并出具交接单（总墙钟约 19 h 13 m）。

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
| 1 | 5,006 | 1.00 | 57.44 | — |
| 4 | 20,024 | 0.68 | 62.94 | — |
| 8 | 40,048 | 0.63 | 65.46 | — |
| 12 | 60,072 | 0.59 | 68.57 | — |
| 16 | 80,096 | 0.57 | 70.40 | — |
| 20 | 100,120 | 0.56 | 70.45 | — |
| **23（选中）** | **115,138** | **0.55** | **70.71** | **70.162** |
| 24 | 120,144 | 0.55 | 70.83 | 70.125 |
| 25 | 125,150 | 0.55 | 70.83 | 70.129 |

**选模规则**：末三轮（ep23/24/25）在完整 `validation_manifest.csv`（19,661 瓦片、clean S0、forest macro F1）上评测，取 S0 最高者；并列取更早 epoch。本次 ep23 最高（70.162%），选中 ep23。

| epoch | 全量 S0 (%) | 候选 `epoch_N.pt` SHA-256 |
|---:|---:|---|
| **23（选中）** | **70.162** | `11247d2c3bdf0af6dd2854d3f3002c686ec8a14237507bbc1873744abe4fce53` |
| 24 | 70.125 | `ef372fff96c01e8101cb21ed0aeb99d3e29a25b45fc6c99d59e92d4ec316c2a5` |
| 25 | 70.129 | `ebfc402bec19c946e9a05741ff6e2bef5d964fecf16469833c3e5149cbcd9e9a` |

**耗时拆分**：数据加载 49,721.3 s、前向/反传 17,290.0 s、validation 1,991.7 s、监控验证 934.0 s、选模 1,057.7 s、checkpoint 2.8 s；总墙钟 69,172.3 s；单步总耗时 0.535 s（纯计算 0.138 s）。

---

## 5. 40k / 80k 中间检查点（快检，record-only）

| 目标 | 快检完成（UTC） | 检查点（GPU-A） | epoch / step | 检查点 SHA-256 | S0 (%) | F_cloud (%) | S0_planted (%) | 评测耗时 |
|---|---|---|---|---:|---|---:|---:|---:|---:|
| **40k** | 2026-12-11 00:40 | `fastcheck/A15_40k.pt` | 8 / 40,048 | `e4bfce7122f18a7321138e3e9794068b0cebefaaf721601fc80a2418cd3ae43b` | **65.464** | 40.426 | 51.639 | 1,736.5 s |
| **80k** | 2026-12-11 06:35 | `fastcheck/A15_80k.pt` | 16 / 80,096 | `9fb7c8fae3f2240645288089eb6e4de7021407a783757e7ee514cacdad46b900` | **70.397** | 42.736 | 55.941 | 1,206.3 s |

**规则适用（2026-12-11 用户口径）**：A15 的 40k/80k **只记录 A15 自身轨迹**，不比较 A13/A14、不设自动停跑线。两次快检 JSON 均**无 `ref_model` / `ref_S0` / `delta_vs_ref_pp` 字段**；40k 快检在旧 watcher（A13 参照）下完成，其历史 ref 字段已不参与任何判定，80k 由 record-only watcher 产出。快检以 `--device cpu` 运行（`pin_memory=False`、`workers=4`），不占 GPU、不影响训练。

---

## 6. 三种子 A 参考（信息性）

| 模型 | seed | 选中 epoch | 全量 `val_19661` S0 (%) | best.pt SHA-256 |
|---|---|---:|---:|---|
| A13 | 20261113 | 24 | 70.032 | `85b61bb9…a100098` |
| A14 | 20261114 | 25 | 70.110 | `ab4985d9…7a61f2` |
| **A15** | **20261115** | **23** | **70.162** | **`aa2c6d74…23c54d`** |

> 三种子 A 的全量 S0 极差约 0.13 pp，一致性良好。该表仅供信息参考；CAC*14 的 ΔS0 以 A14 自身为分母，CAC*15 的 ΔS0 以 A15 自身为分母，CAC*15 的 40k/80k 轨迹以 A15 自身快检值为参照。

---

## 7. 下游用途与依赖

1. **CAC*15 阶段二（5 轮 Clean-Anchored 微调）**：以本 `best.pt`（epoch 23）作为 `--anchor-ckpt`；阶段一 `CACstar15_stage1`（seed 20261115）为独立 25 轮 Clean-BN 训练，已于 **2026-12-11 13:24:43 UTC** 自动启动（训练 PID 124681，watcher 124682）。
2. **CAC*15 快检参照**：以 A15 自身轨迹 `40k 65.464% / 80k 70.397%` 为准，阈值 **40k 63.964% / 80k 68.897%**（A15 −1.5 pp）；低于阈值**只报告、不自动停**（v1.5 rule=report）。不再使用 A13 的 66.36/70.31 或 A14 的 68.098/70.124。
3. **v1.5 必交 stage1 权重**：`CACstar15_stage1/epoch_25.pt` 必须完整保留，并生成 `handoff/CACstar15_stage1_handoff.{json,md}` 交阮业诚；seed15 按条件触发评测。
4. **评测归属（v1.5）**：A15 的全量 `val_19661` 评测（S0/S1–S3/SCG）、第一层双维扫描与终评均由阮业诚 GPU-B 承接；GPU-A 不跑 A15 全量评测。
5. **暂停项**：`Adapter15` 保持暂停，严禁启动；`test_20148` 保持封存。

---

## 8. 合规声明

- 所有训练/选模/评测清单均为 **`split=validation`**，`official_test_accessed=false`。
- **`test_20148` 全程未触碰、未读取**；开盒需阮业诚核对封存状态并由组长书面指令后统一进行。
- 所有产物写入专属目录 `/home/ubuntu/paper1-v72/step3_160k_gaohui/`；`/opt/dlami/nvme` 仅作只读数据源，未写入权重或日志。
- 40k/80k 快检在训练同卡期间以 `--device cpu` 运行，未与训练争用 GPU。

---

## 9. 文件清单与同步状态

**GPU-A 远程**（`/home/ubuntu/paper1-v72/step3_160k_gaohui/`）：
- `train/A15/best.pt`（正式权重，`aa2c6d74…`）、`train/A15/last.pt`（epoch 25 续跑检查点）、`train/A15/epoch_{23,24,25}.pt`（选模候选）、`train/A15/run_summary.json`（完整训练报告）
- `handoff/A15_handoff.json`（SHA `b2bd107c…`）、`handoff/A15_handoff.md`（本文件）
- `fastcheck/A15_40k.{pt,json}`、`fastcheck/A15_80k.{pt,json}`、`fastcheck/A15_watcher.log`
- `logs/A15.log`

**本地已同步**（`D:\zzzzz\Chong\第二周\项目工作区\step3_160k_gaohui\`，与远程 SHA 一致）：
- `handoff/A15_handoff.json`（SHA `b2bd107c…`）、`handoff/A15_handoff.md`（本文件）
- `train/A15/run_summary.json`（SHA `06d6fc5f…`）
- `fastcheck/A15_40k.json`（SHA `02fc36f7…`）、`fastcheck/A15_80k.json`（SHA `82f1de76…`）
- `pipeline/PIPELINE_STATUS.json`
