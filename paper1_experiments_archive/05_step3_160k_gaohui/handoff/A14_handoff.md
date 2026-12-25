# 160k 模型正式交接单：A14（详细版）

> **机器可读回执**：`A14_handoff.json`（SHA-256 `4e4b5106163040736242178369d0dbe24588dafcd0689cff71ce154daa6a4e35`）。本 MD 为面向人工交接的详细版，权重与哈希以 JSON 为准。

## 0. 结论摘要

- **A14（160k 纯 A，seed 20261114）已完成全部 25 轮训练**（125,150 步，5,006 步/轮）。正式连续训练段墙钟 **66,739.2 s ≈ 18 小时 32 分**（单步总耗时 0.517 s，纯计算 0.130 s）。
- **末三轮全量验证选模**（`val_19661`、clean S0）选中 **epoch 25**：S0 = **70.110%**（ep23 69.998%、ep24 69.941%）。相对 A13 的选中值 70.032% 高 **+0.08 pp**（仅作信息，不构成独立结论）。
- **正式权重 `best.pt`**：SHA-256 `ab4985d937aa743f9309ef115526c1e0c42298a60a65babbdab1c04eec7a61f2`，23,716,991 B（23.72 MB），payload epoch=25、global_step=125,150。
- **40k / 80k 快检均高于 v1.5 停跑线**：S0 **68.098% / 70.124%**，相对 A13 同检查点 **+1.738 / −0.188 pp**；对应 v1.5 阈值 `<64.86% / <68.81%` 分别有 +3.238 / +1.314 pp 余量。训练期间按 v1.1 用户口径（只记录并标注 vs A13，仅低于 3 pp 或 NaN/崩溃才停报）与 v1.2 `rule=none` 执行，未触发停跑，无 NaN / 崩溃。
- **下游用途**：作为 **CAC*14 阶段二 anchored 微调的锚点**（`--anchor-ckpt train/A14/best.pt`）；`CACstar14_stage1` 的 `epoch_25.pt` 将按 v1.5 额外生成 `CACstar14_stage1_handoff.{json,md}` 交阮业诚（seed14 条件触发）。
- **v1.5 分工**：A14 的全量评测（S0/S1–S3/SCG）由阮业诚 GPU-B 负责；GPU-A 只做训练与 40k/80k 快检。`Adapter14` 保持暂停，严禁启动。

---

## 1. 权重文件与校验

| 项 | 值 |
|---|---|
| 模型 ID | `A14` |
| 负责人 | 高辉（GPU-A，`ubuntu@184.73.81.241`） |
| 训练组 / 种子 | `A` / `20261114` |
| 交接时间（UTC） | `2026-12-09T11:00:20+00:00` |
| 权重路径（GPU-A） | `/home/ubuntu/paper1-v72/step3_160k_gaohui/train/A14/best.pt` |
| **best.pt SHA-256** | `ab4985d937aa743f9309ef115526c1e0c42298a60a65babbdab1c04eec7a61f2` |
| 文件大小 | 23,716,991 B（23.72 MB） |
| 选中 epoch / global_step | **25 / 125,150** |
| 训练实际完成 | 25 轮 / 125,150 步（`training_completed=true`） |
| 终端续跑检查点 | `train/A14/last.pt`（epoch 25，23,734,207 B） |
| 峰值显存 | 1,060.94 MiB allocated / 1,760.00 MiB reserved |

> **注意 1**：交接单 JSON 中的 `final_epoch=25` 指**被选中的权重 epoch**，也是训练实际末轮。
> **注意 2**：`best.pt` 的 SHA 与 `epoch_25.pt` 的候选 SHA（`5db04d9b…`）不同——`best.pt` 是在选中 epoch 权重基础上重新签入选模 provenance 后的正式副本，这是预期行为（与 A13 一致）。

---

## 2. 训练配置（锁定配方，未改动）

| 参数 | 值 |
|---|---|
| 协议 | `P1-v7.2`（`train_v72.py`，git `55aa0d5`） |
| group / seed | `A` / `20261114` |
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
  --group A --seed 20261114 --output $W/train/A14 \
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
- `2026-12-08T15:46:55Z` 首次启动（当时 v1.1 驱动，A14 快检线为 20k 相对线）。
- `2026-12-08T16:18Z` 因驱动切换 v1.2 中断，尚未完成第 1 轮（不产生可续跑 epoch 权重）。
- `2026-12-08T16:27:46Z` 从头重启，按 v1.2“快检只记录、不自动停”执行。
- `2026-12-09T11:00:20Z` 训练完成并出具交接单。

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
| 1 | 5,006 | 0.98 | 59.60 | — |
| 4 | 20,024 | 0.68 | 62.63 | — |
| 8 | 40,048 | 0.63 | 68.10 | — |
| 12 | 60,072 | 0.60 | 68.80 | — |
| 16 | 80,096 | 0.57 | 70.12 | — |
| 20 | 100,120 | 0.56 | 70.62 | — |
| 23 | 115,138 | 0.55 | 70.62 | 69.998 |
| 24 | 120,144 | 0.55 | 70.52 | 69.941 |
| **25（选中）** | **125,150** | **0.55** | **70.78** | **70.110** |

**选模规则**：末三轮（ep23/24/25）在完整 `validation_manifest.csv`（19,661 瓦片、clean S0、forest macro F1）上评测，取 S0 最高者；并列取更早 epoch。本次 ep25 最高，直接选中。

| epoch | 全量 S0 (%) | 候选 `epoch_N.pt` SHA-256 |
|---:|---:|---|
| 23 | 69.998 | `4e7274496b15c06dfdf14378d1ea91ddf295e60856434f6bdd75e8a98b0f818e` |
| 24 | 69.941 | `efbf24c8cf3d6b2583968df07e261a5e3e643aa0c8fdb5c88be1600815fe02e5` |
| **25（选中）** | **70.110** | `5db04d9bffe82626cd86913ddbd46337cc013713cbb4a9cdb38ca688fa17977c` |

**耗时拆分**：数据加载 48,449.3 s、前向/反传 16,286.9 s、validation 1,858.6 s、监控验证 866.8 s、选模 991.8 s、checkpoint 2.8 s；总墙钟 66,739.2 s；单步总耗时 0.517 s（纯计算 0.130 s）。

---

## 5. 40k / 80k 中间检查点（快检）

| 目标 | 快检完成（UTC） | 检查点（GPU-A） | epoch / step | 检查点 SHA-256 | S0 (%) | F_cloud (%) | S0_planted (%) | 评测耗时 | 对 A13 Δ |
|---|---|---|---|---:|---|---:|---:|---:|---:|---:|
| **40k** | 2026-12-08 22:40 | `fastcheck/A14_40k.pt` | 8 / 40,048 | `3d00f0deff41e8cd59fdbd554d3d6e1ea290cc0af5bd0b56c69f63c55f65fcb6` | **68.098** | 48.750 | 53.613 | 1,654.7 s | **+1.738 pp** |
| **80k** | 2026-12-09 04:34 | `fastcheck/A14_80k.pt` | 16 / 80,096 | `de0961e3f59464abc0c5628c2e62a1ff13339d94c952e22032c6ddd7c61d3a17` | **70.124** | 51.621 | 54.720 | 1,657.2 s | **−0.188 pp** |

**快检说明：**
- 数据为 `val_2000.csv`（2,000 瓦片），`fastcheck_160k.py` 以 **CPU** 运行（与训练共用 4 核，约 27–28 分钟/次），不占 GPU、不影响训练。
- `S0`：clean S0 forest macro F1；`F_cloud`：S1/S2/S3 × 云种子的平均 forest macro F1（纯 A 仅作信息记录，不适用 `<56` 停跑线）；`S0_planted`：S0 planted 类 F1。
- **规则适用**：A14 训练期间按 v1.1 用户口径（只记录轨迹并标注与 A13 差值；仅低于 3 pp 即 40k `<63.36%` / 80k `<67.31%`，或 NaN/崩溃才停报）与 v1.2 `rule=none` 执行；两检查点均未触发任何异常。若按 **v1.5** 的停跑线（40k `<64.86%`、80k `<68.81%`）复核，40k 余量 +3.238 pp、80k 余量 +1.314 pp，**同样通过**。
- 40k/80k 的 `.pt` 副本仅保留在 GPU-A（未同步本地，避免大权重传输）；对应 JSON 已同步本地。

---

## 6. 下游用途与依赖

1. **CAC*14 阶段二（5 轮 Clean-Anchored 微调）**：按 2C-2 锁死配方，以本 `best.pt` 作为 `--anchor-ckpt`；阶段一（`CACstar14_stage1`，seed 20261114）为独立 25 轮 Clean-BN 训练。
2. **v1.5 必交 stage1 权重**：`CACstar14_stage1/epoch_25.pt` 必须完整保留，并生成 `handoff/CACstar14_stage1_handoff.{json,md}` 交阮业诚；seed14 按条件触发评测（不无条件开跑）。
3. **三种子 A 参考**：A14 与 A13、A15 共同构成 160k 纯 A 的三种子参考；`CAC*14` 的 `ΔS0` 以 A14 自身为分母汇报，**40k/80k 快检对标 A14 的 68.098/70.124（阈值 66.598/68.624；低于 >1.5 pp 报告/停，2026-12-09 11:30 UTC 用户修正）**；`CAC*15` 按同原则使用 A15 自身快检值，不再回退到 A13 的 66.36/70.31。
4. **评测归属（v1.5）**：A14 的全量 `val_19661` 评测（S0/S1–S3/SCG）、第一层双维扫描与终评均由阮业诚 GPU-B 承接；GPU-A 不跑 A14 全量评测。
5. **暂停项**：`Adapter14` 保持暂停，严禁启动。

---

## 7. 合规声明

- 所有训练/评测清单均为 **`split=validation`**，`official_test_accessed=false`。
- **`test_20148` 全程未触碰、未读取**；开盒需阮业诚核对封存状态并由组长书面指令后统一进行。
- 所有产物写入专属目录 `/home/ubuntu/paper1-v72/step3_160k_gaohui/`；`/opt/dlami/nvme` 仅作只读数据源，未写入权重或日志。
- 主表严格锁定 `(0.4, 0.6)` 阈值，不混 Protocol-Rand。

---

## 8. 文件清单与同步状态

**GPU-A 远程**（`/home/ubuntu/paper1-v72/step3_160k_gaohui/`）：
- `train/A14/best.pt`（正式权重）、`train/A14/last.pt`（epoch 25 续跑检查点）、`train/A14/epoch_{23,24,25}.pt`（选模候选）、`train/A14/run_summary.json`（完整训练报告）
- `handoff/A14_handoff.json`（SHA `4e4b5106…`）、`handoff/A14_handoff.md`（本文件）
- `fastcheck/A14_40k.{pt,json}`、`fastcheck/A14_80k.{pt,json}`、`fastcheck/A14_watcher.log`
- `logs/A14.log`

**本地已同步**（`D:\zzzzz\Chong\第二周\项目工作区\step3_160k_gaohui\`）：
- `handoff/A14_handoff.json`（SHA `4e4b5106…`，与远程一致）、`handoff/A14_handoff.md`（本文件）
- `train/A14/run_summary.json`（SHA `37a7ab96…`，与远程一致）
- `fastcheck/A14_40k.json`（SHA `ea709a22…`）、`fastcheck/A14_80k.json`（SHA `2ca30351…`）
- `pipeline/PIPELINE_STATUS.json`
