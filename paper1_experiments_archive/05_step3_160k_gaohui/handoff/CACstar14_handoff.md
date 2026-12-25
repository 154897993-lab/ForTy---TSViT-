# 160k 模型正式交接单：CACstar14（详细版）

> **机器可读回执**：`CACstar14_handoff.json`（SHA-256 `2390afbdf055e6d1c001ac564620146fd0044870ce944764276ae81fadde7f60`）。本 MD 为面向人工交接的详细版，权重与哈希以 JSON 为准。

## 0. 结论摘要

- **CACstar14（160k，seed 20261114，锁死 2C-2 配方）已完成**：阶段一 25 轮（Clean-BN + α=0.2, λ=1.0）+ 阶段二 5 轮 Clean-Anchored 微调（固定取 `epoch_5.pt`，不做 BN 重校准）。
- **阶段一末三轮全量选模**（`val_19661`、clean S0）：ep23 69.896%、ep24 69.940%、**ep25 70.243%（选中）**；`CACstar14_stage1/best.pt` SHA `23e44988…`。
- **阶段二固定交付权重 `epoch_5.pt`**：SHA-256 `a9d51b2538601b5b73b4153eebf1d9a39ec491d5f783d1dab3d7e5db4fda4678`，23,734,675 B，epoch 5、global_step 25,030。
- **40k / 80k 快检均通过 v1.5.1 的 A14 相对口径**：S0 **67.129% / 70.653%**，相对 A14 同检查点 **−0.969 / +0.529 pp**；对应阈值 `66.598% / 68.624%` 均未触发停跑。
- **阶段一耗时**：25 轮 / 125,150 步，`run_summary` 墙钟 **92,997.9 s ≈ 25 h 50 m**（0.727 s/step；含 2026-12-10 实例重启后的续跑段，不含约 30 分钟停机）。
- **阶段二耗时**：5 轮 / 25,030 步，**16,651.5 s ≈ 4 h 37 m 31 s**（0.665 s/step）；mean loss 0.6736 → 0.6686。
- **评测状态（v1.5）**：GPU-A 不跑最终全量评测；`epoch_5.pt` 的 `val_19661` S0/S1–S3/SCG、`ΔS0 vs A14`、`F_cloud` 等均由**阮业诚 GPU-B** 负责。
- **阶段一权重另单交接**：`CACstar14_stage1_handoff.{json,md}`（`epoch_25.pt`，SHA `daf4a887…`），供 seed14 条件触发评测。
- **暂停项**：`Adapter14` 保持暂停，严禁启动。

---

## 1. 权重文件与校验

| 项 | 值 |
|---|---|
| 模型 ID | `CACstar14` |
| 负责人 | 高辉（GPU-A，`ubuntu@184.73.81.241`） |
| 训练组 / 种子 | `CAC` / `20261114` |
| 交接时间（UTC） | `2026-12-10T18:11:36+00:00` |
| 权重路径（GPU-A） | `/home/ubuntu/paper1-v72/step3_160k_gaohui/train/CACstar14_ft/epoch_5.pt` |
| **epoch_5.pt SHA-256** | `a9d51b2538601b5b73b4153eebf1d9a39ec491d5f783d1dab3d7e5db4fda4678` |
| 文件大小 | 23,734,675 B（23.73 MB） |
| 固定 epoch / global_step | **5 / 25,030** |
| 阶段一选中权重 | `train/CACstar14_stage1/best.pt`，SHA-256 `23e44988151e5bcc21f5dd79d540f332ef463cc39ced8ef871e0378bd0d8c4ae`（epoch 25，全量 S0 70.243%） |
| 阶段一必交 `epoch_25.pt` | SHA-256 `daf4a887f4dd8b0dc5558f37b266ac8d282b1c54bfeb2cd6c9223452501ac3e5`（23,733,551 B，epoch 25 / step 125,150） |
| 锚点权重 | `train/A14/best.pt`，SHA-256 `ab4985d937aa743f9309ef115526c1e0c42298a60a65babbdab1c04eec7a61f2`（A14 选中 epoch 25，全量 S0 70.110%） |
| 阶段一配方 | `Clean-BN`，`cloud_ce_weight=0.2`，`kl_weight=1.0`，25 轮 |
| 阶段二配方 | `alpha=0.1, lambda=1.0, gamma=0.5, mu=0.0`，lr `5e-5→1e-5`，5 轮 |

> **注意 1**：交接单 JSON 的 `final_epoch=5` 为阶段二固定末轮；按指令书**严禁挑模**，直接取 `epoch_5.pt`。
> **注意 2**：阶段一 `best.pt` 的 SHA 与 `epoch_25.pt` 候选 SHA 不同——`best.pt` 是在选中 epoch 权重基础上重新签入选模 provenance 后的正式副本，属预期行为（与 A13/A14/CACstar13 一致）。
> **注意 3**：`epoch_5.pt` 是**阶段二最终交付权重**；阶段一 `best.pt` 只作为阶段二初始化，不单独作为最终模型交付（阶段一另有 `CACstar14_stage1_handoff`）。

---

## 2. 训练配置与命令（锁死 2C-2 配方，未改动）

### 2.1 阶段一（25 轮，Clean-BN + α=0.2，λ=1.0）

| 参数 | 值 |
|---|---|
| group / seed | `CAC` / `20261114` |
| epochs | **25** |
| batch / eval batch / workers | 32 / 32 / 4（训练 `pin_memory=False`） |
| precision / base channels | `float32` / 16 |
| lr / lr_min / warmup | `1e-3` → `1e-5`，1.0 epoch |
| weight decay / grad clip | `0.0` / `10.0` |
| KL warmup | 2.0 epoch |
| clean-bn / cloud-ce / kl | `true` / `0.2` / `1.0` |
| 数据 | `train_parent.csv`（160,191 行）、`storage=tar_npz`、`scale=reflectance` |
| 确定性 | `deterministic=true` |
| 实际耗时 | **92,997.9 s ≈ 25 h 50 m**；0.727 s/step（纯计算 0.273 s） |
| 峰值显存 | 1,863.70 MiB allocated / 2,450.00 MiB reserved |

```bash
PYTHONUNBUFFERED=1 $PY $W/repo/train_v72.py \
  --group CAC --seed 20261114 --output $W/train/CACstar14_stage1 \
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

> 2026-12-10 05:34 UTC 实例重启后，驱动器对同一目录追加 `--resume` 续跑；`resume_loaded` 事件显示 `loaded_epoch=17, next_epoch=18, global_step=85102, provenance_verified=true`。

### 2.2 阶段二（5 轮 Clean-Anchored 微调，固定 `epoch_5.pt`）

| 参数 | 值 |
|---|---|
| init / anchor | 阶段一 `best.pt` / **A14 `best.pt`** |
| epochs / lr | **5** / `5e-5` → `1e-5` |
| alpha / lambda / gamma / mu | `0.1` / `1.0` / `0.5` / `0.0` |
| batch / workers | 32 / 4 |
| 实际耗时 | **16,651.5 s ≈ 4 h 37 m 31 s**；0.665 s/step |
| 轨迹 | mean loss 0.673640 → 0.671729 → 0.670362 → 0.669645 → **0.668554** |

```bash
PYTHONUNBUFFERED=1 $PY $W/scripts/train_anchored_160k.py \
  --init-ckpt $W/train/CACstar14_stage1/best.pt \
  --anchor-ckpt $W/train/A14/best.pt \
  --output $W/train/CACstar14_ft \
  --seed 20261114 --epochs 5 --lr 5e-5 --lr-min 1e-5 \
  --alpha 0.1 --lam 1.0 --gamma 0.5 --mu 0.0 \
  --batch-size 32 --workers 4 --device cuda:0 --log-every 200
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

## 4. 阶段一：末三轮选模、40k/80k 快检与重启续跑

### 4.1 末三轮全量选模（`val_19661`，clean S0）

| epoch | 全量 S0 (%) | 候选 `epoch_N.pt` SHA-256 |
|---:|---:|---|
| 23 | 69.896 | `20cdf55fc5ff85575015d629b0db6cf514ecc26d877fe81b0820defce0f02383` |
| 24 | 69.940 | `fbe413d2fca31b7cfe9e37b0e3093ab5fa7ae360707b43766529f866598124b9` |
| **25（选中）** | **70.243** | `daf4a887f4dd8b0dc5558f37b266ac8d282b1c54bfeb2cd6c9223452501ac3e5` |

**选模规则**：末三轮（ep23/24/25）在完整 `validation_manifest.csv`（19,661 瓦片、clean S0、forest macro F1）上评测，取 S0 最高者；并列取更早 epoch。本次 ep25 最高，选中 ep25；`best.pt` SHA `23e44988…`。

### 4.2 40k / 80k 快检（`val_2000`，CPU，A14 相对口径）

| 目标 | 快检时点（UTC） | 检查点 | epoch / step | 检查点 SHA-256 | S0 (%) | A14 同检查点 (%) | Δ | F_cloud (%) | S0_planted (%) | 耗时 |
|---|---|---|---|---:|---|---:|---:|---:|---:|---:|---:|
| 40k | 2026-12-09 19:22→19:45 | `fastcheck/CACstar14_stage1_40k.pt` | 8 / 40,048 | `04cb4f93116f55429759a168e3bba773f118db387a44d85df4b67daf74ad007f` | **67.129** | 68.098 | **−0.969 pp** | 66.312 | 51.607 | 1,391.3 s |
| 80k | 2026-12-10 03:52→04:14 | `fastcheck/CACstar14_stage1_80k.pt` | 16 / 80,096 | `bf0450b06f96481112729501ecf175bbceb8a0af72c7ea8b557a2f9d06625f7e` | **70.653** | 70.124 | **+0.529 pp** | 70.075 | 56.347 | 1,347.6 s |

**规则适用（2026-12-09 11:30 UTC 用户修正）**：CAC*14 快检**不再以 A13 的 66.36/70.31 为参照**，改为对标 **A14 的 68.098/70.124**；同检查点低于 A14 超过 1.5 pp（即 40k `<66.598%`、80k `<68.624%`）→ 停跑并报告。两次快检均高于阈值（余量 +0.531 / +2.029 pp），未触发停跑，训练正常继续。

### 4.3 实例重启与断点续跑

- 阶段一于 **2026-12-09 11:14:14 UTC** 启动（seed 20261114，25 轮）。
- 2026-12-10 约 **05:04 UTC** 实例重启，训练中断；`last.pt` 保存于 **epoch 17 / step 85,102**（重启前日志已跑到 ep18 step 85,800，故 ep18 约 700 步需重跑）。
- **05:34 UTC** 驱动器重启并对同一目录 `--resume`；`resume_loaded` 校验 `provenance_verified=true`，数据/云引擎/清单哈希全部一致。
- **13:33:56 UTC** 阶段一完成，`run_summary` 墙钟 92,997.9 s（含重启前段；不含约 30 分钟停机）；训练共 25 轮 / 125,150 步。

**耗时拆分**：数据加载 56,766.4 s、前向/反传 34,218.3 s、validation 1,871.0 s、监控验证 902.4 s、选模 968.6 s、checkpoint 2.6 s；总墙钟 92,997.9 s；单步总耗时 0.727 s（纯计算 0.273 s）。

---

## 5. 阶段二：5 轮 anchored 微调轨迹

| epoch | global_step | mean loss | 落盘时间（UTC，约） |
|---:|---:|---:|---|
| 1 | 5,006 | 0.673640 | 2026-12-10 14:29 |
| 2 | 10,012 | 0.671729 | 2026-12-10 15:24 |
| 3 | 15,018 | 0.670362 | 2026-12-10 16:20 |
| 4 | 20,024 | 0.669645 | 2026-12-10 17:16 |
| **5（固定交付）** | **25,030** | **0.668554** | **2026-12-10 18:11** |

**阶段二说明**：`train_anchored_160k.py` 以阶段一 `best.pt` 初始化、以 A14 `best.pt` 为 anchor；按指令书固定取第 5 轮 `epoch_5.pt`，**严禁挑模**，不做 BN 重校准。阶段二总耗时 16,651.5 s（4 h 37 m 31 s），平均 0.665 s/step。

---

## 6. v1.5 评测分工与下游用途

1. **最终评测归阮业诚 GPU-B**：`CACstar14_ft/epoch_5.pt` 的全量 `val_19661` 评测（S0、S1–S3、F_cloud、SCG 4,989 blocks）、第一层双维扫描与终评均由阮侧承接；GPU-A 不跑最终 eval/SCG。本文不提供 `epoch_5.pt` 的最终 S0/F_cloud/SCG 数值，避免与阶段一选模值混淆。
2. **判定口径**：`CAC*14` 的 `ΔS0` 以 **A14 自身**为分母（A14 全量 S0 70.110%）；`F_cloud` 对照 58.5% 与 `A+R_160k +1.5 pp`；`SCG ≥ 52.0%`；主表严格锁 `(0.4, 0.6)`，不混 Protocol-Rand。
3. **阶段一权重交接**：`handoff/CACstar14_stage1_handoff.{json,md}`（`epoch_25.pt`，SHA `daf4a887…`）已单独交付，供 seed14 条件触发评测；`CACstar14_stage1/epoch_23/24/25.pt` 与 `run_summary.json` 全部保留。
4. **三种子关系**：CAC*14 与 CAC*13/CAC*15 共同构成三种子 CAC* 表；A14 与 A13/A15 为对应纯 A 参考。CAC*14 的快检参照为 A14（68.098/70.124），不再使用 A13 的 66.36/70.31。
5. **暂停项**：`Adapter14` 保持暂停，严禁启动；`test_20148` 保持封存。

---

## 7. 合规声明

- 所有训练/选模/评测清单均为 **`split=validation`**，`official_test_accessed=false`。
- **`test_20148` 全程未触碰、未读取**；开盒需阮业诚核对封存状态并由组长书面指令后统一进行。
- 所有产物写入专属目录 `/home/ubuntu/paper1-v72/step3_160k_gaohui/`；`/opt/dlami/nvme` 仅作只读数据源，未写入权重或日志。
- 40k/80k 快检在训练同卡期间以 `--device cpu` 运行（`pin_memory=False`、`workers=4`），未与训练争用 GPU。

---

## 8. 文件清单与同步状态

**GPU-A 远程**（`/home/ubuntu/paper1-v72/step3_160k_gaohui/`）：
- `train/CACstar14_stage1/`：`best.pt`（`23e44988…`）、`last.pt`、`epoch_{23,24,25}.pt`、`run_summary.json`
- `train/CACstar14_ft/`：`epoch_5.pt`（正式权重，`a9d51b25…`）、`last.pt`、`epoch_{1..5}.pt`、`ft_summary.json`
- `handoff/CACstar14_handoff.json`（SHA `2390afbd…`）、`handoff/CACstar14_handoff.md`（本文件）
- `handoff/CACstar14_stage1_handoff.json`（SHA `e89d1b03…`）、`handoff/CACstar14_stage1_handoff.md`（SHA `cd06d2a7…`）
- `fastcheck/CACstar14_stage1_40k.{pt,json}`、`fastcheck/CACstar14_stage1_80k.{pt,json}`、`fastcheck/CACstar14_stage1_watcher.log`
- `logs/CACstar14_stage1.log`、`logs/CACstar14_ft.log`

**本地已同步**（`D:\zzzzz\Chong\第二周\项目工作区\step3_160k_gaohui\`，均与远程 SHA 一致）：
- `handoff/CACstar14_handoff.json`（SHA `2390afbd…`）、`handoff/CACstar14_handoff.md`（本文件）
- `handoff/CACstar14_stage1_handoff.json`（SHA `e89d1b03…`）、`handoff/CACstar14_stage1_handoff.md`（SHA `cd06d2a7…`）
- `train/CACstar14_stage1/run_summary.json`（SHA `cfb88781…`）
- `train/CACstar14_ft/ft_summary.json`（SHA `e6624a6a…`）
- `fastcheck/CACstar14_stage1_40k.json`（SHA `d3fd32f9…`）、`fastcheck/CACstar14_stage1_80k.json`（SHA `faa923df…`）
- `pipeline/PIPELINE_STATUS.json`
