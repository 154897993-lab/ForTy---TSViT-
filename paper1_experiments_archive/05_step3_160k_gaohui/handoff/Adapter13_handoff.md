# 160k 模型正式交接单：Adapter13（详细版）

> **机器可读回执**：`Adapter13_handoff.json`（SHA-256 `835f9c8a4ad811ccb9a35c957e11212f07ddd50a7020e6202d35efeb6276fde1`）。本 MD 为面向人工交接的详细版，权重与哈希以 JSON 为准。

## 0. 结论摘要

- **Adapter13（Track 1 `M2_plus`，seed 20261113，160k）已完成全部 24 轮训练**（120,144 步，总墙钟 78,796 s ≈ 21 小时 53 分）。
- **T46 首评（固定末轮 `epoch_24.pt`）三项全过（PASS_ALL = true）**：
  - **S0 = 70.032%**（A13 = 70.032%，**ΔS0 = 0.0 pp**，门槛 ≥ −0.10 pp）；
  - **F_cloud = 66.739%**（门槛 ≥ 58.5%）；
  - **SCG = 62.626%**（门槛 ≥ 52.0%，4,989 blocks 校验通过）。
- **正式权重 `epoch_24.pt`**：SHA-256 `35a91d84b60a059bda2c4096d166f52a2cf49aa8915c450134bffaf9eaaa8353`，9.54 MB，epoch 24、global_step 120,144。
- **分流结论**：按任务书，Track 1 seed13 过线 → **阮业诚可继续跑 Adapter14/15**；我方主表继续 `CAC*13 → A14 → CAC*14 → A15 → CAC*15`（当前 CAC*13 训练中）。
- 附加门禁 `F_cloud ≥ A+R_160k + 1.5 pp` **待 A+R_160k 产出后追加判定**。

---

## 1. 权重文件与校验

| 项 | 值 |
|---|---|
| 模型 ID | `Adapter13` |
| 负责人 | 高辉（GPU-A，`ubuntu@184.73.81.241`） |
| 训练组 / 种子 | `GatedAdapter` / `20261113` |
| 交接时间（UTC） | `2026-12-07T07:51:50+00:00` |
| 权重路径（GPU-A） | `/home/ubuntu/paper1-v72/step3_160k_gaohui/train/Adapter13/epoch_24.pt` |
| **epoch_24.pt SHA-256** | `35a91d84b60a059bda2c4096d166f52a2cf49aa8915c450134bffaf9eaaa8353` |
| 文件大小 | 9,541,865 B（9.54 MB） |
| 固定 epoch / global_step | **24 / 120,144** |
| 训练模式 | `multiscale_plus`，`head_residual=false` |
| A 基座 | `train/A13/best.pt`，SHA-256 `85b61bb95665ae3a33ca4a67eb93a98fffc55611cbed0e9ac8061b642a100098`（A13 选中 epoch 24） |
| 自适应门控 | `gate_hidden=64`，推理门限 `gate_threshold=0.0` |
| 载体格式 | v7.2 checkpoint（A backbone + M2_plus adapter），group=`GatedAdapter` |

> 交接单 JSON 的 `final_epoch=24` 即固定末轮；该模型按指令书**严禁挑模**，直接取 `epoch_24.pt` 评测。

---

## 2. 训练配置（锁定配方，未改动）

| 参数 | 值 |
|---|---|
| 协议 | `step2c3_frozen_a_gated_adapter_v1`（git `55aa0d5`） |
| mode / head_residual | `multiscale_plus` / `false` |
| seed / epochs | `20261113` / **24** |
| batch / workers | 32 / 4（`pin_memory=False`） |
| precision | `float32` |
| lr / lr_min | `1e-4` → `1e-5` |
| beta / lam | `1.0` / `1.0` |
| 梯度裁剪 | 10.0 |
| 保存策略 | `--save-epochs 24`（固定末轮） |
| 可训练参数 | 2,376,513 |
| A 基座 | A13 `best.pt`（SHA 见上） |
| 数据 | `train_parent.csv`（160,191 行）、`storage=tar_npz`、`scale=reflectance` |

**启动命令（原文照录）：**

```bash
PY=/opt/dlami/nvme/paper1-v72-step1/chong-paper1/bin/python
W=/home/ubuntu/paper1-v72/step3_160k_gaohui
PYTHONUNBUFFERED=1 $PY $W/scripts/train_adapter_160k.py \
  --a-checkpoint $W/train/A13/best.pt \
  --output $W/train/Adapter13 \
  --mode multiscale_plus --seed 20261113 \
  --epochs 24 --lr 1e-4 --lr-min 1e-5 --beta 1.0 --lam 1.0 \
  --batch-size 32 --workers 4 --grad-clip 10.0 --device cuda:0 \
  --save-epochs 24 --log-every 200
```

---

## 3. 数据与哈希（训练/评测全程只读）

| 文件 | 行数 | SHA-256 |
|---|---:|---|
| `train_parent.csv`（训练清单） | 160,191 | `aa0adf990bd9f1fed917202e781b996ac98451fa9da7d9463dc51f5abe79270e` |
| `val_2000.csv`（逐轮监控） | 2,000 | `17119879c9bbc2975885c1f46a20334c1c6f90e6be0b7d284d350a39e212c2d8` |
| `validation_manifest.csv`（全量首评，19,661） | 19,661 | `9e9f41aa8b3777654bf44f20ea3abecd3e509706541ea4ed33e8caef7ed24ac3` |
| `norm_stats.json` | — | `bbe9370b99efc208be45b0b609eacc99093e1a6d633f2d8caeeb7e158023d6a0` |
| `cloud_haze_v2.py`（冻结云引擎） | — | `19b34161d244cd5c29e669d09a9b7f1e434d1cd7355f6edcad882312cccb81da` |

---

## 4. 训练轨迹（关键 epoch）

| epoch | global_step | mean total | clean | ce_cloud | kl_cloud | g_clean | g_cloud | 累计耗时 (s) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 5,006 | 0.98 | 0.02 | 0.73 | 0.21 | 0.02 | 0.99 | 3,329.0 |
| 6 | 30,036 | 0.79 | 0.00 | 0.65 | 0.14 | 0.00 | 1.00 | 19,661.4 |
| 12 | 60,072 | 0.76 | 0.00 | 0.63 | 0.12 | 0.00 | 1.00 | 39,291.7 |
| 18 | 90,108 | 0.73 | 0.00 | 0.62 | 0.11 | 0.00 | 1.00 | 58,869.8 |
| 24 | 120,144 | 0.73 | 0.00 | 0.61 | 0.11 | 0.00 | 1.00 | 78,795.8 |

- **总墙钟**：78,796 s ≈ **21 h 53 m**；平均约 **0.656 s/step**、**54.7 min/epoch**。
- 门控学习正常：clean 视图 g→0、cloud 视图 g→1，训练过程稳定无 NaN。

---

## 5. T46 首评（v1.1 门禁）

**评测协议**：全量 `val_19661`、`split=validation`、`official_test_accessed=false`；gated eval 1,772.06 s；SCG 4,989 blocks。

### 5.1 S0 + S1–S3（gated）

| 场景 | forest macro F1 (%) |
|---|---:|
| S0（clean） | **70.032** |
| S1 | 67.929 |
| S2 | 65.286 |
| S3 | 67.003 |
| **F_cloud（S1–S3 平均）** | **66.739** |

### 5.2 门控统计（gate_stats）

| 项 | clean 视图 | cloud 视图 |
|---|---:|---:|
| g 均值 | 0.001425（0.14%） | 0.999783（99.98%） |
| 分位 | p95 = 0.000136 | p05 = 1.0 |
| 极值 | max ≈ 1.0 | min = 5.64e-05 |

逐场景平均 g：S0 `0.14%`；S1 三个云种子 `99.93%–99.94%`；S2/S3 三个云种子均 `99.9998%`。门控分离度良好。

### 5.3 SCG（跨引擎云图）

| 云种子 | forest macro F1 (%) |
|---|---:|
| 20261201 | 62.417 |
| 20261202 | 62.662 |
| 20261203 | 62.799 |
| **平均** | **62.626** |

SCG 版本 `0.4`，commit `d0787cbdc1b39a7976f89aa085f1430f3207eda6`；`passed=true`，4,989 blocks。

### 5.4 v1.1 过线判定

| 指标 | 实测 | v1.1 门槛 | 判定 |
|---|---:|---|---|
| **S0** | 70.032% | ΔS0 vs A13 ≥ −0.10 pp（A13 70.032% → 门槛 69.932%） | ✅ Δ = 0.0 pp |
| **F_cloud** | 66.739% | ≥ 58.5% | ✅ |
| **SCG** | 62.626% | ≥ 52.0% | ✅ |
| **PASS_ALL** | — | 三项全过 | ✅ **true** |
| 附加门禁 | — | F_cloud ≥ A+R_160k + 1.5 pp | ⏳ 待 A+R_160k |

---

## 6. 下游用途与分流结论

1. **分流结论**：Track 1 seed13 过线，按任务书 **阮业诚可继续跑 `Adapter14/15`**（我方随后会交 `A14/A15` 权重）。
2. **我方主表不停**：`CAC*13 → A14 → CAC*14 → A15 → CAC*15` 按计划继续；**CAC*13 已于 2026-12-07 07:54 UTC 启动**（25 轮）。
3. **参考用途**：Adapter13 为 seed 20261113 的 Track 1 `M2_plus` 代表模型；A13（70.032%）为同 seed 纯 A 基线。
4. **Track 2 路由评测**（阮，CPU）使用后续交付的 `CAC*13` 权重，不依赖本 Adapter13。

---

## 7. 合规声明

- 所有训练/评测清单均为 **`split=validation`**，`official_test_accessed=false`。
- **`test_20148` 全程未触碰、未读取**。
- 所有产物写入专属目录 `/home/ubuntu/paper1-v72/step3_160k_gaohui/`；`/opt/dlami/nvme` 仅作只读数据源。

---

## 8. 文件清单与同步状态

**GPU-A 远程**（`/home/ubuntu/paper1-v72/step3_160k_gaohui/`）：
- `train/Adapter13/epoch_24.pt`（正式权重）、`train/Adapter13/last.pt`、`train/Adapter13/train_summary.json`、`logs/Adapter13.log`
- `handoff/Adapter13_handoff.json`、`handoff/Adapter13_handoff.md`
- `eval/Adapter13_ep24/`：`eval_summary.json`、`gate_stats.json`、`scene_summary.csv`、`metrics.csv`、`block_confusions.csv`
- `scg/Adapter13_ep24/`：`scg_interface_check.json` 及 block 结果
- `pipeline/reports/Adapter13_gate.json`

**本地已同步**（`D:\zzzzz\Chong\第二周\项目工作区\step3_160k_gaohui\`）：
- `handoff/Adapter13_handoff.json`、`handoff/Adapter13_handoff.md`（本文件）
- `train/Adapter13/train_summary.json`
- `eval/Adapter13_ep24/eval_summary.json`、`gate_stats.json`、`scene_summary.csv`
- `scg/Adapter13_ep24/scg_interface_check.json`
- `pipeline/reports/Adapter13_gate.json`
