# G15（seed 20261115）交接单（详细版）

> **机器可读回执**：`G15_handoff.json`（SHA-256 `35d9831bf005683193e7aff1db0f1760d218864e2675772edddbff709e71a6b2`）。本 MD 为面向人工交接的详细版，权重与哈希以 JSON 为准。

## 0. 结论摘要

- **G15（160k G 组，seed 20261115）已完成全部 25 轮训练**（125,150 步，5,006 步/轮）。总墙钟 **82,038.6 s ≈ 22 小时 47 分 18.6 秒**（含 Spot 段 epoch 1–10 与 GPU-A 续训段 epoch 10–25）；峰值显存 **1125.9 MiB allocated / 1950.0 MiB reserved**。
- **末三轮全量验证选模**（`val_19661`、clean S0、forest macro F1）：ep23 **70.088%**、ep24 70.059%、ep25 69.917%，**选中 epoch 23**。
- **正式权重 `best.pt`**：SHA-256 `0ee4405aa7231d5252a1f6923e10f7766eddf2ab40edea17202dc0b964fc7480`，23,717,311 B（22.62 MB），payload epoch=23、global_step=115,138。
- **全量评测（val_19661）**：S0 **70.089%**、S1 60.196%、S2 47.758%、S3 51.811%、F_cloud **53.255%**、SCG **50.220%**（4989 blocks，passed=True）。
- **续训记录**：G15 首段在 Spot 训练至 epoch 10（S3 最后检查点 step 50,060），Spot 回收后于 2026-12-14T01:19:21Z 在 GPU-A 用 `--resume` 续训，2026-12-14T14:24:46Z 完成；`provenance_verified=true`。
- **定位**：G 组矩形擦除基线（预算匹配，v7.2 §4.1；无云叠加），不参与 `CAC*` 锚点；G15 是 Step 3 计划内最后一个模型。

---

## 1. 权重文件与校验

| 项 | 值 |
|---|---|
| 模型 ID | `G15` |
| 负责人 | 高辉（GPU-A，`ubuntu@184.73.81.241`） |
| 训练组 / 种子 | `G` / `20261115` |
| 交接时间（UTC） | 2026-12-14T15:15:14Z |
| 权重路径（GPU-A） | `/home/ubuntu/paper1-v72/step3_160k_gaohui/train/G15/best.pt` |
| **best.pt SHA-256** | `0ee4405aa7231d5252a1f6923e10f7766eddf2ab40edea17202dc0b964fc7480` |
| 文件大小 | 23,717,311 B（22.62 MB） |
| 选中 epoch / global_step | **23 / 115,138** |
| 训练实际完成 | 25 轮 / 125,150 步（`training_completed=true`） |
| 终端续跑检查点 | `train/G15/last.pt`（epoch 25，23,734,719 B，SHA `f5eb1db5f210565ae55d16bb5f7f225a0143316ae52ac50c36bb60f39a8c99c0`） |
| 峰值显存 | 1125.9 MiB allocated / 1950.0 MiB reserved |

| 候选权重 | SHA-256 | 文件大小 |
|---|---|---:|
| `epoch_23.pt`（选中候选） | `cd3a9a03dcd5da7d9b3db83fd914606fb9f0eca20c1b0921e23532b35e2e3d33` | 23,733,871 B |
| `epoch_24.pt` | `faac2014f74df8e84f716c339d92c7842f0e5521ac7c43d0057622aaaf15d342` | 23,733,871 B |
| `epoch_25.pt` | `3258c10436cfae406c17877a060afb07021347d673e21ae4a2ccf1763db4a17a` | 23,733,871 B |

> **注意 1**：交接单中的 `selected_epoch=23` 指**被选中的权重 epoch**，不是训练轮数；训练本身完成了 25 轮。
> **注意 2**：`best.pt` 的 SHA 与 `epoch_23.pt` 的候选 SHA（`cd3a9a03dcd5da7d9b3db83fd914606fb9f0eca20c1b0921e23532b35e2e3d33`）不同——`best.pt` 是在选中 epoch 权重基础上重新签入选模 provenance 后的正式副本，这是预期行为（与 A13/A14/A15/CACstar13/14/15 一致）。
> **注意 3**：`epoch_23.pt`、`epoch_24.pt`、`epoch_25.pt` 与 `last.pt` 均完整保留，便于复算与留档。

---

## 2. 训练配置（锁定配方，未改动）

| 参数 | 值 |
|---|---|
| 协议 | `P1-v7.2`（`train_v72.py`，git `55aa0d5`） |
| group / seed | `G` / `20261115` |
| epochs | **25** |
| batch / eval batch | 32 / 32 |
| workers | 4（训练 loader `pin_memory=False`） |
| precision / base channels | `float32` / 16 |
| 优化器 | Adam，lr `0.001` → `1e-05`，warmup 1.0 epoch，weight decay 0.0 |
| 梯度裁剪 | 10.0 |
| KL warmup | 2.0 epoch（G 为单视图，不生效） |
| clean-bn / cloud-ce / kl | `False` / `1.0` / `1.0` |
| `--rand-cloud-v81` | `False`（未启用） |
| 随机抽样记录 | mode `sample`；`rand_cov_range`=[0.1, 0.7]；`rand_alpha_range`=[0.35, 0.85] |
| G 擦除参数 | `g-rect-erase-v1.0`：training-only；probability=0.5；seasons=2–4；coverage=U(0.1,0.7)；aspect ratio=0.5–2.0；填充均值来自 `g-fill-stats-v1.0`；无云叠加 |
| 数据 | `--storage tar_npz --scale-mode reflectance --skip-sha256-check` |
| 训练数据根 | 首段 Spot `/data/p1-v73-160k-baselines/data_npz`；续训 GPU-A `/opt/dlami/nvme/p1-v73-160k-baselines/data_npz` |
| 确定性 | `deterministic=True` |
| 初始权重 | trunk SHA `d9bf2d0614313859dd417078f9a3f3beb7691bb6a210b4ec0e908b5e2de5eaa2`；head SHA `665688d2db2664eb1e5c13f72bfcc477d255eacf35b4c4dc679e09f0f8c86214` |

**启动命令（原文照录，续训段）：**

```bash
PY=/opt/dlami/nvme/paper1-v72-step1/chong-paper1/bin/python
W=/home/ubuntu/paper1-v72/step3_160k_gaohui
IN=/home/ubuntu/paper1-v72/step2a_seed20261113/inputs
DATA=/opt/dlami/nvme/p1-v73-160k-baselines/data_npz
PYTHONUNBUFFERED=1 $PY $W/repo/train_v72.py \
  --group G --seed 20261115 --output $W/train/G15 \
  --device cuda:0 --precision float32 --base-channels 16 \
  --train-manifest $IN/train_parent.csv \
  --monitor-val-manifest $IN/val_2000.csv \
  --select-val-manifest $IN/validation_manifest.csv \
  --norm-stats $IN/norm_stats.json \
  --data-root $DATA --storage tar_npz --scale-mode reflectance --skip-sha256-check \
  --epochs 25 --batch-size 32 --eval-batch-size 32 --workers 4 \
  --lr 0.001 --lr-min 1e-5 --lr-warmup-epochs 1.0 --weight-decay 0.0 --grad-clip-norm 10.0 \
  --kl-warmup-epochs 2.0 --kl-warmup-mode epoch --log-every 200 \
  --resume
```

**时间线：**
- `2026-12-13T07:19:02Z`：Spot 首段开训（epoch 1；`--data-root /data/p1-v73-160k-baselines/data_npz`，无 `--resume`）。
- `2026-12-13T17:03:36Z`：S3 最后检查点上传（epoch 10 / step 50,060，`last.pt` SHA `477627996158525b5ef44f1b64b349afbf37179e969f3034ef47230bdd6694c0`）；随后 Spot 被回收，丢失 epoch 11 的部分进度（≤1 h）。
- `2026-12-14T01:19:21Z`：GPU-A 从 epoch 10 `last.pt` 续训（`resume_loaded`: epoch 10 → next 11，step 50,060，`provenance_verified=true`）。
- `2026-12-14T14:24:46Z`：25 轮训练完成（125,150 步）。
- `2026-12-14T14:29:02Z`：G15 全量评测启动；`14:57:34Z` S0–S3 完成；`14:57:34Z` SCG 启动；`15:06:15Z` SCG 完成。

---

## 3. 数据与哈希（训练/评测全程只读）

| 文件 | 行数 | SHA-256 |
|---|---:|---|
| `train_parent.csv`（训练清单） | 160,191 | `aa0adf990bd9f1fed917202e781b996ac98451fa9da7d9463dc51f5abe79270e` |
| `val_2000.csv`（逐轮监控） | 2,000 | `17119879c9bbc2975885c1f46a20334c1c6f90e6be0b7d284d350a39e212c2d8` |
| `validation_manifest.csv`（末三轮选模，19,661） | 19,661 | `9e9f41aa8b3777654bf44f20ea3abecd3e509706541ea4ed33e8caef7ed24ac3` |
| `norm_stats.json` | — | `bbe9370b99efc208be45b0b609eacc99093e1a6d633f2d8caeeb7e158023d6a0` |
| `cloud_haze_v2.py`（冻结云引擎） | — | `19b34161d244cd5c29e669d09a9b7f1e434d1cd7355f6edcad882312cccb81da` |

---

## 4. 训练轨迹（关键 epoch）

| epoch | global_step | mean loss | `val_2000` S0 F1 (%) | 全量 `val_19661` 选模 S0 (%) |
|---:|---:|---:|---:|---:|
| 1 | 5,006 | 1.057 | 56.70 | — |
| 4 | 20,024 | 0.721 | 63.72 | — |
| 8 | 40,048 | 0.661 | 65.88 | — |
| 12 | 60,072 | 0.629 | 67.57 | — |
| 16 | 80,096 | 0.606 | 69.87 | — |
| 20 | 100,120 | 0.590 | 70.80 | — |
| **23** | 115,138 | 0.584 | 71.23 | 70.088 |
| 24 | 120,144 | 0.582 | 71.19 | 70.059 |
| 25 | 125,150 | 0.581 | 70.98 | 69.917 |

**选模规则**：末三轮（ep23/24/25）在完整 `validation_manifest.csv`（19,661 瓦片、clean S0、forest macro F1）上评测，取 S0 最高者；并列取更早 epoch。本次 ep23 最高（70.088%），选中 ep23。

| epoch | 全量 S0 (%) | 候选 `epoch_N.pt` SHA-256 |
|---:|---:|---|
| **23（选中）** | 70.088 | `cd3a9a03dcd5da7d9b3db83fd914606fb9f0eca20c1b0921e23532b35e2e3d33` |
| 24 | 70.059 | `faac2014f74df8e84f716c339d92c7842f0e5521ac7c43d0057622aaaf15d342` |
| 25 | 69.917 | `3258c10436cfae406c17877a060afb07021347d673e21ae4a2ccf1763db4a17a` |

**耗时拆分（run_summary 记录，含 Spot 段与续训段）**：数据加载 56,397.4 s、前向/反传 23,467.0 s、validation 2,025.8 s、监控验证 1,055.7 s、选模 970.2 s、checkpoint 2.8 s；总墙钟 **82,038.6 s**；单步总耗时 0.638 s（纯计算 0.188 s）。
按续训起止时间拆分：Spot 段 ≈ **34,913.6 s（9 小时 41 分 53.6 秒）**，GPU-A 续训段 **47,125.0 s（13 小时 5 分 25.0 秒）**。

---

## 5. 续训与容错记录

- G15 原在 Spot 与 G14 并行训练；Spot 被回收后，最后可用检查点为 **epoch 10 / step 50,060**（已由备份脚本上传 S3 `s3://paper1-forty-20261125-7a4c/forty_v1/spot-gaohui-20261213/train/G15/`，`last.pt` SHA `477627996158525b5ef44f1b64b349afbf37179e969f3034ef47230bdd6694c0`）。
- 用户确认改回 GPU-A 续训（方案 B）：`last.pt` 预置到 GPU-A `train/G15/last.pt`，2026-12-14T01:19:21Z 以 `--resume` 启动；启动日志 `resume_loaded loaded_epoch=10 next_epoch=11 global_step=50060 provenance_verified=true`，确认 group/seed/数据清单/引擎 SHA 一致。
- 2026-12-14T14:24:46Z 完成剩余 15 轮并做末三轮全量选模；`run_summary.json` 含完整 25 轮 `history`。

---

## 6. 全量评测结果（val_19661，19,661 样本）

| 指标 | 数值 |
|---|---:|
| S0（clean） | **70.0887%** |
| S1（cloud，0.40/0.60） | 60.1955% |
| S2（cloud，0.40/0.60） | 47.7581% |
| S3（cloud，0.40/0.60） | 51.8112% |
| **F_cloud（S1–S3 均值）** | **53.2549%** |
| **SCG（4,989 blocks）** | **50.2197%**（passed=True） |

**S1–S3 逐云种子明细：**

| 场景 | 均值 | 20261201 | 20261202 | 20261203 |
|---|---:|---:|---:|---:|
| S1 | **60.196** | 60.146 | 60.341 | 60.100 |
| S2 | **47.758** | 47.844 | 47.713 | 47.717 |
| S3 | **51.811** | 51.862 | 51.713 | 51.858 |

- 评测协议：`split=validation`、`official_test_accessed=false`；`eval_cloud_seeds=[20261201, 20261202, 20261203]`、`alpha_op=0.6`、`target_coverage=0.4`；`checkpoint_sha256=0ee4405aa7231d5252a1f6923e10f7766eddf2ab40edea17202dc0b964fc7480`（= `best.pt`）；eval 窗口 `2026-12-14T14:29:02Z` → `2026-12-14T14:57:34Z`，`elapsed_seconds=1707.4`。
- SCG：`SatelliteCloudGenerator` v0.4（commit `d0787cbdc1b39a7976f89aa085f1430f3207eda6`）；`zero_finetuning=True`；4,989 blocks；逐云种子 49.9596% / 50.2790% / 50.4204%；窗口 `2026-12-14T14:57:34Z` → `2026-12-14T15:06:15Z`（521.0 s）。
- 说明：SCG 的 `≥ 52.0%` 门槛针对 `CAC*`，不适用于 G 基线；G 组作为矩形擦除基线如实报数。

---

## 7. 与 G14 对照（信息性）

| 模型 | 选中 epoch | S0 | S1 | S2 | S3 | F_cloud | SCG |
|---|---:|---:|---:|---:|---:|---:|---:|
| G14 | 24 | 69.994% | 60.791% | 48.491% | 52.470% | 53.918% | 50.740% |
| **G15** | **23** | **70.089%** | 60.196% | 47.758% | 51.811% | **53.255%** | **50.220%** |

> G15 与 G14 同配方、不同种子；G13 由阮侧负责，本表仅列高辉侧完成的 G14/G15。

---

## 8. 下游用途与注意事项

1. G 组是 Table 1 的矩形擦除基线（budget-matched，无云叠加），不参与 `CAC*` 的 anchored 微调，也不作为任何下游权重锚点。
2. G15 为 Step 3 计划内最后一个模型；G15 交接后，高辉侧 Step 3 主表相关训练/评测全部完成（Step 6 未见浓度扫描未触发；PASTIS 按用户指示暂停）。
3. 使用结果时区分：G 组是擦除基线，不是纯 A、A+R 或 CAC*；论文与表注不得写“训练固定 40% / fixed training”，训练期为默认逐样本随机口径。
4. 旧权重、候选 epoch 权重与 `last.pt` 均只保留、不移动不删除。

---

## 9. 合规声明

- 训练/选模/评测清单均为 **`split=validation`**，`official_test_accessed=false`。
- **`test_20148` 全程未触碰、未读取**。
- `--rand-cloud-v81` 全程未启用（`False`）；未改 `cloud_haze_v2.py`（SHA `19b34161…`）、未改配方、未挑 epoch（末三轮全量选模，并列取更早）。
- 所有新产物写入专属目录 `/home/ubuntu/paper1-v72/step3_160k_gaohui/`；`/opt/dlami/nvme` 仅作只读数据源。
- Spot 中断期间仅通过 S3 备份与 GPU-A 续训恢复，`provenance_verified=true`。

---

## 10. 文件清单与同步状态

**GPU-A 远程**（`/home/ubuntu/paper1-v72/step3_160k_gaohui/`）：
- `train/G15/best.pt`（`0ee4405aa7231d5252a1f6923e10f7766eddf2ab40edea17202dc0b964fc7480`）、`epoch_23.pt`（`cd3a9a03dcd5da7d9b3db83fd914606fb9f0eca20c1b0921e23532b35e2e3d33`）、`epoch_24.pt`（`faac2014f74df8e84f716c339d92c7842f0e5521ac7c43d0057622aaaf15d342`）、`epoch_25.pt`（`3258c10436cfae406c17877a060afb07021347d673e21ae4a2ccf1763db4a17a`）、`last.pt`（`f5eb1db5f210565ae55d16bb5f7f225a0143316ae52ac50c36bb60f39a8c99c0`）、`run_summary.json`（SHA `5fbbb0bd4539c70a4798bbe1e5487867d1ae8647962a73561d49c928a6eebaa6`）
- `eval/G15/eval_summary.json`（SHA `e3ccb5d02efeb08c1bad18a784a330665aaee90eea767cd594fdf91e9e798073`）、`metrics.csv`、`scene_summary.csv`、`block_confusions.csv`
- `scg/G15/scg_interface_check.json`（SHA `128ed8766b25e43923b489c12225820508f5f436173b8e691065cb05115f530d`）、`scg_block_summary.csv`
- `logs/G15_train_pipeline.log`、`logs/G15_eval.log`、`logs/G15_scg.log`、`logs/G15_eval_pipeline.log`
- `handoff/G15_handoff.json`（SHA `35d9831bf005683193e7aff1db0f1760d218864e2675772edddbff709e71a6b2`）、`handoff/G15_handoff.md`（本文件）
- `scripts/run_G15_resume.sh`、`scripts/run_eval_G15_gpuA.sh`、`scripts/make_g15_handoff.py`

**本地已同步**（`D:\zzzzz\Chong\第二周\项目工作区\step3_160k_gaohui\`，与远程 SHA 一致）：
- `handoff/G15_handoff.json`（SHA `35d9831bf005683193e7aff1db0f1760d218864e2675772edddbff709e71a6b2`）、`handoff/G15_handoff.md`（本文件）
- `train/G15/run_summary.json`（SHA `5fbbb0bd4539c70a4798bbe1e5487867d1ae8647962a73561d49c928a6eebaa6`）
- `eval/G15/`（4 文件，`eval_summary.json` SHA `e3ccb5d02efeb08c1bad18a784a330665aaee90eea767cd594fdf91e9e798073`）
- `scg/G15/`（2 文件，`scg_interface_check.json` SHA `128ed8766b25e43923b489c12225820508f5f436173b8e691065cb05115f530d`）
- `scripts/make_g15_handoff.py`、`scripts/run_eval_G15_gpuA.sh`
