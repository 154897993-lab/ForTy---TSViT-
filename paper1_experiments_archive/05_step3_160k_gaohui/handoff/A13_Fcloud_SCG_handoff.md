# A13（seed 20261113）云下 F_cloud 与 SCG 结果交接单

> **2026-12-14 更新**：A13/A14/A15 的纯 A 全量 F_cloud 与 SCG 已完成并独立复算，详见 `A_3seed_plain_Fcloud_SCG_handoff.md`（A13：F_cloud 45.600%、SCG 37.772%）。本单第一、二节中“未测”的表述以新单为准。

- **生成时间（UTC）**：2026-12-13
- **提交人/机器**：高辉侧执行 Agent，GPU-A `ubuntu@184.73.81.241`
- **模型**：`A13`（160k 纯 A，seed `20261113`）
- **正式权重**：`train/A13/best.pt`，SHA-256 `85b61bb95665ae3a33ca4a67eb93a98fffc55611cbed0e9ac8061b642a100098`，选中 epoch **24**，`global_step` 120,144
- **合规**：全部评测 `split=validation`、`official_test_accessed=false`；`test_20148` 未触碰

---

## 一、结论摘要（如实标注口径）

1. **A13 全量 `val_19661` 的晴空 S0 = 70.032%**（末三轮全量选模值，选中 epoch 24）。
2. **全量 `val_19661` 的 A+R 云下结果**（真值云掩膜 `M ≥ 0.5` + 跨季中位数恢复）：**F_cloud = 64.116%**（S1 66.743%、S2 61.799%、S3 63.805%）。
3. **A13 纯 A（不做恢复）的全量云下 `F_cloud`：未测**——v1.5 起 A 模型的全量 S0/S1–S3/SCG 评测由阮业诚 GPU-B 承接，GPU-A 仅做过 40k/80k 的 `val_2000` 快检（见下表）。
4. **A13 的 SCG：未测**（无任何 A13 SCG 记录；`scg/` 目录下只有 Adapter13 与 CAC*13/14/15）。
5. 请勿把第 2 条的 A+R `F_cloud` 当作纯 A 的云下成绩；两者相差约 20 pp（恢复大幅提升云下表现）。

---

## 二、全量 `val_19661` 结果（19,661 样本）

| 场景/指标 | A13 纯 A | A13 + R（真值掩膜 M≥0.5 中位数恢复） |
|---|---:|---:|
| S0（晴空） | **70.032%**（选模值） | **70.032%** |
| S1（云，0.40/0.60） | —（未测） | 66.743% |
| S2（云，0.40/0.60） | —（未测） | 61.799% |
| S3（云，0.40/0.60） | —（未测） | 63.805% |
| **F_cloud（S1–S3 均值）** | **—（未测）** | **64.116%** |
| SCG（4,989 blocks） | **—（未测）** | —（不适用） |

> A+R 来源：GPU-A `eval/AR_160k/A13/eval_summary.json`；检查点 SHA 与 `best.pt` 一致；S0 与纯 A 完全一致（恢复只作用于云场景）。

---

## 三、40k / 80k 快检（`val_2000` 子集，2,000 样本）

| 检查点 | epoch / step | 检查点 SHA-256（前缀） | S0 | **F_cloud** | S0_planted | 说明 |
|---|---|---:|---|---:|---:|---:|---|
| `fastcheck/A13_40k.pt` | 8 / 40,048 | `a2b8b44a…` | 66.360% | **43.221%** | 51.171% | 纯 A，未恢复 |
| `fastcheck/A13_80k.pt` | 16 / 80,096 | `2680c276…` | 70.312% | **44.981%** | 55.553% | 纯 A，未恢复 |

> 快检口径：`val_2000.csv`（SHA `17119879…`）、固定 `(0.40, 0.60)`、3 云种子，`split=validation`。这两行是**纯 A 的云下 F_cloud**，但样本为 2,000 子集，**不是全量 19,661**。

---

## 四、为什么缺少纯 A 全量 F_cloud / SCG

- 按 **v1.5 指令**（2026-12-09 11:10 UTC 起），A13/A14/A15 的全量评测（S0/S1–S3/SCG）归阮业诚 GPU-B；GPU-A 仅保留训练与 40k/80k 快检。
- 训练期与后续主表中，A13 的全量数据只有末三轮选模的 **S0**；A13 的云下全量 `F_cloud` 与 `SCG` 从未在 GPU-A 上运行。
- 本次为整理交接单，未新增评测（GPU-A 正在训练 G14，Spot 正在训练 G15，均不宜插入评测）。

---

## 五、若需补齐（建议）

| 缺项 | 所需计算 | 单模型耗时（空闲 GPU） |
|---|---|---:|
| 纯 A 全量 `S1–S3 / F_cloud` | `eval_single_fast_2c1.py`（`val_19661`） | ~30–45 分钟 |
| 纯 A `SCG`（4,989 blocks） | `eval_scg_single_2c2.py` | ~10–25 分钟 |

- 可安排在 **G14 训练结束后的 GPU-A 空档**（约 12/14 00:20 UTC 之后），或 Spot 空闲时执行；补齐后可把本单第二节的“未测”替换为实测值。

---

## 六、产物与来源

| 产物 | 路径 | SHA-256（前缀） |
|---|---|---|
| A13 权重 | `train/A13/best.pt` | `85b61bb9…` |
| A13 选模/训练 | `train/A13/run_summary.json`、`handoff/A13_handoff.{json,md}` | `960ab50d…`（JSON） |
| 40k 快检 | `fastcheck/A13_40k.{pt,json}` | `a2b8b44a…` / JSON |
| 80k 快检 | `fastcheck/A13_80k.{pt,json}` | `2680c276…` / JSON |
| A+R 全量 | `eval/AR_160k/A13/eval_summary.json` 等 | 见文件 |
| 本交接单 | `handoff/A13_Fcloud_SCG_handoff.md/.json` | 生成后登记 |

**口径锁**：云引擎 `cloud_haze_v2.py` SHA `19b34161d244cd5c29e669d09a9b7f1e434d1cd7355f6edcad882312cccb81da`；`split=validation`、`official_test_accessed=false`。
