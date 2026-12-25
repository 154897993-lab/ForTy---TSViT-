# A13 / A14 / A15 纯 A 全量云下 F_cloud 与 SCG 交接单

- **生成时间（UTC）**：2026-12-14T02:20Z
- **提交人/机器**：高辉侧执行 Agent，经 Oregon GPU 服务器（`18.237.94.123` / `34.219.34.96`）
- **模型**：`A13`（seed 20261113）、`A14`（seed 20261114）、`A15`（seed 20261115），160k 纯 A
- **口径**：**纯 A（无恢复）**，全量 `val_19661`；S1–S3 固定 `(0.40, 0.60)`、`alpha_op=0.60`、3 云种子；SCG 4,989 blocks
- **合规**：`split=validation`、`official_test_accessed=false`；`test_20148` 未触碰

---

## 一、结论摘要

1. **A13/A14/A15 的纯 A 全量云下 `F_cloud`** 分别为 **45.600% / 49.185% / 42.438%**，均值 **45.741 ± 3.376%**。
2. **SCG** 分别为 **37.772% / 45.123% / 36.437%**，均值 **39.777 ± 4.677%**（均 4,989 blocks、`passed=true`）。
3. **S0（晴空）** 为 70.032% / 70.110% / 70.162%，与各自选模值一致。
4. **独立复算核验**：A13 在第二台机器上用本机数据重跑，结果与首轮**逐位一致**（S0 70.0319 / F_cloud 45.5996）；检查点 SHA 均为 `85b61bb9…`。
5. **重要区分**：本单是**纯 A**；`A+R_160k`（真值掩膜 M≥0.5 + 中位数恢复）的 F_cloud 为 64.116 / 63.609 / 62.664，**不要混用**。

---

## 二、主表（全量 val_19661，19,661 样本）

| 模型 | S0 | S1 | S2 | S3 | **F_cloud** | **SCG（4,989 blocks）** |
|---|---:|---:|---:|---:|---:|---:|
| A13 | 70.032% | 53.352% | 35.525% | 47.922% | **45.600%** | **37.772%** |
| A14 | 70.110% | 56.263% | 41.970% | 49.322% | **49.185%** | **45.123%** |
| A15 | 70.162% | 50.903% | 31.498% | 44.913% | **42.438%** | **36.437%** |
| **Mean ± SD** | **70.101 ± 0.066** | 53.506 ± 2.683 | 36.331 ± 5.282 | 47.386 ± 2.253 | **45.741 ± 3.376** | **39.777 ± 4.677** |

> S1/S2/S3 的均值/SD 为三颗种子对应列的统计；F_cloud = 各模型 S1–S3 均值。

---

## 三、权重与检查点

| 模型 | 正式权重 | SHA-256 | 选中 epoch |
|---|---|---|---|
| A13 | `train/A13/best.pt` | `85b61bb95665ae3a33ca4a67eb93a98fffc55611cbed0e9ac8061b642a100098` | 24 |
| A14 | `train/A14/best.pt` | `ab4985d937aa743f9309ef115526c1e0c42298a60a65babbdab1c04eec7a61f2` | 25 |
| A15 | `train/A15/best.pt` | `aa2c6d74cbfce9045035f0067aed244a20e20275c40e069dcd6654bad323c54d` | 23 |

---

## 四、口径与来源

- **云引擎**：`cloud_haze_v2.py` SHA `19b34161d244cd5c29e669d09a9b7f1e434d1cd7355f6edcad882312cccb81da`。
- **验证清单**：`validation_manifest.csv` SHA `9e9f41aa8b3777654bf44f20ea3abecd3e509706541ea4ed33e8caef7ed24ac3`（19,661 行）。
- **norm_stats**：SHA `bbe9370b99efc208be45b0b609eacc99093e1a6d633f2d8caeeb7e158023d6a0`。
- **评测网格**：`coverage=0.40`、`alpha_op=0.60`、云种子 `[20261201, 20261202, 20261203]`。
- **数据布局**：Oregon 两台机器的本机 NVMe tar 分片（train 177 GB / validation 22 GB，各 1,024 个 `.tar`），与 v72 staging 清单一一对应。
- **执行机器**：
  - 首轮：`34.219.34.96`，`/home/ubuntu/paper1-forty-v54/a-only-val19661/A{13,14,15}/{eval,scg}`，2026-12-13 16:30–17:51 UTC；
  - 独立复算：`18.237.94.123`，`/home/ubuntu/paper1-forty-v54-eval/a-only-val19661/A13/eval_verify`，2026-12-14 01:55 UTC。
- **S3 留档**：`s3://paper1-forty-20261125-7a4c/forty_v1/checkpoints/ruan-v54-oregon/plain-A-val19661/A{13,14,15}/`（eval 4 文件 + scg 2 文件/模型）。

---

## 五、文件清单与同步

| 产物 | 本地路径 | 说明 |
|---|---|---|
| A13 评测 | `eval/A13/` | 4 文件（`eval_summary.json` SHA `d719c014…`） |
| A14 评测 | `eval/A14/` | 4 文件（`eval_summary.json` SHA `0084882d…`） |
| A15 评测 | `eval/A15/` | 4 文件（`eval_summary.json` SHA `9203c8e0…`） |
| A13 SCG | `scg/A13/` | `scg_interface_check.json` SHA `fc9615df…` |
| A14 SCG | `scg/A14/` | `scg_interface_check.json` SHA `bf403c84…` |
| A15 SCG | `scg/A15/` | `scg_interface_check.json` SHA `853e55c1…` |
| 本交接单 | `handoff/A_3seed_plain_Fcloud_SCG_handoff.md/.json` | 生成后登记 |

---

## 六、使用注意

- 本表的 `F_cloud` 是**纯 A 直接把云图输入模型**的结果，不是 `A+R` 恢复后的结果，也不是 `CAC*` 的结果。
- 与 `CAC*` 对照时：`F_cloud ≥ A+R + 1.5` 的判据用的是 **A+R**（64.116/63.609/62.664），不是本表的纯 A 值。
- 若论文/汇报需要“A 基线在云下的原始表现”，使用本表；若需要“A + 恢复的上界”，使用 `A+R_160k`。
