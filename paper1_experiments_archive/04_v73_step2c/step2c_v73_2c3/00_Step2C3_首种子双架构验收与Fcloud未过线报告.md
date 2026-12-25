# Step 2C-3（冻结 A + 门控残差适配器）首种子验收与 F_cloud 未过线报告

- 生成时间：2026-12-05 10:50（+08:00）/ 02:50 UTC
- 固定配方（未看 `F_cloud` 挑模，固定末轮 `epoch_12.pt`）：
  - 架构 M1：`mode="bottleneck"`（z 单尺度残差 + 可选 head 残差，已启用；head 残差为零初始化的 16→16→8 头适配器）；可训练参数约 297k
  - 架构 M2：`mode="multiscale"`（z / d4 / quarter / half / full 五级残差，共用同一 image-level gate）；可训练参数约 368k
  - 超参：`beta=1.0`、`lam=1.0`、Adam `lr=1e-4 → 1e-5`（cosine，无 warmup）、`epochs=12`、`batch_size=32`、float32、`grad_clip_norm=10.0`
  - 冻结 A：seed 20261113 的 `step2a_seed20261113/train/A/best.pt`（group=A，epoch=23）
  - 训练数据：`train_20k.csv`（20,000 行），`ForTyV72Dataset(mode="dual", augment_geom=True)`；评测仅用 `validation_manifest.csv`（19,661 行）

---

## 一、合规铁律核验

| 项目 | 结果 |
| :--- | :--- |
| `cloud_haze_v2.source_sha256()` | `19b34161d244cd5c29e669d09a9b7f1e434d1cd7355f6edcad882312cccb81da` ✅ |
| 评测 `split` | `validation` ✅（19,661 样本） |
| `official_test_accessed` | `false` ✅（未触碰 `test_20148`） |
| 冻结 A 位级等价 | 初始 `max_abs_diff = 0.0`；强制 `g=0` 且适配器随机化 `max_abs_diff = 0.0` ✅ |
| 冻结 A 参数/BN 统计 | 3 步假训练后 `backbone_a` 全部参数与 18 层 BN `running_mean/var/num_batches_tracked` 变化均为 `0.0` ✅ |
| 44 通道输入 | 两种模式均抛 `ValueError` ✅ |
| 门禁回执 | `verify_frozen_a_gate.json`（`passed: true`） |

---

## 二、首种子实测表（`val_19661`，固定 `epoch_12.pt`，`gate_threshold=0.0`）

| 架构 | **S0 (%)** | S1 (%) | S2 (%) | S3 (%) | **F_cloud (%)** | S0 natural / planted / tree_crops (%) | F_cloud planted (%) | `epoch_12.pt` SHA-256 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **M1 `bottleneck`** | **64.100** | 53.244 | 44.628 | 53.190 | **50.354** | `75.748 / 45.872 / 70.681` | 27.820 | `ad8f39763956ba9f…` |
| **M2 `multiscale`** | **64.100** | 56.467 | 50.434 | 56.380 | **54.427** | `75.754 / 45.867 / 70.681` | 33.379 | `f1260d1a327d1a6a…` |
| *对照：seed 20261113 纯 A（`g=0` 诊断）* | *64.090* | *44.047* | *24.773* | *40.001* | *36.274* | *75.748 / 45.850 / 70.673* | *23.851* | — |
| *对照：2B 原 A（3 种子均值）* | *63.331* | — | — | — | *39.602 ± 4.44* | *— / 43.74 / —* | *23.73* | — |
| *对照：2C-2 CAC*（seed 20261113，`epoch_5`）* | *63.353* | *62.123* | *60.659* | *60.946* | *61.243* | *75.670 / 44.191 / 70.197* | *41.741* | — |

> 说明：`g=0` 诊断（`gate_threshold=1.01`，数学上等价纯 A）的 S0 = **64.0902%**，与 A 权重内记录的 `val_select_clean`（19,661 样本）`forest_macro_f1 = 0.6409018` **逐位一致**，证明评测管线无偏；seed 20261113 纯 A 的精确 `F_cloud = 36.274%`。2B 报告中的 A 三种子均值 `39.602 ± 4.44%`，本种子低于均值约 0.75 SD，属正常种子波动。

---

## 三、门控分布（评测时原始 sigmoid，`gate_threshold=0.0`）

| 架构 | `g_clean` mean / p95 / max | `g_cloud` mean / p05 / min |
| :--- | :---: | :---: |
| **M1** | `0.005792 / 0.002094 / 0.999999` | `0.999613 / 0.999925 / 0.000033` |
| **M2** | `0.005724 / 0.001762 / 0.999997` | `0.999582 / 0.999927 / 0.000058` |

- 干净/云图分离极强：`g_clean` 的 p95 仅约 0.002，`g_cloud` 的 p05 约 0.9999；
- 但 `g_clean.max ≈ 1.0`，表明极少数干净样本被门控判为云（训练集同样存在此尾部），这也是 S0 相对纯 A 实测（64.090%）仍有 `+0.010 pp` 微小扰动的原因（按指令书标注 A=64.01% 计为 `+0.09 pp`）；
- 由于 `g_clean` p95 远低于任何候选阈值（0.1/0.2/0.3/0.5），阈值兜底不会改善 S0（S0 已达标），也不会显著提升 F_cloud（`g_cloud` p05 已近 1）。

---

## 四、第三步判据逐条核对（结论：**F_cloud 未过线，按指令停止扩种子**）

| 判据（seed 20261113） | M1 实测 | M2 实测 | 门槛 | 判定 |
| :--- | :---: | :---: | :---: | :--- |
| **S0** | **64.100%**（较纯 A 实测 64.090% **+0.010 pp**；按指令书标注 A=64.01% 计 **+0.09 pp**） | **64.100%**（同左） | `≥ 63.91%` | **✅ PASS（两者）** |
| **F_cloud** | **50.354%** | **54.427%** | `≥ 58.5%` | **❌ FAIL（两者）** |

**按指令书第三步：`M1` 与 `M2` 均 `F_cloud < 58.5%` → 停止扩种子，如实汇报，等组长决策。**
未启动 seed 20261114 / 20261115、未启动 SCG、未启动任何 160k 训练；两台 AWS 实例保持运行。

### 架构对比
- **M2（multiscale）显著优于 M1（bottleneck）**：`F_cloud` **+4.073 pp**（54.427 vs 50.354），S0 完全一致（64.100 vs 64.100），S2 提升最明显（50.434 vs 44.628，+5.81 pp）；
- 相对 seed 20261113 纯 A（`g=0` 实测 `F_cloud = 36.274%`）：**M2 增益 +18.153 pp、M1 增益 +14.080 pp**；分场景增益（M2）：S1 `+12.42`、S2 `+25.66`、S3 `+16.38`；
- 但距 `58.5%` 门槛仍差 **4.07 pp（M2）** / **8.15 pp（M1）**；
- 与 2C-2 CAC*（S0 63.353 / F_cloud 61.243）相比：本架构把 S0 抬高 **+0.75 pp** 并锁死在 A 以上，但 F_cloud 低 **6.82 pp**——这是「S0 保底 vs 云下适应容量」的直接权衡。

### 零训练诊断（已完成，评测管线验证通过）
- 用 M1 `epoch_12.pt` + `gate_threshold=1.01` 强制 `g=0`（数学上等价于纯 A）重跑 S0+S1–S3，结果：
  - **S0 = 64.0902%**，与 A 权重内记录的 `val_select_clean`（19,661 样本）`forest_macro_f1 = 0.6409018` **完全一致**（差 0.0）；
  - 纯 A（seed 20261113）的精确 `F_cloud = 36.2738%`（S1 44.047 / S2 24.773 / S3 40.001），S0 planted 45.850%、F_cloud planted 23.851%；
  - 结论：评测管线无偏，M1/M2 的 F_cloud 提升与 S0 保持均为真实效果。

---

## 五、产物清单（已同步本地）

- 判定与汇总：`step2c3_seed20261113_summary.csv`、`step2c3_seed20261113_summary.json`
- 门禁回执：`verify_frozen_a_gate.json`
- M1 评测：`eval/M1_bottleneck_seed20261113_ep12/{eval_summary.json, gate_stats.json, metrics.csv, scene_summary.csv, block_confusions.csv}`
- M2 评测：`eval/M2_multiscale_seed20261113_ep12/{eval_summary.json, gate_stats.json, metrics.csv, scene_summary.csv, block_confusions.csv}`
- 纯 A 诊断（`g=0`）：`eval/DIAG_M1_tau1.01_ep12/{eval_summary.json, gate_stats.json, metrics.csv, scene_summary.csv, block_confusions.csv}`
- 训练摘要：`train/M1_bottleneck_seed20261113/train_summary.json`、`train/M2_multiscale_seed20261113/train_summary.json`
- 训练/评测日志：`logs/train_M1_seed20261113.log`、`logs/eval_M1_seed20261113.log`、`logs/train_M2_seed20261113.log`、`logs/eval_M2_seed20261113.log`
- 远端完整产物（含 `.pt`）：A10G `/home/ubuntu/paper1-v72/step2c_v73_2c3/`；Spot 结果已 rsync 回 A10G `spot_backup/`

---

## 六、待组长决策（未授权前不执行）

1. **接受折中**：以 M2（multiscale）为「S0 保底优先」版本，但 F_cloud 仅 54.43%，需组长确认是否降低验收线或用于论文的特定场景；
2. **继续强化 M2**（需新授权）：延长训练轮数、扩大适配器 mid 通道/加深、或调整 `beta/lam`（当前指令固定 12 轮与 `beta=1, lam=1`，不得擅自更改）；
3. **回退 2C-2 CAC***：S0 63.353 / F_cloud 61.243，代价是 S0 不保底；
4. **其他组长指定方案**（如混合 A+适配器分场景部署、门控阈值策略调整等）。

> 本报告未做任何模型挑选：M1/M2 均固定取 `epoch_12.pt`；所有评测仅使用验证集。
