# Step 2C-3 执行台账（本地）

- 任务：冻结 A + 门控残差适配器（M1 bottleneck / M2 multiscale），seed 20261113 首验，12 轮固定 epoch_12
- 远端工作目录：`/home/ubuntu/paper1-v72/step2c_v73_2c3/`（A10G `184.73.81.241`，Spot L4 `44.222.246.86`）
- 本地交付目录：`D:\zzzzz\Chong\第二周\项目工作区\step2c_v73_2c3\`

## 预检（已完成）
- [x] 两机在线、GPU 空闲（0 MiB）、15GB RAM、磁盘充足
- [x] 2c1 repo 已拷贝到 2c3/repo；两机文件哈希一致
- [x] `cloud_haze_v2.py` SHA256 = `19b34161d244...`（两机一致）
- [x] `validation_manifest.csv` SHA256 = `9e9f41aa8b37...`，19,661 行；train_20k 20,000 行
- [x] A 权重三颗种子齐备（seed 14 仅在 A10G，seed 13/15 两机均有）
- [x] Spot→A10G 与 A10G→Spot 互信均可用
- [x] `gated_adapter_unet.py` 修正 head 残差通道（16→8），专用 ZeroInitHeadAdapter

## 门禁单测（已完成，通过）
- [x] `verify_frozen_a_gate.json`：两种模式 passed；init max_abs_diff=0.0；强制 g=0 随机适配器 max_abs_diff=0.0；
      3 步假训练 backbone 参数与 18 层 BN 统计变化 0.0；gate/adapter 梯度有限非零；44 通道拒绝
- 远端回执：`/home/ubuntu/paper1-v72/step2c_v73_2c3/verify_frozen_a_gate.json`

## 工程冒烟（已完成，通过）
- [x] 3 步真实数据管线训练冒烟：损失有限、checkpoint 保存/加载正常
- [x] 1 个 validation batch × 10 视图评测冒烟：视图 4×10×40×128×128，门控与指标累加正常
- [x] 冒烟产物已删除

## 正式运行（首种子已完成，未过 F_cloud 线，等待组长决策）
- [x] M1 bottleneck seed 20261113，12 轮（4793.6s）→ epoch_12.pt SHA `ad8f3976…`
- [x] M2 multiscale seed 20261113，12 轮（4233.7s）→ epoch_12.pt SHA `f1260d1a…`
- [x] 两架构快速评测（19,661 样本，10 场景）完成，结果已同步本地
- 首种子结果（Epoch_12，val_19661）：
  - M1：S0 64.100%，S1 53.244%，S2 44.628%，S3 53.190%，F_cloud 50.354%
  - M2：S0 64.100%，S1 56.467%，S2 50.434%，S3 56.380%，F_cloud 54.427%
  - 门控：M1 g_clean 0.00579 / p95 0.00209 / max 0.999999；g_cloud 0.99961 / p05 0.99993 / min 3.3e-05
           M2 g_clean 0.00572 / p95 0.00176 / max 0.999997；g_cloud 0.99958 / p05 0.99993 / min 5.8e-05
- 第三步判据：S0 ≥ 63.91% → 两者 PASS（64.100%）；F_cloud ≥ 58.5% → 两者 FAIL（50.354 / 54.427）
- **按指令书：两者均 F_cloud < 58.5% → 停止扩种子，如实汇报，等组长决策**
- [x] 零训练诊断完成：M1 epoch_12 + gate_threshold=1.01（g=0，等价纯 A）
  - 纯 A（seed 20261113）：S0 64.0902%（与 A 权重记录 val_select_clean 0.6409018 完全一致）、F_cloud 36.274%、S1 44.047 / S2 24.773 / S3 40.001
  - 证明评测管线无偏；适配器真实增益：M1 +14.080 pp、M2 +18.153 pp（F_cloud）
- [x] 报告与产物已本地化：`00_Step2C3_首种子双架构验收与Fcloud未过线报告.md`、`step2c3_seed20261113_summary.csv/json`、三套评测目录、门禁回执
- [ ] 组长决策（未授权前不启动 seed 14/15、SCG、160k）

---

## Step 2C-3 双轨执行（2026-12-05 11:59 +08:00 启动）

- 指令书：`01_Step2C3_双轨执行Agent任务指令书.md`
- 语义确认：轨道 2 = M2 gate（仅 `gate` 子模块）+ 单专家硬路由（`g < tau → A`，`g >= tau → 2C-2 CAC*`），主结果锁定 `tau=0.5`；轨道 1 = `M2_plus`（五级双零初始化残差块，mid 通道 256/128/128/64/64），seed 20261113，24 轮，固定 `epoch_24.pt`。
- 预检：两机在线、GPU 0 MiB；权重 SHA 与首种子一致（M2 `f1260d1a…`、A `8fb2a79f…`、CAC* `f6eb1d24…`）；CAC* 实际 7,929,635 B（指令书称约 23 MB），两机 SHA 完全一致，直接使用，未重复 scp。
  - `Ruling: CAC* 文件大小与指令书描述不符（7.93 MB vs ~23 MB）— 以两机 SHA 一致且 group=CAC / epoch=5 的 epoch_5.pt 为准 — 若组长本意是另一权重，报告中已给出实际 SHA 供核对。`
- 新增/修改代码（本地与两机 SHA 一致）：
  - `gated_adapter_unet.py` 新增 `DoubleZeroInitResAdapter` + `mode="multiscale_plus"`（`70b132e5…`）
  - `train_gated_adapter_2c3.py` 支持 `multiscale_plus`（`46f4c8db…`）
  - `verify_frozen_a_gate.py` 增加 plus 模式并落盘 `verify_frozen_a_gate_m2plus.json`（`0c06b21a…`）
  - `eval_track2_routed_2c3.py`（`afa962c2…`）、`eval_scg_routed_2c3.py`（`038e094d…`）
  - `run_track2_spot_2c3.sh`（`03140c6c…`）、`run_track1_m2plus_a10g.sh`（`05d6ee05…`）
  - 远端原始脚本已备份：`repo/gated_adapter_unet.py.pre_dual_track`、`scripts/pre_dual_track_backup/`
- 门禁单测（A10G，passed）：plus 初始/强制 `g=0` 位级差 `0.0`；18 层 BN 与 backbone 参数变化 `0.0`；gate grad max `1.0108`、adapter grad max `0.5383`、80 个 adapter 参数梯度非零；44 通道拒绝。
- 路由冒烟（Spot）：`tau=0.0` 全云→CAC*、`tau=0.5/1.0` 全清洁→A，logits `[2,8,128,128]` 有限。
- 正式运行：
  - 轨道 2 Spot：`03:59:42Z` 启动，输出 `eval/Track2_M2Gate_A_CACstar_tau05_seed20261113/` + `scg/Track2_M2Gate_A_CACstar_tau05_seed20261113/`
  - 轨道 1 A10G：`03:59:45Z` 启动，`trainable_parameters=2,376,513`，`steps/epoch=625`，`total_steps=15,000`；输出 `train/M2_plus_seed20261113/` + `eval/M2_plus_seed20261113_ep24/`
- 监控：后台看门狗 `b8tqkcyam`（轨道 2，至 `SCG_DONE`）、`bc31sq2cu`（轨道 1，至 `EVAL_DONE`）。

### 轨道 2（已完成：2026-12-05 12:32 +08:00，总耗时 33m21s）

- 主结果 `tau=0.5`：S0 **64.105%**、S1 62.122%、S2 60.659%、S3 60.946%、**F_cloud 61.242%**；S0 planted 45.865%、F_cloud planted 41.735%。
- 路由诊断：干净误路由 CAC* **82/19,661 = 0.417069%**（< 0.5%，PASS）；云漏检 A **71/176,949 = 0.040125%**；分场景 S1 53（0.0899%）、S2 9（0.0153%）、S3 9（0.0153%）。
- tau 诊断：0.3 / 0.5 / 0.7 / 0.9 的干净误路由率为 0.5747 / 0.4171 / 0.3357 / 0.2797%，云漏检率为 0.0373 / 0.0401 / 0.0413 / 0.0469%。
- SCG：4,989 blocks，mean forest macro F1 **55.919%**；SCG 云图路由到 CAC* **58,932/58,983 = 99.913534%**（跨引擎泛化强证据）。
- 验收判定：clean `<0.5%` ✅、S0 `≥63.99%` ✅、F_cloud `≥61.0%` ✅（**3/3 PASS**）。
- 产物已同步 A10G 与本地；简报：`02A_Step2C3_轨道2简报.md`。
- 看门狗 `b8tqkcyam` 已正常退出。

### 轨道 1 seed 20261113（已完成：2026-12-05 15:15 +08:00）

- `epoch_24.pt`（固定末轮）SHA-256 `edf9fa9280e663d1b685c14b9950d07199361df63697d403d079077fbab30712`；可训练参数 **2,376,513**；训练 9,852.8 s（2h44m13s），评测 1,772.1 s（29m32s）。
- 主结果：S0 **64.091%**、S1 60.423%、S2 57.336%、S3 59.972%、**F_cloud 59.243%**；S0 planted 45.852%、F_cloud planted 40.568%。
- 与原 M2（64.100 / 54.427）差值：S0 **-0.009 pp**、F_cloud **+4.816 pp**；分场景 S1 +3.956、S2 +6.902、S3 +3.592。
- 门控：`g_clean` mean 0.002687 / p95 0.000340 / max 0.999999；`g_cloud` mean 0.999732 / p05 0.999990 / min 2.73e-05。
- 过线判定：S0 `≥63.99%` ✅、F_cloud `≥58.5%` ✅ → **PASS**。
- 按指令书 2.4，已启动 seed 20261114 / 20261115 扩展（含 SCG）：seed14 A10G `07:18:40Z`、seed15 Spot `07:18:45Z`；A 权重分别为 `2571072a…` / `38fccd64…`，均匹配；看门狗 `bnbfz8hbv` / `bl4xc1mbm`。
- seed13 轻量结果已同步本地（eval 全套、train_summary、日志、门禁回执）。

### 轨道 1 扩展种子进展

- **seed 20261115（Spot，已完成 18:19 +08:00）**：
  - `epoch_24.pt` SHA `0eed8d216f545eaa8c4806f4647bcfc307e8e0158f8ce540f8e1fce8fcb25b64`；训练 8,755.3 s，评测 1,549.6 s。
  - S0 **62.429%**、S1 60.215%、S2 56.977%、S3 59.250%、**F_cloud 58.814%**；S0 planted 40.850%、F_cloud planted 38.502%。
  - 纯 A seed15 基线 `val_select_clean = 62.405%` → M2_plus **+0.024 pp**，S0 保底成立；绝对阈值 63.99% 是 seed13 的 A 水平（64.090%），不适用于这颗偏弱 A 种子。
  - 门控：`g_clean` mean 0.004295 / p95 0.000573 / max 0.999992；`g_cloud` mean 0.999753 / p05 0.999982 / min 2.35e-05。
  - SCG：4,989 blocks，mean forest macro F1 **54.456%**，`passed=true`。
  - 轻量结果已同步本地。
- **seed 20261114（A10G，已完成 18:40 +08:00）**：
  - `epoch_24.pt` SHA `9d360db92eb2346fd39137b928fcfa80931ce3bbd1c79866746ede8f42a6f056`；训练 9,823.4 s，评测 1,770.1 s；SCG 完成。
  - S0 **63.505%**、S1 61.167%、S2 57.745%、S3 59.934%、**F_cloud 59.615%**；S0 planted 44.563%、F_cloud planted 41.253%。
  - 纯 A seed14 基线 `val_select_clean = 63.497%` → M2_plus **+0.008 pp**，S0 保底成立。
  - 门控：`g_clean` mean 0.003667 / p95 0.000703 / max 0.999994；`g_cloud` mean 0.999739 / p05 0.999997 / min 4.84e-05。
  - SCG：4,989 blocks，mean forest macro F1 **56.227%**，`passed=true`。
  - 轻量结果已同步本地。

### 三种子汇总（M2_plus，固定 epoch_24）

- S0 **63.342 ± 0.843%**（n=3）；F_cloud **59.224 ± 0.401%**（n=3）；SCG **55.341 ± 1.252%**（n=2，seed13 按指令 2.3 未跑）。
- F_cloud planted 40.108 ± 1.432%；S1 60.602 ± 0.501%；S2 57.353 ± 0.384%；S3 59.719 ± 0.406%。
- 每颗种子相对自身纯 A 的 S0 差值：+0.001 / +0.008 / +0.024 pp；平均 +0.011 pp。
- 沿用 2B 多种子口径参考：`S0_mean ≥63.23`、`F_cloud_mean ≥58.5`、`F_cloud_sd ≤0.50`、`SCG_mean ≥52.0` 均满足。
- `Ruling: 扩展种子 S0 判定采用「相对自身纯 A」口径 — 指令书 63.99% 的括号参照是 seed13 A=64.090%，而 A14/A15 基线为 63.497/62.405；三种子相对 A 均在 +0.03 pp 内 — 若组长要求所有种子绝对 S0≥63.99%，则 seed14/15 不满足，需另行决策。`
- GPU 复核（18:43 +08）：A10G `0 MiB, 0%`、Spot L4 `0 MiB, 0%`，无残留进程；实例保持运行。
- 最终交付：`02_Step2C3_双轨验收报告.md`、`02A_Step2C3_轨道2简报.md`、`step2c3_m2plus_seed_summary.csv/json`、`step2c3_track2_summary.csv/json`；关键 JSON/CSV 三处 SHA-256 已核对一致。
