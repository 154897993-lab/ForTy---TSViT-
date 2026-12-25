# Step 3（160k）高辉侧执行台账

- 计划文件：`01_Step3_160k_执行Agent任务指令书.md`（v1.0，2026-12-05）
- 执行开始：2026-12-05 12:18 UTC（远程 GPU-A `ubuntu@184.73.81.241`）
- 执行方式：远程流水线驱动器 `scripts/run_pipeline_gaohui.sh`（nohup 脱离会话，按指令书 7 阶段顺序自动推进）

## 开跑前核验（全部通过）

| 项 | 结果 |
|---|---|
| GPU | NVIDIA A10G，0 MiB / 23,028 MiB，0%（空闲） |
| 根盘 | 48 GB 可用（`/`） |
| NVMe | 13 GB 可用（只读数据源，不写权重/日志） |
| `cloud_haze_v2.py` SHA-256 | `19b34161d244cd5c29e669d09a9b7f1e434d1cd7355f6edcad882312cccb81da` ✅ |
| `train_parent.csv` SHA-256 / 行数 | `aa0adf990bd9f1fed917202e781b996ac98451fa9da7d9463dc51f5abe79270e` / 160,191 行 ✅ |
| `validation_manifest.csv` | 19,661 行 ✅ |
| `val_2000.csv` | 2,000 行 ✅ |
| 专属脚本 | `train_adapter_160k.py`、`train_anchored_160k.py`、`fastcheck_160k.py`、4 个评测脚本、`make_handoff_receipt.py` 均在 ✅ |
| 数据根 | `train` 160,191 个 npz、`validation` 19,661 个 npz ✅ |
| 残留训练进程 | 无 ✅ |

## 关键裁决（Ruling）

1. **轮数采用指令书默认值**：`EPOCHS_MAIN=25`、`EPOCHS_ADAPTER=24`（未收到组长改 18/12 的确认，按指令书默认）。成本：若组长随后要求 18/12，需停跑并调整计划。
2. **A14/A15 快检停跑线**：按「完全复用阶段 1」及总计划「同 A13」，以各自 20k 纯 A 基线 −0.5 pp 为停跑阈值：A13 `<63.59`（基线 64.090）、A14 `<62.997`（基线 63.497）、A15 `<61.905`（基线 62.405，基线值取自 Step 2C-3 正式验收报告）。成本：若组长只要求 A13 启用停跑线，A14/15 可能被过早暂停（可 `--resume` 恢复）。
3. **CAC\* 阶段一快检**：`S0<63.0` 仅记录告警、不自动停（按指令书）。
4. **快检在训练同卡期间以 `--device cpu` 运行**（指令书红线允许），不占 GPU。
5. **主表连续推进**：Adapter13 的 T46 首评结果仅作为分流汇报（供组长/阮业诚决策），我方 `CAC*13 → A14 → CAC*14 → A15 → CAC*15` 主表不停（指令书原文）。
6. **终评 T188–200 不自动化**：流水线在 7 个模型交接单完成后停止，`test_20148` 保持封存，等待阮业诚核对后统一开盒。

## 已启动状态（2026-12-05 12:18 UTC）

- 驱动器 PID：188917（PPID=1，已脱离 SSH 会话；`SigIgn` 含 SIGHUP）
- 当前阶段：A13（seed 20261113，25 轮，`train/A13/`，日志 `logs/A13.log`）
- 快检 watcher PID：188935（ep8→`fastcheck/A13_40k.json`，ep16→`fastcheck/A13_80k.json`，CPU）
- 状态文件：`pipeline/PIPELINE_STATUS.json`；流水线日志：`logs/pipeline.log`
- 首轮已见 step 200，loss 1.782（正常下降），GPU 显存 2.1 GB，无 OOM 迹象

## 后续阶段顺序（驱动器自动执行）

1. `A13` → 快检 40k/80k → `handoff/A13_handoff.{json,md}`
2. `Adapter13`（24 轮，固定 `epoch_24.pt`）→ T46 全量 eval（S0+S1–S3、SCG）→ `pipeline/reports/Adapter13_gate.json` → 交接单
3. `CACstar13_stage1`（25 轮，Clean-BN α=0.2 λ=1.0）→ 快检 → `CACstar13_ft`（5 轮，固定 `epoch_5.pt`）→ 交接单
4. `A14`（seed 20261114）→ 快检 → 交接单
5. `CACstar14`（anchor=`train/A14/best.pt`）→ 交接单
6. `A15`（seed 20261115）→ 快检 → 交接单
7. `CACstar15`（anchor=`train/A15/best.pt`）→ 交接单

## 运行记录

- **2026-12-05 13:05 UTC**：A13 epoch 1 完成并落盘 `last.pt`（epoch=1、step=5006、val_clean_f1=57.23%），训练自动续跑。
- **2026-12-05 18:23–18:53 UTC**：A13 **ep8（40k 步）快检完成**：`S0=66.360%`、`F_cloud=43.221%`、`S0_planted=51.171%`（checkpoint `fastcheck/A13_40k.pt`，SHA `a2b8b44a…9abd85`）。S0 高于 20k A13 基线 64.09，**未触发 `<63.59` 停跑线**；快检结束时训练已到 epoch 9 step 42400，继续正常。快检 CPU 实际耗时 ~29.8 分钟（与训练共用 4 核，略慢于文档估计）。
- **2026-12-06 00:38–01:08 UTC**：A13 **ep16（80k 步）快检完成**：`S0=70.312%`、`F_cloud=44.981%`、`S0_planted=55.553%`（checkpoint `fastcheck/A13_80k.pt`，SHA `2680c276…2f4f17`）。S0 较 40k 再升 +3.95 pp，远高于停跑线；训练已在 epoch 17 step 82400 正常继续。快检 CPU 耗时 ~30.3 分钟。
- **2026-12-06 08:41 UTC**：**A13 完成**（25 轮、125,150 步、总墙钟 73,328 s ≈ 20.37 h）。末三轮全量 `val_19661` 选模：ep23 `69.477%`、ep24 **`70.032%`（选中）**、ep25 `69.933%`；`best.pt` SHA-256 `85b61bb95665ae3a33ca4a67eb93a98fffc55611cbed0e9ac8061b642a100098`（23.72 MB，epoch 24）。`handoff/A13_handoff.{json,md}` 已生成并同步本地（本地/远程 SHA 一致 `960ab50d…9ddc`），`run_summary.json`、40k/80k 快检 JSON 已同步。
- **2026-12-06 08:42 UTC**：驱动器自动启动 **Adapter13**（`mode=multiscale_plus`、24 轮、120,144 步、A13 best.pt SHA 已核验一致），当前 GPU 显存 3.7 GB、系统可用内存 9.8 GB。
- **2026-12-06 06:45–约 09:32 UTC**：同机存在一个外部 CPU 评测（`step2c_v73_2c3` 阮业诚目录下的 seed13 SCG，只读观察、未触碰），占用约 1 个核，导致 Adapter13 早期步速偏慢；该进程约 09:32 UTC 结束。

## v1.1 判据修订（2026-12-06 09:10 UTC）

指令书更新为 **v1.1**，**废止旧 20k 绝对门槛（63.30 / 63.59 / 63.0）**，启用 160k 相对判据：

- **Adapter13 T46 首评**：`ΔS0 vs A13 ≥ −0.10 pp`（即 `S0 ≥ 69.932%`）、`F_cloud ≥ 58.5%`、`SCG ≥ 52.0%`；`F_cloud` 待 `A+R_160k` 出来后追加 `≥ A+R_160k + 1.5 pp`。
- **CAC\* 阶段一 40k/80k 快检**：比同 seed 的 A 同检查点低超过 **1.5 pp** 立即报告并停跑。`CAC*13` 阈值：40k `<64.86%`、80k `<68.81%`（A13 为 66.36 / 70.31）；`CAC*14/15` 阈值由 A14/A15 快检值动态计算。
- **CAC\* 终值**：额外跑全量 `val_19661` 单模型评测（`eval_single_fast_2c1.py --data-root <160k>`），报告 `ΔS0 vs A`、`F_cloud vs 58.5 / A+R_160k`。
- **A14/A15 40k/80k 快检**：只记录轨迹、不设停跑线（v1.1 未给绝对阈值）。
- 40k/80k 快检仍按 **30 min** 排期（CPU，与训练共用 4 核）。
- **执行切换**：2026-12-06 09:10 UTC 停止旧驱动器并用 v1.1 驱动器重启；因 Adapter13 当时尚无 `last.pt`，从第 1 轮重新开始（损失约 28 分钟）。A13 已完成，原详细交接单保留（`handoff` 函数改为已存在则跳过，避免覆盖详细版）。
- **2026-12-06 09:20 UTC（用户确认口径）**：**A14/A15 的 40k/80k 快检仅记录轨迹并回报**，快检 JSON 自动标注 `ref_model=A13`、`ref_S0` 与 `delta_vs_ref_pp`；**仅当低于 A13 同检查点超过 3 pp（40k <63.36%、80k <67.31%）或出现 NaN/明显训练崩溃时才停报**。**1.5 pp 停跑线仅用于 CAC\*13/14/15 对标同种子 160k A** 的 40k/80k 轨迹。已据此再次更新脚本并重启驱动器（Adapter13 从第 1 轮重启，累计损失约 38 分钟）；新增 `FASTCHECK_FAILED_*` 标志供监视器告警。
- **2026-12-07 07:13–07:51 UTC**：**Adapter13 T46 首评完成并全过（PASS_ALL=true）**：`S0=70.032%`（A13 `70.032%`，ΔS0=`0.0 pp`）、`F_cloud=66.739%`（≥58.5）、`SCG=62.626%`（≥52.0）。全量 `val_19661`，gated eval 1,772 s；SCG 4,989 blocks。交接单 `handoff/Adapter13_handoff.{json,md}`：`epoch_24.pt` SHA-256 `35a91d84b60a059bda2c4096d166f52a2cf49aa8915c450134bffaf9eaaa8353`（9.54 MB）。结果已同步本地并校验 SHA 一致（`835f9c8a…fde1`）。按计划，**阮业诚可继续 Adapter14/15**。
- **2026-12-07 07:51–07:54 UTC（故障与修复）**：CAC*13 自动启动时，`relative_fastcheck_spec` 的 Python 单行命令缺少 `import sys`，导致阈值计算报错、ERR trap 日志被捕获进 SPEC，CAC watcher 的 40k/80k 配置被污染（训练本身正常）。已修复（补 `import sys`；`log()` 改走 stderr，避免污染 `$(...)`），07:54 UTC 重启驱动器；**CAC*13 从第 1 轮重新开始**（损失约 2 分钟），正确配置为 `8:40k:64.86,16:80k:68.81 rule=stop ref=A13`。Adapter13 门禁报告/交接单保留未动。
- **2026-12-07 16:30–17:06 UTC**：**CAC*13 阶段一 ep8（40k 步）快检完成**：`S0=67.786%`（A13 40k 66.36%，**Δ=+1.426 pp**）、`F_cloud=66.183%`、`S0_planted=53.05%`；检查点 `CACstar13_stage1_40k.pt`（epoch 8、step 40,048，SHA `2661a0b3…0b100`）。阈值 64.86 未触发、无停跑，训练继续至 epoch 9 step 41,800。快检 CPU 实测 2,199 s（~36.7 分钟）；JSON 已自动标注 `ref_model=A13`、`ref_S0`、`delta_vs_ref_pp=1.426`。下一节点为 ep16（80k 步）快检，阈值 68.81%。
- **2026-12-08 01:07–01:44 UTC**：**CAC*13 阶段一 ep16（80k 步）快检完成**：`S0=71.010%`（A13 80k 70.312%，**Δ=+0.698 pp**）、`F_cloud=69.682%`、`S0_planted=57.805%`；检查点 `CACstar13_stage1_80k.pt`（epoch 16、step 80,096，SHA `a0e1078d…a8834`）。阈值 68.81 未触发、无停跑；快检结束时训练已到 epoch 17 step 85,000（约 68%）。快检 CPU 实测 2,183 s（~36.4 分钟）。两次快检均高于 A13 同检查点，CAC*13 轨迹健康。
- **2026-12-08 10:34–15:47 UTC**：**CAC*13 全部完成并交接**。阶段一 25 轮（96,016 s ≈ 26 h 40 m；末三轮选模 ep23 69.758 / ep24 70.090 / **ep25 70.202 选中**，stage1 `best.pt` SHA `040dd4cd…e94c34`）；阶段二 5 轮 anchored ft（16,986 s ≈ 4 h 43 m；`epoch_5.pt` SHA `178b0f9d…d2e85`，23.73 MB）。全量 `val_19661` 终值：**S0 70.522%、ΔS0 vs A13 +0.49 pp、F_cloud 69.266%（≥58.5 通过）**；40k/80k 快检 S0 67.786 / 71.010（Δ +1.426 / +0.698 pp）。`handoff/CACstar13_handoff.{json,md}` 与 `pipeline/reports/CACstar13_report.json` 已生成；详细版 MD 9,482 B（SHA `234f0e20…`），交接 JSON 已同步本地并校验一致（`f319eae2…`）。
- **2026-12-08 15:47 UTC**：流水线自动进入 **A14**（seed 20261114，25 轮）。A14/A15 快检按用户口径只记录并标注 vs A13，仅当低于 A13 同检查点 >3 pp（阈值 63.36 / 67.31）或 NaN/崩溃才停报。

## v1.2 判据修订（2026-12-08 16:18 UTC）

指令书升级为 **v1.2**，主要变化与执行决定：

- **Adapter14 / Adapter15 暂停，严禁启动**；Adapter13 产物完整保留作消融证据。我方驱动器本就不含 Adapter14/15，无需额外动作。
- **立即补 `CAC*13` 直接 SCG + `A+R_160k` 推理**：
  - SCG（`eval_scg_single_2c2.py`，4,989 blocks）由 v1.2 驱动器在 CAC*13 收尾处自动补跑（16:18 UTC 启动，GPU，~7 分钟）；此前并行启动的 CPU 版 SCG 已停止以避免重复。
  - `A+R_160k` 推理安排在 **A14 训练结束后的首个 GPU 间隙**（训练期间同卡全量评测违反红线）；结果写 `pipeline/reports/A_plus_R_160k.json`，供 `F_cloud ≥ A+R_160k + 1.5 pp` 判定。
- **快检规则**：A14/A15 **只记录轨迹并对比 A13（66.36 / 70.31），不自动停跑**（v1.2 取消 3 pp 崩溃保护线；NaN 仍由训练脚本自身拦截）；**CAC*14/15 统一以 A13 轨迹为准**，同检查点低 >1.5 pp（`<64.86 / <68.81`）才报告/停。
- **CAC* 终值报告新增直接 SCG**（≥52.0）；3/3 过线判据：`ΔS0 ≥ −0.10 pp`、`F_cloud mean/min ≥ 58.5%`、`SCG ≥ 52.0`、`F_cloud ≥ A+R_160k + 1.5 pp`。全部通过则按 v1.2 永久取消 Adapter14/15 与 Track 2 路由（待用户/组长确认）；任一不过线则等指令恢复 Adapter14/15。
- **执行切换**：2026-12-08 16:18 UTC 升级驱动器到 v1.2（PID 500569）；A14 因尚无 `last.pt` 从第 1 轮重启（损失约 30 分钟）。CAC*13 报告将由驱动器用补跑的 SCG 重新生成（含 SCG 字段）。
- **2026-12-08 16:18–16:28 UTC**：**CAC*13 直接 SCG 补测完成**：`SCG = 65.226%`（4,989 blocks、19,661 samples、`passed=true`）→ `SCG ≥ 52.0` 通过；`pipeline/reports/CACstar13_report.json` 已更新（SCG=65.226，A+R 仍 pending）；详细交接单已补入 SCG。
- **2026-12-08 16:27:46 UTC**：A14 按 v1.2 正式启动（epoch 1），快检 watcher 配置确认 `8:40k,16:80k ... rule=none ref=A13`（只记录、不自动停）。
- **2026-12-08 22:13–22:40 UTC**：**A14 ep8（40k 步）快检完成**：`S0=68.098%`（A13 40k 66.36%，**Δ=+1.738 pp**）、`F_cloud=48.750%`、`S0_planted=53.613%`；检查点 `A14_40k.pt`（epoch 8、step 40,048，SHA `3d00f0de…5fcb6`）。按 v1.2 `rule=none` 只记录，无停跑；快检结束时训练已到 epoch 9 step 42,200。CPU 实测 1,654.7 s（~27.6 分钟）；JSON 已标注 `ref_model=A13`、`delta_vs_ref_pp=1.738`。
- **2026-12-09 04:07–04:36 UTC**：**A14 ep16（80k 步）快检完成**：`S0=70.124%`（A13 80k 70.312%，**Δ=−0.188 pp**，基本持平）、`F_cloud=51.621%`、`S0_planted=54.72%`；检查点 `A14_80k.pt`（epoch 16、step 80,096，SHA `de0961e3…d3a17`）。`rule=none` 只记录，无停跑；快检结束时训练已到 epoch 17 step 82,400。CPU 实测 1,657.2 s（~27.6 分钟）；JSON 标注 `ref_model=A13`、`delta_vs_ref_pp=-0.188`。
- **2026-12-09 11:00 UTC**：**A14 完成并交接**（25 轮、125,150 步，总墙钟 66,739 s ≈ 18 h 32 m，0.517 s/step）。末三轮全量选模：ep23 69.998%、ep24 69.941%、**ep25 70.110%（选中）**；`best.pt` SHA-256 `ab4985d937aa743f9309ef115526c1e0c42298a60a65babbdab1c04eec7a61f2`（epoch 25）。`handoff/A14_handoff.{json,md}` 已生成。快检轨迹：40k 68.098%（+1.738 vs A13）、80k 70.124%（−0.188 vs A13）。
- **2026-12-09 11:00 UTC 起**：v1.2 驱动器曾在 A14→CAC*14 的 GPU 间隙启动 **A+R_160k 推理**（`eval_ar_v72.py`，A13/best.pt）；**11:10 UTC 因 v1.5 生效立即停止**（评测归阮侧），A+R 未产出。

## v1.5 判据修订（2026-12-09 11:10 UTC）

指令书升级为 **v1.5**：

- **主线不变**：`A14（已完成）→ CAC*14 → A15 → CAC*15`；**Adapter14 / Adapter15 保持暂停，严禁启动**。
- **评测全归阮业诚 GPU-B**：`CAC*13` 直接 SCG、`CAC* stage1` 评测、`A+R_160k`、第一层双维扫描与终评均由阮侧承接；GPU-A 只做训练 + 40k/80k 快检，不接评测、不接临时插单。
- **新增必交权重**：每颗种子 `CAC* stage1` 的 `epoch_25.pt` 必须完整保留，并用 `make_handoff_receipt.py` 生成 `CACstar{13,14,15}_stage1_handoff.{json,md}`；seed13 立即交阮无条件评测，seed14/15 保留备条件触发。
- **快检规则**：`A14/A15` 相对 A13 同检查点（66.36/70.31）低 >1.5 pp（`<64.86/<68.81`）→ **立即停跑并报告**；`CAC*14/15` 同阈值 → **只报告、不自动停**。
- 主表严格锁 `(0.4, 0.6)`，不混 Protocol-Rand；`test_20148` 严禁触碰。

**执行记录：**

- **2026-12-09 11:10 UTC**：停止 GPU-A 上的 A+R_160k 评测，清理旧驱动/孤儿 CAC*14 训练（`train/CACstar14_stage1/` 为空目录，未产生权重）；`pipeline.lock` 已释放（LOCK_FREE）。
- **2026-12-09 11:10 UTC**：生成并同步 **`CACstar13_stage1_handoff.{json,md}`**：检查点 `train/CACstar13_stage1/epoch_25.pt`，SHA-256 `07440a24bf1b839c24ecd74587511695f2e7b64296149167602ed778a4ff2c86`，23,733,551 B，epoch 25 / step 125,150。本地与远程哈希一致：JSON `b0c292d5346464a755849c95e5e7736acfbd2ba663b2a0438aa7f345f61627bf`，MD `1b3d85895ea338b817bca418f4704de4764e130563b22c5ab3c5f0e0297b1b33`。**可供阮业诚立即启动 seed13 无条件评测。**
- **2026-12-09 11:12 UTC**：**A14 详细版交接单完成**（`handoff/A14_handoff.md`，SHA-256 `1e38193778625152d07d108f5863d027ce525e15635747bdf2fdff75c1334fe7`；11:30 UTC 已补入 CAC*14 对标 A14 的修正），已上传远程并与本地一致；机器回执 JSON `4e4b5106…` 未变。A14：25 轮/125,150 步/66,739.2 s（18 h 32 m）；选中 ep25，全量 S0 70.110%；40k/80k 快检 68.098%（+1.738 vs A13）/ 70.124%（−0.188 vs A13），按 v1.5 阈值同样通过。
- **2026-12-09 11:14:14 UTC**：驱动器升级 **v1.5**（本地/远程 SHA `29a1ffc3714206e81b13814240a0549b78592d0e357257ecdeb9fa9627b03be8`）并启动（PID 623056，`setsid` 脱离 SSH）。自动跳过 A13/Adapter13/CAC*13/A14（均已验收）；**CACstar14_stage1 开始训练**（训练 PID 623117，快检 watcher 623118；spec `8:40k:64.86,16:80k:68.81 rule=report ref=A13`）。后续自动 `CAC*14 ft → A15 → CAC*15`，每颗种子 stage1 完成后强制生成 `epoch_25` 交接单。
- **v1.5 费用提醒**：若 Spot L4（`44.222.246.86`）当前空闲无任务，请按“Spot 空闲即停”原则提醒用户关停；按需 A10G 保持运行。

### 2026-12-09 11:30 UTC 用户口径修正：CAC*14 快检对标 A14

- 用户明确：**CAC*14 以 A14 `best.pt` 为锚；40k/80k 快检对标 A14 的 `68.098 / 70.124`，不再使用 A13 的 `66.36 / 70.31`；同检查点低于 A14 超过 1.5 pp 才报告/停。**
- 新阈值：40k `< 66.598%`、80k `< 68.624%`（= A14 快检值 −1.5 pp）。
- 已替换 CAC*14 stage1 快检 watcher：旧 PID 623118（spec `64.86/68.81`、`rule=report`、`ref=A13`）→ **新 PID 624934**（spec `66.598/68.624`、`rule=stop`、`ref=A14`）。训练 PID 623117 未受影响；ep8 快检尚未发生（训练当时在 ep1 step 1200 左右）。
- 驱动器脚本已改为按“同种子 A”动态计算（`relative_fastcheck_spec "$a_model" 1.5`；CAC*14 `rule=stop`，CAC*15 `rule=report`），新 SHA-256 `8129205d494ca108a384dc70a146e7d7e85bc75131d2f827024b9c263b0c8e26`，并用 `mv` 原子替换（运行中的 PID 623056 保持旧 inode 不受影响）。
- **注意（已于 2026-12-10 05:34 UTC 解决）**：当时运行中的驱动器为旧逻辑；实例重启后已用更新版脚本重启（PID 2258），CAC*14 实际按 A14 阈值运行，`CAC*15` 将自动以 A15 自身快检值 −1.5 pp 计算（v1.5 为只报告），无需手动替换 watcher。
- CAC*15 参考原则同上：使用 A15 的 40k/80k 快检值（A15 完成后可得），不再回退到 A13。
- **2026-12-09 19:22–19:45 UTC：CAC*14 stage1 40k 快检完成**：`S0=67.129%`（A14 68.098%，**Δ=−0.969 pp**）、`F_cloud=66.312%`、`S0_planted=51.607%`；检查点 `fastcheck/CACstar14_stage1_40k.pt`（epoch 8、step 40,048，SHA `04cb4f93116f55429759a168e3bba773f118db387a44d85df4b67daf74ad007f`）。新阈值 66.598 未触发（余量 +0.531 pp），训练未停，快检结束时已到 epoch 9 step 41,200；CPU 实测 1,391.3 s（约 23.2 分钟）。
- **2026-12-10 03:52–04:14 UTC：CAC*14 stage1 80k 快检完成**：`S0=70.653%`（A14 70.124%，**Δ=+0.529 pp**）、`F_cloud=70.075%`、`S0_planted=56.347%`；检查点 `fastcheck/CACstar14_stage1_80k.pt`（epoch 16、step 80,096，SHA `bf0450b06f96481112729501ecf175bbceb8a0af72c7ea8b557a2f9d06625f7e`）。阈值 68.624 未触发（余量 +2.029 pp），训练未停，快检结束时已到 epoch 17 step 81,000；CPU 实测 1,347.6 s（约 22.5 分钟）。**40k/80k 两项均通过 A14 相对口径（−0.969 / +0.529 pp）**，进入 stage1 末段（ep17→25）。
- **2026-12-10 04:51 UTC 连接异常**：监视器连续 5 次 SSH 失败后退出（`REMOTE_UNREACHABLE`）。本机 `Test-NetConnection` 显示 TCP 22 可建立，但 SSH 在 `kex_exchange_identification` 阶段被远端关闭；疑似 sshd `MaxStartups`/瞬时限流，非实例宕机。训练与驱动器在远端独立运行，预计不受影响。已启动每分钟重试（后台任务 `bdzckulca`，最多 60 次），恢复后立即核对 CAC*14 stage1 状态与文件。
- **2026-12-10 05:33 UTC 实例重启后恢复**：实例 uptime 19 min（用户重启）；重启前训练日志到 ep18 step 85,800，但 `last.pt` 仅保存到 **ep17 / step 85,102**（05:04 UTC），因此丢失 ep18 约 700 步（约 10 分钟）。重启后确认：`pipeline.lock` 空闲、`/opt/dlami/nvme` 160k 数据仍在、无残留训练进程。已重新启动驱动器（**PID 2258**）；自动跳过 A13/Adapter13/CAC*13/A14，**CAC*14 stage1 以 `--resume` 恢复**（`resume_loaded`: ep17→18，step 85,102，provenance_verified=true；训练 PID 2319）。新版 per-anchor watcher 已启动（spec `66.598/68.624`、rule=stop、ref=A14，PID 2320）。监视器已重启（后台任务 `bb3j4ab9g`）。
- **2026-12-10 13:33:56 UTC：CAC*14 stage1 完成并交接**：25 轮 / 125,150 步，`run_summary` 墙钟 92,997.9 s ≈ **25 h 50 m**（0.727 s/step；含 05:34 起的续跑段）。末三轮全量选模：ep23 69.896%、ep24 69.940%、**ep25 70.243%（选中）**；stage1 `best.pt` SHA `23e44988151e5bcc21f5dd79d540f332ef463cc39ced8ef871e0378bd0d8c4ae`。v1.5 必交 `epoch_25.pt` SHA `daf4a887f4dd8b0dc5558f37b266ac8d282b1c54bfeb2cd6c9223452501ac3e5`（23,733,551 B，epoch 25 / step 125,150）；`handoff/CACstar14_stage1_handoff.{json,md}` 已生成并同步本地：JSON SHA `e89d1b03757619d12eb7750aa46fad0047cc6e13f3f552f4ecb3207ac080718b`，MD SHA `cd06d2a70a1172475971f7fd686c8f1de0632a4f793a87e3c690549dec504579`。40k/80k 快检 67.129%（−0.969 vs A14）/ 70.653%（+0.529 vs A14），均通过。驱动器已自动进入 **CACstar14_ft**（5 轮 anchored FT，13:33:56 UTC 启动；按 CACstar13 同配方约 4 h 43 m 估算，预计 **18:15–18:30 UTC** 完成）。监视器已重启（后台任务 `brru3ffj2`）。
- **2026-12-10 18:11:36 UTC：CAC*14 全部完成并交接**：阶段二 5 轮 anchored FT 耗时 16,651.5 s ≈ **4 h 37 m 31 s**（0.665 s/step；mean loss 0.6736→0.6686）。固定 `epoch_5.pt` SHA `a9d51b2538601b5b73b4153eebf1d9a39ec491d5f783d1dab3d7e5db4fda4678`（23,734,675 B，epoch 5 / step 25,030）。`handoff/CACstar14_handoff.{json,md}` 已生成并同步本地：JSON SHA `2390afbdf055e6d1c001ac564620146fd0044870ce944764276ae81fadde7f60`；MD 已于 2026-12-11 00:07 UTC 升级为详细版（13,203 B，SHA `f8b912ea1f55b3019eaa102a595a34729969f75b3aded86fbf26252340810070`，本地/远程一致）。驱动器随即自动启动 **A15**（seed 20261115；训练 PID 51653、watcher 51654；快检 spec `8:40k:64.86,16:80k:68.81`、rule=stop、ref=A13）。当前驱动器 PID 2258 为更新后的 per-anchor 脚本，`CAC*15` 将自动以 A15 自身快检值计算阈值，无需手动替换 watcher。
- **2026-12-11 00:10–00:40 UTC：A15 40k 快检完成**：`S0=65.464%`（A13 66.36%，**Δ=−0.896 pp**）、`F_cloud=40.426%`、`S0_planted=51.639%`；检查点 `fastcheck/A15_40k.pt`（epoch 8、step 40,048，SHA `e4bfce7122f18a7321138e3e9794068b0cebefaaf721601fc80a2418cd3ae43b`）。阈值 64.86 未触发（余量 +0.604 pp），训练未停，快检结束时 ep9 step 42,200；CPU 实测 1,736.5 s（约 28.9 分钟）。下一节点 ep16（80k），阈值 68.81。
- **2026-12-11 01:55 UTC 再次 SSH 瞬断**：监视器连续 5 次失败后退出；本机测试 TCP 22 可建立、SSH 仍在 `kex_exchange_identification` 阶段被远端关闭，与 2026-12-10 04:51 同一现象。A15 训练在远端独立运行（预计 ~06:10 UTC 出 80k 快检），预计不受影响。已启动每 90 秒重试（后台任务 `b1kvpomsp`，40 次 ≈ 60 分钟）。
- **2026-12-11 02:11 UTC SSH 恢复**：重试第 11 次成功（断开约 16 分钟）。核对：驱动器 PID 2258 正常，A15 已到 **ep11 / step 52,400**，无 STOP/WARN/FAILED 标志，80k 快检尚未到点。监视器脚本已将 SSH 失败容忍从 5 次提高到 **10 次（约 20 分钟）**，避免瞬断导致监视器中止；随后重新启动监视器。
- **2026-12-11 02:12–02:28 UTC 第三次 SSH 瞬断 + 用户口径修正**：02:11 恢复后监视器刚重启即再次在 KEX 阶段被关闭；为降低连接压力已停止监视器，改为每 **120 秒**单路重试（后台任务 `bvbl1p0qg`，30 次 ≈ 60 分钟）。用户新口径：**A15 的 40k/80k 按 A15 自身轨迹记录，不再用 A13/A14 代替**。已更新本地驱动器：`stage_a` 的 A14/A15 分支改为 `rule=none`、`ref=""`、只记录，不再以 A13 阈值停跑。待 SSH 恢复后立即执行：①原子替换远程驱动脚本；②替换 A15 80k watcher 为 record-only；③重启监视器。A15 80k 预计 ~06:00 UTC，时间充足。
- **2026-12-11 02:34 UTC 驱动上传成功，watcher 替换待完成**：`bvbl1p0qg` 第 4 次重试恢复（02:33:56 UTC，A15 ep11 step 55,000）。已成功原子替换远程驱动器：本地/远程 SHA `d88a5071e08762ff37e395dce19461c9a6cca8de1c423be76649b66e4e3a09b2`，A14/A15 快检为 record-only。随后执行“kill 旧 watcher 51654 + 启动新 watcher”的 SSH 会话再次在 KEX 阶段被关闭，**结果未确认**；旧 watcher 可能仍在。
- **2026-12-11 02:35 UTC watcher 替换改为“首次成功即执行”**：02:34:47 恢复后确认旧 watcher 51654 仍在（`rule=stop, ref=A13`）；紧接着的替换命令又在 KEX 阶段被关闭。已改为后台重试：每 180 秒尝试一次，**首个成功连接立即执行替换**（kill 51654 → 启动 `8:40k,16:80k rule=none ref=""` 新 watcher → 输出 `A15_FIX_DONE`），任务 `bzfnwi7u0`（30 次）。A15 80k 预计 ~06:00 UTC，仍来得及。
- **2026-12-11 02:35:32 UTC A15 watcher 替换完成**：旧 51654 已终止；新 watcher **PID 86722** 启动，`A15_watcher.log` 确认 `spec=8:40k,16:80k global_threshold=0 rule=none ref= pid=51653`。A15 当时 **ep12 step 55,200**。80k 将只记录 A15 自身 S0（不再标注/比较 A13/A14），也不自动停跑。驱动器新版 SHA `d88a5071…` 已生效；监视器已重启（后台任务 `bn14d66ej`）。`CAC*15` 开始时将读取 `A15_40k.json` / `A15_80k.json` 计算 −1.5 pp 阈值（rule=report）。
- **2026-12-11 06:15–06:35 UTC：A15 80k 快检完成（record-only）**：`S0=70.397%`、`F_cloud=42.736%`、`S0_planted=55.941%`；检查点 `fastcheck/A15_80k.pt`（epoch 16、step 80,096，SHA `9fb7c8fae3f2240645288089eb6e4de7021407a783757e7ee514cacdad46b900`）；CPU 实测 1,206.3 s（约 20.1 分钟）。JSON **无 `ref_model`/`delta` 字段**，确认只记录 A15 自身轨迹。A15 轨迹：**40k 65.464% → 80k 70.397%**；训练继续至 ep17 step 81,600，无 STOP/WARN/FAILED。`CAC*15` 参照阈值由此确定：**40k 63.964%、80k 68.897%**（低于才报告，rule=report）。A15_40k/80k JSON 已同步本地（SHA `02fc36f7…` / `82f1de76…`）；监视器重启（后台任务 `bugwc82j7`）。
- **2026-12-11 13:24:42 UTC：A15 完成并交接**：25 轮 / 125,150 步；墙钟 69,172.3 s ≈ **19 h 12 m 52 s**（0.535 s/step）。末三轮全量选模：**ep23 70.162%（选中）**、ep24 70.125%、ep25 70.129%；`best.pt` SHA `aa2c6d74cbfce9045035f0067aed244a20e20275c40e069dcd6654bad323c54d`（23,716,991 B，epoch 23 / step 115,138）。40k/80k record-only 快检 65.464% / 70.397%（无 ref 字段）。`handoff/A15_handoff.json` SHA `b2bd107cff3555ad96bfb90e16af84a0902c509e7ee4d548dd0bd3479953b229`；**详细版 MD 已生成**（10,845 B，SHA `1e568a201db4959dc540aae93831bdf70853f723b677fc19b8d218700eda9f25`，本地/远程一致）；`run_summary.json` SHA `06d6fc5f…`。驱动器于 **13:24:43 UTC** 自动启动 **CACstar15_stage1**（训练 PID 124681、watcher 124682；快检 `8:40k:63.964,16:80k:68.897 rule=report ref=A15`）。监视器重启（后台任务 `bb290b1jq`）。

## v1.6 修订（2026-12-11 13:40 UTC 读取）

指令书升级为 **v1.6：仅剩 CAC*15 收官 + GPU-A 接管三项评测**。

- **快检口径**：全面 `record-only`——40k/80k 只记录自身轨迹，不跨种子比较、**不设停跑线、绝不因快检停训练**。CAC*15 备查参考线 `40k 63.964 / 80k 68.897`（A15 −1.5），低于只报告、不改配方、不重训。训练安全网仅：不崩、loss 有限、`val_2000` 与同轮次 A 偏离超 3 pp 报一次警。
- **CAC*15 三个必须点**：
  1. 阶段一 `epoch_25.pt` **必须完整保留并单独出 handoff**（另 `best.pt` 也要单独 handoff），不可只留 `final.pt`/`best.pt`；
  2. 阶段二 `--anchor-ckpt` 必须是 **`train/A15/best.pt`（ep23，SHA `aa2c6d74…`）**，严禁 `epoch_25.pt`/`last.pt`；
  3. 阶段二固定 `epoch_5.pt`，配方不变（γ=0.5, α=0.1, λ=1.0, μ=0.0, LR 5e-5→1e-5, 5 轮），严禁挑轮。
- **判定线**：单种子 S0 ≥ **70.062%** 即过（70.062–70.162 均算过）；三种子均值线 70.001%；严禁加跑种子；**低于 70.062% 不重跑、不改配方、不挑 epoch，直接报数**给用户/组长。`Adapter15` 严禁启动，`test_20148` 封存。
- **CAC*15 完成后 GPU-A 按序接管三项评测**（全部 `val_19661`，只碰 `validation`）：
  1. `A+R_160k` 推理（A13/A14/A15 `best.pt`，真值云掩膜 M≥0.5 + 跨季中位数恢复，产出三种子 `F_cloud` 基准）；
  2. `CAC*13` 直接 SCG（`eval_scg_single_2c2.py`，`epoch_5.pt`，4,989 块，约 7 分钟）；
  3. 第一层浓度扫描：`coverage ∈ {0.20,0.40,0.60,0.80}` @ `alpha_op=0.60`；`alpha_op ∈ {0.35,0.60,0.85}` @ `coverage=0.40`；模型覆盖 CAC* / A / A+R / Adapter13 / DualSup / CAC* stage1，输出 `F_cloud` 与 `ΔF vs A / A+R / DualSup` 汇总并同步本地。
- **执行状态**：本地驱动器 `stage_cac` 已按 v1.6 更新：n=15 生成 `CACstar15_stage1_ep25_handoff` 与 `CACstar15_stage1_best_handoff` 两份；FT 前硬核验 A15 anchor（路径/SHA 前缀/epoch==23）；FT 后写 `pipeline/reports/CACstar15_summary.json`（stage1 ep25 / stage1 best / stage2 ep5 三个 SHA）并纳入 handoff notes。**当前运行中的驱动器仍是旧逻辑**（stage1 完成时只会生成旧的 `CACstar15_stage1_handoff`），需在 stage1 完成时手动补生成两份 v1.6 handoff；待 SSH 恢复后上传新驱动。
- **SSH 瞬断**：读取 v1.6 时 SSH 再次在 KEX 阶段被关闭；重试任务 `bbi0psaq6` 每 120 秒尝试（30 次）。CAC*15 stage1 在远端独立运行，不受影响。
- **2026-12-11 14:19 UTC SSH 恢复并完成 v1.6 部署**：第 14 次重试成功（断开约 26 分钟）。核对：CAC*15 stage1 已到 **ep1 step 4,600**，训练 PID 124681、watcher 124682 正常，无标志；`train/CACstar15_stage1` 尚无权重（ep1 未结束，正常）。**A15/best.pt 硬核验通过：epoch 23、SHA `aa2c6d74cbfce9045035f0067aed244a20e20275c40e069dcd6654bad323c54d`。** v1.6 驱动器已上传并原子替换，远程 SHA `28b89e40f348cfb9311e0c7312f9eb05249f85d3adec55f0377066e3f72c93fd`（运行中的 PID 2258 仍持旧 inode；stage1 完成时旧驱动只会生成旧名 handoff，需手动补两份 v1.6 handoff）。监视器已重启（后台任务 `buhyx4sr1`）。

## v3.0 / v8.1 主表切换（2026-12-11 15:00 UTC）

指令书再次升级为 **v3.0：v8.1 随机主表 R-CAC* 三连**，**旧 v1.x 固定版队列全部作废**。

- **止损**：2026-12-11 **14:58:43 UTC** 主动终止 CAC*15 stage1（当时 ep2 / step 7,800；训练 PID 124681、watcher 124682、驱动器 PID 2258 均已终止；GPU 0 MiB）。`logs/CACstar15_stage1.log` 已追加 `manual_stop` 事件，注明“主表切换 v8.1 随机浓度，主动终止（非训练失败）”；标记 `pipeline/STOPPED_CAC15_FOR_V81`。`Adapter15` 未启动。
- **归档**：`$W/archive_fixed_v73/` 已建立，`cp -a` 复制 CAC*13/14 的 `best.pt`/`epoch_5.pt`/`epoch_25.pt` 与 handoff（共 14 个文件，只复制不移动），生成 `INDEX.md` + `SHA256SUMS.txt`（`sha256sum -c` 全 OK）；根盘剩余约 46 GB。
- **v8.1 代码接线（默认关闭，cloud_haze_v2.py 零修改）**：
  - `repo/v72_data.py`：`ForTyV72Dataset` 新增 `rand_cloud_v81`、`cov_min/cov_max`、`alpha_min/alpha_max`、`rand_cloud_mode="sample"`；dual 分支按 `derived_seed("rand_alpha_v81", train_seed, epoch, sid)` 逐样本采样 `alpha_i ~ U(0.35,0.85)`，再调用 `v2.apply_training_cloud(..., coverage_range=(0.10,0.70), alpha_choices=(alpha_i,))`；item 额外返回 `cloud_coverage/cloud_alpha_op/cloud_applied` 供门禁统计。
  - `repo/train_v72.py` / `scripts/train_anchored_160k.py`：新增默认关闭的 `--rand-cloud-v81 --cov-min 0.10 --cov-max 0.70 --alpha-min 0.35 --alpha-max 0.85` 及 provenance 字段；FT 脚本新增 `--max-steps` 仅用于 smoke。远程哈希：`v72_data.py` `5b1d5c42…`、`train_v72.py` `2f05c194…`、`train_anchored_160k.py` `cffbb0fd…`；`cloud_haze_v2.py` SHA 仍为 `19b34161…`。
- **门禁 ①（100 batch 分布单测）通过**（2026-12-11 15:03:30 UTC，64.6 s）：100 batches / 3,200 samples；coverage min/max/mean = `0.100375 / 0.699675 / 0.399267`，alpha_op = `0.350365 / 0.849655 / 0.600354`，applied 比例 1.0；epoch 1/2 的 alpha 与 coverage 种子均不同；JSON `fastcheck/v81_dist_test_100b.json`（SHA `eebf7bd1…`，已同步本地）。
- **门禁 ②（R-CAC*13 smoke）通过**（2026-12-11 15:07:06 UTC）：
  - 第一次因 `--monitor-val-manifest` + `--select-val-manifest` 触发 dual-validation 与 `--max-steps` 冲突而失败（stage1 rc=1，未训练）；改用 `--val-manifest val_2000.csv` 后重跑成功。
  - stage1：**200 步**，loss `2.490852–2.820589` 全部有限；stage1 best.pt SHA `f7b90fd729b6281b95f4db37cb569d9c0c2412da50aa011be9837217b428d426`。
  - stage2：**10 步**，loss `2.945940–3.401700` 全部有限；init SHA 与 stage1 best 一致；anchor = A13/best.pt，SHA `85b61bb95665ae3a33ca4a67eb93a98fffc55611cbed0e9ac8061b642a100098`；峰值显存 **274.74 MB**。
  - 全部 checks 为 true（rc、步数、loss 有限、无 NaN/Inf、anchor/init SHA、VRAM<4096MB）；`smoke/RCACstar13_smoke/smoke_summary.json` SHA `80ca579b…`，已同步本地；GPU 已清零、无残留 smoke 进程。
  - **正式 R-CAC*13 25+5 尚未启动，等待用户/组长确认门禁结果后放行。**
- **给组长的说明已生成**：`handoff/V81_主表切换与门禁汇报_组长.md`（7,634 B，SHA `9fd4acf1b3a637839204b28c05527f4a25f85c10eb8ea0dbb3c4425248956bc7`），涵盖止损、归档、v8.1 接线、门禁①/②结果与放行申请。
- **默认口径 100 batch 单测通过（`--rand-cloud-v81` OFF）**（2026-12-11 16:01:12 UTC）：100 batches / 3,200 样本；coverage `0.200281–0.649756`、均值 **0.424450**（目标 0.425 ±0.02）；alpha_op 唯一值 **严格 `{0.35, 0.60, 0.85}`**（计数 1,088 / 1,101 / 1,011，无插值）；`cloud_haze_v2.py` SHA 仍 `19b34161…`；贴云比例 1.0；耗时 65.12 s。结果 `fastcheck/default_dist_test_100b.json`（SHA `080e87e745aaeab23f0a2147b71f2168404d14e6cd6ce8ba5927ff259a091c68`，本地/远程一致）；测试脚本 SHA `8163bf3e…`。
- **默认口径单测报告已生成**：`handoff/默认口径_100batch_单测报告_组长.md`（3,942 B，SHA `675b1bd7f611a6a5efaea952c36c4cedb5dcdc725e3f7243f936f3fb5405932e`），含结果文件 SHA 与三项确认。

## v5.3 执行（2026-12-11 16:30 UTC 起：默认逐样本随机口径收官）

- **v5.3 口径**：全项目训练一直采用默认逐样本随机加云（cov ~ U(0.20, 0.65)、alpha ∈ {0.35, 0.60, 0.85} 三档），`(0.40, 0.60)` 仅为验证评测网格；`--rand-cloud-v81` 保持关闭（代码不回滚，留作备胎）；20k 不再核；PASTIS 暂停。严格单机单卡串行，任意时刻 GPU 只跑一个任务。
- **开跑前核验（16:31 UTC，全部通过）**：GPU-A 空闲 0 MiB / 23,028 MiB；根盘 46 GB、NVMe 13 GB（只读）；`cloud_haze_v2.py` SHA `19b34161…`；`train_parent.csv` SHA `aa0adf99…`（160,191 行）；`validation_manifest.csv` SHA `9e9f41aa…`（19,661 行）；`CACstar14_ft/epoch_5.pt` SHA `a9d51b2538601b5b73b4153eebf1d9a39ec491d5f783d1dab3d7e5db4fda4678` 与指令一致；无残留训练/评测进程。
- **16:33:33 UTC：步骤 1 启动** —— CAC*14 `epoch_5.pt` 全量 `val_19661` 评测：S0–S3（固定 `(0.40, 0.60)`、3 云种子，`eval_single_fast_2c1.py`）→ `eval/CACstar14_ep5/`；结束后串行跑 SCG（4,989 块，`eval_scg_single_2c2.py`）→ `scg/CACstar14_ep5/`。runner `scripts/run_eval_CACstar14_ep5.sh`，日志 `logs/CACstar14_eval_pipeline.log`。
- **16:35 UTC：间隙小事完成** —— `archive_fixed_v73/INDEX.md` 顶部已补【口径勘误】行（新 SHA `760ac06457bcf3f33b66bf72830ace46c9a66f3f845d8d5e38cbb29cb0af298e`）。

### 步骤 1 完成（CAC*14 `epoch_5.pt` 全量评测，2026-12-11 17:10:29 UTC）

- 16:33:33–17:10:29 UTC：`eval_single_fast_2c1.py`（S0–S3，固定 `(0.40, 0.60)`、`alpha_op=0.60`、3 云种子）+ `eval_scg_single_2c2.py`（4,989 块）串行完成，`EVAL_RC=0`、`SCG_RC=0`。检查点 `CACstar14_ft/epoch_5.pt` SHA `a9d51b25…`，19,661 样本，`split=validation`、`official_test_accessed=false`。
- **结果**：S0 **69.895%**、S1 69.482%、S2 68.964%、S3 68.961%、F_cloud **69.136%**、SCG **65.065%**。
- **ΔS0 vs A14（70.110%）= −0.215 pp**（未达 `S0 ≥ 同种子 A − 0.1` 判据）；F_cloud 69.136%（≥58.5 通过；`≥ A+R_160k + 1.5` 待步骤 3）；SCG 65.065%（≥52.0 通过）。
- 产物与 SHA：`eval/CACstar14_ep5/`（`eval_summary.json` `ed0958c4…`、`metrics.csv` `560a06a6…`、`scene_summary.csv` `1b13608e…`、`block_confusions.csv` `451ecabb…`）；`scg/CACstar14_ep5/`（`scg_interface_check.json` `368428b5…`、`scg_block_summary.csv` `3949bec0…`）；`logs/CACstar14_eval_pipeline.log` `5be8c879…`。已同步本地，SHA 全部一致。
- **口径说明**：CAC*14 交接单（v1.5）中的 70.243% 是**阶段一选模值**，不是 `epoch_5.pt` 最终评测值；本次为该权重首次全量终评。

### 步骤 2 启动（CAC*15 v5.3 从头复跑）

- **17:11:18 UTC**：`scripts/run_rcac15_v53.sh` 启动。stage1 使用全新干净目录 `train/CACstar15_v53_stage1`（seed 20261115、25 轮、双验证集、`--rand-cloud-v81` 未传），GPU 利用率 96%、显存约 2.6 GB。
- runner 内置串行保护：stage1 成功后先硬核验 `train/A15/best.pt` SHA 前缀 `aa2c6d74` 且 `epoch==23`，再启动 stage2（5 轮 anchored FT，固定 `epoch_5.pt`）；日志 `logs/CACstar15_v53_stage1.log` / `logs/CACstar15_v53_ft.log`，总控 `logs/CACstar15_v53_pipeline.log`。
- 80k（epoch 16）里程碑监视已启动：到点上报 S0 趋势后继续跑，不停训。

### Spot 实例安排（2026-12-12）

- **用途**：低重要性、纯验证集（`val_19661`）实验；不承担主链路训练。所有产出每 3 分钟 `aws s3 sync` 到 `s3://paper1-forty-20261125-7a4c/forty_v1/spot-gaohui-20261212/`，随时可被回收。
- **实例变更**：首台 `44.203.43.112`（T4）在 06:43 UTC 自举接近完成时被回收；新实例 **`34.205.225.31`**（Tesla T4 15 GB，NVMe 109 GB）于 07:03–07:08 UTC 完成自举：conda 环境 6 GB、`repo/scripts`、inputs、CAC*13/14 ep5 + A13/14/15 best、验证集 19,661 文件（22 GB）。校验：`cloud_haze_v2.py` SHA `19b34161…`、`validation_manifest.csv` SHA `9e9f41aa…`、torch 2.13.0+cu126 在 T4 可用。
- **双机互信**：Spot 生成的 `id_ed25519_sync` 公钥已加入 GPU-A `authorized_keys`（限本条）。
- **Job 1（进行中）**：07:08:54 UTC 启动 CAC*14 `epoch_5.pt` 的 S0–S3 全量复评（`eval_single_fast_2c1.py`，输出 `eval/CACstar14_ep5_spot/`），用于与 GPU-A 的 S0 69.895% 做跨机一致性对照 → S3 `eval/CACstar14_ep5_spot/`。
- **规则**：Spot 结果仅作辅助/交叉验证，正式主表仍以 GPU-A 为准；`test_20148` 不触碰。

**Spot 回收与第三次安排（2026-12-12 08:37 UTC）**

- 第二台 `34.205.225.31` 于 07:19 UTC 左右被回收（开机约 16 分钟）。Job1 当时已跑到 3,200/19,661（7.4 tiles/s，T4），未产出最终指标；S3 仅保留日志与 bootstrap 脚本。
- **第三台 `3.218.240.74`**（Tesla T4 15 GB）08:37 UTC 就绪，改用「短任务优先」策略：
  1. 自举时只拉 **val_2000 数据包（2.2 GB，GPU-A 预打包 `spot_pkg/val2000_npz.tar`）**，约 2.5 分钟即可开跑；
  2. 先跑 `fastcheck_160k.py`（val_2000，S0 + F_cloud，T4 约 5–8 分钟），结果立即同步 S3；
  3. 仅当 fastcheck 成功且实例继续存活，才补齐全量验证集（22 GB）并跑全量 S0–S3。
- 08:41 UTC 首次重跑因脚本目录笔误（`$G/logs` 未创建）导致 fastcheck 未真正启动；已修正并重跑，fastcheck 进程运行中。
- **08:46:51 UTC fastcheck 成功（跨机一致性通过）**：CAC*14 `epoch_5.pt` 在 Spot T4 上 `val_2000` 得 **S0 = 70.961%**，与 GPU-A 训练时 monitor 值 **70.961%** 完全一致；F_cloud 70.254%、S0_planted 56.886%、耗时 295.7 s；检查点 SHA `a9d51b25…`、引擎 SHA `19b34161…` 一致，`split=validation`、`official_test_accessed=false`。结果已存 S3 `eval/fastcheck_spot/CACstar14_ep5_val2000.json`。
- 随后自动补齐全量验证集并启动 CAC*14 ep5 全量 S0–S3（预计 ~45 分钟）；若实例被回收，fastcheck 结果已在 S3 留存。
- **09:35 UTC 全量评测完成（Spot，T4）**：S0 **69.8956%**、S1 69.4827%、S2 68.9643%、S3 68.9610%、F_cloud **69.1360%**，耗时 2,692.9 s。与 GPU-A 同权重结果（69.8954 / 69.4823 / 68.9638 / 68.9605 / 69.1356）逐项差 **< 0.001 pp**，跨机一致性通过。
- **09:24 UTC 低优先级 CAC*13 ep5 fastcheck 完成**：S0 **71.242%** vs GPU-A 参照 71.241%（差 +0.001 pp）、F_cloud 69.727%，`nice 19 + workers=1` 与主评测共存，历时 864.8 s。
- **09:37 UTC 起**：Spot 串行执行 **A+R_160k 三种子预览**（A13 → A14 → A15 `best.pt`，真值掩膜 M≥0.5 + 中位数恢复，逐模型同步 S3 `eval/AR_160k_spot/A{13,14,15}/`）；仅作提前预览/交叉验证，正式结果仍由 GPU-A 产出。
- **资源结论**：T4 上评测为 CPU 受限（4 vCPU 满载、GPU ~18%、磁盘 0.2%），并行 CPU 任务不提升总吞吐；Spot 任务按串行 + 低优先级填补空隙安排。
- **A+R_160k 三种子预览完成（15:40 UTC）**：A13 S0 70.032% / F_cloud **64.117%**；A14 S0 70.110% / F_cloud **63.609%**；A15 S0 70.162% / F_cloud **62.664%**（三者 S0 与官方 A `best.pt` 完全一致）；F_cloud 均值 **63.463 ± 0.737**。判据预览：CAC*13 门槛 65.617（通过 +3.65）、CAC*14 门槛 65.109（通过 +4.03）、CAC*15 门槛 **64.164**。产物在 S3 `eval/AR_160k_spot/A{13,14,15}/`。
- **15:43 UTC 起**：Spot 继续跑 **CAC*13/14 stage1 `best.pt` 全量评测**（消融补充：stage1 vs FT），权重 SHA 已核对（CAC*13 `040dd4cd…`、CAC*14 `23e44988…`），输出 `eval/CACstar{13,14}_stage1_best_spot/` 并同步 S3。
- **stage1 vs FT 消融结果（全量 val_19661，Spot）**：
  | 模型 | stage1 best S0 | FT ep5 S0 | Δ S0 | stage1 F_cloud | FT F_cloud | Δ F_cloud |
  |---|---:|---:|---:|---:|---:|---:|
  | CAC*13 | **70.202%** | 70.522% | **+0.320 pp** | 69.118% | 69.266% | +0.148 pp |
  | CAC*14 | **70.243%** | 69.895% | **−0.348 pp** | 69.420% | 69.136% | −0.284 pp |
  - Spot 的 stage1 S0（70.2017 / 70.2433）与当初选模值（70.202 / 70.243）完全吻合。
  - **结论**：Clean-Anchored FT 效果随种子不一致（CAC*13 提升、CAC*14 下降），属固定配方真实结果，未挑轮；CAC*15 需等终评。
  - **数字澄清（回复组长）**：台账 70.243% = stage1 `best.pt`（ep25）全量 `val_19661` 选模 S0，不是 val_2000（该权重 val_2000 为 71.236%）；FT ep5 全量 S0 为 69.8954%（GPU-A）/ 69.8956%（Spot）。
- **16:40 UTC 起**：Spot 继续跑 **CAC*13/14 stage1 的 SCG**（补全消融跨引擎列），输出 `scg/CACstar{13,14}_stage1_best_spot/`。
- **17:23 UTC SCG 消融完成**：CAC*13 stage1 SCG **64.909%**（FT 65.226，+0.317）；CAC*14 stage1 SCG **65.629%**（FT 65.065，−0.564）。三指标方向一致：FT 对 CAC*13 全升、对 CAC*14 全降。
- **Spot 第三次回收（约 17:24–19:48 UTC 之间）**：`3.218.240.74` 在 17:23 完成 SCG 后失联，20 分钟重试无果、22 端口无 SSH banner，判定被回收；回收时无任务在跑，**无数据损失**。已产出并保留在 S3：A+R 三种子预览、CAC*13/14 stage1 全量评测 + SCG。CAC*15 stage1 评测尚未在 Spot 启动（等新实例或改由 GPU-A 在空档补跑）。

### CAC*15 stage1 完成（2026-12-12 19:47:22 UTC）

- 25 轮 / 125,150 步，rc=0；墙钟 **95,747.8 s ≈ 26 h 35 m 48 s**（0.765 s/step）；峰值显存 1,863.01 MB（allocated）/ 2,454 MB（reserved）。
- 末三轮全量选模：ep23 69.907%、**ep24 70.114%（选中）**、ep25 70.035%；`best.pt` = **epoch 24**，SHA `53b9165c1dda00d5aaabffc5d5507e312274d28b4d14d89664f790b9e1e2605a`；`epoch_25.pt` SHA `aa73e192…`（完整保留）。
- **锚点硬核验通过**：`train/A15/best.pt` SHA `aa2c6d74cbfce9045035f0067aed244a20e20275c40e069dcd6654bad323c54d`、epoch 23。
- **stage2 已于 19:47:22 UTC 自动启动**（`--init-ckpt` = stage1 `best.pt`，5 轮，固定 `epoch_5.pt`）；20:11 UTC 时 ep1 step 2,000，预计 **~00:25 UTC（12 月 13 日）** 完成。

### CAC*15 stage2 完成（2026-12-13 00:32:25 UTC）

- 5 轮 anchored FT，`STAGE2_RC=0`、`EPOCH5_OK`；墙钟 **17,095.2 s ≈ 4 h 44 m 55 s**；`epoch_5.pt` SHA-256 **`cfd4e280d9a08eb750480785df4c4463b6419f1d7b9c2598aa3dc22d9bf360e7`**。
- FT 各轮 `val_2000` S0：ep1 70.943 / ep2 70.794 / ep3 71.127 / ep4 70.592 / ep5 **70.953**；末轮 loss 0.6674。
- 锚点与初始化核验：init = stage1 `best.pt`（ep24，SHA `53b9165c…`）；anchor = A15 `best.pt`（ep23，SHA `aa2c6d74…`）。
- **00:37:30 UTC：步骤 3 启动** —— CAC*15 `epoch_5.pt` 全量 `val_19661` 评测（S0–S3 → SCG，串行，GPU-A）。评测完成后生成 `CACstar15_handoff.json`（三 SHA + 评测值 + 清单/引擎 SHA + 采样口径），随后跑 `A+R_160k` 三种子正式推理与三种子汇总表。

### CAC*15 全量评测完成（2026-12-13 01:14:47 UTC）

- 检查点：`train/CACstar15_v53_ft/epoch_5.pt`，SHA `cfd4e280d9a08eb750480785df4c4463b6419f1d7b9c2598aa3dc22d9bf360e7`；19,661 样本，`split=validation`、`official_test_accessed=false`。
- **结果**：S0 **70.081%**、S1 69.594%、S2 68.860%、S3 68.719%、F_cloud **69.058%**、SCG **64.187%**（4,989 blocks）。
- **逐条判据**：S0 70.081 ≥ 同种子 A15−0.1 = 70.062 → **通过（+0.019 pp）**；F_cloud 69.058 ≥ 58.5 → 通过（≥ A+R+1.5 待正式 A+R，Spot 预览门槛 64.164，+4.89）；SCG 64.187 ≥ 52.0 → 通过。
- **三种子（CAC*13/14/15）**：S0 **70.166 ± 0.322%**（均值线 70.001 通过）、F_cloud **69.153 ± 0.105%**、SCG **64.826 ± 0.559%**。
- `handoff/CACstar15_handoff.json`（SHA `ec54f671…`）与 `.md`（SHA `1fcdfbfa…`）已生成；`eval/CACstar15_ep5/*`、`scg/CACstar15_ep5/*`、两份 summary 已同步本地，SHA 一致。
- **01:16 UTC 起**：GPU-A 正式跑 `A+R_160k` 三种子（A13→A14→A15，真值掩膜 M≥0.5 + 中位数恢复），用于 `F_cloud ≥ A+R + 1.5` 最终判定。
- **02:35 UTC：三种子汇总交接单已生成** —— `handoff/CACstar_3seed_summary_handoff.md`（5,524 B，SHA `14cbf0d3…`）+ `.json`（SHA `5f854eaa…`），本地/远程 SHA 一致。含主表、Mean±SD、逐条判据（S0 逐种子 2/3 过、均值过；F_cloud 基础线与 A+R 预览全过；SCG 全过）、stage1→FT 消融、产物清单。A+R 正式值生成中，落定后复核并更新。
- **02:56:14 UTC：正式 A+R A13 完成**（GPU-A，1 h 39 m）：S0 70.0319%、S1 66.7434%、S2 61.7987%、S3 63.8048%、F_cloud **64.1156%**；与 Spot 预览（64.1173%）差 **0.0017 pp**。A14 已自动开始（ETA ~04:35），A15 随后（~06:15）。
- **02:55 UTC 第五台 Spot `3.85.21.93`（T4）就绪**：自举 v3 已启动（环境/代码/权重 + 全量验证集 22 GB），随后自动跑 **CAC*15 stage1 `best.pt` 全量 S0–S3 + SCG**（补齐 seed15 消融），S3 前缀 `forty_v1/spot-gaohui-20261213/`。
- **03:56:53 UTC：CAC*15 stage1 消融完成（Spot）**：S0 **70.1147%**（与选模 70.114% 一致）、S1 69.5968%、S2 68.8859%、S3 68.7668%、F_cloud **69.0832%**、SCG **64.132%**。stage1→FT：ΔS0 −0.034 pp、ΔF −0.026 pp、ΔSCG **+0.055 pp**（基本持平）。
- **04:00 UTC：三种子汇总交接单已更新**（补入 CAC*15 stage1 消融）—— `CACstar_3seed_summary_handoff.md`（新 SHA `01300deb…`）、`.json`（新 SHA `e76edcea…`），本地/远程一致。第五台 Spot 评测完成后空闲。

### 新分工：GPU-A 只训练，评测全部移到 Spot（2026-12-13 04:10 UTC，用户指令）

- **分工**：GPU-A 只承担训练（`G14 → G15`）；所有评测/推理（A+R 余项、G14/G15 全量 + SCG）统一在 Spot 上执行。跨机一致性已有充分证据：CAC*14 全量复评差 <0.001 pp、A+R A13 差 0.0017 pp、CAC*13/14/15 stage1 选模值均逐位吻合。
- **GPU-A A+R 现状**：A13 官方已完成（F_cloud **64.1156%**）；A14 于 02:56 启动、04:08 时已跑 1 h 12 m（接近完成），**待其完成后立即终止流水线、不再跑 A15**，随即启动 **G14** 训练。
- **A+R A15**：改在 Spot `3.85.21.93` 上正式跑（04:12 UTC 启动），输出 S3 `spot-gaohui-20261213/eval/AR_160k_spot/A15/`；A14 若 GPU-A 完成则保留官方值，否则也在 Spot 补。
- **G14 训练**：runner `scripts/run_G_train.sh` 已就绪（`--group G --seed 20261114`，25 轮，双验证集，`--rand-cloud-v81` 未传），A14 一结束即启动；G15 随后串行。
- **G14/G15 评测**：待权重产出后拷到 Spot，按“S0–S3 + SCG”执行并同步 S3；若 Spot 被回收，再向用户索取新 IP。
- **04:35 UTC：正式 A+R A14 完成并停止流水线**：S0 70.1102%、S1 66.4158%、S2 61.0925%、S3 63.3183%、F_cloud **63.6089%**（与 Spot 预览 63.6092% 差 0.0003 pp）；A15 未在 GPU-A 启动（按新分工移到 Spot）。GPU-A 已清零。
- **04:39:01 UTC：G14 训练启动**（GPU-A，`scripts/run_G_train.sh 14 20261114`，25 轮、双验证集、`--rand-cloud-v81` 未传）；日志 `logs/G14_train.log` / `logs/G14_train_pipeline.log`。G15 随后串行。
- **04:57 UTC：A+R A15（Spot）完成**：S0 70.1621%、S1 66.0440%、S2 59.7440%、S3 62.2050%、F_cloud **62.6644%**（与预览逐位一致）。**A+R 三种子正式表齐**：A13 64.1156（GPU-A）、A14 63.6089（GPU-A）、A15 62.6644（Spot）；`F_cloud ≥ A+R + 1.5` 余量 +3.650 / +4.027 / +4.893 pp，全部通过。
- **05:00 UTC：三种子汇总交接单最终版** —— `CACstar_3seed_summary_handoff.md`（SHA `c06ab377…`）、`.json`（SHA `2e4608c9…`），A+R 已改为正式值并标注来源；本地/远程一致。
- **06:31 UTC 用户决定：G15 继续留在 GPU-A**（Spot 的 155 GB 可用空间装不下 G15 所需的 177 GB 训练集 + 22 GB 验证集 + 6 GB 环境；S3 直读会整包下载 tar，不可行）。
- **G15 自动接力已布好**：GPU-A 上的 `scripts/chain_G15.sh` 监听 `G14_TRAIN_RC=0`，G14 一完成即自动启动 G15（seed 20261115），无需人工干预；G14 若失败则不启动。
- **G14 进度（06:31 UTC）**：epoch 3 / step 12,400，实测 **0.543 s/step**，预计 **23:30–00:00 UTC（12 月 13 日）** 完成；G15 预计 **12 月 14 日 19:00–20:00 UTC** 完成。
- **评测安排**：G14/G15 权重完成后在 Spot 上跑全量 `S0–S3 + SCG`；当前 Spot 3.85.21.93 从此刻到 G14 完成前空闲（约 18 h），建议用户停掉以省成本，届时再开新 Spot（自举约 5 分钟）。

### 并行方案启动：G15 改到 Spot（2026-12-13 06:45 UTC，用户确认“并行”）

- **磁盘扩容**：用户把 Spot 根卷从 100 GB 扩到 **300 GB**；已在空闲区创建 `/dev/nvme0n1p17`（196 GB ext4）并挂载到 **`/data`**，写入 `/etc/fstab`（UUID `10b242bc…`、`nofail`）。当前可用约 341 GB，足以容纳 G15（训练 177 + 验证 22 + 环境 6 ≈ 205 GB）。
- **G15 改 Spot**：已终止 GPU-A 的 `chain_G15.sh` 自动接力；Spot 正在把 160k 训练集 rsync 到 `/data/p1-v73-160k-baselines/data_npz/train`（177 GB，`--bwlimit=100000`，预计 30–40 分钟）。
- **自动开训**：`watch_copy_then_train.sh` 监听 rsync 结束与文件数（≥160,191），满足即自动启动 `spot_g15_train.sh`（`--group G --seed 20261115`、25 轮、双验证集、`--rand-cloud-v81` 未传、`--data-root /data/...`）。
- **防回收**：`g15_ckpt_backup.sh` 每 180 s 把 `train/G15/` 同步到 S3 `spot-gaohui-20261213/train/G15/`；`spot_g15_train.sh` 检测到 `last.pt` 即自动加 `--resume`，回收重建后可续训。
- **G14 不受影响**：06:47 UTC 已到 step 14,200，实测 0.533 s/step，预计 23:30–00:00 UTC 完成。
- **评测安排调整**：Spot 在训练 G15 期间不再接评测；G14 完成后先由 GPU-A 跑 G14 全量 + SCG（约 70 分钟），G15 完成后在其所在机器跑 G15 全量 + SCG。
- **07:19:02 UTC：G15 在 Spot 开训**（训练集 160,191 文件已全部到位，`--data-root /data/...`）。实测稳态 **~0.73 s/step**（首 200 步热身较慢；400→800 步实测 ~0.73）：预计 **12 月 14 日 08:30–09:00 UTC** 完成 25 轮，评测后 ~10:15 全部结束，比串行方案（~21:00）**节省约 10–11 小时**。
- **防回收**：检查点每 180 s 同步 S3；`last.pt` 每轮落盘后自动可 `--resume`。若中途被回收，最坏损失 1 个 epoch（~1.5 h）。
- **09:10 UTC：A13 云下/SCG 交接单已生成** —— `handoff/A13_Fcloud_SCG_handoff.md`（4,326 B，SHA `2b557696…`）+ `.json`（SHA `20ff97d8…`），本地/远程一致。如实标注：A13 全量仅有 S0 70.032%；A+R 全量 F_cloud 64.116%（非纯 A）；纯 A 全量 F_cloud 与 SCG **未测**（v1.5 起归阮侧）；40k/80k 快检 F_cloud 43.221/44.981（val_2000）。

### G14 完成与 G15 中断（2026-12-13 23:50 UTC）

- **G14 训练完成（23:50:05 UTC）**：25 轮 / 125,150 步，墙钟 **69,064.6 s ≈ 19 h 11 m**，峰值显存 **1,060.94 MB**；末三轮全量选模：ep23 69.962%、**ep24 69.993%（选中）**、ep25 69.980%；`best.pt` SHA **`1a50c5aea857c5a762ea0322a79211bf431c243f378c8f096d1b0d92392a92ee`**；`epoch_25.pt` 与 `last.pt` 完整保留。
- **23:59 UTC：G14 全量评测启动**（GPU-A，S0–S3 + SCG，`scripts/run_eval_G14_gpuA.sh`），预计 ~50 分钟完成。
- **G15（Spot）被回收**：最后 S3 检查点为 **epoch 10 / step 50,060**（17:03:36 上传，ep10 `val_2000` S0 68.3%）；丢失 epoch 11 的部分进度（≤1 h）。Spot 的 `/data` 随实例丢失，新实例需重传 177 GB。
- **G15 续训待决**：方案 A（新 Spot，重传数据 + `--resume`，约 12/14 11:00–12:00 完成）或方案 B（GPU-A 在 G14 评测后续训，剩 15 轮约 11.5 h，约 12/14 12:00 完成）。等用户确认。
- **01:15:42 UTC：G14 全量评测 + SCG 完成**：S0 **69.9938%**、S1 60.7915%、S2 48.4914%、S3 52.4702%、F_cloud **53.9177%**、SCG **50.7405%**（4,989 blocks，passed）。G 组作为矩形擦除基线，云下/跨引擎指标明显低于 CAC*（符合设计预期）。
- **G14 交接单已生成并同步**：`handoff/G14_handoff.json`（SHA `e906d2e6…`）、`.md`（SHA `b0dfa028…`），含 best.pt/epoch_25 双 SHA、选中 ep24、末三轮 S0、墙钟、峰值显存、全量评测与 SCG；本地/远程一致。
- **G15 预留**：epoch-10 `last.pt`（SHA `47762799…`，step 50,060）已从 S3 预置到 GPU-A `train/G15/last.pt`，方案 B 可一键 `--resume`。
- **01:19:21 UTC：G15 在 GPU-A 续训（方案 B）**：`resume_loaded` epoch 10 → next 11，step 50,060，`provenance_verified=true`；剩余 15 轮约 11.5 h，预计 **12/14 13:00–13:30 UTC** 完成（含末三轮选模），随后在 GPU-A 跑 G15 全量 + SCG（~1.2 h）。Spot 已回收，不再使用。

### A 组三 seed 纯 A 全量云下评测与交接（2026-12-14 02:20 UTC）

- **来源**：Oregon 两台机器（`34.219.34.96` 首轮；`18.237.94.123` 独立复算 A13），使用本机 1,024 个 tar 分片（与 v72 staging 清单一致），权重 SHA 与 GPU-A 完全一致。
- **结果（全量 `val_19661`，纯 A，无恢复）**：
  - A13：S0 70.0319、S1 53.3518、S2 35.5250、S3 47.9221、F_cloud **45.5996**、SCG **37.7717**
  - A14：S0 70.1102、S1 56.2628、S2 41.9696、S3 49.3224、F_cloud **49.1849**、SCG **45.1231**
  - A15：S0 70.1623、S1 50.9030、S2 31.4980、S3 44.9126、F_cloud **42.4379**、SCG **36.4374**
  - 均值±SD：S0 70.1015±0.0657；F_cloud 45.7408±3.3757；SCG 39.7774±4.6773
- **独立复算**：A13 在 `18.237.94.123` 用本机数据重跑，各项指标与首轮逐位一致（S0 70.0319 / F 45.5996），checkpoint SHA `85b61bb9…`。
- **交接单**：`handoff/A_3seed_plain_Fcloud_SCG_handoff.md` SHA `7f0a93ff…`、`.json` SHA `f195bf32…`，已同步 GPU-A `$W/handoff/` 并校验一致；S3 留档 `s3://paper1-forty-20261125-7a4c/forty_v1/checkpoints/ruan-v54-oregon/plain-A-val19661/`。
- **口径提示**：这是纯 A 的云下原始表现，不是 A+R（A+R F_cloud = 64.116/63.609/62.664），也不是 CAC*；`F_cloud ≥ A+R+1.5` 判据仍用 A+R 值。
- **旧 A13 交接单已加更新注记**，指向新单。
- **G15 续训**：GPU-A 进行中（01:19 UTC 起），后台 watcher `bz4411t2k` 监视。

### A+R_160k 三种子交接单（2026-12-14 04:00 UTC）

- **结果**：A13/A14/A15 的 A+R 全量 `F_cloud` = **64.116 / 63.609 / 62.664%**，均值 **63.463 ± 0.737%**；S0 = 70.032 / 70.110 / 70.162%；S1–S3 分别为 66.401±0.350 / 60.878±1.044 / 63.109±0.820。
- **口径**：真值云掩膜 `M ≥ 0.5` + 跨季中位数恢复，oracle-mask 上界；仅作 CAC* `F_cloud ≥ A+R + 1.5` 的基准。
- **交接单**：`handoff/AR_160k_handoff.md`（SHA `d7a07233…`）、`.json`（SHA `f698e299…`），已同步 GPU-A 并校验一致；A15 结果从 Spot S3 补全到本地与 GPU-A `eval/AR_160k/A15/`。

### G15 训练完成、全量评测与交接（2026-12-14 15:06 UTC）

- **G15 训练完成（14:24:46 UTC）**：25 轮 / 125,150 步；总墙钟 82,038.6 s（含 Spot 段 ep1–10 与 GPU-A 续训段 01:19:21→14:24:46Z）；峰值显存 1125.9 MB allocated / 1950 MB reserved。
- **末三轮全量选模**：ep23 70.0879%（选中）、ep24 70.0593%、ep25 69.9172%；`best.pt` SHA `0ee4405aa7231d5252a1f6923e10f7766eddf2ab40edea17202dc0b964fc7480`（epoch 23），`epoch_25.pt` SHA `3258c10436cfae406c17877a060afb07021347d673e21ae4a2ccf1763db4a17a`。
- **G15 全量评测 + SCG 完成（15:06:15 UTC）**：S0 **70.0887%**、S1 60.1955%、S2 47.7581%、S3 51.8112%、F_cloud **53.2549%**、SCG **50.2197%**（4,989 blocks，passed）。
- **交接单（详细版）**：`handoff/G15_handoff.json`（SHA `35d9831b…`）/`.md`（SHA `ed969bc0…`），含训练配置、时间线、逐 epoch 轨迹、续训记录、逐云种子评测、与 G14 对照、合规声明与文件清单；已同步本地与 GPU-A；`eval/G15/`（`e3ccb5d0…`）、`scg/G15/`（`128ed876…`）、`train/G15/run_summary.json` 已归档本地。




