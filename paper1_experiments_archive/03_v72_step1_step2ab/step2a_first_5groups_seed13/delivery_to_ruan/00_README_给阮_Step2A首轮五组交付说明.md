# P1 v7.2 Step 2A 首轮五组交付说明（给阮业诚）

- **交付日期**：2026-12-01（北京时间）
- **交付人**：高辉
- **代码 / Commit**：`c508076f0e53a92509f61d97f389fc967883895a`
- **锁定云引擎 SHA-256**：`19b34161d244cd5c29e669d09a9b7f1e434d1cd7355f6edcad882312cccb81da`（`cloud_haze_v2.py`）
- **训练种子**：`20261113`（首轮）
- **训练配置**：25 轮、`batch=32`、FP32、`lr 1e-3→1e-5`、`kl_warmup_mode=epoch`、末三轮（23/24/25）在完整 `val_19661` 上按 S0 晴空三类森林 Macro F1 选模（同分取较早轮，严禁含云选模）
- **官方 test 状态**：`official_test_accessed = false`（全程封存未触碰）
- **工作窗口**：2026-12-01 01:04–23:28（北京时间），22.41 小时；`g5.xlarge` / A10G / us-east-1

---

## 一、核心交付核对表

| 交付项 | 对应路径 | 状态 |
| :--- | :--- | :---: |
| 五组 `S0–S3` 验证结果（A / A+R / CAC / DualSup / G） | `02_首轮五组完整回执/eval/{A,A_plus_R,CAC,DualSup,G}/`、`five_group_summary.csv` | ✅ |
| 4 次训练权重曲线与末三轮选模（含选中权重 SHA-256） | `02_首轮五组完整回执/train/{A,CAC,DualSup,G}/run_summary.json`、`convergence.csv`、`convergence.png` | ✅ |
| `CAC − DualSup` 空间块配对 Bootstrap 95% CI | `02_首轮五组完整回执/eval/paired_CAC_vs_DualSup/paired_bootstrap.json` | ✅ |
| 同瓦片四云排列 Fig. 3 初图（中英双语 + 底表） | `02_首轮五组完整回执/eval/perm4_Fig3_{en,zh}/` | ✅ |
| 第二生成器接口验通（SatelliteCloudGenerator，零微调） | `02_首轮五组完整回执/eval/SCG/{A,CAC,DualSup,G}/scg_interface_check.json` | ✅ |
| 开跑前补齐三项（A+R 隔离、正式首批、GPU 两段续跑） | `03_开跑前补齐三项_20261201/` | ✅ |
| 同环境 `--peer-report` 互核 | `04_同环境互核_20261201/` | ✅ |
| 整包完整性校验 | `02_首轮五组完整回执/SHA256SUMS.txt`、本包根目录 `SHA256SUMS.txt` | ✅ |

---

## 二、首轮五组关键结果（种子 20261113，val_19661）

| 组别 | 选中轮次 | S0 | S1 | S2 | S3 | F_cloud | SCG（第二生成器） |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 23 | 64.090% | 44.047% | 24.773% | 40.001% | 36.274% | 25.713% |
| G | 23 | 60.553% | 51.128% | 37.904% | 43.889% | 44.307% | 42.462% |
| DualSup | 23 | 61.460% | 60.630% | 59.110% | 59.113% | 59.617% | 56.483% |
| CAC | 23 | 61.494% | 61.013% | 60.285% | 60.090% | 60.463% | 56.557% |
| A+R | 23（用 A） | 64.090% | 59.576% | 54.188% | 57.044% | 56.936% | — |

- 五组均通过运行阶段收敛检查与非有限数值保护；`training_config` 与每轮 625 步在各组间完全一致。
- 四组同源初始化一致：`initial_trunk_sha256 = b2aa27ce...d17a870`，`initial_head_sha256 = 581ed482...f012e21`。
- `A+R` 的 S0 直接复用同种子 A 的预测缓存（`s0_source=cache`，缓存校验通过），S0 指标与 A 逐位一致。

### `CAC − DualSup` 配对 Bootstrap（1663 个 1° 空间块，2000 次重采样）

| 指标 | 配对差（pp） | 95% CI（pp） |
| --- | ---: | --- |
| **F_cloud** | **+0.845** | **[+0.333, +1.401]** |
| S1 | +0.383 | [−0.117, +0.925] |
| S2 | +1.175 | [+0.600, +1.803] |
| S3 | +0.978 | [+0.510, +1.471] |
| S0 | +0.034 | [−0.452, +0.541] |

### Fig. 3 同瓦片四云排列初图（验证集 19,661 瓦片）

- 整瓦片 F1：高重叠（AA/BB）CAC 60.081% vs DualSup 59.082%；低重叠（AB/BA）CAC 60.303% vs DualSup 59.113%。
- CAC − DualSup 配对真类 NLL（负值 = CAC 更好）：剩余 4 季 −0.0018 [−0.0054, +0.0017]；剩余 3 季 −0.0109 [−0.0146, −0.0075]；剩余 2 季 −0.0242 [−0.0277, −0.0208]。
- 中英文图点底表逐字节一致（`fig3_points.csv`），仅图面文字语言不同。

---

## 三、服务器上保留的资产（不在包内，凭 SHA-256 核对）

| 资产 | 服务器路径 |
| :--- | :--- |
| 四份 `best.pt` | `/home/ubuntu/paper1-v72/step2a_seed20261113/train/{A,CAC,DualSup,G}/best.pt` |
| 末三轮权重（23/24/25 轮） | 同上 `epoch_23.pt / epoch_24.pt / epoch_25.pt` |
| A 的 S0 全量预测瓦片（19,661 个，供 A+R 直接复用） | `/home/ubuntu/paper1-v72/step2a_seed20261113/eval/A/S0_predictions/`（`index.csv` 含逐瓦片 SHA-256） |

- 全部资产的路径、字节数与 SHA-256 见 `02_首轮五组完整回执/remote_assets.json`。
- 四份选中权重 SHA-256：
  - A `8fb2a79fdcdfab4904303b532a8eebd4edd37378bc969e9e1d25449dfe2441af`
  - G `cf223d42b8ab794e327ca61bdeda28dec591a42e4c397a89bdedf7032565cd73`
  - DualSup `52a88bc57daf799a27223e6924d206ca2c704bc6922a9d240088a82ca75c50c4`
  - CAC `8275ef5943e9bddd2e445ea174d9176115a7e46be330c847417bb450437a9471`

---

## 四、请阮复核的清单（Step 2A 放行 2B 的门禁）

1. 五组权重与 `best.pt` SHA-256、末三轮选模记录（`run_summary.json` 的 `last3_select_s0_scores` 与 `selected_last3_epoch`）是否一致；
2. 常规 `S0–S3` 五组结果、`A+R` 结果（S0 与 A 逐位一致、含云场景恢复口径）与收敛曲线是否正常；
3. 配对 Bootstrap 口径（同种子、同验证清单、1° 空间块、2000 次重采样）与 Fig. 3 初图底表是否可复算；
4. 第二生成器接口验通记录（`passed=true`、`zero_finetuning=true`、四组均值）是否符合预期；
5. 共同确认无 NaN、不收敛或云实例错位后，放行 Step 2B（高辉补 A、CAC 各 2 颗种子；阮补 G、DualSup 各 2 颗种子并用对应种子 A 跑 A+R）。

---

## 五、预算与后续

- 本窗口 EC2 按 USD 1.006/h 估算 **USD 22.55**；S3 跨区应用实读 43.10 GB，按 USD 0.02/GB 估算 **USD 0.86**；最终以 AWS 账单为准。
- 按本轮实测外推：Step 2B（8 次训练 + 评测，两人各一台并行）约 40 GPU·h（高辉侧约 18 h、阮侧约 22 h）；Step 3（160k 12 次）约 250 GPU·h，合计仍在 USD 1,500 预算内。
- 核对交付物后请在 AWS 控制台手动 Stop GPU 实例（实例 `i-073151d1565d3964e`），避免空转计费。
