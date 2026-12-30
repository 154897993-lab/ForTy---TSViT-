# Stage A-2 回执：00109 37 点 / 148 槽双口径几何敏感性 + 弗吉尼亚吞吐压测

- 生成时间（UTC）：2026-12-30T00:15Z；远端计算运行于 2026-12-29T23:53Z 启动、2026-12-30T00:13Z 左右完成
- 运行机器：弗吉尼亚 Spot `54.236.11.198`（L4 24 GB），venv `/opt/dlami/nvme/p012_venv/bin/python`
- 远端隔离目录：`/opt/dlami/nvme/p012_stageB_prep/a2_00109_va/`
- 本地同步目录：`D:\zzzzz\Chong\第二周\docs\final\p012_stageB_prep\a2_00109_va\`（`output/` 镜像 + 本回执）
- 原格网门禁保留 `FAIL`（未改 `iv100_8c61a4dd_single_va/verdict.json` 等）；本回执为名义格网下配对评测 + 独立低云控制日几何敏感性诊断 + 吞吐压测，**不是** Stage B 自动放行。
- 安全边界：未改动任何冻结父包（`a1_*` / `a15_*` / `a16_*` / `iv100_*` / B0 冻结文件）；未向远端写 AWS 密钥；未泄露私钥；未终止 Spot；`spotwatch_va` 仍在运行；完成后远端无残留 A2 进程（仅 `spotwatch_va` tmux）。
- 驱动与接口修复：补齐 `tools/a2_runner.py`（+ `tools/run_a2_va.sh`）；修正 `a2_windows.adapt()` 同时兼容 `uniform` 与 `per_band` 两种 `raster_scale_offset_nodata`；核对 `a2_core.py` 四个 SHA 常量：`NORM=bbe9370b…`（`norm_stats.json`）、`REF=6f58c384…`（`received/va/s0_conf/shard_00109.json`）、`STAC=762dd459…`（`stac/shard_00109.jsonl.gz`）、`RAW=3c9b3a12…`（A1 原始 shard 00109 meta 中 sha256）均与实际文件一致，无需修改；运行侧在 runner 中补齐 `a16_io.Meter.close` 兼容封装，未改冻结源模块。

## 1. 硬门禁检查汇总

| 门禁 | 结果 | 实测摘要 |
|---|---|---|
| 9 枚权重 SHA-256 | **PASS** | A13–15、DualSup13–15、CACstar13–15 全部逐枚与 `weights_verified.json`/expected/frozen SHA 一致；与 `p01` checkpoint SHA 一致 |
| OCM 1.8.1 双模型 SHA-256 | **PASS** | `omnicloudmask==1.8.1`，CUDA L4；edgenext `d5fe67ad…`（30,711,472 B）、regnety `7f6e4202…`（27,094,520 B）与 manifest 一致；TF32/AMP 关闭 |
| 输入 SHA 绑定 | **PASS** | 114 个输入文件逐一 SHA-256 清单化；`test_20148_metadata`/grid/norm/ref/stac/holdout 全部核对；`a15_selection` 等只读复制 |
| ±0.5 px 平移符号自检 | **PASS** | 四个 `(±0.5,±0.5)` 组合：`left'=left+10*dx1`、`top'=top-10*dy1` 精确成立；合成 FFT 亚像元峰符号四例 `gh.measure` 全部返回预期 `dx,dy`（精度 1e-9） |
| S0 双路径 0 差核对 | **PASS** | 37 点 S0 严格 FP32（batch=16，cudnn/matmul TF32=False，AMP=False）九权重逐格混淆矩阵与 `received/va/s0_conf/shard_00109.json` **9/9 完全一致，max_abs_diff=0，sum_abs_diff=0**；有效像元 505,433 精确一致 |
| 32 个留出控制日重投影 | **PASS** | `holdout()` 实测 32/32 留出控制日 S 臂与 C 臂均可靠；`median(C-S dx)=0.0`、`median(C-S dy)=0.0`；`max |dx_C-dx_S|=0.55 px`、`max |dy_C-dy_S|=0.65 px`；S 臂复投影与 A16 原窗口逐值一致（脚本内断言通过） |
| 6 个跨带特殊槽中心一致性 | **PASS** | `159865_DJF`, `159865_SON`, `16370_JJA`, `16370_SON`, `20417_SON`, `165560_SON`：11/11 可测臂行通过（5 个 C 臂 + 6 个 S 臂；`20417` 无可靠第一控制日，仅 S 臂）；256→128 中心裁剪 RGB 与规范 `rho` 在有效像元 `max_delta=0`；S 臂 `scl` 的 `num/den` 与选片签名完全一致；OCM 中心 mask 形状 (128,128) 且使用同一 `[64:192]` 裁剪 |
| 早停等价（148 槽） | **PASS** | **148/148 槽** `selected == early` 签名完全一致；0 no-candidate；`Σfull_n=4,086`、`Σearly_n=264`；按观测扫描量节省 **15.477×**（逐槽 ratios mean 21.93×、median 18.0×、range 1.7–54.0×）；若按三年度全候选过境组 11,572 对比则理论完整/早停扫描节省 **43.83×**（`full_n` 只计实际 fetch 年份已分类记录） |
| OCM raw256 批次守卫 | **PASS（触发单帧回退）** | 292 个臂样本（148 S + 144 C）全部执行单帧 vs batch16 对比；**2 个臂样本出现 1 像元差**：`91420_SON` S 臂、`170812_DJF` C 臂（`diff_pixels_256=1`）；按协议**整条 OCM 路径回退单帧模式**（`mode=single_fallback`，292/292 采用 single 预测中心 mask）；其余 290 臂 diff=0；无输出类越界 |
| 校准覆盖 | 如实记录 | 37 点中 36 点有可靠第一控制日（`calibrated`，144 槽双臂）；`20417` 标 `missing_calibration`（4 槽仅 S 臂），未伪造 C 臂分数 |
| 数据一致性 | **PASS** | 148/148 槽完成选片；无控制日泄漏（脚本断言）；预算 C/A+R 外其余 30 通道与 S0 逐位一致（每臂脚本断言）；供体恢复无 donor 缺失（`no_donor_cells=0`） |
| 原始格网门禁 | 保持 **FAIL** | 本次不更改 IV100 `grid_gate_pass=false`；新协议 `paired_report.gate=INCONCLUSIVE`（见第 2 节） |

补充数值：Oracle-Median (A+R) 供体变化汇总（`donor_summary.json`）：292 臂样本的 cloudy cells 39,689,950；restored 39,689,950；changed 39,689,486；no_donor 0；`max_abs_delta=0.99705`。按臂：S 臂 148 槽 cloudy 20,049,100 / changed 20,048,650；C 臂 144 槽 cloudy 19,640,850 / changed 19,640,836。

## 2. 双臂 S/C 配对评价（4 方法 Macro-F1、G_m、D_m 与 95% 区间）

- 评价口径：4 方法 `A`（A13–15）、`A+R`（Oracle-Median，复用 A13–15）、`DualSup`（DualSup13–15）、`CAC`（CACstar13–15）；每方法 3 seeds；池化 9×9 整数混淆后计算三类森林等权 Macro-F1；`G_m=F1(C,m)-F1(S,m)`，`D_m=G_m-G_A` 及预注册方法差；按地点联合配对重抽 **B=5,000**（`n_joint=36`，有效重抽 5,000/5,000）；原始 `paired_report.json` 域包含全部 `all_S_* / common / fixed_S_cloud / cloud_intersection / natural_* / fixed_S_ocm / ocm_intersection` 的整数混淆、Macro-F1 与 3 类森林 P/R/F1（完整明细见 JSON/CSV）。
- 主域：`common`（36 点 ×4 槽可校准共同有效域，支持像元 1,964,588）、`fixed_S_cloud`（固定 S 臂云影域，支持 1,641,986）。`all_S_valid`（主报告 37 点支持 2,021,732）与 `all_S_cloud`（37 点支持 1,678,388）在 `a2_core.tally` 中对 `all_S_*` 仅输出 `S0/S` 两行；为满足双臂 S/C 对照，额外生成 `paired_all_S_report.json`：在 36 个可校准点上以 3 臂（S0/S/C）同域重算 `all_S_valid`/`all_S_cloud`，实测其支持域与 `common`/`fixed_S_cloud` 逐像元一致（36 点支持分别为 1,964,588 / 1,641,986），因此其 G/D 结果与主域一致；`20417` 的 4 槽仅进入主报告 `all_S_*` 的 S0/S 两行。

### 2.1 4 方法 Macro-F1（%）

| 域（点数/支持） | 臂 | A | A+R | DualSup | CAC |
|---|---|---:|---:|---:|---:|
| common（36 / 1,964,588） | S0 | 75.0498 | 75.0498 | 73.8956 | 75.2985 |
| common | S | 48.8755 | 71.1059 | 63.6364 | 65.5021 |
| common | C | 48.9591 | 71.1159 | 63.6228 | 65.4503 |
| fixed_S_cloud（36 / 1,641,986） | S0 | 75.8294 | 75.8294 | 74.7044 | 76.2158 |
| fixed_S_cloud | S | 46.4500 | 72.4232 | 63.2347 | 65.1839 |
| fixed_S_cloud | C | 46.4718 | 72.4136 | 63.2370 | 65.0954 |
| all_S_valid（主报告37 / 2,021,732） | S0 | 74.8224 | 74.8224 | 73.6111 | 75.0158 |
| all_S_valid（主报告37） | S | 48.3154 | 70.3793 | 62.6295 | 64.2127 |
| all_S_valid（补算36 / 1,964,588） | S0 | 75.0498 | 75.0498 | 73.8956 | 75.2985 |
| all_S_valid（补算36） | S | 48.8755 | 71.1059 | 63.6364 | 65.5021 |
| all_S_valid（补算36） | C | 48.9591 | 71.1159 | 63.6228 | 65.4503 |
| all_S_cloud（主报告37 / 1,678,388） | S0 | 75.6862 | 75.6862 | 74.5371 | 76.0190 |
| all_S_cloud（主报告37） | S | 45.8478 | 71.8183 | 62.3029 | 64.1093 |
| all_S_cloud（补算36 / 1,641,986） | S0 | 75.8294 | 75.8294 | 74.7044 | 76.2158 |
| all_S_cloud（补算36） | S | 46.4500 | 72.4232 | 63.2347 | 65.1839 |
| all_S_cloud（补算36） | C | 46.4718 | 72.4136 | 63.2370 | 65.0954 |

### 2.2 G_m / D_m 点估计、95% 区间与容差判定

说明：`percentile95` 为按地点联合配对重抽的逐项 2.5–97.5 分位区间；`simultaneous95` 为 5,000 次重抽最大绝对偏差同时 95% 区间（`a2_core.paired_report` 定义）。主域容差：`|G_m| ≤ 1.0 pp`，`|D_m| ≤ 0.5 pp`。`all_S_valid`/`all_S_cloud` 的 36 点补算结果与 `common`/`fixed_S_cloud` **逐值相同**（支持域一致），下表共用。

| 域（同 all_S_* 补算） | 对比 | 点估计(pp) | 容差(pp) | 逐项95%区间 | 同时95%区间 | point_inside | interval_inside |
|---|---|---:|---:|---|---|---|---|
| common = all_S_valid(36) | G_A | +0.083592 | 1.0 | [-0.067287, +0.490587] | [-0.305667, +0.472851] | True | True |
| common = all_S_valid(36) | G_A+R | +0.009949 | 1.0 | [-0.080324, +0.440346] | [-0.379309, +0.399208] | True | True |
| common = all_S_valid(36) | G_DualSup | -0.013596 | 1.0 | [-0.121597, +0.098441] | [-0.402854, +0.375663] | True | True |
| common = all_S_valid(36) | G_CAC | -0.051776 | 1.0 | [-0.213623, +0.136429] | [-0.441035, +0.337483] | True | True |
| common = all_S_valid(36) | D_A+R-A | -0.073643 | 0.5 | [-0.183094, +0.057761] | [-0.462901, +0.315616] | True | True |
| common = all_S_valid(36) | D_DualSup-A | -0.097188 | 0.5 | [-0.422879, +0.034637] | [-0.486446, +0.292071] | True | True |
| common = all_S_valid(36) | D_CAC-A | -0.135368 | 0.5 | [-0.406596, +0.036993] | **[-0.524627, +0.253891]** | True | **False** |
| common = all_S_valid(36) | D_CAC-DualSup | -0.038180 | 0.5 | [-0.127771, +0.067511] | [-0.427439, +0.351078] | True | True |
| common = all_S_valid(36) | D_DualSup-A+R | -0.023545 | 0.5 | [-0.377869, +0.075246] | [-0.412803, +0.365714] | True | True |
| fixed_S_cloud = all_S_cloud(36) | G_A | +0.021753 | 1.0 | [-0.055334, +0.124699] | [-0.367506, +0.411012] | True | True |
| fixed_S_cloud = all_S_cloud(36) | G_A+R | -0.009611 | 1.0 | [-0.029781, +0.016389] | [-0.398869, +0.379648] | True | True |
| fixed_S_cloud = all_S_cloud(36) | G_DualSup | +0.002218 | 1.0 | [-0.108387, +0.231342] | [-0.387041, +0.391476] | True | True |
| fixed_S_cloud = all_S_cloud(36) | G_CAC | -0.088487 | 1.0 | [-0.243867, +0.079373] | [-0.477745, +0.300772] | True | True |
| fixed_S_cloud = all_S_cloud(36) | D_A+R-A | -0.031364 | 0.5 | [-0.125709, +0.044509] | [-0.420622, +0.357895] | True | True |
| fixed_S_cloud = all_S_cloud(36) | D_DualSup-A | -0.019535 | 0.5 | [-0.117156, +0.143687] | [-0.408794, +0.369723] | True | True |
| fixed_S_cloud = all_S_cloud(36) | D_CAC-A | -0.110240 | 0.5 | [-0.267696, +0.048208] | [-0.499498, +0.279019] | True | True |
| fixed_S_cloud = all_S_cloud(36) | D_CAC-DualSup | -0.090704 | 0.5 | [-0.260346, +0.037674] | [-0.479963, +0.298554] | True | True |
| fixed_S_cloud = all_S_cloud(36) | D_DualSup-A+R | +0.011828 | 0.5 | [-0.101510, +0.221116] | [-0.377430, +0.401087] | True | True |

**判定：`paired_report.gate = INCONCLUSIVE`（`paired_all_S_report.gate = INCONCLUSIVE`）**。
- 主域 18 个对比的**点估计全部落入容差**（`point_inside=true`）；但 `common` 的 `D_CAC-A` 同时 95% 区间下限 `-0.524627 pp` 越过 `-0.5 pp`，因此未满足“全部区间落入容差”（`interval_inside=false`），不能判 `PILOT_INSIDE`。
- `fixed_S_cloud` 9 项同时区间均落入 ±1.0 / ±0.5 pp。
- 方向性：`G_m` 点估计均接近 0（最大 +0.0836 pp common G_A），S/C 差异 `D_m` 最大为 common `D_CAC-A -0.1354 pp`；点估计上未出现超容差方法排序变化，但小样本 36 点同时区间较宽，按协议仅给描述性结论、不作稳健性 PASS 声明。
- 补充支持/变动像元：`cloud_intersection` 支持 1,640,618；`fixed_S_ocm` 支持 1,572,079；`ocm_intersection` 支持 1,568,280；其余自然支持/变动数见 `changes_summary.csv`、`slot_eval.csv`、`paired_report.json`。逐槽/逐点整数混淆矩阵见 `point_confusions.npz`、`point_confusions_summary.csv`、`eval/`。

## 3. 弗吉尼亚实测并发吞吐与 Stage B 墙钟推算

### 3.1 `4 / 8 / 16` 并发实测（12 槽确定性平衡小样）

小样构造：全部 6 个跨带特殊槽 `159865_DJF/SON, 16370_JJA/SON, 20417_SON, 165560_SON`（其中 4 个属 SON）+ 确定性非特殊补充（DJF +2、MAM +3、JJA +1；因 6 个特殊槽已占 4 个 SON，季节分布为 DJF3/MAM3/JJA2/SON4）。每次用新的 `aio.Meter` 连接从零跑 `readslot()`（含 SCL 候选扫描、S/C 双臂光学读窗与重投影；不含 OCM/GPU 推理/ACK）。

| 并发 | 槽数 | 墙钟(s) | slots/sec | MB/slot | 请求数 | 发送字节 | 429 | retries | failures | slot worker p50(s) | p95(s) | max(s) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | 12 | 111.22 | 0.1079 | 11.06 | 2,189 | 132,725,271 | 0 | 0 | 0 | 26.99 | 45.61 | 48.84 |
| 8 | 12 | 67.62 | 0.1775 | 11.06 | 2,189 | 132,725,271 | 0 | 0 | 0 | 26.42 | 46.36 | 52.53 |
| 16 | 12 | 49.31 | **0.2434** | 11.06 | 2,189 | 132,725,271 | 0 | 0 | 0 | 26.28 | 43.81 | 49.03 |

- 选片一致性：`4/8/16` 三档逐槽 `selected` 签名（`item_id/date/bin/fallback/no_candidate`）、`q=num/den`、`scl_sha` **100% 一致**（`equivalent_across_concurrency=true`，联合选择键 SHA-256 `167094b96cffda66…`）。
- 无 429、无重试、无失败；p95 在 16 并发未恶化（43.81 s vs 4 并发 45.61 s），选择 **c* = 16**。
- 全量 148 槽（含 8 并发压测外的剩余 136 槽实际耗时 324.3 s；阶段 1 完成后 148 槽复加载）汇总：`full_n=4,086`、`early_n=264`，全局 `early_n/full_n=264/4086=6.46%`，总节省 **15.477×**；148/148 槽早停签名完全等价；无候选槽 0。

### 3.2 Stage B 墙钟小时数推算（同 VA 环境、c*=16，基于实测分段 worker 时间）

推算参数（`throughput_bench.json.projections`）：按槽平均 SCL worker 时间 `0.87361 s/record`；按槽平均光学双臂 worker 时间 `9.6996 s/slot`；三年度候选过境组合计 `11,572`（平均 78.19 组/槽）用于“完整 SCL”；实测早停平均 `1.7838 record/槽`；有效并发 `E=7.546`（基准 16 并发 12 槽的 `Σworker_s/wall`）；**墙钟仅计 `readslot()`（SCL+光学双臂），不含 OCM/GPU 推理/ACK/回传**；含 20% 余量请另行 ×1.2。

| 情景 | 点数 / 槽数 | 每槽 worker 时间(s) | 推算墙钟（E=7.546，VA 实测口径） |
|---|---:|---:|---:|
| 3,200 点 **完整 SCL + 双臂** | 3,200 / 12,800 | 78.006（0.8736×78.19+9.70） | **36.76 h** |
| 3,200 点 **早停 SCL + 双臂** | 3,200 / 12,800 | 11.258（0.8736×1.784+9.70） | **5.30 h** |
| 全量 **20,148 点 早停 SCL + S 臂 + 3,200 点嵌套 C 臂** | 20,148 / 80,592（嵌套 12,800 槽） | 11.258（保守：非嵌套 S 臂也按实测双臂光学时间计；S-only 应略快） | **33.40 h** |

- 与预注册目标对照：`3,200 早停双臂 5.30 h` 显著低于 15 h/10 h 目标；`3,200 完整双臂 36.76 h` 与 `全量早停 33.40 h` 仍远超 15 h 单机目标（均需另加 OCM/推理/ACK 与 20% 余量）；按本实测口径不支持单机 15 h 全量早停承诺。注意本推算使用 `readslot` 实测的 `full_n=4,086` 与三年度 `total_catalog_groups=11,572` 区分完整/早停，所有假设与分段耗时均已写入 `throughput_bench.json`。

## 4. 本地同步与产物清单

- 远端 `output/` 已打包回传；`output/SHA256SUMS` 列出 **463 个同步文件**，本地逐文件校验 **0 失败**（含全部汇总表、`slot_logs/` 148 个逐槽选片/早停日志、`eval/` 逐槽混淆/检查点、`point_confusions.npz`、`throughput_bench.json/.csv`、`paired_report.json`、`paired_all_S_report.json`、`holdout_reprojection.json`、`ocm_guard.json`、`preflight.json`、`summary.json` 等）。
- 关键产物（本地 `a2_00109_va/output/`）：
  - `preflight.json`、`holdout_reprojection.json`、`ocm_guard.json`、`weights_ocm_lock.json`
  - `throughput_bench.json` / `.csv`、`early_stopping.csv`、`slot_logs/*.json.gz`
  - `paired_report.json`、`paired_all_S_report.json`、`paired_terms.csv`、`domains_macro_f1.csv`
  - `point_confusions.npz`、`point_confusions_summary.csv`、`slot_eval.csv`、`changes_summary.csv`
  - `donor_changes.csv`、`donor_summary.json`、`summary.json`
- 本回执：`D:\zzzzz\Chong\第二周\docs\final\p012_stageB_prep\a2_00109_va\A2_00109_RECEIPT.md`；本地根 `SHA256SUMS` 覆盖本回执及 `output/` 全部同步文件；运行代码版本（本地 tools，已与远端核对）：`a2_runner.py` SHA-256 `06db3466069403340e774967e7ee91389e8285a8b73335daf202ff3285afc4c4`、`a2_windows.py`（修复后）`1306429afa03235232179f133ef9fc748dc71c5c5654641f0b26b49bd0d73f18`、`a2_core.py`（未改，四常量核对一致）`222e0815d004c8d3492a8c0d66c9ee695e3386f3fa9bdd51ee285d7eb6f1a84d`、`stageb_policy.py` `41597bc77f14a8c2696e1de400f1d1205c6eddf0e972ceea5ae64abc7a888d46`、`run_a2_va.sh` `79c961a3b500b0a6267cb79783887263d95a71c0b7f179e5fbe0188efa19311f`。
- 清理：本地临时上传包已删除；远端无 A2 运行进程、无多余 puller；仅保留 `spotwatch_va` 与远端审计中间目录 `stage1/`（424 MB）、`stage2/`（9.8 MB）、`eval/`（37 MB）与 `output/`。
