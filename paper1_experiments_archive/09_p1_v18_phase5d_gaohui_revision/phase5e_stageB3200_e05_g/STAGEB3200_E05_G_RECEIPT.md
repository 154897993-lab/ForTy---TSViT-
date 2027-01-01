# Phase 5E 正式执行回执（Stage B-3200 真实云补跑 DualSup-Matched E05 & Random-Erase G）

- 生成时间（UTC）：`2026-12-31T23:29:30Z`
- 本地目录：`D:\zzzzz\Chong\第二周\项目工作区\p1_v17_revision\experiments\phase5e_stageB3200_e05_g\`
- 远端执行节点：GPU #1 `i-0e69e75f0d1f7c4a1`（`184.198.220.99`，us-east-1，L4 Spot）
- 状态：**50/50 批已完成并 100% 回传本地、逐批 SHA-256 校验 PASS；A13 守门对账 50/50 批精确 0 差；合并 6 方法主表、配对 CI、几何敏感性汇总完成。**

> 说明：本地核验（第 1–6 节及第 8 节文件校验）完成并落盘后，按任务强制清单终止 GPU #1；终止与 A10G 复核结果记录于第 7 节。

## 1. 冻结输入、7 枚权重与运行约束

| 项目 | SHA-256 / 说明 |
|---|---|
| `work/inputs/selected_slots.csv`（12,771 选定槽位，17,249 donor `(pid,item_id)`） | `f5b44cdd73272ffbad211075c14256d16172f1d1a891ef8d7cd7818a1704e2ad` |
| `work/inputs/selected_stac_hrefs.json.gz` | `b0ca3f9b244541946b08a77f81e0ae124d28513905da905cf70ef0ddd1857e5b` |
| `work/inputs/b3200_manifest.csv`（3,200 点冻结分层概率样本） | `fa1129cc501c6f4927ef4669fab09294ed9dbc9c4ff2c5ffd210017d4191ddb0` |
| `work/inputs/norm_stats.json` | `bbe9370b99efc208be45b0b609eacc99093e1a6d633f2d8caeeb7e158023d6a0` |
| `cloud_haze_v2.py`（冻结读图/雾霾/掩膜协议） | `19b34161d244cd5c29e669d09a9b7f1e434d1cd7355f6edcad882312cccb81da` |
| `work/inputs/test_20148_manifest.csv` | `d2424f23b4b79a92b355d451f55c5675ef190d1b97ac4281dd357ff39aa5ac44` |

7 枚同程评估权重（逐批 `weights_manifest` 一致，全部为严格 FP32、`allow_tf32=False`、`cudnn.benchmark=False`）：

| 权重 | SHA-256 |
|---|---|
| A13（守门哨兵） | `85b61bb95665ae3a33ca4a67eb93a98fffc55611cbed0e9ac8061b642a100098` |
| E05_s13（抢救原版） | `5b46a54c3cd78308936bef3dc3b63c9949e195f69c5405c1efe3c349a06be098` |
| E05_s14（5C 新训） | `84c477543e25cb6b9f574b4b50feb686e038f6bc151ebab307069a1ba0f2293b` |
| E05_s15（5C 新训） | `123b4ac59c3862c6e53acdf35ce4830d28df4fce71283c35c4356ef3db2ecb10` |
| G13 | `8883df593dca09d7a83a3b2d9c07f8c62d156b6e69936ef55351c7bc8932a21c` |
| G14 | `1a50c5aea857c5a762ea0322a79211bf431c243f378c8f096d1b0d92392a92ee` |
| G15 | `0ee4405aa7231d5252a1f6923e10f7766eddf2ab40edea17202dc0b964fc7480` |

- OCM：`omnicloudmask 1.8.1`，双 safetensors 权重 SHA 复验通过：
  - edgenext-small `d5fe67ad00f6fdb73eb8382ad925849e97fb82cedb46225344afff1a734a9c1d`（30,711,472 B）
  - regnety-004 `7f6e4202e17ee73efa4aba7abb5c34f4f90a9f7eb42480820714994dff2db660`（27,094,520 B）
- 协议：直接重放冻结的 12,771 个 selected 槽位（不重新做 STAC 搜索/控制日配准/SCL 候选扫描）；S 臂北 H4b / 南 H1_round，C 臂冻结 `dx1, dy1`；10 波段反射率 + Z-score；OCM `raw256` 单帧 per-arm 推理；5 域掩膜定义与 `common` / `fixed_S_cloud` 几何敏感性完全沿用 `p012_stageB_3200/code/` 冻结代码；未上传任何 AWS 凭证，仅用本地临时预签名 URL 拉取测试分片，URL 列表用后删除；未触碰 Phase 5D 三台 A10G。

## 2. 执行完整性、性能与异常记录

- 执行时间：`2026-12-31T18:14:15Z` 启动，`2026-12-31T23:15:10Z` 全部完成并正常退出（`rc=0`）；墙钟全长 **5 h 00 min 55 s**（含 3 次瞬时 IO 失败与恢复/重跑）。
- 50 批全部产出 `batches/batch_000..049.tar.gz` + `.sha256`，已 100% 回传本地目录并逐一 SHA-256 核对 PASS（`50/50`，本地重算 `bad=0`）。
- 成功批次自身 `timing_s.total` 合计 **13,326.47 s = 3.70 h**；平均 **266.53 s/批**（4.44 min），min **175.08 s**，max **417.72 s**；50 批均记录 `strict_fp32_tf32_disabled=True`。
- 新 runner 累计 IO Meter 请求 **444,893** 次，累计传输 **140,103,767,351 B**（约 140.10 GB / 130.48 GiB），Meter 内部重试 **72** 次；OCM 单帧调用 **25,313** 次（= 12,771 S 臂 + 12,542 C 臂）。
- **瞬时异常与恢复（如实记录，未改任何数值算法）**：
  - Batch 015（槽 `48658_SON`）、Batch 024（槽 `32721_JJA`）、Batch 039（槽 `68696_SON`）先后出现 GDAL 读取远端 COG tile 的瞬时 `TIFFFillTile / RasterioIOError`；在 16 并发 + 本地回环代理下对个别景的重试仍持续失败，逐次以 `--resume` 从该批续跑后通过（三段失败槽单槽回读均在单线程下秒级成功）。
  - 为此仅做传输/容错层修复并保留远端原始备份（`a16_io.py.orig_pre_retryfix`、`phase5e_runner.py.orig_pre_retryfix`）：`a16_io.Meter` loopback HTTP 队列 `request_queue_size=256`、进程级 32 个 `requests.Session` 池（按请求借还，避免多线程共享 Session）、错误日志与读超时 60 s；`phase5e_runner.py` 单槽外层重试 3→5 次（5–30 s 退避）。数值路径（波段转换、Z-score、掩膜、7 权重推理、9×9 混淆、A13 gate 计算）未改动；所有 50 批（无论修复前后）A13 gate 均为精确 0 差。
  - 最终远端代码 SHA-256：`phase5e_runner.py` `4cab7914cbe835da5042c21c593b2b77c00bc09cb1d64b9bff5fa056d6bde60b`；`a16_io.py` `7519664cb192eb1036ce0420f60a01ab65e5ddcccdd9f1123a2f40971ab7cbea`；`scripts/run_phase5e.sh` `e8dfe5d7f595f5015b87e5f517add494ec70169d8ef63eafa135a78b533f751e`（本地 `work/code/`、`work/scripts/` 与之一致）。
  - 最终完整远端日志已回传：`logs/phase5e_remote.log`（4,614,301 B，SHA-256 `daf76f3b7fd8727b99274d7acb6d80a7c87ccfada515b0fbe4a5f6a9a03b6d27`），`logs/remote_exit_status.txt` 记录退出码 `0`。

## 3. A13 守门对账（50/50 批）

- 50/50 批 `gate_pass=True`、`gate_pass_exact=True`；逐批将 A13 在全部 9 个域（4 个 S 域 `all_S_valid` / `all_S_cloud` / `all_S_clear_in_cloudy` / `all_S_ocm_cloud` + 5 个配对域 `common` / `fixed_S_cloud` / `cloud_intersection` / `fixed_S_ocm` / `ocm_intersection`）与双臂 S/C 的 9×9 混淆矩阵，与原 `p012_stageB_3200/batches/batch_XXX.tar.gz` 内 `confusions.npz` 对应路径 `[:,0,0]` 逐格比较：
  - **最大逐格绝对差 = 0**；**总绝对差 = 0**（50 批全域全臂全部 0）；
  - 冻结标量 `scl_num / scl_den / valid_intersection / ocm_cloud_count` 不一致数 = **0**；
  - 支持像元数 `support_mismatch` 不一致数 = **0**（最大支持差 0）；
  - 累计核对 **113,794 个槽×域混淆矩阵**（12,771 槽 × 9 域 − 229 个 `missing_calibration` 槽 × 5 配对域），累计比较 **3,206,360,443 个像元**。
- 逐批 gate 记录完整保存在 `summary/summary_stats.json` 的 `gate_a13_batches` 与 `summary/merged_primary_contrasts_ci.json`；结论：`gate_a13_all_pass=True, gate_a13_all_exact=True`。

## 4. 合并 6 方法主结果（2020-only，S 臂，Macro-F1 3 类，3 种子 mean ± SD，%）

> 方法列：Clear-Only / Oracle-Median / DualSup / CAC 为原 Stage B-3200 冻结结果；DualSup-Matched = E05 s13/s14/s15 均值；Random-Erase = G13/G14/G15 均值。完整 3 类森林 P/R/F1、8 类明细、所有 seed 值、所有域×档×臂×种子见 `summary/table_primary_2020_only.csv`。未加权与设计加权数值都来自同一 `table_primary_2020_only.csv`。

### 4.1 四个 S 主域（2020-only，S 臂，Macro-F1 mean ± SD）

| 域 | 方法 | 未加权 | 设计加权 | 正支持地点 / 槽 |
|---|---|---:|---:|---:|
| all_S_valid | Clear-Only | 46.388 ± 2.107 | 45.941 ± 2.147 | 3199 / 12726 |
| all_S_valid | Oracle-Median | 67.166 ± 0.080 | 66.117 ± 0.101 | 3199 / 12726 |
| all_S_valid | DualSup | 58.656 ± 0.637 | 57.854 ± 0.602 | 3199 / 12726 |
| all_S_valid | CAC | 58.958 ± 0.409 | 58.177 ± 0.398 | 3199 / 12726 |
| all_S_valid | **DualSup-Matched** | **58.211 ± 0.490** | **57.371 ± 0.554** | 3199 / 12726 |
| all_S_valid | **Random-Erase** | **50.984 ± 1.826** | **50.232 ± 1.738** | 3199 / 12726 |
| all_S_cloud | Clear-Only | 42.292 ± 2.796 | 41.935 ± 2.817 | 3199 / 12726 |
| all_S_cloud | Oracle-Median | 67.380 ± 0.077 | 66.327 ± 0.085 | 3199 / 12726 |
| all_S_cloud | DualSup | 57.218 ± 0.741 | 56.430 ± 0.698 | 3199 / 12726 |
| all_S_cloud | CAC | 57.579 ± 0.426 | 56.835 ± 0.450 | 3199 / 12726 |
| all_S_cloud | **DualSup-Matched** | **56.760 ± 0.490** | **55.936 ± 0.557** | 3199 / 12726 |
| all_S_cloud | **Random-Erase** | **47.980 ± 2.090** | **47.277 ± 1.993** | 3199 / 12726 |
| all_S_clear_in_cloudy | Clear-Only | 66.070 ± 0.522 | 65.076 ± 0.571 | 3199 / 12726 |
| all_S_clear_in_cloudy | Oracle-Median | 66.684 ± 0.530 | 65.680 ± 0.583 | 3199 / 12726 |
| all_S_clear_in_cloudy | DualSup | 66.180 ± 0.204 | 65.280 ± 0.214 | 3199 / 12726 |
| all_S_clear_in_cloudy | CAC | 66.185 ± 0.812 | 65.166 ± 0.859 | 3199 / 12726 |
| all_S_clear_in_cloudy | **DualSup-Matched** | **65.786 ± 0.915** | **64.836 ± 0.953** | 3199 / 12726 |
| all_S_clear_in_cloudy | **Random-Erase** | **65.390 ± 0.987** | **64.359 ± 0.986** | 3199 / 12726 |
| all_S_ocm_cloud | Clear-Only | 41.443 ± 2.978 | 41.025 ± 3.022 | 3199 / 12726 |
| all_S_ocm_cloud | Oracle-Median | 67.297 ± 0.082 | 66.233 ± 0.101 | 3199 / 12726 |
| all_S_ocm_cloud | DualSup | 56.884 ± 0.785 | 56.054 ± 0.740 | 3199 / 12726 |
| all_S_ocm_cloud | CAC | 57.277 ± 0.443 | 56.486 ± 0.456 | 3199 / 12726 |
| all_S_ocm_cloud | **DualSup-Matched** | **56.404 ± 0.455** | **55.536 ± 0.526** | 3199 / 12726 |
| all_S_ocm_cloud | **Random-Erase** | **47.391 ± 2.186** | **46.614 ± 2.095** | 3199 / 12726 |

### 4.2 配对主域（common / fixed_S_cloud，2020-only，S 臂，Macro-F1 mean ± SD）

| 域 | 方法 | 未加权 | 设计加权 | 正支持地点 / 槽 |
|---|---|---:|---:|---:|
| common | Clear-Only | 46.375 ± 2.114 | 45.923 ± 2.156 | 3142 / 12500 |
| common | Oracle-Median | 67.179 ± 0.080 | 66.126 ± 0.100 | 3142 / 12500 |
| common | DualSup | 58.666 ± 0.649 | 57.861 ± 0.614 | 3142 / 12500 |
| common | CAC | 58.983 ± 0.409 | 58.199 ± 0.400 | 3142 / 12500 |
| common | **DualSup-Matched** | **58.228 ± 0.481** | **57.385 ± 0.546** | 3142 / 12500 |
| common | **Random-Erase** | **50.987 ± 1.835** | **50.231 ± 1.747** | 3142 / 12500 |
| fixed_S_cloud | Clear-Only | 42.282 ± 2.806 | 41.921 ± 2.829 | 3142 / 12500 |
| fixed_S_cloud | Oracle-Median | 67.397 ± 0.079 | 66.341 ± 0.087 | 3142 / 12500 |
| fixed_S_cloud | DualSup | 57.234 ± 0.756 | 56.443 ± 0.712 | 3142 / 12500 |
| fixed_S_cloud | CAC | 57.607 ± 0.422 | 56.862 ± 0.447 | 3142 / 12500 |
| fixed_S_cloud | **DualSup-Matched** | **56.782 ± 0.480** | **55.956 ± 0.547** | 3142 / 12500 |
| fixed_S_cloud | **Random-Erase** | **47.982 ± 2.093** | **47.277 ± 1.996** | 3142 / 12500 |

> 其余 3 个配对域（`cloud_intersection`、`fixed_S_ocm`、`ocm_intersection`）及 paired C 臂同结构在 CSV 中；登记框 3,200 地点中，2020-only paired 正支持 3,142 地点 / 12,500 槽，combined paired 正支持 3,142 地点 / 12,542 槽（差 42 槽为 2019/2021 fallback 配对槽）。表中 n_sites 与 n_slots 分列以便区分“正支持地点数 vs 登记数”。

### 4.3 SCL 云量三档（all_S_cloud，2020-only，S 臂，Macro-F1 mean ± SD）

| 云量档 | 方法 | 未加权 | 设计加权 | 正支持地点 / 槽 |
|---|---|---:|---:|---:|
| 5_20 | Clear-Only | 63.852 ± 1.068 | 63.228 ± 1.168 | 828 / 941 |
| 5_20 | Oracle-Median | 67.773 ± 0.697 | 67.015 ± 0.641 | 828 / 941 |
| 5_20 | DualSup | 66.971 ± 0.903 | 66.351 ± 0.863 | 828 / 941 |
| 5_20 | CAC | 67.171 ± 0.161 | 66.401 ± 0.219 | 828 / 941 |
| 5_20 | **DualSup-Matched** | **66.852 ± 0.883** | **66.161 ± 0.931** | 828 / 941 |
| 5_20 | **Random-Erase** | **65.277 ± 1.514** | **64.493 ± 1.546** | 828 / 941 |
| 20_50 | Clear-Only | 57.403 ± 1.214 | 56.646 ± 1.263 | 1060 / 1245 |
| 20_50 | Oracle-Median | 64.506 ± 1.076 | 63.667 ± 1.074 | 1060 / 1245 |
| 20_50 | DualSup | 63.655 ± 0.156 | 62.931 ± 0.119 | 1060 / 1245 |
| 20_50 | CAC | 63.430 ± 0.952 | 62.657 ± 1.001 | 1060 / 1245 |
| 20_50 | **DualSup-Matched** | **63.225 ± 0.760** | **62.471 ± 0.750** | 1060 / 1245 |
| 20_50 | **Random-Erase** | **60.804 ± 1.251** | **60.011 ± 1.183** | 1060 / 1245 |
| 50_100 | Clear-Only | 41.342 ± 2.963 | 40.995 ± 2.987 | 3194 / 10540 |
| 50_100 | Oracle-Median | 67.480 ± 0.105 | 66.421 ± 0.110 | 3194 / 10540 |
| 50_100 | DualSup | 56.828 ± 0.784 | 56.034 ± 0.742 | 3194 / 10540 |
| 50_100 | CAC | 57.221 ± 0.460 | 56.476 ± 0.498 | 3194 / 10540 |
| 50_100 | **DualSup-Matched** | **56.364 ± 0.491** | **55.535 ± 0.561** | 3194 / 10540 |
| 50_100 | **Random-Erase** | **47.209 ± 2.144** | **46.503 ± 2.046** | 3194 / 10540 |

## 5. 重点配对对比（2020-only，S 臂；单位 pp）

> 未加权差值来自 unweighted Macro-F1；1° 空间块配对自助法 B=5,000 95% CI。设计加权差值来自 design-weighted Macro-F1；分层有限总体（FPC=1−n_h/N_h）Taylor 线性化 95% CI。完整所有对比（含原 4 对比）见 `summary/merged_primary_contrasts_ci.csv/.json` 与 `summary/table_primary_2020_only.csv`。

| 域 | 对比 | 未加权差值 | 1°块自助 95% CI | 设计加权差值 | 分层有限总体 95% CI |
|---|---|---:|---|---:|---|
| all_S_valid | DualSup-Matched-Clear-Only | +11.822 | [+10.757, +12.888] | +11.430 | [+10.810, +12.050] |
| all_S_valid | CAC-DualSup-Matched | +0.748 | [+0.322, +1.176] | +0.805 | [+0.501, +1.109] |
| all_S_valid | DualSup-Matched-DualSup | -0.445 | [-0.586, -0.304] | -0.483 | [-0.610, -0.356] |
| all_S_valid | Random-Erase-Clear-Only | +4.596 | [+3.957, +5.220] | +4.290 | [+3.856, +4.724] |
| all_S_cloud | DualSup-Matched-Clear-Only | +14.468 | [+13.239, +15.680] | +14.001 | [+13.301, +14.702] |
| all_S_cloud | CAC-DualSup-Matched | +0.819 | [+0.359, +1.285] | +0.899 | [+0.563, +1.234] |
| all_S_cloud | DualSup-Matched-DualSup | -0.458 | [-0.610, -0.309] | -0.493 | [-0.633, -0.353] |
| all_S_cloud | Random-Erase-Clear-Only | +5.687 | [+4.952, +6.387] | +5.342 | [+4.842, +5.841] |
| all_S_clear_in_cloudy | DualSup-Matched-Clear-Only | -0.284 | [-1.078, +0.551] | -0.239 | [-0.987, +0.508] |
| all_S_clear_in_cloudy | CAC-DualSup-Matched | +0.399 | [-0.207, +0.975] | +0.330 | [-0.166, +0.825] |
| all_S_clear_in_cloudy | DualSup-Matched-DualSup | -0.394 | [-0.655, -0.122] | -0.444 | [-0.665, -0.223] |
| all_S_clear_in_cloudy | Random-Erase-Clear-Only | -0.680 | [-1.259, -0.093] | -0.716 | [-1.265, -0.167] |
| all_S_ocm_cloud | DualSup-Matched-Clear-Only | +14.961 | [+13.723, +16.205] | +14.510 | [+13.797, +15.224] |
| all_S_ocm_cloud | CAC-DualSup-Matched | +0.873 | [+0.405, +1.339] | +0.950 | [+0.612, +1.288] |
| all_S_ocm_cloud | DualSup-Matched-DualSup | -0.480 | [-0.636, -0.330] | -0.519 | [-0.659, -0.378] |
| all_S_ocm_cloud | Random-Erase-Clear-Only | +5.948 | [+5.199, +6.683] | +5.588 | [+5.087, +6.090] |

**关键读数（如实报告）**：在真实云主域 `all_S_cloud` / `all_S_ocm_cloud` 上，`CAC − DualSup-Matched` 为 **+0.819 / +0.873 pp（未加权）**、**+0.899 / +0.950 pp（设计加权）**，两种 95% CI 均排除 0；`DualSup-Matched − DualSup` 为 **−0.458 / −0.480 pp（未加权）**、**−0.493 / −0.519 pp（设计加权）**，两种 CI 均低于 0；`Random-Erase − Clear-Only` 为 +4.3～5.7 pp 但仍显著低于 DualSup/CAC；`DualSup-Matched − Clear-Only` 在云域约 +14 pp。即 +5 轮微调在该冻结真实云集上相较 DualSup 基线有小幅负净效应，CAC 相对补跑对齐后的 E05 仍保持约 +0.8–0.95 pp 优势；所有数值交给汇总表，不做方向性修饰。

## 6. 双臂 S/C 几何敏感性（`table_geometry_sensitivity_SC.csv`）

- 56 行 = 2 样本（`all_3200` / `exclude_dev`）× 2 域（`common` / `fixed_S_cloud`）× 14 项（原 9 项 + 新补 5 项 `G_E05, G_G, D_CAC-E05, D_E05-A, D_E05-DualSup`）；1° 空间块配对自助法 B=5000，simultaneous max-abs 95% 区间。
- **all_3200**：max|G| = **0.0416 pp**（容差 ±1.0），max|D| = **0.0271 pp**（容差 ±0.5）；28 行全部 `point_inside=True`、`interval_inside=True`，项数 28。
- **exclude_dev**：max|G| = **0.0426 pp**，max|D| = **0.0277 pp**；28 行全部 `point_inside=True`、`interval_inside=True`，项数 28。
- 新补 5 项（all_3200）：

| 域 | 项 | 值 (pp) | 同时 95% CI (pp) | point_inside | interval_inside |
|---|---|---:|---|---|---|
| common | G_E05 | +0.0220 | [-0.0136, +0.0576] | True | True |
| common | G_G | +0.0416 | [+0.0060, +0.0773] | True | True |
| common | D_CAC-E05 | -0.0020 | [-0.0376, +0.0336] | True | True |
| common | D_E05-A | -0.0158 | [-0.0514, +0.0198] | True | True |
| common | D_E05-DualSup | +0.0062 | [-0.0294, +0.0418] | True | True |
| fixed_S_cloud | G_E05 | +0.0284 | [-0.0040, +0.0607] | True | True |
| fixed_S_cloud | G_G | +0.0340 | [+0.0017, +0.0663] | True | True |
| fixed_S_cloud | D_CAC-E05 | +0.0027 | [-0.0296, +0.0350] | True | True |
| fixed_S_cloud | D_E05-A | -0.0034 | [-0.0357, +0.0289] | True | True |
| fixed_S_cloud | D_E05-DualSup | +0.0096 | [-0.0227, +0.0419] | True | True |

- 口径说明：原 9 项点值与 Stage B-3200 精确 0 差；同时 95% simult max-abs 半径因家族从 9 项扩为 14 项而略有变宽（原 9 项 CI 端点最大变化 0.00092 pp），全部 56 行仍落在容差内（`work/summary_postrun_check.json`）。

## 7. 覆盖/支撑红线和 GPU #1 终止、A10G 复核

- **覆盖漏斗（12,800 槽）**：selected **12,771**；no_candidate **29**；error **0**；年份 2020 **12,726** / 2019 **36** / 2021 **9**；calibrated **12,568**，missing_calibration **232**；S 臂槽 **12,771**，C 臂槽 **12,542**。设计加权见 `table_coverage_funnel_12800.csv`。
- **精确像素域支持（全 12,771 selected 槽）**：`all_S_valid` 178,240,532；`all_S_cloud` 148,416,739；`all_S_clear_in_cloudy` 18,281,791；`all_S_ocm_cloud` 141,395,287（均未加权像元数；设计加权列见 CSV）。**未计算、未输出 `pixel_2x2_derived`（CSV 中 0 行）**；仅保留四个精确域支持数、槽级 `slot_2x2_*` 与 `slot_bin_crosstab`（例如槽级 SCL≥5% × OCM>0：11838/933；SCL≥5% × OCM≥5%：11644/1127，分母 12,771）。
- **稀疏补年红线**：`table_fallback_2019_2021.csv` 中低/中/高档（5_20 / 20_50 / 50_100）的 Macro3 均值、SD、各 seed 及 Macro3 对比全部标 **`---`**（828 个 metric 行已全部标 NA；`all` 档仅作描述性报告，非 2020-only，无正式 CI）；`table_combined_all_years.csv` 保留全年份合并敏感性，不冒充 2020-only。
- **原 Stage B-3200 4 方法复现核对**：`table_primary_2020_only.csv` 与 `table_combined_all_years.csv` 各 1,472 行原 4 方法指标及原对比逐字段最大数值差 **0.0**（0 unexpected diffs）；`table_fallback_2019_2021.csv` 除上述按红线把稀疏分档 Macro3 改为 `---`（5,520 个预期格式差）外所有数值逐字段 **0 差**；说明合并口径与原 Stage B-3200 一致（见 `work/summary_postrun_check.json`，`pass=true`）。
- **GPU #1 终止**：本地 Phase 5C 69/69 `SHA256SUMS.txt` 校验 PASS；Phase 5E 50/50 批及 summary/receipt 本地 SHA 校验 PASS；A13 gate 全 50 批精确 PASS。随后**仅**执行 `aws ec2 terminate-instances --region us-east-1 --instance-ids i-0e69e75f0d1f7c4a1` 并 `describe-instances` 确认；结果见下方终止核验段（本节在终止后补充写入）。
- **三台 On-Demand A10G（Phase 5D）**：执行期间未触碰 `oregon-1`（`34.216.142.28`）、`oregon-2`（`54.191.90.17`）、`va-g5-29-120`（`98.93.228.132`）；终止 GPU #1 后复核三机 tmux/进程持续运行（见下方核验段）。

### 7.1 GPU #1 终止核验（2026-12-31T23:28Z，本地全部校验 PASS 之后执行）

- 终止前本地校验：Phase 5C `SHA256SUMS.txt` **69/69 OK**；Phase 5E `SHA256SUMS.txt` **144/144 OK**（pre-termination，见 §8）。
- 通过 AWS MCP 调用 EC2 `TerminateInstances`（等价于 `aws ec2 terminate-instances --region us-east-1 --instance-ids i-0e69e75f0d1f7c4a1`），**仅指定** `i-0e69e75f0d1f7c4a1`：
  - 返回：`PreviousState = running` → `CurrentState = shutting-down`。
- 随后 `DescribeInstances`（`us-east-1`）确认：`InstanceId = i-0e69e75f0d1f7c4a1`，`State = shutting-down`，`StateReason = Client.UserInitiatedShutdown: User initiated shutdown`（`2026-12-31T23:28:47Z` 复核）；未对任何其他实例执行终止/停止/修改操作。

### 7.2 三台 On-Demand A10G（Phase 5D）复核（终止 GPU #1 后即时 SSH 只读检查，未干扰）

| 节点 | 地址 | tmux 会话 | 训练进程 | 状态 / 最新日志（UTC） | GPU 显存 |
|---|---|---|---|---|---:|
| oregon-1 | `34.216.142.28` | `e01_s13` | PID 140293 `train_standard_method.py --method dualbns --scale 160k --seed 20261113 --output .../seed13 --resume` | RUNNING（exit 文件不存在）；`23:25:59` e12 step 3534/5006 | 2947 MiB |
| oregon-2 | `54.191.90.17` | `e01_s14` | PID 145096 `... --seed 20261114 ... --resume` | RUNNING；`23:27:03` e13 step 128/5006 | 2947 MiB |
| va-g5-29-120 | `98.93.228.132` | `e01_s15` | PID 110966 `... --seed 20261115 ... --resume` | RUNNING；`23:25:06` e12 step 3534/5006 | 2947 MiB |

三机均持续运行中（Epoch 12–13 进度）；本次 Phase 5E 全程未触碰三台 A10G。

## 8. 交付文件与本地 SHA-256

- `batches/batch_000..049.tar.gz` + `.sha256`（50/50 本地逐一校验 PASS；每批含 `slot_records.csv`、`confusions.npz`、`crossyear_sanity.csv`、`batch_stats.json`、`gate_a13.json`）
- `summary/table_primary_2020_only.csv`（6 方法完整 2020-only 表）
- `summary/table_fallback_2019_2021.csv`（补年表；稀疏分档 Macro3 = `---`）
- `summary/table_combined_all_years.csv`（全年份合并敏感性）
- `summary/table_geometry_sensitivity_SC.csv`（56 行，14 项含新 5 项）
- `summary/table_coverage_funnel_12800.csv`（无 `pixel_2x2_derived`）
- `summary/table_crossyear_sanity.csv`
- `summary/merged_primary_contrasts_ci.csv` / `.json`（6 方法主表 + 配对对比双 CI + gate 记录）
- `summary/summary_stats.json`
- `work/code/`（最终 runner / a16_io 等）、`work/scripts/`（汇总、同步、预签 URL、自检脚本）、`work/inputs/`（冻结输入/权重/OCM 清单/自检 JSON）、`logs/phase5e_remote.log`、`logs/remote_exit_status.txt`
- `STAGEB3200_E05_G_RECEIPT.md`（本回执）
- 根 `SHA256SUMS.txt`：对本目录交付文件逐一 SHA-256 校验（回执写入最终状态后生成并全量复核 `bad=0`）。

### 已知边界 / 声明

- 本回执全部数值来自 50/50 批本地 SHA-256 校验后的 `summary/` CSV/JSON；未伪造任何数值或哈希。
- `table_fallback_2019_2021.csv` 稀疏分档 Macro3 的 `---` 是遵循 GPT 终审红线的显式 NA，不是缺失数值伪造；`all` 档仅作描述性展示。
- 未将任何 AWS 密钥写入远端；测试分片预签 URL 列表用后已删除；未触碰/终止 `i-0e69e75f0d1f7c4a1` 之外的任何 EC2 实例；GPU #1 上 `phase5_train_data/validation` 保留（Phase 5C 后 `train/` 已在本地校验通过后按 Phase 5E 授权清理），未干扰三台 A10G 的 Phase 5D。
