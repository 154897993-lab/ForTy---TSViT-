# Stage B-3200 正式执行回执（B3200_RECEIPT）

- 生成时间（UTC）：`2026-12-30T06:57:05Z`
- 本地隔离目录：`D:\zzzzz\Chong\第二周\docs\final\p012_stageB_3200\`
- 远端隔离目录：`/opt/dlami/nvme/p012_stageB_3200/`（弗吉尼亚 Spot `54.236.11.198`）
- 状态：**50/50 批已回传并通过本地 SHA-256；3,200 patch × 4 season = 12,800 槽**

## 1. 预注册 3,200 全球分层概率样本与冻结

- Seed：`ForTy-B3200-20261230-v1`
- `b3200_manifest.csv` SHA-256：`fa1129cc501c6f4927ef4669fab09294ed9dbc9c4ff2c5ffd210017d4191ddb0`
- 分层公式（已冻结并写入 manifest_freeze）：`stratum = f"{hemi}_{lo:02d}_{lo+15:02d}"`，层内按 `SHA256(f"ForTy-B3200-20261230-v1|{stratum}|{patch_id}")` 十六进制升序取前 `n_h`。
- 抽样：3,200 点 / 50 批 × 64 点；按 `(shard, int(patch_id))` 排序连续切入 `batch_id=0..49`。
- 标记：`is_00109=1` 共 **2** 点；`is_iv100=1` 共 **27** 点（未剔除、未强制塞入；17 个 V=0 patch 保留在抽样框）。

| 层 | N_h | n_h | 抽样点数 | 权重 w_h |
|---|---:|---:|---:|---:|
| N_00_15 | 4466 | 640 | 640 | 6.978125000000 |
| N_15_30 | 3375 | 500 | 500 | 6.750000000000 |
| N_30_45 | 2727 | 416 | 416 | 6.555288461538 |
| N_45_60 | 3191 | 476 | 476 | 6.703781512605 |
| N_60_75 | 1866 | 305 | 305 | 6.118032786885 |
| N_75_90 | 23 | 23 | 23 | 1.000000000000 |
| S_00_15 | 2124 | 339 | 339 | 6.265486725664 |
| S_15_30 | 1679 | 281 | 281 | 5.975088967972 |
| S_30_45 | 622 | 145 | 145 | 4.289655172414 |
| S_45_60 | 75 | 75 | 75 | 1.000000000000 |

总计：3200 点；shard 覆盖 983 个；1° 空间块 1154 个。

## 2. 执行完整性、性能与资源

- 50 批（每批 64 patch / 256 槽）本地 `batches/batch_*.tar.gz` 已逐一核对 `.sha256`，本地单实例 puller 30s 轮询并回写 ACK。
- 单批实测耗时：min **256.5s** / mean **427.0s** / max **871.4s**（约 7.12 min/批）；50 批累计 runner 统计耗时 **5.93 h**。
- 累计 HTTP/GCS 请求 **692,362**，累计传输字节 **192.05 GB**；Meter 内部重试 **158**，429 **0**；Meter final_error 记录 **1**（由外层 source 指数退避重试恢复，未造成槽/批失败），GCS 错误 0；50 批全部产出成功、无批次级失败。
- 远端 NVMe 占用：**73 MB（B3200 目录）；NVMe 总用量 7.2 / 229 GiB（4%），始终 <30 GiB**；逐批只落盘 tar.gz 轻量结果包（均 ~0.9–1.0 MB），原始影像数组按批释放、无大数组持久化，未触碰 30 GiB 红线。
- 惰性 enrich 缓存在最后一批时约 **48,103** 个 `item_id`（仅按当前距离层/控制日按需查询，未对 124 万条候选全量 enrich）。
- 实测早停：全部已选槽的 early_n 中位数=1.0，P95=5.0，max=58（逐槽 early_n 见 slot_records.csv）。
- donor（A+R 中位恢复）汇总：cloudy_cells=3,455,296,110，changed_cells=3,454,090,790，no_donor_cells=368450，max_abs_delta=1.00000。
- 冻结红线：未改动 `p012_pilot_00109/`、`p012_stageB_prep/iv100_*`、`p012_stageB_prep/a2_00109_va/` 及 B0 冻结产物；未向远端写入 AWS 密钥；未终止 Spot；`spotwatch_va` 保持运行。
- 运行事件记录：约 03:45 UTC 因本地网络到 22 端口路径异常执行 1 次 Spot `reboot`（未 stop/terminate；NVMe instance-store 数据保留）。重启后核对已完成的 batch_000–025 共 26 个结果包完好，从 batch_026 续跑；无整批成品丢失；重启后已恢复 `spotwatch_va` 并保持运行。

## 3. 算法与门禁核对

- **S0 Range 解码**：逐 record GCS Range 读取（header+payload 双 CRC32C 校验），无临时大文件；与 B0-1 `test_20148_metadata.csv` 的 valid_pixels、class0..8 计数、season_valid 与 lat/lon/EPSG/shard/record_idx 逐项核对。
  - 结果：**3200/3200 patch 元数据逐项 0 差异**（metadata_all_exact=True）。
  - S0 混淆：批次 `batch_stats.json` 保存 9 个模型逐模型 9×9 S0 混淆；另对抽样命中的 `00109` 点使用 A-2 冻结 `base_preds.npz` 做逐点严格 FP32 参考比对（**2/2 点，all_equal=True**）。
  - 说明：B0-1 的 `s0_conf/shard_*.json` 仅保存**整片 37/20 点聚合混淆**，无法与任意分层抽样得到的少量 patch 子集直接逐片相减；因此采用“每个抽样 patch 与 B0-1 元数据/计数精确对账 + 重叠 00109 点与 A-2 已验证零差 base_preds 逐点对账 + 同源严格 FP32 推理路径”三重核对，并在 batch_stats 中保留逐批 S0 混淆与该方法学说明。
- **C 臂控制日校准**：复用 IV100/A16 顺序：2020 低云候选日（H0 网格 q<5%、D_s≥95%，按季节锚点距离轮转），取首个可靠峰（n5≥256、PSR≥8、PSR≥1.5×次优方向），最多 6 个低云控制日；控制日从被测候选日排除；无可靠峰标 `missing_calibration`，仅跑 S 臂。
- **早停选片**：按 2020→2019→2021，年内按 `abs(gap_to_anchor)` 距离层从小到大逐层完整分类后选首个满足 D_s≥95%、q_scl≥5%、10 带交集≥95% 的合格日；S/C 共享同一目标日与源瓦片，共享 24 px 源余量、各单次重投影。
- **OCM / 严格 FP32**：`omnicloudmask 1.8.1`（双 safetensors 权重 SHA 复验）raw256、未裁剪 BOA B4/B3/B8、缺测 -1、关闭 TF32/AMP、**single 单帧推理**；9 枚已验权重 SHA 复验，S0 与替换臂均严格 FP32、`batch=16`、`inference_mode()`；A+R 用 A13–15，按本臂 SCL 3/8/9/10 其余可观测季中位恢复，并逐槽断言其余 30 通道与 S0 逐位一致。
- **并发**：c*=16 IO 线程（每线程独立 session/GDAL），单 GPU 顺序队列；瞬时 GDAL TIFF tile 读取失败已加多层指数退避 source 重试与 point 级重试（最终 50 批无批次失败；batch_026 有 1 条 Meter final_error 被外层重试恢复）。

## 4. 覆盖漏斗与 SCL×OCM 一致性（12,800 槽）

- 总槽：12800（设计加权 80592.0）；selected：12771（设计加权 80531.4）；no_candidate：29（设计加权 60.6）；error：0（设计加权 0.0）。
- 年份命中：2020=12726（设计加权 80237.3）；2019=36（设计加权 234.6）；2021=9（设计加权 59.5）；fallback 槽合计=36（设计加权 234.6） + 9（设计加权 59.5）。
- 校准：calibrated（槽）= 12568（设计加权 79179.0）；missing_calibration（槽）= 232（设计加权 1413.0）；S 臂槽=12771（设计加权 80531.4）；C 臂槽=12542（设计加权 79132.5）。
- SCL×OCM 一致性：完整像素级 2×2 见 `table_coverage_funnel_12800.csv` 的 `pixel_support_domain`/`pixel_2x2_derived` 段（由已保存域支持度推导；SCL 2/7/11 非云类归入非云，非精确四格）；槽级 2×2（SCL q_scl≥5% × OCM cloud_frac 阈值）见 `slot_2x2_*` 段。
  - `slot_2x2_scl_ge5_x_ocm_pos`：scl_ge5_1/ocm_pos_0=933; scl_ge5_1/ocm_pos_1=11838
  - `slot_2x2_scl_ge5_x_ocm_ge5`：scl_ge5_1/ocm_ge5_0=1127; scl_ge5_1/ocm_ge5_1=11644

## 5. 主表结果（2020-only，S 臂；完整字段见 `summary/table_primary_2020_only.csv`）

> 类别顺序：class1=Natural，class2=Planted，class3=Tree crops（3 类森林）；class4..8=other_veg, built, water, ice, bare。

### 5.1 4 域 Macro-F1（3 seeds mean ± SD，%）

| 域 | 方法 | 未加权 | 设计加权 |
|---|---|---:|---:|
| all_S_valid | Clear-Only | 46.39 ± 2.11 | 45.94 ± 2.15 |
| all_S_valid | Oracle-Median | 67.17 ± 0.08 | 66.12 ± 0.10 |
| all_S_valid | DualSup | 58.66 ± 0.64 | 57.85 ± 0.60 |
| all_S_valid | CAC | 58.96 ± 0.41 | 58.18 ± 0.40 |
| all_S_cloud | Clear-Only | 42.29 ± 2.80 | 41.94 ± 2.82 |
| all_S_cloud | Oracle-Median | 67.38 ± 0.08 | 66.33 ± 0.09 |
| all_S_cloud | DualSup | 57.22 ± 0.74 | 56.43 ± 0.70 |
| all_S_cloud | CAC | 57.58 ± 0.43 | 56.84 ± 0.45 |
| all_S_clear_in_cloudy | Clear-Only | 66.07 ± 0.52 | 65.08 ± 0.57 |
| all_S_clear_in_cloudy | Oracle-Median | 66.68 ± 0.53 | 65.68 ± 0.58 |
| all_S_clear_in_cloudy | DualSup | 66.18 ± 0.20 | 65.28 ± 0.21 |
| all_S_clear_in_cloudy | CAC | 66.19 ± 0.81 | 65.17 ± 0.86 |
| all_S_ocm_cloud | Clear-Only | 41.44 ± 2.98 | 41.03 ± 3.02 |
| all_S_ocm_cloud | Oracle-Median | 67.30 ± 0.08 | 66.23 ± 0.10 |
| all_S_ocm_cloud | DualSup | 56.88 ± 0.78 | 56.05 ± 0.74 |
| all_S_ocm_cloud | CAC | 57.28 ± 0.44 | 56.49 ± 0.46 |

### 5.2 主配对差值（S 臂，全部 2020-only 域；单位 pp）

| 域 | 对比 | 未加权差值 | 1°块自助 95% CI | 设计加权差值 | 分层有限总体 95% CI |
|---|---|---:|---|---:|---|
| all_S_valid | CAC-Clear-Only | 12.570 | [11.490, 13.681] | 12.235 | [11.588, 12.883] |
| all_S_valid | DualSup-Clear-Only | 12.268 | [11.216, 13.309] | 11.913 | [11.286, 12.540] |
| all_S_valid | CAC-DualSup | 0.303 | [-0.117, 0.723] | 0.322 | [0.005, 0.639] |
| all_S_valid | DualSup-Oracle-Median | -8.510 | [-9.930, -7.052] | -8.262 | [-9.008, -7.517] |
| all_S_cloud | CAC-Clear-Only | 15.287 | [14.086, 16.497] | 14.900 | [14.169, 15.630] |
| all_S_cloud | DualSup-Clear-Only | 14.926 | [13.717, 16.115] | 14.495 | [13.784, 15.205] |
| all_S_cloud | CAC-DualSup | 0.361 | [-0.094, 0.818] | 0.405 | [0.055, 0.755] |
| all_S_cloud | DualSup-Oracle-Median | -10.161 | [-11.753, -8.507] | -9.897 | [-10.740, -9.055] |
| all_S_clear_in_cloudy | CAC-Clear-Only | 0.115 | [-0.588, 0.884] | 0.090 | [-0.548, 0.729] |
| all_S_clear_in_cloudy | DualSup-Clear-Only | 0.110 | [-0.707, 0.987] | 0.205 | [-0.542, 0.951] |
| all_S_clear_in_cloudy | CAC-DualSup | 0.005 | [-0.624, 0.623] | -0.114 | [-0.630, 0.401] |
| all_S_clear_in_cloudy | DualSup-Oracle-Median | -0.504 | [-1.352, 0.404] | -0.400 | [-1.158, 0.359] |
| all_S_ocm_cloud | CAC-Clear-Only | 15.834 | [14.654, 17.058] | 15.461 | [14.729, 16.192] |
| all_S_ocm_cloud | DualSup-Clear-Only | 15.441 | [14.209, 16.648] | 15.029 | [14.307, 15.751] |
| all_S_ocm_cloud | CAC-DualSup | 0.393 | [-0.076, 0.856] | 0.432 | [0.082, 0.781] |
| all_S_ocm_cloud | DualSup-Oracle-Median | -10.413 | [-11.971, -8.764] | -10.178 | [-11.020, -9.337] |

### 5.3 配对主域（common / fixed_S_cloud）摘要（S 臂，Macro-F1 mean±SD）

| 域 | 方法 | 未加权 | 设计加权 |
|---|---|---:|---:|
| common | Clear-Only | 46.37 ± 2.11 | 45.92 ± 2.16 |
| common | Oracle-Median | 67.18 ± 0.08 | 66.13 ± 0.10 |
| common | DualSup | 58.67 ± 0.65 | 57.86 ± 0.61 |
| common | CAC | 58.98 ± 0.41 | 58.20 ± 0.40 |
| fixed_S_cloud | Clear-Only | 42.28 ± 2.81 | 41.92 ± 2.83 |
| fixed_S_cloud | Oracle-Median | 67.40 ± 0.08 | 66.34 ± 0.09 |
| fixed_S_cloud | DualSup | 57.23 ± 0.76 | 56.44 ± 0.71 |
| fixed_S_cloud | CAC | 57.61 ± 0.42 | 56.86 ± 0.45 |

### 5.4 SCL 云量三档（S 臂 all_S_cloud，Macro-F1 mean±SD）

| 云量档 | 方法 | 未加权 | 设计加权 |
|---|---|---:|---:|
| 5_20 | Clear-Only | 63.85 ± 1.07 | 63.23 ± 1.17 |
| 5_20 | Oracle-Median | 67.77 ± 0.70 | 67.01 ± 0.64 |
| 5_20 | DualSup | 66.97 ± 0.90 | 66.35 ± 0.86 |
| 5_20 | CAC | 67.17 ± 0.16 | 66.40 ± 0.22 |
| 20_50 | Clear-Only | 57.40 ± 1.21 | 56.65 ± 1.26 |
| 20_50 | Oracle-Median | 64.51 ± 1.08 | 63.67 ± 1.07 |
| 20_50 | DualSup | 63.65 ± 0.16 | 62.93 ± 0.12 |
| 20_50 | CAC | 63.43 ± 0.95 | 62.66 ± 1.00 |
| 50_100 | Clear-Only | 41.34 ± 2.96 | 41.00 ± 2.99 |
| 50_100 | Oracle-Median | 67.48 ± 0.10 | 66.42 ± 0.11 |
| 50_100 | DualSup | 56.83 ± 0.78 | 56.03 ± 0.74 |
| 50_100 | CAC | 57.22 ± 0.46 | 56.48 ± 0.50 |

> 完整 3 类森林 P/R/F1、8 类明细（class1..8）、各 seed 值与全部域×档×臂×方法均在 `table_primary_2020_only.csv`；fallback 与 combined 同结构见 `table_fallback_2019_2021.csv`、`table_combined_all_years.csv`。

## 6. 双臂 S/C 几何敏感性（`table_geometry_sensitivity_SC.csv`）

- **all_3200**：max|G|=0.038 pp（容差±1.0），max|D|=0.027 pp（容差±0.5）；point_inside_all=True，simultaneous95_interval_inside_all=True，项数=18。
- **exclude_dev**：max|G|=0.039 pp（容差±1.0），max|D|=0.028 pp（容差±0.5）；point_inside_all=True，simultaneous95_interval_inside_all=True，项数=18。

| 样本 | 域 | 项 | 值(pp) | 同时95% CI | point_inside | interval_inside |
|---|---|---|---:|---|---|---|
| all_3200 | common | G_A | 0.038 | [0.003, 0.072] | True | True |
| all_3200 | common | G_A+R | 0.012 | [-0.023, 0.047] | True | True |
| all_3200 | common | G_DualSup | 0.016 | [-0.019, 0.050] | True | True |
| all_3200 | common | G_CAC | 0.020 | [-0.015, 0.055] | True | True |
| all_3200 | common | D_A+R-A | -0.026 | [-0.061, 0.009] | True | True |
| all_3200 | common | D_DualSup-A | -0.022 | [-0.057, 0.013] | True | True |
| all_3200 | common | D_CAC-A | -0.018 | [-0.052, 0.017] | True | True |
| all_3200 | common | D_CAC-DualSup | 0.004 | [-0.030, 0.039] | True | True |
| all_3200 | common | D_DualSup-A+R | 0.004 | [-0.031, 0.039] | True | True |
| all_3200 | fixed_S_cloud | G_A | 0.032 | [0.000, 0.063] | True | True |
| all_3200 | fixed_S_cloud | G_A+R | 0.005 | [-0.027, 0.036] | True | True |
| all_3200 | fixed_S_cloud | G_DualSup | 0.019 | [-0.013, 0.050] | True | True |
| all_3200 | fixed_S_cloud | G_CAC | 0.031 | [0.000, 0.063] | True | True |
| all_3200 | fixed_S_cloud | D_A+R-A | -0.027 | [-0.059, 0.004] | True | True |
| all_3200 | fixed_S_cloud | D_DualSup-A | -0.013 | [-0.044, 0.018] | True | True |
| all_3200 | fixed_S_cloud | D_CAC-A | 0.000 | [-0.032, 0.031] | True | True |
| all_3200 | fixed_S_cloud | D_CAC-DualSup | 0.012 | [-0.019, 0.044] | True | True |
| all_3200 | fixed_S_cloud | D_DualSup-A+R | 0.014 | [-0.017, 0.046] | True | True |
| exclude_dev | common | G_A | 0.039 | [0.004, 0.073] | True | True |
| exclude_dev | common | G_A+R | 0.012 | [-0.023, 0.047] | True | True |
| exclude_dev | common | G_DualSup | 0.017 | [-0.018, 0.052] | True | True |
| exclude_dev | common | G_CAC | 0.021 | [-0.014, 0.056] | True | True |
| exclude_dev | common | D_A+R-A | -0.026 | [-0.061, 0.008] | True | True |
| exclude_dev | common | D_DualSup-A | -0.022 | [-0.057, 0.013] | True | True |
| exclude_dev | common | D_CAC-A | -0.018 | [-0.053, 0.017] | True | True |
| exclude_dev | common | D_CAC-DualSup | 0.004 | [-0.031, 0.039] | True | True |
| exclude_dev | common | D_DualSup-A+R | 0.005 | [-0.030, 0.040] | True | True |
| exclude_dev | fixed_S_cloud | G_A | 0.033 | [0.000, 0.064] | True | True |
| exclude_dev | fixed_S_cloud | G_A+R | 0.005 | [-0.027, 0.037] | True | True |
| exclude_dev | fixed_S_cloud | G_DualSup | 0.020 | [-0.012, 0.052] | True | True |
| exclude_dev | fixed_S_cloud | G_CAC | 0.032 | [0.000, 0.064] | True | True |
| exclude_dev | fixed_S_cloud | D_A+R-A | -0.028 | [-0.060, 0.004] | True | True |
| exclude_dev | fixed_S_cloud | D_DualSup-A | -0.013 | [-0.045, 0.019] | True | True |
| exclude_dev | fixed_S_cloud | D_CAC-A | 0.000 | [-0.033, 0.031] | True | True |
| exclude_dev | fixed_S_cloud | D_CAC-DualSup | 0.012 | [-0.020, 0.044] | True | True |
| exclude_dev | fixed_S_cloud | D_DualSup-A+R | 0.015 | [-0.017, 0.047] | True | True |

## 7. 跨年非云晴空一致性（`table_crossyear_sanity.csv`）

- 有晴空像元的命中槽年份集合：['2019', '2020', '2021']；完整逐带 MAE/Bias（年×臂×带，未加权与设计加权像素加权）见 CSV。
- 2020（S 臂，10 带）：MAE 范围 [0.0175, 0.0390]，Bias 范围 [0.0036, 0.0228]；正晴空槽数/带=3685，总晴空像素=21314595。
- 2019（S 臂，10 带）：MAE 范围 [0.0240, 0.0465]，Bias 范围 [0.0131, 0.0374]；正晴空槽数/带=13，总晴空像素=66302。
- 2021（S 臂，10 带）：MAE 范围 [0.0308, 0.0701]，Bias 范围 [0.0274, 0.0616]；正晴空槽数/带=5，总晴空像素=15064。

## 8. 交付文件与校验

- `b3200_manifest.csv` + `manifest_freeze.json`（冻结样本）
- `batches/batch_000.tar.gz` .. `batch_049.tar.gz` + `.sha256`（50 批轻量结果包）
- `summary/table_primary_2020_only.csv`
- `summary/table_fallback_2019_2021.csv`
- `summary/table_combined_all_years.csv`
- `summary/table_geometry_sensitivity_SC.csv`
- `summary/table_coverage_funnel_12800.csv`
- `summary/table_crossyear_sanity.csv`
- `summary/summary_stats.json`
- 本地脚本：`tools/summary_b3200.py`、`tools/pull_b3200.py`、`tools/make_receipt.py`；远端 runner/冻结代码副本：`code/`
- 根 `SHA256SUMS`：对本目录交付文件逐一 SHA-256 校验，bad=0。

### 说明 / 已知边界

- 本回执基于 50/50 批本地拉取并通过 SHA-256 的产物生成；所有数值来自 `summary/` CSV。
- 若 `table_fallback_2019_2021.csv` 行数较少或某些年份无晴空像素，表示预注册 2020→2019→2021 早停协议下 2020 已命中绝大多数槽，fallback 按协议自然稀疏；不人为补点。
- 设计加权 95% CI 采用分层有限总体（FPC=1-n_h/N_h）Taylor 线性化比值估计；1° 块自助法 B=5,000、RNG seed=13；两类 CI 均在 CSV 中独立列出。
- S0 与 B0-1 逐片参考的边界见 §3；未伪造逐片交集参考。
