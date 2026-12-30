# Stage B0-1 回执：全量 `test_20148` 流式解码 + 9 权重 S0 对账

- 生成时间（UTC）：2026-12-29T18:41Z
- 状态：**B0-1 完成（1,024/1,024 分片，20,148/20,148 patch，9 权重全量 S0）**；B0-2 已在双机后台运行（见末节进度快照）。
- 隔离目录：本地 `D:\zzzzz\Chong\第二周\docs\final\p012_stageB_prep\`；远端 `/opt/dlami/nvme/p012_stageB_prep/`。
- 冻结边界：未改动 `p012_pilot_00109/runs/a1_*`、`a15_*`、`a16_*`、`src/a16_*` 或任何冻结父包；未读取任何 Sentinel-2 COG 像素，未跑 OCM，未跑真实云替换分割推理；未向远端写 AWS 密钥；未终止任一 Spot；两台 `spotwatch_va` / `spotwatch_a15` 仍在运行。

## 1. TF32 vs 严格 FP32（首片 00109，Virginia L4）

- 输出：`tf32_vs_fp32_shard00109.json`（SHA-256 `f2ed9a0aa930f37069af05305526b358d438739f8b3638687b331c3d9b416a21`）。
- 对照设置：严格 FP32 `cudnn.allow_tf32=False, matmul.allow_tf32=False` vs 原归档默认 `cudnn.allow_tf32=True, matmul.allow_tf32=False`；shard 00109 共 37 patch、505,433 有效像元；9 枚权重全部逐枚 SHA-256 校验通过。
- 首片 37 patch 推理耗时：严格 FP32 0.620 s；归档默认 TF32 0.307 s（L4）。
- 首片最大差：`logits` 最大绝对差 **0.088913**；`argmax` 像素差最大 **140**（全像元）/ **96**（有效像元）；混淆矩阵最大格差 **51**（DualSup15）。
- 逐模型 `argmax` 差（全像元）/ 混淆最大格差：A13 92/21，A14 111/8，A15 120/14，DualSup13 73/9，DualSup14 120/9，DualSup15 140/51，CACstar13 119/9，CACstar14 104/12，CACstar15 97/15。
- **全量跑账选用严格 FP32**（与 Phase 1 归档建议一致）；上述 TF32 差幅表明全量若用 TF32 会造成远大于本回执残余的逐格漂移。

## 2. B0-1 双机流式执行

| 机器 | GPU / venv | 分片范围 | 完成 | 耗时 | 原始 TFRecord 残留 | NVMe 使用（执行中观测） |
|---|---|---|---:|---:|---:|---:|
| 弗吉尼亚 `54.236.11.198` | L4 24 GB / `/opt/dlami/nvme/p012_venv/bin/python` | `00000–00511` (512) | 512/512，`all_outputs_bundled=true` | 408.0 s（17:57:40Z 启动 → 18:09:58Z 完成） | `tmp/` 0 文件 | ~6 GiB |
| 首尔 `3.35.135.220` | A10G 24 GB / `/opt/dlami/nvme/p012_00109/venv/bin/python` | `00512–01023` (512) | 512/512，`all_outputs_bundled=true` | 2109.1 s ≈ 35.2 min（17:57:46Z 启动 → 18:38:23Z 完成） | `tmp/` 0 文件 | ~9 GiB（全程 <10 GiB） |

- 9 枚权重在启动时显式校验 `weights_verified.json` 中 SHA-256 与 PyTorch checkpoint provenance（cloud/norm SHA、format v7.2、unet_v0.1、参数数 1,972,506），全部通过；9 枚权重 SHA-256 与 Phase 1 `p01_test20148_160k_by_seed.csv` 中 checkpoint_sha256 逐枚一致。
- 逐片流程：GCS 下载（指数退避 + Content-Length 校验）→ TFRecord CRC 校验 → 解析 metadata → 9 权重 batch=16 严格 FP32 推理 → 写 `meta/shard_{shard:05d}.csv` 与 `s0_conf/shard_{shard:05d}.json` 并回读校验 → **立即删除原始 TFRecord**。两机 `tmp/` 均核验为空，原始 1,024 个 TFRecord 未在 Spot 留副本。
- 边界处理如实记录：shard 00183 含 2 个 `valid_pixels=0` 的 patch（其中一个全部 `s2_mask=0` 无观测，另一个 raw label 全为 0）；流式脚本按“零观测 patch 输入全 0、`V` 为空、对混淆矩阵零贡献”处理，不中断、不丢弃元数据行；全量总有效像元仍与归档精确相等（281,982,992）。

## 3. 全量元数据核验

- `test_20148_metadata.csv`（2,430,454 B，SHA-256 `a6ca96168078302ce8c1ff4ac65f9942fbe4f09e47b61cfcb143df7cf87d930c`）：
  - 行数 **20,148**（期望 20,148），唯一 `patch_id` **20,148**，重复 **0**；
  - 分片覆盖 512（VA）+ 512（Seoul）= 1,024；
  - 有效像元合计 **281,982,992**（与期望精确相等）；
  - 每 patch `class0_counts..class8_counts` 为原始 label 0..8 全 16,384 像元直方图（每行之和 = 16,384）；`valid_pixels` 为 `V=(label!=0)&O.any(axis=(0,3))` 的有效像元数；`season_valid_*` 为该季节 `O` 真值数。
  - 预检错误 0，元数据校验项全部 PASS。

## 4. 与 Phase 1 Table 2 S0 归档逐格对账

参考文件（`docs/final/phase1_offline_recalc/tables/`）：`p03_test20148_confusion_long.csv`（S0 过滤后 9 组 × 64 行，每组总计 281,982,992）、`p03_test20148_class_scores.csv`、`p01_test20148_160k_by_seed.csv`。9 枚权重 9×9 混淆矩阵均由 1,024 片逐片混淆矩阵整数求和得到。

| 模型 | seed | 权重 SHA 前12 | 本地 Macro-F1 (%) | 归档 Macro-F1 (%) | ΔMacro(pp) | 本地 mIoU (%) | 归档 mIoU (%) | ΔmIoU(pp) | 混淆最大格差 | 混淆绝对差合计 | 差分格数 |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A13 | 20261113 | 85b61bb95665 | 71.079025 | 71.078594 | +0.000431 | 65.099894 | 65.099658 | +0.000235 | 1383 | 10966 | 55 |
| A14 | 20261114 | ab4985d937aa | 70.849336 | 70.849346 | -0.000010 | 65.285793 | 65.285792 | +0.000001 | 1213 | 8718 | 56 |
| A15 | 20261115 | aa2c6d74cbfc | 71.007639 | 71.007643 | -0.000004 | 65.099976 | 65.100135 | -0.000159 | 624 | 4776 | 54 |
| DualSup13 | 20261113 | 5c8159d9254f | 70.442246 | 70.441564 | +0.000682 | 64.849866 | 64.849875 | -0.000009 | 1599 | 12906 | 56 |
| DualSup14 | 20261114 | 5ce24cfed2bb | 70.788526 | 70.788876 | -0.000350 | 64.939863 | 64.939968 | -0.000106 | 1372 | 8598 | 54 |
| DualSup15 | 20261115 | 6718816da097 | 70.982043 | 70.981618 | +0.000425 | 65.207095 | 65.207047 | +0.000048 | 1837 | 12666 | 53 |
| CACstar13 | 20261113 | 178b0f9de270 | 71.340980 | 71.340839 | +0.000141 | 65.135043 | 65.134817 | +0.000227 | 1745 | 9866 | 56 |
| CACstar14 | 20261114 | a9d51b253860 | 70.563575 | 70.563569 | +0.000006 | 64.754942 | 64.754814 | +0.000128 | 372 | 2850 | 54 |
| CACstar15 | 20261115 | cfd4e280d9a0 | 70.799682 | 70.799558 | +0.000124 | 64.669020 | 64.668911 | +0.000110 | 790 | 4156 | 55 |

**整体最大误差（如实报告，不掩盖）**

- `all_confusion_equal = false`（9 个模型 9×9 混淆矩阵均非逐格完全相同），`all_valid_pixels_match = true`。
- 9×9 混淆矩阵：最大单格绝对差 **1,837 像元**（DualSup15）；最大绝对差合计 **12,906 像元**（DualSup13，占 281,982,992 有效像元的 **0.004576%**）；差分格数 53–56 / 81。
- 3 类森林 P/R/F1 最大绝对差 **0.005474 pp**（DualSup13 planted Recall；本地/归档逐类 P/R/F1 全部在 `s0_full_20148_reconciliation.csv` 与 `.json`）。
- 森林 Macro-F1（natural/planted/tree_crops 平均）最大绝对差 **0.000682 pp**（DualSup13）；与 `p01_test20148_160k_by_seed.csv` 的 `S0_pct` 最大差同为 0.000682 pp。
- mIoU（8 类中 support>0 的 7 类平均）最大绝对差 **0.000235 pp**（A13）。
- 残余仅出现在极少数边界像元的预测翻转；9 枚权重 SHA-256 与归档完全一致、预处理/norm/解码已按冻结规则严格复现，且所有模型偏差量级远小于 TF32 对照（TF32 首片单模型混淆差就达 51 像元/505k），判断为上游归档评测环境/GPU 数值路径的微小浮点差异；本回执按要求如实记录，未用任何方式遮掩或强行对齐。

## 5. 增量回传与产物

- 每完成 32 分片打包增量包（每机 16 包，每包约 0.12 MB）；本地低频拉取器逐个校验 `.sha256` 后解包，全部 1,024 片 `meta/` 与 `s0_conf/` 均已落盘本地并校验；远端已清理已回传压缩包（仅留清单 JSON）。
- 产物：
  - `test_20148_metadata.csv`
  - `s0_full_20148_reconciliation.csv`（7,978 B，SHA-256 `cb30a84689ebcfe3006af9bd7547101ff5f1543c73375cd71cb541f85e6bf381`）
  - `s0_full_20148_reconciliation.json`（199,106 B，SHA-256 `15a9bf7f1af112558f3eaecf65df736ac31ed27058fdf0b7fb779bd0b88ef440`）
  - `tf32_vs_fp32_shard00109.json`
  - 本地逐片：`received/va/meta|s0_conf/shard_00000..00511`、`received/seoul/meta|s0_conf/shard_00512..01023`

## 6. B0-2 状态快照（回执生成时）

- 两台机器已在 B0-1 完成后无缝转入 Earth Search STAC 2019–2021 候选元数据预爬（仅元数据，无 COG 读取）。
- 捕获时间 2026-12-29T18:40:08Z：Virginia `stac/` 已落盘 376 文件（188 分片，约 106 MB），Seoul 16 文件（8 分片，约 5.1 MB）；双机 tmux `b0stac_va` / `b0stac_seoul` 运行中，6 并发，每 32 分片增量回传本地 `stac/`。
- 运行记录：Earth Search 对高纬密集查询在 `limit>=400` 时返回 HTTP 502；已改为稳定 `limit=300` 并按 `next` 链接分页（已验证 1,100+ 场景 patch），5xx/429 指数退避重试与请求统计保留。B0-2 可按分片无损暂停/续跑，完整 `B0_PREP_RECEIPT.md` + `SHA256SUMS` 将在全量 1,024 分片完成后交付。
