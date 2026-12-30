# Stage B 先遣总回执（B0-1 + B0-2 全部完成）

- 生成时间（UTC）：2026-12-29T20:01Z
- 总结论：**B0-1（全量 1,024 分片 / 20,148 patch 流式解码 + 9 权重严格 FP32 S0 对账）与 B0-2（全量 20,148 patch Earth Search STAC 2019–2021 候选元数据预爬）均已完成并落盘本地**；B0-2 在首尔 Spot 被 AWS 回收后由弗吉尼亚 Spot 无损补齐；未读取任何 COG 像素、未跑 OCM、未跑真实云替换分割推理。
- 隔离目录：本地 `D:\zzzzz\Chong\第二周\docs\final\p012_stageB_prep\`；远端 `/opt/dlami/nvme/p012_stageB_prep/`（首尔实例已由 AWS 回收，弗吉尼亚仍运行）。
- 冻结边界：未改动 `p012_pilot_00109/runs/a1_*`、`a15_*`、`a16_*`、`src/a16_*` 或任何冻结父包；未向远端写 AWS 密钥；未泄露私钥；未由我方终止任何 Spot。首尔 Spot 为 AWS `SpotInstanceTermination` 回收；弗吉尼亚 `spotwatch_va` 仍在运行，未终止。
- 说明：本地目录中的 `independent_grid_val_manifest.csv`（2026-12-30 03:06 +0800 写入）为下游/主控在本目录生成的外部文件，本任务未创建也未修改，未纳入 `SHA256SUMS`；其余本任务产物均已纳入。

## 1. B0-1 摘要（详见 `B0_S0_RECONCILIATION_RECEIPT.md`）

- 两机均启动前逐枚校验 9 枚权重 SHA-256（与 `weights_verified.json` 及 Phase 1 `p01` checkpoint_sha256 一致），严格 FP32（`cudnn.allow_tf32=False`、`matmul.allow_tf32=False`），batch=16。
- 首片 `00109` TF32 对照输出 `tf32_vs_fp32_shard00109.json`：严格 FP32 选定；首片 logits 最大差 0.088913、argmax 像素差 140、混淆最大格差 51（TF32 差幅远大于全量对账残余）。
- 执行：Virginia L4 `00000–00511` 512/512，408.0 s；Seoul A10G `00512–01023` 512/512，2109.1 s；逐片写盘校验后立即删除原始 TFRecord，两机 `tmp/` 最终为空（首尔终止前核验为空）。
- 本地合并：`test_20148_metadata.csv` 共 **20,148 行**、唯一 `patch_id` **20,148**、重复 0、有效像元合计 **281,982,992**（与期望精确一致），分片覆盖 1,024/1,024；预处理/解码错误 0。
- 与 Phase 1 Table 2 S0 对账（9 模型 9×9 混淆矩阵由 1,024 片整数求和）：
  - 9 枚权重 SHA-256 全与归档吻合；`all_valid_pixels_match=true`，`all_confusion_equal=false`（如实报告）。
  - 混淆矩阵最大单格差 **1,837 像元**（DualSup15），最大绝对差合计 **12,906 像元**（DualSup13，占有效像元 **0.004576%**）。
  - 3 类森林 P/R/F1 最大差 **0.005474 pp**；森林 Macro-F1 最大差 **0.000682 pp**；mIoU 最大差 **0.000235 pp**。
  - 残余为极少数边界像元翻转，量级远小于 TF32 对照；未做遮掩或强行对齐，逐模型逐类明细在 `s0_full_20148_reconciliation.csv/.json` 与 B0-1 回执。
- B0-1 核心产物 SHA-256：
  - `test_20148_metadata.csv`：`a6ca96168078302ce8c1ff4ac65f9942fbe4f09e47b61cfcb143df7cf87d930c`
  - `s0_full_20148_reconciliation.csv`：`cb30a84689ebcfe3006af9bd7547101ff5f1543c73375cd71cb541f85e6bf381`
  - `s0_full_20148_reconciliation.json`：`15a9bf7f1af112558f3eaecf65df736ac31ed27058fdf0b7fb779bd0b88ef440`
  - `tf32_vs_fp32_shard00109.json`：`f2ed9a0aa930f37069af05305526b358d438739f8b3638687b331c3d9b416a21`
  - `B0_S0_RECONCILIATION_RECEIPT.md` 与逐片 `received/{va,seoul}/meta|s0_conf/` 全部落盘本地（1,024 meta + 1,024 conf）。

## 2. B0-2 Earth Search STAC 2019–2021 候选元数据预爬

### 2.1 查询与落盘设置

- 端点 `https://earth-search.aws.element84.com/v1/search`；collection `sentinel-2-c1-l2a`；datetime `2019-01-01T00:00:00Z/2021-12-31T23:59:59Z`；对本地 `meta/shard_*.csv` 中每个 patch 以中心 `(lat, lon)` 外扩 ±800 m（`dlat=800/111320`，`dlon=dlat/max(cos(lat),0.05)`）发 `bbox` 查询；逐 patch 一查，不跳过、不合并 patch。
- 并发与重试：每机 6 个工作线程、每线程 `requests.Session` + `HTTPAdapter` 连接池复用；429/5xx/网络异常指数退避最多 6 次；按 `next` 链接分页。
- 接口发现并处理如实记录：Earth Search 对高纬/密集查询在 `limit>=400` 时返回 HTTP 502（`Internal server error`）；生产改为稳定 `limit=300`（已验证 1,100+ 场景高纬 patch），典型 patch 200–204 场景单页返回，密集 patch 按 `next` 分页。生产运行的分片统计中 `retries=0, failures=0`。
- 每片输出 `stac/shard_{shard:05d}.jsonl.gz`（gzip level 9，紧凑 JSONL）+ `stac/shard_{shard:05d}.meta.json`（n_patches、n_items、per-patch min/max、请求统计、jsonl SHA-256、字节数）；仅保留核心字段：
  `patch_id, shard, item_id, datetime, platform, relative_orbit, processing_baseline, mgrs_tile, cloud_cover, bbox, scl_href, band_hrefs(B02,B03,B04,B05,B06,B07,B08,B8A,B11,B12), raster_scale_offset_nodata`（uniform 摘要；SCL 与 10 带不一致时给 `per_band` 明细）。
- 每 32 分片打包增量 tar.gz（约 10–12 MB/包）+ `.sha256`，本地低频拉取器验证 SHA-256 后解包到本地 `stac/`；远端已回传压缩包在本地验证后清理，仅留清单 JSON。

### 2.2 执行与故障恢复（Spot 防丢）

| 阶段 | 机器 | 分片范围 | 结果 | 耗时 / 时间 | 累计 patches | 累计 HTTP 请求=页 | 累计候选 items | 统计 retries/failures |
|---|---|---|---:|---|---:|---:|---:|---:|
| B0-2 第一批 | Virginia | `00000–00511` | 512/512 | 3568.6 s；18:19:26Z→19:18:55Z | 10,118 | 18,215 | 3,910,389 | 0 / 0 |
| B0-2 首尔（中断） | Seoul | `00512–00721` 已回传 | 210 片已落盘本地 | 18:38:36Z 启动；约 19:18Z 被 AWS 回收 | 4,154（本地已存） | 7,361（本地对应） | 1,623,563（本地已存） | 已落盘分片 0 / 0 |
| B0-2 补爬 | Virginia | `00722–01023` | 302/302 | 2137.5 s；19:21:54Z→19:57:32Z | 5,876 | 10,342 | 2,276,966 | 0 / 0 |
| **合计（本地校验）** | — | **`00000–01023`** | **1,024/1,024** | — | **20,148** | **35,918** | **7,810,918** | **0 / 0** |

- Spot 事件：首尔实例 `i-0c722db36e688774f`（`3.35.135.220`）在 2026-12-29T19:18Z 左右被 AWS 以 `Server.SpotInstanceTermination` 回收（Spot request `sir-8z8r3npg`），非我方终止。防丢机制有效：B0-1 全部 1,024 片 `meta/`+`s0_conf/` 与 B0-2 已完成的 722/1,024 片（Virginia 512 + 首尔回传 512–721 共 210）均已在本地并校验 SHA-256；未丢失任何已回传成果。
- 补爬：利用本地已保存的 512–1023 `meta/`，将缺失的 `00722–01023` meta 上传到仍存活的 Virginia Spot，在 `/opt/dlami/nvme/p012_stageB_prep/` 全新日志 `logs/b0_stac_va2.log` 启动补爬，完成 302/302，`all_outputs_bundled=true`；全程无 COG 读取、无 AWS 密钥写入。
- 磁盘与隔离：Virginia 结束时 `/opt/dlami/nvme` 使用 **7 GiB**（其中 `stac/` 444 MB；含既有冻结文件），全程 <10 GiB；首尔终止前核验 ~9 GiB（含 `stac/`，<10 GiB）。现 Virginia 仅保留 `spotwatch_va`，无我方残留计算进程。

### 2.3 B0-2 全量本地校验（`validate_b0_summary.json`）

- 本地 `stac/`：**1,024 个 `jsonl.gz` + 1,024 个 `.meta.json` + `stac_manifest.csv`**；缺失分片 **0**；`field_or_sha_errors = 0`（逐片压缩文件 SHA-256 与每片 meta 记录一致，逐行计数均等于 n_items，抽检首末条必需字段/10 带 href/SCL href 全部存在）。
- 候选规模：**总候选 items = 7,810,918**；`avg_items_per_patch = 387.677`；`min = 40`（单 patch 最少候选）、`max = 3,267`（单 patch 最多候选，高纬多轨重叠）；总压缩体积 **581,322,441 B = 554.392 MiB**；每 32 片 bundle 约 10–12 MB（与任务预期轻量级一致）。
- 请求统计（分片 meta 汇总）：**35,918 次 HTTP 请求 = 35,918 页**；重试 0、失败 0（生产 limit=300 运行；开发探测阶段对 limit>=400 的 502 现象见 2.1，不属于生产分片请求统计）。
- 首末条抽检字段完整示例见 `validate_b0_summary.json` 的 `sample_first_item`/`sample_last_item`；`stac_manifest.csv`（106,046 B，SHA-256 `6e6ab1074dec77fbb171473ed484e381d477b7f319dbfd1027e695c57546b763`）逐片记录 n_patches/n_items/items范围/压缩字节/SHA-256/requests/pages/retries/failures。
- `validate_b0_summary.json` SHA-256：`d4cf085ccd22c86b78906e874fd3fe2b01f24091d19508f88305e14816ea6329`。

## 3. 本地交付清单

- 回执：`B0_S0_RECONCILIATION_RECEIPT.md`、`B0_PREP_RECEIPT.md`、`SHA256SUMS`
- B0-1：`test_20148_metadata.csv`、`s0_full_20148_reconciliation.csv`、`s0_full_20148_reconciliation.json`、`tf32_vs_fp32_shard00109.json`、`received/va/{meta,s0_conf}/shard_00000..00511`、`received/seoul/{meta,s0_conf}/shard_00512..01023`
- B0-2：`stac/shard_00000..01023.jsonl.gz`、`stac/shard_00000..01023.meta.json`、`stac/stac_manifest.csv`、`validate_b0_summary.json`
- 脚本（只读复用与自写）：`tools/b0_stream.py`、`tools/b0_stac.py`、`tools/run_stac_after_b0.sh`、`tools/reconcile_s0.py`、`tools/pull_incremental.py`、`tools/validate_b0.py`、`src/`（冻结模块副本 + `norm_stats.json`）、`weights_verified.json`
- 校验：`SHA256SUMS` 覆盖上述本任务数据/脚本/回执（排除 `logs/`、`received/*/_bundles/` 原始传输包、`__pycache__`、`received/pull_state.json` 及外部文件 `independent_grid_val_manifest.csv`）；可用 `sha256sum -c SHA256SUMS` 复核。
