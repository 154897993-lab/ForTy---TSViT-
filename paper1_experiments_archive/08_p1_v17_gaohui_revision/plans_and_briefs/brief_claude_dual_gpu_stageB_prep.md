# 双机并行 Stage B 先遣任务（100% 格网/OCM 无关，给 Claude）

Stage A-1.6 已在首尔顺利封包通过（`241/241` 包校验 PASS）；GPT（`w3:p6`）因 5 小时额度耗尽暂停至约 `02:56 AM`（已定 `03:01` 唤醒）。为充分利用这 1 小时、避免**首尔 A10G** 与**弗吉尼亚 L4** 双机空转烧钱，请你立刻在两台机器上并行执行两项 **100% 不依赖最终格网与 OCM 裁决、且 Stage B 正式放行前必做** 的硬前置任务！

> **严格红线**：
> 1. **绝对隔离目录**：所有新脚本与产物放在全新目录——本地 `D:\zzzzz\Chong\第二周\docs\final\p012_stageB_prep\`，远端 `/opt/dlami/nvme/p012_stageB_prep/`。**严禁改动** `p012_pilot_00109/runs/a1_*`、`a15_*`、`a16_*`、`src/a16_*` 或任何冻结父包。
> 2. **严格盲测门控**：本任务**严禁读取任何 Sentinel-2 COG 像素、严禁跑 OCM、严禁跑任何真实云替换分割推理**！只做 GCS `test_20148` S0 全量对账与 STAC 2019–2021 候选元数据预爬。
> 3. **Spot 防丢与安全**：两台均为 Spot（首尔 `3.35.135.220` `ken-spot-key.pem`、弗吉尼亚 `54.236.11.198` `forest-key.pem`）；保留各自 `spotwatch` 运行，按分片断点续传，每完成 32 个分片即增量打包同步回本地 Windows（校验 SHA-256），不把唯一副本留在 Spot NVMe；严禁向远端写 AWS 密钥、严禁泄露私钥、不终止任一 Spot。
> 4. **NVMe 空间红线**：`forty_v1` 官方 test 共 1,024 个 TFRecord 分片（总约 102.39 GiB）。必须**流式逐片处理**：拉下 1 个分片（或限量预取 2–4 片）→ 解码 + 9 权重 S0 推理 → 落盘轻量元数据与混淆矩阵 → **立刻删除原始 TFRecord 文件**，确保单机 NVMe 占用始终 `< 10 GiB`！

---

## 任务拆分（双机均分 1,024 个 GCS `test` 分片）

- **弗吉尼亚 `g6.xlarge` Spot（`ubuntu@54.236.11.198`，L4 24 GB）**：负责分片 **`00000`–`00511`**（512 片）
  - 复用已验证 venv：`/opt/dlami/nvme/p012_venv/bin/python`
  - 复用已验证 9 枚权重：`/opt/dlami/nvme/p012_00109/weights/`
- **首尔 `g5.xlarge` Spot（`ubuntu@3.35.135.220`，A10G 24 GB）**：负责分片 **`00512`–`01023`**（512 片）
  - 复用已验证 venv：`/opt/dlami/nvme/p012_00109/venv/bin/python`
  - 复用已验证 9 枚权重：`/opt/dlami/nvme/p012_00109/weights/`
- 复用冻结模型/数据代码：从本地 `p012_pilot_00109/src/` 同步只读模块（`forest_unet.py`、`forty_adapter.py`、`v72_data.py`、`record_io.py`、`metrics_reference.py`、`inputs/norm_stats.json`）到两机 `/opt/dlami/nvme/p012_stageB_prep/src/`。

---

## 阶段 B0-1：全量 `test_20148`（1,024 分片 / 20,148 patch）流式解码 + 9 枚权重全量 S0 Table 2 对账

1. **TF32 vs 严格 FP32 首片对照（GPT 刚提示的要点）**：
   - 启动全量前，在首尔或弗吉尼亚对 `00109` 单片用 10 秒快速对比 `cudnn.allow_tf32=False, matmul.allow_tf32=False`（严格 FP32）与 `cudnn.allow_tf32=True`（原归档默认）在 9 枚权重上的 `logits` 最大差、`argmax` 像素差与混淆矩阵差，记入 `tf32_vs_fp32_shard00109.json`。
   - 全量跑账选用与 Phase 1 归档 `test_20148` Table 2 S0 一致且可完全复现的精度设置（建议严格 FP32 `allow_tf32=False`，并在汇总对账中明确记录逐格误差；若与归档存在微小数值差则如实记录，不掩盖）。
2. **逐片流式解码与推理**：
   - 从公共 GCS `https://storage.googleapis.com/forest_typology/forty_v1/1.0.0/forty_v1-test.tfrecord-{shard:05d}-of-01024` 下载分片（带指数退避重试与 Content-Length 校验）。
   - 解析出每片所有 patch 的元数据并写入逐片表 `meta/shard_{shard:05d}.csv`：
     `patch_id, shard, record_idx, lat, lon, utm_epsg, valid_pixels, class0..class8_counts, season_valid_djf, season_valid_mam, season_valid_jja, season_valid_son`
   - 在 GPU 上对当前分片全部 patch 跑完全部 9 枚已验证冻结权重（`A13–15`、`DualSup13–15`、`CACstar13–15`，batch_size=16/32，显式验证 9 枚权重启动前 SHA-256），计算并保存每片每个模型的 9×9 混淆矩阵（`s0_conf/shard_{shard:05d}.json`）。
   - **处理完该分片并校验落盘后，立即删除本地该原始 TFRecord 文件**。
3. **断点续传与增量回传**：
   - 每完成 32 个分片（或每约 5 分钟）打一个轻量增量包（仅含 `meta/` 与 `s0_conf/` JSON/CSV，几 MB 级）同步拉回本地 `D:\zzzzz\Chong\第二周\docs\final\p012_stageB_prep\` 并校 SHA-256（低频拉取，避免 SSH 限流）。
4. **全量汇总与 Table 2 严格对账**：
   - 两机合计跑满 `1,024/1,024` 分片后，在本地合并生成：
     - `test_20148_metadata.csv`（核验总行数 == **20,148**，总有效像元 == **281,982,992**，零重复 `patch_id`）；
     - `s0_full_20148_reconciliation.csv` 与 `s0_full_20148_reconciliation.json`：将 9 枚权重的 9×9 混淆矩阵、3 类森林 P/R/F1、Macro-F1、mIoU 与 `D:\zzzzz\Chong\第二周\docs\final\phase1_offline_recalc\tables\` 归档的官方 `test_20148` Table 2 S0 逐格比对，报告最大误差！

---

## 阶段 B0-2：全量 20,148 点 Earth Search STAC（2019–2021）候选元数据并发预爬（双机各爬 512 分片）

B0-1 在每台机器上跑完后（约 15–25 分钟），两台机器立即各自基于刚导出的 512 分片 `meta/` 坐标表（每机约 10,074 个 patch），并行启动 **Earth Search STAC 2019–2021 候选元数据预爬**：
1. 查询集合：`sentinel-2-c1-l2a`（端点 `https://earth-search.aws.element84.com/v1/search`），时间范围 `2019-01-01T00:00:00Z/2021-12-31T23:59:59Z`，查询框为 patch 中心 `(lat, lon)` 外扩安全缓冲（例如 `±800 m`，确保覆盖任何 H0/H1/H4/per-patch 格网与 256×256 OCM 上下文窗口！）。
2. 礼貌并发与限流保护：每机控制在 `4–6` 并发连接 + 连接池复用 + 遇 429/5xx 指数退避重试 + 记录完整请求统计（成功数、重试数、失败数、耗时）。
3. 紧凑落盘（按分片保存 `stac/shard_{shard:05d}.jsonl.gz`，仅保留核心字段以控体积）：
   - `patch_id`, `shard`, `item_id`, `datetime`, `platform`, `relative_orbit`, `processing_baseline`, `mgrs_tile`, `cloud_cover`, `bbox`, `scl_href`, `band_hrefs`（10 带 `B02..B12`）, `raster_scale_offset_nodata`（精简摘要）。
4. 断点续传 + 每 32 分片增量同步回本地 `D:\zzzzz\Chong\第二周\docs\final\p012_stageB_prep\stac\` 并校 SHA-256（每 32 片压缩后仅 ~15–25 MB）。
5. 注意：如果在 B0-2 跑的过程中已到 `03:01` 或收到后续指令，B0-2 按分片随时可无损暂停/续跑，不影响已经落盘回传的分片。

---

## 回执与完成回调

1. **先在 B0-1（全量 20,148 S0 对账）全部完成并合并核对完毕时**，写出阶段回执 `D:\zzzzz\Chong\第二周\docs\final\p012_stageB_prep\B0_S0_RECONCILIATION_RECEIPT.md`（若 B0-2 已同步在后台跑起，可先回报 B0-1 完成与 B0-2 进度，不要死等整个 B0-2 才首次报信！）。
2. 全部完成后更新总回执 `D:\zzzzz\Chong\第二周\docs\final\p012_stageB_prep\B0_PREP_RECEIPT.md` 并附 `SHA256SUMS`。
3. 通过以下指令通知主控：
   `herdr agent prompt w3:p1 "Stage B 先遣并行任务阶段回执：... 详情见 D:\zzzzz\Chong\第二周\docs\final\p012_stageB_prep\..."`
