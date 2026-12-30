# P0-12 Stage A-1 执行回执（pilot 00109）

- run_id: `a1_00109_20261229T1125Z_e8392f4c435d`
- config SHA256: `83d4ec714ca5ab854c37439cd3a8e2c58e04f72b52d785deb0cbf80ba65bd806`
- 完成时间 UTC: `2026-12-29T13:49:17Z`
- **A1 状态**: `A1_PROVISIONAL / NO_GO`
- **A2 状态**: `A2_WAIT_WEIGHTS`
- gate overall: `NO_GO`

## 1. 数据解码与硬对账

- 37/37 TFRecord 记录解码完成，CRC32C/长度/offset/id/坐标/geo key/八类有效像元计数全部通过。
- 总有效像元 V = 505,433（预期 505,433）；八类 counts = class1:134500, class2:56858, class3:25530, class4:191230, class5:32152, class6:33705, class7:0, class8:31458。
- 文件名与 SHA256：`forty_v1-test.tfrecord-00109-of-01024`，201,887,093 bytes，GCS header CRC32C 对账通过（详见 inputs/*.meta.json 与 work/decode37.csv）。
- S0 npz 数组：37 份，保存 raw_dn/rho(float32)/O(bool)/label/V/lat/lon/season_order；无 pickle。
- 量纲抽核：首片 raw DN min=137.0, max=5308.0；策略 dn_single_divide_10000_clip01；各季各带分位数见 work/s0_season_quantiles.json。

## 2. 格网独立门禁

- 状态：**PROVISIONAL_SEARCH_ONLY**
- 原因：No traceable per-patch affine/EPSG/projection/pixel-center rule was found in GCS metadata, Example keys or official README; official 100 km split design does not provide per-patch block IDs.
- 官方 README 观测到 1280×1280 m、10 m 与 100 km 分块设计；但未找到官方逐片 CRS/EPSG、affine、pixel center、方向或 official_block_id 字段。
- 因此 `official_block_id` 留空，`degree_id` 保留原 block_id；所有检索/裁剪使用明确标注的 PROVISIONAL_SEARCH_ONLY 1.28 km 本地 UTM 中心假设窗，**不作为正式配准或正式配对分数依据**。

## 3. 148 槽检索、SCL 分档与选片

- 37 patches × 4 seasons = 148 行；selected=148，no_eligible=0，pending/error=0。
- 分布：selected_by_year={'2020': 148}；selected_by_bin={'50_100': 118, '5_20': 12, '20_50': 18}；selected_by_season={'DJF': 37, 'MAM': 37, 'JJA': 37, 'SON': 37}；cross_year=0。
- 唯一 patch 数=37；唯一日期数=148；candidate.log 总候选=6671。
- 选片遵循 2020→2019→2021 逐槽回退、SCL D_s≥95%、q 分档 5–20/20–50/50–100（<5 仅低云诊断）、十带交集≥95%，同档按锚点距离/有效率/UTC/ID 排序；不依据 OCM/模型分数。
- 注：2020 优先；仅当 2020 无合格候选时才查 2019/2021，未对已锁定槽使用跨年候选。

## 4. 十带、配准、OCM 与 mask agreement

- 十带顺序 B2,B3,B4,B5,B6,B7,B8,B8A,B11,B12；scale/offset/nodata 从各 Item asset raster:bands 元数据读取（未按年份统一减偏移）；输出 rho [128,128,10] float32，O_target bool，缺测填零。
- OCM: omnicloudmask=1.8.1, model_version_expected=4.0, batch_size=16, 首帧 batch1 vs batch16 equal=True。
- OCM 模型文件及 SHA256 见 work/ocm_manifest.json；若仅文件名匹配，已在 ocm_manifest 中记录实际哈希，不宣称历史字节一致。
- mask_agreement: 见 work/mask_agreement.csv（双有效域重算 SCL/OCM 1/2/1/2/3、差、IoU、2×2、换档）。

## 5. 跨年/同类非云 sanity

- {"n_selected": 148, "n_cross_year": 0, "n_cross_year_zero": true, "sanity_rows": 148, "low_support_rows": 114, "zero_clear_rows": 103, "group_rows": 12, "utc": "2026-12-29T13:27:23Z", "mask_definition": "SCL 4/5/6 & OCM==0 & OCM_valid & O_target & S0 seasonal all-10-band valid; metadata/snow/phenology/illumination confounded; PROVISIONAL grid engineering diagnostic only."}
- 定义：SCL∈{4,5,6} 且 OCM=0 且 OCM_valid、O_target、S0 同季十带均有效；仅用 Z 前物理反射率（目标减 S0）。<256 像元标 low_support，不删样；跨年 N=0 时如实记录，不伪造异常阈值。
- 混杂：雪、太阳角/物候、合成 vs 单景、地物变化、局部位移均可能影响；临时 PROVISIONAL 网格仅工程诊断，不作正式配准统计。

## 6. 成本与资源

- HTTP 请求总数=27781；按服务汇总={"cog_proxy": {"n_requests": 27325, "response_bytes": 1679960094, "sum_elapsed_s": 5724.766, "status": {"200": 8653, "206": 18672}, "retry_sum": 0}, "gcs": {"n_requests": 3, "response_bytes": 201937480, "sum_elapsed_s": 8.321, "status": {"200": 3}, "retry_sum": 0}, "github": {"n_requests": 1, "response_bytes": 8585, "sum_elapsed_s": 0.0, "status": {"200": 1}, "retry_sum": 0}, "stac": {"n_requests": 452, "response_bytes": 152446999, "sum_elapsed_s": 162.716, "status": {"200": 452}, "retry_sum": 0}}
- 实测 pilot 流量合计 2034353158 bytes（COG 1679960094、STAC 152446999、GCS 约 201937480、GitHub 8585）；COG 响应体由本地 loopback Range proxy 计数；STAC/GCS 用 requests 实际内容计数；单位价格未提供 → NA；资源量已实测，未把未知价格写零。
- 全量上界估算（仅资源量，不作价格）：全量槽位 Q20 = 20,148 patches × 4 seasons = 80,592；pilot 148/148 槽在 2020 命中，2020 未命中率观测 0/148；不把 0 比例外推到全量，按最多三轮最坏上界 3×Q20 = 241,776 槽-年检索。
- 高流量线性上界（按 pilot 单位槽/ patch 外推，单分片 pilot 不代表全球）：COG 1679960094×544.54 ≈ 914.8 GB；STAC 152446999×544.54 ≈ 83.0 GB；全量 test TFRecord 约 109.94 GB（dataset_info numBytes）；合计约 1.11 TB。若为省流量应先并行/分片与缓存优化，不能把 pilot 直接当正式成绩或全量承诺。
- 存储与吞吐：pilot 全量目标数组理论 float32 上限约 92.5 MiB（148×128×128×10×4），SCL+OCM uint8 约 4.625 MiB；线性放大到 80,592 槽约 50.3 GiB + 2.6 GiB；NVMe 初测可用 217G，当前仍有约 200G+ 余量（详见运行期 df）。pilot OCM 148 帧 batch16 纯推理约 5 s（首帧/模型加载另计），sanity 约 3 s；搜索/裁剪为 wall-clock 主耗时（多次断点恢复执行，单分片 pilot 仅验证链路）。
- 未做正式全量性能/价格承诺；A-1 单分片 pilot 只验证链路与资源量，不作模型排名；保留 Spot 实例不自行终止。

## 7. 权重与 A-2 接续

- 9 枚 main required + 3 枚 optional FT 期望值已冻结于 inputs/expected_weights.csv；A-1 未挂载权重：main matched=0/9，FT matched=0/3。
- 状态：**A2_WAIT_WEIGHTS**（权重到位后再执行 A-2 只读冻结前向；不等待权重的 A-1 至此结束，不自行终止 Spot 实例）。

## 8. 结论与缺口

- 交付状态：**A1_PROVISIONAL / NO_GO**。
- 已通过：SSH/Spot 监控与首包 ACK 闭环、模拟 STOP 隔离自测与空目录恢复续跑、37/37 TFRecord 解码硬对账、148 槽检索/分档/裁剪、OCM 1.8.1、mask agreement、sanity、成本记录与增量回传。
- 缺口：PROVISIONAL_SEARCH_ONLY 格网（缺官方逐片 affine/CRS/pixel-center/100km block ID）；A2 权重未挂载；A-1 不产出正式 test/paired 成绩。

文件：a1_manifest.json、SHA256SUMS、gate.json、selection.csv、candidate.jsonl.gz、decode37.csv、support.csv、geo_evidence.json、targets/、s0/ 等。
