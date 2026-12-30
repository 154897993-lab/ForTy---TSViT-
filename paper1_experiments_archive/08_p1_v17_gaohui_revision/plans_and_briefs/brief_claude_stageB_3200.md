# Stage B-3200 正式执行指令书（3,200 全球分层概率样本 × 12,800 槽 × 双臂 S/C，给 Claude）

Stage A-2（`00109`）已全部硬门禁 PASS，实测结果极其理想：
- 真实云下（`fixed_S_cloud`）：`Clear-Only 46.45%` → `DualSup 63.23%` → `CAC 65.18%`（`Oracle-Median 72.42%`）；
- 双臂 `S/C` 几何敏感性点差极小（`|G_m| ≤ 0.088 pp`，`|D_m| ≤ 0.135 pp`，`fixed_S_cloud` 全部 9 项同时 95% 区间已落容差）；
- 锚点早停 148/148 槽与全量扫描 **100% 等价**（节省 `15.48×` SCL 扫描），弗吉尼亚 `c*=16` 零 429/零重试/零失败，推算 **`3,200` 早停双臂 I/O 仅 5.30 小时（总计约 6.5–8 小时）**。

按用户要求立即在**弗吉尼亚 Spot（`54.236.11.198`）**启动正式 **Stage B-3200**（不让服务器空转；**暂不打扰 GPT**，等 Stage B-3200 全部跑完回传后再交给 GPT 做最终独立审核）。且本 3,200 样本严格嵌套于全量 20,148 总体，后续若需扩至全量可 100% 复用，零浪费。

---

## 一、隔离目录与冻结红线

- **全新隔离目录**：
  - 本地：`D:\zzzzz\Chong\第二周\docs\final\p012_stageB_3200\`
  - 弗吉尼亚远端：`/opt/dlami/nvme/p012_stageB_3200/`
- **只读复用**：`/opt/dlami/nvme/p012_venv/bin/python`、`/opt/dlami/nvme/p012_00109/weights/`（9 枚已验权重）、`/opt/dlami/nvme/p012_00109/models/ocm`（OCM 1.8.1 双模型）、`/opt/dlami/nvme/p012_stageB_prep/stac/`（全部 1,024 分片 STAC 缓存）、`test_20148_metadata.csv`。
- **绝对红线**：严禁改动 `p012_pilot_00109/`、`p012_stageB_prep/iv100_*`、`p012_stageB_prep/a2_00109_va/` 及 B0 冻结产物；严禁向远端写 AWS 密钥或泄露私钥；不终止 Spot，保持 `spotwatch_va` 运行；**单机 NVMe 占用始终 `< 30 GiB`**（逐 patch 处理完即释放原始影像数组，只落盘轻量元数据、选片日志与整数混淆矩阵！）。

---

## 二、预注册 3,200 全球分层概率样本（严格按 GPT §6.1 配额表）

基于 `D:\zzzzz\Chong\第二周\docs\final\p012_stageB_prep\test_20148_metadata.csv`（20,148 行，SHA-256 `a6ca9616...`），使用固定确定性种子 **`ForTy-B3200-20261230-v1`**，在**完整 20,148 总体**内按 `(hemisphere, abs_lat_15deg)` 分层无放回等概率抽样（层内按 `SHA256(seed | stratum | patch_id)` 排序取前 `n_h` 个，**不得剔除也不得强制塞入 `00109`/`IV100`，17 个 `V=0` patch 保留在抽样框中**）：

| 绝对纬带 | 北半球总体 `N_h` / 抽样 `n_h` | 南半球总体 `N_h` / 抽样 `n_h` |
|---|---:|---:|
| `0–15°` | `4,466` / **`640`** | `2,124` / **`339`** |
| `15–30°` | `3,375` / **`500`** | `1,679` / **`281`** |
| `30–45°` | `2,727` / **`416`** | `622` / **`145`** |
| `45–60°` | `3,191` / **`476`** | `75` / **`75`**（全取） |
| `60–75°` | `1,866` / **`305`** | `0` / `0` |
| `75–90°` | `23` / **`23`**（全取） | `0` / `0` |
| **合计** | `15,648` / **`2,360`** | `4,500` / **`840`** |

- 总计 **`3,200` patch = `12,800` patch×season 槽**；每点携带精确纳入概率 `p_h = n_h / N_h` 与设计权重 `w_h = N_h / n_h`，并标记是否属于 `00109` / `IV100`（以便汇总时同时输出“完整 3,200 总体设计加权主表”与“剔除开发点敏感性对照”）。
- 生成并冻结 `D:\zzzzz\Chong\第二周\docs\final\p012_stageB_3200\b3200_manifest.csv`（含 `patch_id, shard, record_idx, lat, lon, utm_epsg, stratum, N_h, n_h, design_weight, block_1deg, batch_id, is_00109, is_iv100`），按 `batch_id = 0..49` 均分为 **50 个批次 × 64 patch/批**（优先按 shard 排序分批，利于高效按 shard 流式读取 GCS TFRecord！）。

---

## 三、核心算法与 3 项关键提速优化（100% 严格等价，零妥协）

1. **GCS S0 读取提速**：
   - 将 3,200 点按 `shard` 分组（每批 64 点通常涉及 ~55–64 个分片；若通过 GCS Range 读取单条 record 需 `byte_offset`，或直接按批流式下载当前批涉及的分片解码目标 `patch_id` 后立刻删原 TFRecord——请选用实测最快且验证 CRC 与 `test_20148_metadata.csv` 有效像元/8类支持 100% 一致的路径，确保临时磁盘 `< 5 GiB`）。
2. **惰性按需 `enrich()`（关键提速 40×+！）**：
   - 绝对不要对 3,200 点全量 124 万条 3 年 STAC 候选全调 `enrich()`！
   - 改为**惰性按距离层 `enrich()`**：先用 `B0-2` 本地已缓存的 `stac/shard_*.jsonl.gz` 按 `(year, season, abs(gap_to_anchor))` 排好距离层，**仅对当前正要访问的那个距离层**（以及每点低云控制日搜索前 6 个候选日）批量调用 Earth Search STAC `ids` 查询补齐 `s2:product_uri`（且内存+磁盘缓存已查 `item_id`，每批只多发几十次 POST，耗时几秒！），保证与 A-2 100% 严格等价的 `(platform, orbit, sensing_start, PB)` 过境归并！
3. **锚点早停 SCL + 双臂 `S/C`（严格遵循 A-2 已验证协议）**：
   - **C 臂控制日校准**（每点 1 次）：复用 `independent_grid_val.py` / `a2_core.py` 冻结逻辑，在 2020 低云候选日（`q<5%, D_s≥95%`）按固定顺序搜索最多 6 日，取**首个可靠峰**（`n5≥256, PSR≥8, PSR≥1.5×次优方向`）作为 `e1=(dx1, dy1)`，平移 `left'=left+10*dx1, top'=top-10*dy1`；无可靠峰标 `missing_calibration`（该点仅跑 S 臂，照实入覆盖表，不伪造 C 臂）。控制日严格从被测云日候选中排除。
   - **S 臂选片（早停等价协议）**：按 `2020 → 2019 → 2021` 顺序，每年内按 `abs(gap_to_anchor)` 距离层从小到大逐层完备检查（同距离层全部过境完整核完，按固定顺序选首个满足 `D_s ≥ 95%`、`q_scl ≥ 5%`、`10带交集 ≥ 95%` 的合格日即停止该季扫描）；C 臂严格复用 S 臂锁定的同一目标日与源瓦片，共享带 24 px 余量的原生源窗各做单次重投影。
   - **OCM `raw256` 共享中心**：严格沿用 A-2 裁决——`omnicloudmask 1.8.1`（双模型 SHA 校验）、未裁剪浮点 BOA `B4/B3/B8`、256×256 外扩（缺测 `-1`，关 TF32/AMP）、直接采用 **`single` 单帧推理**（A-2 批次守卫已裁决全路径 `single_fallback`，免去重复跑两遍单帧+批处理！），中心 `[64:192, 64:192]` 与分割模型严格共用。
   - **冻结 160K 严格 FP32 推理**：关闭 `cudnn.allow_tf32`、`matmul.allow_tf32` 与 `autocast`，`eval()` + `inference_mode()` + `batch=16`。对 9 枚已验权重（`A13–15`, `DualSup13–15`, `CACstar13–15`）+ `Oracle-Median (A+R)`（复用 `A13–15`，用本臂 SCL `3/8/9/10` 其余可观测季中位恢复）执行 S0 与 1 季真实云替换推理（每槽其余 30 通道与 S0 逐位一致；每批顺手核对 S0 混淆与 B0-1 逐片参考一致！）。
   - **并发设置**：按 A-2 压测锁定 **`c* = 16`** IO 线程（每线程独立 session/GDAL，遇 429 自动指数退避降速）+ 单 GPU 顺序消费队列。

---

## 四、每批次（64 patch）增量存储与 Spot 防丢机制

每完成 1 个批次（`batch_000` .. `batch_049`，每批 64 patch / 256 槽，预计约 7–9 分钟/批）：
1. 远端原子落盘该批轻量结果包 `batches/batch_{k:03d}.tar.gz` + `.sha256`（单批仅 ~2–5 MB，**不保存原始影像大数组**），内含：
   - `slot_records.csv`（256 槽完整元数据：选片 `item_id, year, fallback, scl_num, scl_den, q_scl, scl_bin, ocm_cloud_frac, ocm_bin, valid_intersection, calibration_status, dx1, dy1, early_n, worker_s, bytes, status/no_candidate/error`）
   - `confusions.npz`（逐 patch × 逐季 × 逐域 × 逐臂 × 逐方法 × 逐 seed 的 9×9 整数混淆矩阵！必含域：`all_S_valid`, `all_S_cloud`, `all_S_clear_in_cloudy` [SCL 4/5/6 & OCM==0], `all_S_ocm_cloud`, `common`, `fixed_S_cloud`, `cloud_intersection`, `fixed_S_ocm`, `ocm_intersection`）
   - `crossyear_sanity.csv`（跨年 2019/2021 命中槽与 2020 槽在严格晴空像元 `SCL 4/5/6 & OCM==0 & O_target & O_S0` 上的逐带反射率差异 MAE/Bias，用于 P0-12 跨年非云一致性检验！）
   - `batch_stats.json`（该批 S0 核对结果、请求数、字节、耗时、重试/失败数、donor 汇总）。
2. 本地 Windows 运行**唯一一个**低频拉取器（`SleepSeconds=30`，绝不重复启动两个！），每拉完 1 批校验 SHA-256 并落盘本地 `D:\zzzzz\Chong\第二周\docs\final\p012_stageB_3200\batches\`，写入 ACK 后远端可保留/清理已确认 tar，确保即便 Spot 随时回收，最多损失不到 1 批（< 8 分钟）且支持 `--resume` 无缝续跑！

---

## 五、全部 50 批完成后的本地汇总与必出表格（供论文 §5.2 与 GPT 最终审核）

50/50 批（3,200/3,200 patch，12,800 槽）全部回传并 SHA-256 校验通过后，在本地用 `D:\Anaconda\envs\chong-paper1\python.exe` 运行汇总脚本，输出以下完整 CSV/JSON 至 `D:\zzzzz\Chong\第二周\docs\final\p012_stageB_3200\summary\`：
1. **`table_primary_2020_only.csv`**（主表：`2020-only` 命中槽，设计加权 + 未加权并列）：
   - 4 方法（`Clear-Only`, `Oracle-Median`, `DualSup`, `CAC`）在 `all_S_valid`（整景）、`all_S_cloud`（云影域）、`all_S_clear_in_cloudy`（有云景晴空区）、`all_S_ocm_cloud`（OCM `raw256` 云影交叉核验域）以及 **SCL 云量三档（`5–20%`, `20–50%`, `≥50%`）** 的 `n=3` 均值 ± SD、3 类森林 P/R/F1（Natural, Planted, Tree crops）与 8 类明细，以及配对差值 `CAC−Clear-Only`、`DualSup−Clear-Only`、`CAC−DualSup`、`DualSup−Oracle-Median` 的 **1° 空间块配对自助法 95% CI（`B=5,000`）** 与**分层有限总体设计加权 95% CI**。
2. **`table_fallback_2019_2021.csv`**（跨年 2019/2021 补位槽单独汇总）与 **`table_combined_all_years.csv`**（2020 + 2019/2021 合并敏感性总表）。
3. **`table_geometry_sensitivity_SC.csv`**（全量 3,200 点双臂 `S` vs `C` 几何敏感性检验：`G_m`、`D_m`、同时 95% CI、是否全部严格落入 `±1.0 / ±0.5 pp` 容差，以及剔除 `00109`/`IV100` 敏感性对照）。
4. **`table_coverage_funnel_12800.csv`**（12,800 槽全覆盖/跨年/无候选/缺校准/SCL×OCM 一致性 2×2 漏斗表）与 **`table_crossyear_sanity.csv`**（跨年非云晴空一致性检验汇总）。
5. **总回执**：`D:\zzzzz\Chong\第二周\docs\final\p012_stageB_3200\B3200_RECEIPT.md` + `SHA256SUMS`（清理全部临时测试文件，停掉空闲 puller，不终止 Spot）。

---

## 六、里程碑报信（避免长时间盲等）
- **第 1 次简短报信（启动后完成第 1–2 批，约 15–20 分钟）**：确认 `b3200_manifest.csv` 冻结、首 2 批（128 patch）成功落盘本地且 S0 核对 0 差、实测每批耗时与预计总完工时间（发一条简短 `herdr agent prompt w3:p1` 即可，不用停任务！）。
- **最终完成回调**：全部 50/50 批完成、本地汇总与 `SHA256SUMS` 校验 0 错后，通知主控：
  `herdr agent prompt w3:p1 "Stage B-3200（3,200 全球分层概率样本 / 12,800 槽 / 双臂 S/C）全部完成并校验回传本地！回执 D:\zzzzz\Chong\第二周\docs\final\p012_stageB_3200\B3200_RECEIPT.md。核心摘要：..."`
