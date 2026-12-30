# P0-12 Stage A-1.6 微测执行指令书（给 Claude）

基于 GPT 独立审核报告 [gpt_p012_stageA15_审核报告.md](file:///D:/zzzzz/Chong/第二周/docs/final/gpt_p012_stageA15_审核报告.md)，在**不查看任何真实云替换分割成绩**的前提下，执行一次紧凑的 **Stage A-1.6 微测**（新 run_id：`a16_00109_<UTC>_<hash>`；严格保留旧 `a1_*` 与 `a15_*` 只读不动），同步封包回传至本地 `D:\zzzzz\Chong\第二周\docs\final\p012_pilot_00109\`，并产出总回执：

`D:\zzzzz\Chong\第二周\docs\final\p012_pilot_00109\A16_RECEIPT.md`

> **安全与工程红线**：
> - 不改动、不覆盖旧 `a1_*` 与 `a15_*` 产物目录；所有新产物以 `a16_*` 独立封装、SHA256 校验、走 Spot outbox + 唯一 `pull_loop.ps1`（`SleepSeconds=25`）回传本地；严禁启动重复 `pull_loop`。
> - 不自行终止首尔 Spot 实例；严禁输出或记录任何 SSH 私钥、AWS Secret Key / Session Token。
> - 严禁使用任何分割标签、模型预测或 F1 来选择/优化格网或 OCM 参数。

---

## 一、必须完成的 4 项任务

### 1. 工程账本与脚本缺陷补齐（继承并修补 A-1.5）
1. **`changed_slots.csv` 补全**：记录 `old_date / new_date / old_overpass_key / new_overpass_key / old_bin / new_bin / change_reason`（确保明确标出 `86180/MAM` 跨日换景 `2020-04-12 → 2020-04-07` 与 `91420/JJA`、`45664/DJF` 档位变化）。
2. **`selection.csv` 与 `overpass_recheck` 补全**：
   - 补齐全部 148 行的 `ten_band_valid_count`、`intersection_count`、`intersection_frac`，以及新裁槽的 4 项 `preclip` 统计（各带有效计数、裁前分位数、`<0` 与 `>1` 越界比例）。
   - 另存完整 `overpass_all_mapping.csv`（全部 4,192 个过境 → 瓦片 → UTC 日 → 最终入选标记），并明确先做同 tile 重复版本去重再做全覆盖排序与真实多瓦片首有效像元拼接分支（带隔离单测，含：无单片满覆盖拼接、多 PB 先选统一 PB、同瓦片多 item、单日多过境、无 2020 合格日跨年回退）。
3. **HTTP 账本与源 DN 核验**：
   - `http_events.jsonl` 逐行记录 `run_id, attempt, step, slot_or_control, item_id, band, method, status, range_req, content_range, bytes_sent, content_length, etag_or_version, retry_count, final_error, cache_status, elapsed_s`；复用旧槽位行显式记录父包 `run_id` 与源哈希；按 `re_crop / reuse / ocm_context / grid_control / cold_bench` 分账。
   - 抽样代表性像素（至少 3 个槽×代表性波段）核对 1 次原始 GeoTIFF DN → `scale=0.0001, offset=-0.1` 的物理 BOA 转换，将原始 TIFF tag、STAC `raster:bands` 与实际变换函数写入 `radiometry_dn_check.json`。
4. **浮点边界比较修复**：所有 `<= 0.5 px` 判定统一按 0.05 px 整数刻度（`round(val * 20)` 与 `10` 比较）或显式 `+ 1e-9` 容差，消除 `0.5000000000000001` 误判。

### 2. 格网 H4 实测（单次重投影，禁止二次平移）
- 测试 4 组静态假设（同一 74 个独立 2020 低云控制日 + 补抽弱控制日）：
  - `H0`：原 UTM 中心边界参照
  - `H1_round`：目标 UTM 10 m 整格四舍五入参照
  - **`H4a`**：`H0` 保持 `left` 不动，仅 **`top + 5 m`**（向北移半像元）
  - **`H4b`**：`H1_round` 保持 `left` 不动，仅 **`top + 5 m`**（`H1_round` 格线原点在目标 CRS 定义；对 7 个跨 UTM 带地点额外记录 `H4b_src_crs_crop`——即先在源 CRS 取含边缘余量的源窗再单次重投影至目标 H4b 格网——并单独列出 7 个跨带点与 `77472` 的对照）。
- **核心要求**：
  - 每次从原始源 COG 一次读取带足够边缘余量（如 ≥16 px）的源像素窗，**四组假设各自从原始输入单次重投影**，严禁对已重采样成品做二次平移；执行前用已知点与合成位移自检符号方向。
  - **补齐控制日**：对 8 个弱/缺失控制点（双日失败 `20417`；单日失败 `129850, 99913, 129014, 197377, 91464, 125927, 16370`），按**固定日期顺序**和统一最大尝试上限（例如每点最多尝试 6 个独立低云候选日，排除 148 个测试云日）补采独立低云控制日；失败点照实入分母，不静默丢弃。
  - **必须保存原窗与可复现产物**：将 74+ 补采控制日的原始源像素窗（至少 B2/B3/B4/B8 + SCL）或压缩包及逐窗 SHA-256、格网仿射参数、有效掩膜、相位相关主峰/备选峰/7方向对照/PSR/`dx`/`dy` 保存并回传（确保 GPT 可离线独立重算相关峰）。
  - 同时输出两套统计口径：① 全部 37 预选地点为分母（弱峰/无控制计未通过）的**双日分别双轴 ≤0.5 px** 通过率、地点中位双轴 ≤0.5 px 通过率、各轴有符号中位/P90/P95/最大值、南北半球分列；② 与 A-1.5 原 65 可靠观测交集上的严格对照表。
  - 输出：`grid_h4_audit.csv`、`grid_h4_observations.csv`、`grid_h4_crosszone_and_77472.csv`、`grid_h4_control_windows_manifest.json`。

### 3. OCM 六支路联合实测（基于最新 A-1.5 148 槽）+ 冷缓存成本实测
- **样本集合**（严格基于 **A-1.5 最新 `selection.csv`**，包含 4 个换源槽 `91420/SON, 142291/MAM, 159865/DJF, 159865/SON`）：
  1. 最新 A-1.5 中全部 15 个极端高 SCL/低 OCM 槽（完整复核）；
  2. 从其余 133 个 A-1.5 槽中，按 `season (4) × cloud_bin (3)` 12 格用固定确定性哈希顺序每格抽至多 2 槽作非极端对照（空格保留，记录抽样规则与种子）。
- **六支路实验**：固定 OmniCloudMask `1.8.1`（记录精确权重 SHA、版本、batch size、dtype 及内部预处理）；每个样本一次读取未裁剪 `512×512` 浮点 BOA（B4/B3/B8）+ SCL 有效域（缺失三带统一置 `-1`，验证 OCM 1.8.1 对有效物理负值与 `-1` nodata 的处理行为），嵌套中心裁出 `256×256` 与 `128×128`，跑 **2（`clipped [0,1]` vs `unclipped`）× 3（`128 / 256 / 512` 中心裁回 128）= 6 支路**。
- **核验与保存**：
  - 验证单样本推理与 batch 推理标签完全一致、中心 128 像元逐像素坐标对齐、记录云/薄云/云影分量、与 SCL 的 2×2/IoU、相对基准改判率、饱和比例、纹理方差、上下文越界/缺测比例。
  - **保存上述抽样槽的未裁剪 512 三带源窗与全部 6 支路中心 128 预测掩膜**并回传本地，供 GPT 独立核验。
- **独立冷缓存 IO 成本基准（`ocm_cold_io_bench.json`）**：
  - 另取同一 12 槽小样（如每云档 4 槽），**清缓存后分别独立执行三次冷读**：仅 10 带 128×128、7 带 128 + 3 带 256、7 带 128 + 3 带 512，实测真实 HTTP Range 字节数、请求数、耗时、跨瓦片补读率与峰值内存，用于外推 Stage B（80,592 槽）总流量与成本（禁止由 512 嵌套实验估算 128/256 成本）。

### 4. 回执与验收包
- 产出 `A16_RECEIPT.md`（附完整 `SHA256SUMS` 与 `verified_index.json`），明确回答：
  1. `H4b` 实测在 37 点全分母与 29+ 双可靠点上的双日分别达标率、地点中位达标率、南北半球与跨带表现如何？是否达到静态格网门槛（全分母双日分别 ≥95% 且各轴中位 `|med| ≤ 0.1 px`）？
  2. `unclipped × 256` 中心裁 128 在 15 极端槽（含 4 换源槽）与非极端对照槽上的表现、与 `unclipped 128` / `unclipped 512` 的差异、以及冷缓存实测字节倍率与 Stage B 预估总成本如何？
  3. A-1.5 全部账本/代码缺口与单测是否全部通过？

---

## 完成回调
完成后直接通知主控：
`herdr agent prompt w3:p1 "Stage A-1.6 完成并封包回传。回执 D:\zzzzz\Chong\第二周\docs\final\p012_pilot_00109\A16_RECEIPT.md。摘要：..."`
