# P0-12 Stage A-1.5 修复与专项审计回执

- 新 run_id: `a15_00109_20261229T1430Z_e8392f4c435d`（旧 run `a1_00109_20261229T1125Z_e8392f4c435d` 已 `chmod -R a-w` 冻结只读，原目录未改）
- 完成时间 UTC: `2026-12-29T15:07:18Z`
- 结论：**A-1.5 工程修复完成；正式格网仍为 `PROVISIONAL_SEARCH_ONLY` / NO_GO；A2 仍 `A2_WAIT_WEIGHTS`**
- Spot 实例未终止；`spotwatch_a15` 与唯一 `pull_loop.ps1`（SleepSeconds=25）运行。

## 1. 修复 driver.py 缺陷及新 run 验证

### 1a. 双有效域 2x2 与 sanity 严格 D_s

- 已修复 `tn = (dual & ~scl_cloud & ~ocm_cloud).sum()`，逐行断言 `tp+fp+fn+tn == dual_count`；新 run 148/148 行闭合，`row_sum_mismatches=0`。
- 新 run 重算总 2x2: TP=1645129, FP=165041, FN=359922, TN=254740, 总闭合=2424832；TP/FP/FN/TN 全片闭合。
- 旧 A1 冻结包复核（`a15_old_mask_fix_check.json`）: 总 TP/FP/FN/TN=1622953/186801/359047/256016；142291/JJA TN 旧14275→新14265（dual=16374），86180/MAM TN 旧9806→新9801（dual=16379），均闭合。
- 新 run sanity 已去掉 `(D_s | True)`，使用 `same = O_t & O_s.all(-1) & OCM_valid & D_s`；结果: `{"n_selected": 148, "n_cross_year": 0, "n_cross_year_zero": true, "sanity_rows": 148, "low_support_rows": 115, "zero_clear_rows": 106, "group_rows": 12, "utc": "2026-12-29T14:36:22Z", "mask_definition": "SCL 4/5/6 & OCM==0 & OCM_valid & O_target & S0 seasonal all-10-band valid; metadata/snow/phenology/illumination confounded; PROVISIONAL grid engineering diagnostic only."}`。
- 说明：新 run 因同过境修复改变42槽，sanity零晴/低支持槽数与旧版不同，属预期；跨年仍为0槽，不能标跨年验证通过。

### 1b. 同过境多瓦片归并与 UTC 日去重

- 复算 2020 冻结候选 6671 条，按 `(patch, season, platform, orbit, sensing_start, PB)` 归并为 4192 个过境；其中 1448 个多瓦片过境；固定 tile ID 排序后全部 1448 个过境的首瓦片 D_s=16384（全覆盖），因此按 fixed tile ID 首有效像元拼接时其 SCL 统计与首瓦片统计一致，未用云门槛预筛瓦片。
- UTC 日去重后重排锚点：新 run 148/148 selected；selected_by_bin={'50_100': 120, '5_20': 11, '20_50': 17}；较冻结 A1 改动 42 槽（均为同过境 tile-ID 首瓦片替换，未改年份，全部 2020）；结果见 `selection.csv`、`overpass_recheck.csv`、`changed_slots.csv`。
- 新 selection 计数: unique_timestamps=148, unique_utc_dates=55, unique_patch_dates=148, unique_patches=37；selected_by_year={'2020': 148}；旧 A1 对照 148 timestamps / 54 UTC dates / 148 patch-dates。

### 1c. HTTP 账本、failure_count 与资产审计

- 新 run 全逐请求账本保存在 `http_events.jsonl`（并纳入 SHA256SUMS）。总事件 2984，总响应体 1141839665 bytes；methods={'HEAD': 922, 'GET': 2062}；status={'200': 922, '206': 2062}；retry_sum=0；`failure_count=0`（非200/206事件计数，旧版null已修复）。
- 按服务: `{"cog_proxy": {"n_requests": 2984, "response_bytes": 1141839665, "sum_elapsed_s": 821.953, "methods": {"HEAD": 922, "GET": 2062}, "status": {"200": 922, "206": 2062}, "retry": 0}}`。
- 资产审计 `asset_audit.csv` 共 1480 行（148槽×10带）；PB=['05.00']；scale=['0.0001']；offset=['-0.1']；nodata=['0']；gateway scale/offset 全有=True；earthsearch_boa_offset_applied=['']。
- 未发现重复减偏移的直接证据：代码按 asset `raster:bands` 的 scale/offset 一次转换；PB05.00 与 offset=-0.1 已逐槽记录。

## 2. OCM 极端分歧审计

- 旧 A1 中满足 SCL 云影>90% 且 OCM 云影<5% 的槽共 15 个：28420:DJF, 170812:DJF, 51894:JJA, 91420:SON, 142291:MAM, 129014:DJF, 51771:DJF, 159865:DJF, 159865:SON, 171682:MAM, 171682:SON, 54575:JJA, 54575:SON, 131822:SON, 11668:DJF。
- 15槽平均 B4/B3/B8 三通道同时饱和到1.0的像素比例 42.9%；28420/DJF 的 B4/B3/B8 均值均为1.0且99.7%像素三通道同时饱和（原始 preclip 高值被 clip 到1），SCL 为全云/影而裁剪后 OCM 128 预测全晴。
- 对比：128×128 直接推理 vs 同景 256/512 中心裁回 128：发生预测变化的槽数分别 6/15、9/15；将输入恢复为未 clip 的原始反射率后 7/15 槽预测改变（例如 28420/DJF 未clip时OCM云像元比例0%→100%）。旧 A1 保存的OCM与本次同输入重算逐像素差异槽数为 0（模型/推理可复现）。
- 结论：极端分歧的主因是**高反射率云/雪像素在 clip 到[0,1]后三通道全白饱和**，OmniCloudMask 对全饱和无纹理 patch 输出晴（而非 SCL 的云）；扩大上下文可恢复部分槽（尤其512），但不能修复全部；还有少数低反射率/弱纹理云槽 OCM 仍判晴。不能据此判 SCL/OCM 谁是真值，也不按分歧重选片；保留 `ocm_divergence_audit.csv` 完整逐槽字段。

## 3. 格网假设审计（独立 2020 低云控制日）

- 每点取2020 q<5%、D_s≥95% 的独立低云控制日；排除原云测日；共 74 个控制日（37点，尽量2个不同日期）；复用 GPT 同口径亚像元相位相关（B2/B3/B4/B8 高通、0.05px DFT、PSR、7方向对比），合成平移自检 {"test_shift_expect_dx2_dy3": [2.0000000000000004, 3.0000000000000004]}。
- 结果表（完整见 `grid_hypothesis_audit.csv` / `grid_hypothesis_observations.csv`）：
  - H0_UTM_center_boundary: n_reliable=65, patches=36, dx_med=+0.000, dy_med=-0.400, pass=61.1%, max_res=1.15px, north_dy=-0.437, south_dy=-0.125, lat_dy_r=-0.40
  - H1_UTM_native_round: n_reliable=65, patches=36, dx_med=-0.050, dy_med=-0.463, pass=55.6%, max_res=1.20px, north_dy=-0.525, south_dy=-0.112, lat_dy_r=-0.65
  - H1_UTM_native_floor: n_reliable=65, patches=36, dx_med=+0.750, dy_med=+0.100, pass=16.7%, max_res=1.35px, north_dy=+0.063, south_dy=+0.388, lat_dy_r=-0.32
  - H2_EPSG3857_10m: n_reliable=21, patches=11, dx_med=-0.225, dy_med=-0.475, pass=45.5%, max_res=6.40px, north_dy=-0.050, south_dy=-0.925, lat_dy_r=+0.75
  - H2_EPSG4326_ground10m: n_reliable=63, patches=35, dx_med=-0.100, dy_med=-0.325, pass=51.4%, max_res=1.85px, north_dy=-0.425, south_dy=-0.175, lat_dy_r=-0.25
  - H3_UTM_center645_plus_half: n_reliable=65, patches=36, dx_med=+0.550, dy_med=+0.150, pass=33.3%, max_res=1.25px, north_dy=+0.075, south_dy=+0.350, lat_dy_r=-0.39
  - H3_UTM_center635_minus_half: n_reliable=65, patches=36, dx_med=-0.475, dy_med=-0.850, pass=5.6%, max_res=1.65px, north_dy=-0.900, south_dy=-0.625, lat_dy_r=-0.39
- 关键发现：在低云控制日上，H0（当前中心边界约定）复现 dy≈-0.40 px、dx≈0、双轴≤0.5px达标率约61%，与之前 -0.45 px 同向；H1 原生10m整格 round/floor 均未改善（round dy≈-0.46、pass 56%；floor dx≈+0.75、pass 17%）；H2 WebMercator 可靠控制不足且残差大，H2 WGS84 ground10m dy≈-0.33、pass51%；H3 两种半像元约定只把 dx/dy 推离原点（+0.55/+0.15 或 -0.475/-0.85），均达不到双轴≤0.5px达标率95%或中位≤0.1px的建议门槛。
- 结论：没有任何一个静态格网假设能同时把 dx/dy 中位压到 ≤0.1px 或达标率≥95%；不支持盲目整体平移/硬改；保留 PROVISIONAL_SEARCH_ONLY，正式配对需官方格网证据或独立批准的经验配准协议；低云控制日无严格云/OCM过滤的工程诊断只作相对残差证据。

## 4. 首尔 AWS 与弗吉尼亚 SSH 只读检查

- 首尔机 `aws sts get-caller-identity` 仍返回 NoCredentials；IMDSv2 token 可取但 `iam/security-credentials/` 返回404；`~/.aws` 无 config/credentials，仅 `cli/cache/session.db`；AWS S3 不可用（不阻塞本轮 A-1.5）。
- 弗吉尼亚 `ubuntu@54.236.11.198` 使用本地 `forest-key.pem` SSH 成功：hostname `ip-172-31-36-118`，UTC `2026-12-29T14:28:19Z`。

## 5. 产物与状态

- 新 run 产物（新 run work）：selection.csv, changed_slots.csv, overpass_recheck.csv, mask_agreement.csv, mask_agreement_fix_summary.json, sanity*.csv, ocm_divergence_audit.csv, grid_hypothesis_audit.csv, grid_hypothesis_observations.csv, asset_audit.csv, cost.json, coverage.json, http_events.jsonl, a15_old_mask_fix_check.json 等。
- 回传：所有新 run 输出通过 Spot outbox tar.gz + Windows pull_loop 验证/ACK；详见本地 `p012_pilot_00109/runs/a15_.../verified_index.json` 与 `A15_RECEIPT.md`。
- 状态：**A-1.5 修复完成、格网仍 PROVISIONAL / NO_GO、A2_WAIT_WEIGHTS**；不自行终止 Spot 实例。
