# 紧急加速：接手补齐 Stage A-2 驱动并立即在弗吉尼亚开跑（给 Claude）

GPT 在写完 `a2_core.py` 和 `a2_windows.py` 后触达限额。按用户指示，后续不再让 GPT 写代码或来回磨合（GPT 仅留到最终结果出炉后做独立审核），由你直接接手补齐剩余驱动并**立刻在弗吉尼亚 Spot（`54.236.11.198`）上跑完 Stage A-2（`00109` 37 点 / 148 槽双口径几何敏感性 + 吞吐压测）**，停止服务器空转！

---

## 一、已有现成代码与必须注意的小坑

GPT 已在 `D:\zzzzz\Chong\第二周\docs\final\p012_stageB_prep\tools\` 下写好 3 个核心模块，请先快速阅读并复用：
1. `stageb_policy.py`（共享中心 `canonical_inputs`、`check_selection`、`batch_guard`）
2. `a2_core.py`（全部冻结 `CONFIG`、`controls()`、`select()`、`replay()` 早停等价校验、`tally()`、`paired_report()` 5000 次配对重抽）
3. `a2_windows.py`（`enrich()`、`adapt()`、`catalog()`、`classify()`、`optical()`、`readslot()`、`holdout()`、`threaded()`）

**已发现 2 个接口小坑请你直接修掉**：
- **坑 1（`a2_windows.py` 的 `adapt()`）**：`adapt()` 里写了 `r["raster_scale_offset_nodata"]["per_band"][b]`，但 B0-2 的 `shard_00109.jsonl.gz` 在 10 带统一时存的是 `uniform` 摘要而非 `per_band`！请先检查 `stac/shard_00109.jsonl.gz` 真实 JSON 结构，让 `adapt()` 同时兼容 `uniform` 与 `per_band` 两种格式。
- **坑 2（`a2_core.py` 的 4 个 SHA 常量与路径）**：请核对 `a2_core.py` 顶部的 `NORM / REF / STAC / RAW` 哈希及远端 `V/I/OUT` 路径是否与实际本地/远端文件一致（本地 `a16` 恢复目录、`received/va/s0_conf/shard_00109.json`、`stac/shard_00109.jsonl.gz` 等），如有偏差直接修正为真实已校验文件哈希。

---

## 二、需要你补齐并立刻在弗吉尼亚执行的完整流程

隔离目录：
- 本地：`D:\zzzzz\Chong\第二周\docs\final\p012_stageB_prep\a2_00109_va\`
- 弗吉尼亚远端：`/opt/dlami/nvme/p012_stageB_prep/a2_00109_va/`（复用 `/opt/dlami/nvme/p012_venv/bin/python`、`/opt/dlami/nvme/p012_00109/weights/` 9 枚已验权重、`/opt/dlami/nvme/p012_00109/models/ocm`、`/opt/dlami/nvme/p012_stageB_prep/stac/shard_00109.jsonl.gz`）。
- **严禁改动**：`p012_pilot_00109/runs/a1_*`、`a15_*`、`a16_*`、`iv100_8c61a4dd_single_va/` 及 B0 冻结文件；不写 AWS 密钥、不终止 Spot、保持 `spotwatch_va` 运行。

### 补齐 `tools/a2_runner.py`（+ 简洁启动脚本）并立即上弗吉尼亚运行：

1. **输入打包上传与远端硬预检**：
   - 将 `a2_core.py`、`a2_windows.py`、`a2_runner.py`、`stageb_policy.py`、`a16_io.py`、`a16_grid_h4.py` 及冻结模型模块（`forest_unet.py`、`forty_adapter.py`、`v72_data.py`、`eval_ar_v72.py`、`metrics_reference.py`、`norm_stats.json`）、以及 `00109` 37 点 S0 NPZ（或直接从 GCS 仅读 shard 00109 验证后缓存）+ A-1.6 `grid_h4_observations.csv` + `grid_h4_control_windows_manifest.json` + 32 个留出控制窗 NPZ 传至弗吉尼亚 `a2_00109_va/`。
   - 远端预检：
     - 校验 9 枚权重完整 SHA-256 与 OCM 1.8.1 双模型 SHA-256；
     - 合成 `±0.5 px` 平移符号方向自检（确保 `left'=left+10*dx1`, `top'=top-10*dy1` 方向正确）；
     - 跑 `a2_windows.holdout()` 实测 32 个留出控制日上 `S` 臂 vs `C` 臂的真实重投影残差，保存 `holdout_reprojection.json`；
     - 对 `00109` 37 点 S0 跑 9 枚权重严格 FP32（`cudnn.allow_tf32=False, matmul.allow_tf32=False, batch=16`），逐格核对与 `received/va/s0_conf/shard_00109.json` **完全一致（0 差）**！

2. **高效并发压测（`4 / 8 / 16`）+ 全量 148 槽双臂运行（避免重复下载 3 遍 148 槽！）**：
   - 先取确定性 12 槽平衡小样（每季 3 槽，含 6 个跨带特殊槽 `159865_DJF/SON, 16370_JJA/SON, 20417_SON, 165560_SON`），分别以 `4 / 8 / 16` 并发运行 `readslot()`（记录请求数、字节、耗时、429/重试、p50/p95，验证不同并发下选片 `item_id / q / scl_sha` 100% 一致），选出无 429/长尾恶化的最优并发数 `c*`；
   - 再以 `c*` 跑完 `00109` 全部 148 槽（已跑完的 12 槽可直接复用或同跑），`readslot()` 自动验证 **148/148 槽锚点早停与全量扫描 100% 等价**（记录 `full_n` 与 `early_n` 对比，定量算出早停省掉了多少倍 SCL 扫描！）。

3. **OCM `raw256` 共享中心 + 9 权重严格 FP32 + `Oracle-Median (A+R)` 推理**：
   - 每槽双臂（`S` 臂 37 点全覆盖；`C` 臂 36 个可校准点，`20417` 标 `missing_calibration`）：
     - OCM `1.8.1` `raw256`（未裁剪浮点 BOA B4/B3/B8，缺测 `-1`，关 TF32/AMP，中心 `[64:192,64:192]`）；执行 `stageb_policy.batch_guard` 检查单帧与批处理一致性，若有任何像元差整条 OCM 路径回退单帧并记录；
     - 严格 FP32（`batch=16`）对 9 枚权重（`A13–15`, `DualSup13–15`, `CACstar13–15`）+ `Oracle-Median (A+R)`（复用 `A13–15`，在各自臂 Z 标准化前用本臂 SCL 3/8/9/10 与其余可观测季中位恢复，记录 donor 变化）执行 **1 季替换推理**（其余 30 通道与 S0 逐位一致）；
     - 同时按 `a2_core.tally()` 与 `a2_core.paired_report()` 计算全部评价域（`all_S_*`、`common`、`fixed_S_cloud`、`cloud_intersection`、`natural_*`、`fixed_S_ocm`、`ocm_intersection`）的 9×9 整数混淆矩阵、4 方法 Macro-F1、3 类森林 P/R/F1、`G_m`、`D_m` 与 `B=5,000` 配对自助法 95% 区间。

4. **Spot 安全回传与完整回执**：
   - 远端运行按槽断点保存，完成后将全部汇总表、逐槽选片/早停日志、吞吐压测表、`paired_report.json`、`holdout_reprojection.json`、`ocm_guard.json`、逐点混淆矩阵与 `SHA256SUMS` 同步拉回本地 `D:\zzzzz\Chong\第二周\docs\final\p012_stageB_prep\a2_00109_va\` 并校验通过（删除任何临时测试文件）。
   - 写出清晰总回执 `D:\zzzzz\Chong\第二周\docs\final\p012_stageB_prep\a2_00109_va\A2_00109_RECEIPT.md`，必须包含：
     1. 硬门禁检查汇总（S0 0 差、符号自检、32 点留出重投影、6 跨带中心一致性、早停 148/148 等价与 SCL 节省倍数、OCM 批次守卫）；
     2. 双臂 `S / C` 在 `common` 与 `fixed_S_cloud`（以及 `all_S_valid / all_S_cloud`）上 4 方法的 Macro-F1、`G_m`、`D_m` 与 95% 区间、是否落入 `±1.0 / ±0.5 pp` 容差；
     3. 弗吉尼亚实测 `4/8/16` 并发吞吐（`slots/sec`、`MB/slot`、`early_n / full_n`）及据此推算的 Stage B 真实墙钟小时数：**3,200 完整 SCL+双臂** vs **3,200 早停 SCL+双臂** vs **全量 20,148 早停 SCL+S臂+3200嵌套C臂**。

## 完成回调
跑完校验并落盘本地回执后，立刻通知主控：
`herdr agent prompt w3:p1 "Stage A-2（00109 双口径与弗吉尼亚吞吐压测）已完成并回传本地。回执 D:\zzzzz\Chong\第二周\docs\final\p012_stageB_prep\a2_00109_va\A2_00109_RECEIPT.md。核心摘要：..."`
