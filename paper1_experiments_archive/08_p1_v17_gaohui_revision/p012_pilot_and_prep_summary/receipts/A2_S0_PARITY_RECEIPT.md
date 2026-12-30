# P0-12 Stage A-2 并行准备回执：9 枚权重核验 + 首尔 37 点 S0 双路径对齐 + 弗吉尼亚环境就绪

- 完成时间（UTC）：`2026-12-29T15:59Z`（报告落盘于 2026-12-30 本地）
- **总状态**：
  - 任务 1 权重：`WEIGHTS_VERIFIED_9_OF_9`（9/9 双源完整 SHA-256 命中；E05 3 枚保持 `MISSING_UPSTREAM`）
  - 任务 2 S0 对齐：`S0_PARITY_PASS_12_OF_12`（9 枚权重 + 3 条 Oracle-Median A+R 行全部通过；未触碰任何真实云替换推理）
  - 任务 3 弗吉尼亚环境：`VA_ENV_READY`（venv / L4 CUDA / OCM 1.8.1 / spotwatch_va / 9 枚权重 SHA 复核全部完成）
- 红线遵守：未修改或创建 `src/a16_*`、`src/proxy.py` 等 GPT 正在编写的文件；未改动本地或远端 `runs/a1_*`、`runs/a15_*` 冻结目录（仅只读）；未执行任何 S1–S3 或真实云替换推理；未向任何远端写入 AWS 密钥；未终止任一 Spot 实例；报告未写入任何私钥/AWS 密钥内容。

---

## 1. 任务 1：本地拉取并完整 SHA-256 核验 9 枚核心 160K 权重

### 1.1 来源与核验结果

从 `s3://paper1-forty-20261125-7a4c/external-forest/ruan-p1-1229/v3/relay_oregon_v1/` 拉取 `frozen.json` 及 9 枚 `.pt` 到本地 `docs/final/p012_pilot_00109/weights/`（约 213.5 MB）。首次下载 `A13.pt` 遇 S3 连接中断，已重试成功；其余一次完成。全部 9 枚重算完整 SHA-256 后：

- 与 `inputs/expected_weights.csv`：**9/9 完全一致**；
- 与 `frozen.json`：**9/9 完全一致**（`frozen.json` 同时给出每枚 seed 与统一 `norm_stats_sha256 = bbe9370b99efc208be45b0b609eacc99093e1a6d633f2d8caeeb7e158023d6a0`，与 `inputs/norm_stats.json` 及 checkpoint `provenance.norm_stats_sha256` 一致）；
- 因 relay 9/9 命中，**未触发**回退到 `forty_v1/checkpoints/ruan-v54-oregon/` 的流程；未产生需隔离文件。

| model | family | seed | bytes | 完整 SHA-256 | match expected | match frozen | param_count | state_dict_l2_norm |
|---|---|---:|---:|---|---|---|---:|---:|
| A13 | Clear-Only | 20261113 | 23,716,991 | `85b61bb95665ae3a33ca4a67eb93a98fffc55611cbed0e9ac8061b642a100098` | True | True | 1,972,506 | 14168.910577420054 |
| A14 | Clear-Only | 20261114 | 23,716,991 | `ab4985d937aa743f9309ef115526c1e0c42298a60a65babbdab1c04eec7a61f2` | True | True | 1,972,506 | 18191.881523459917 |
| A15 | Clear-Only | 20261115 | 23,716,991 | `aa2c6d74cbfce9045035f0067aed244a20e20275c40e069dcd6654bad323c54d` | True | True | 1,972,506 | 15255.137257381049 |
| DualSup13 | DualSup | 20261113 | 23,716,991 | `5c8159d9254fba1bff175da18dfde6e4ff02bdb0b32724216040783e67cc50d2` | True | True | 1,972,506 | 9708.530110896361 |
| DualSup14 | DualSup | 20261114 | 23,716,991 | `5ce24cfed2bb145b41be72d58cc6c3b70cf8cb63d1046f731682f7718816d3b0` | True | True | 1,972,506 | 16834.990696126821 |
| DualSup15 | DualSup | 20261115 | 23,716,991 | `6718816da097b0ef3218b9824154cef691c078d5359e261c5151ebd9f7e5041b` | True | True | 1,972,506 | 10781.586104354881 |
| CACstar13 | CAC | 20261113 | 23,734,675 | `178b0f9de2708bd98949b9c8153018b4b2278cdcdbdb969220e4c8adeb0d2e85` | True | True | 1,972,506 | 8681.138335038657 |
| CACstar14 | CAC | 20261114 | 23,734,675 | `a9d51b2538601b5b73b4153eebf1d9a39ec491d5f783d1dab3d7e5db4fda4678` | True | True | 1,972,506 | 11429.457722859632 |
| CACstar15 | CAC | 20261115 | 23,734,995 | `cfd4e280d9a08eb750480785df4c4463b6419f1d7b9c2598aa3dc22d9bf360e7` | True | True | 1,972,506 | 10330.944179504402 |

- 9 枚 checkpoint 均为 `format_version=v7.2`、`model_version=unet_v0.1`、`model_config` 40 通道 8 类 ForestUNet，group 分别为 A / DualSup / CAC，seed 与 expected 表一致；`weights_only=True` 安全加载通过。
- **E05 3 枚**：仍为 `MISSING_UPSTREAM`（本地 0 个 `.pt`；S3 前序定向扫描 0 命中），未用任何其他权重代填。
- 导出文件：`docs/final/p012_pilot_00109/weights/weights_verified.json`（含每个 model 的 `seed`、`s3_uri`、`bytes`、`sha256`、`match_expected`、`match_frozen`、`param_count`、`state_dict_l2_norm`、`checkpoint_group`、provenance 哈希等）；`weights/SHA256SUMS_weights.txt` 覆盖 9 枚 `.pt` + `frozen.json` + `weights_verified.json`。

---

## 2. 任务 2：首尔 Spot 权重同步 + 37 点 S0 双路径一致性核验（禁止真实云推理）

### 2.1 权重上传首尔与远端复核

- 已 SCP 9 枚 `.pt`、`frozen.json`、`weights_verified.json`、`SHA256SUMS_weights.txt` 至首尔 `/opt/dlami/nvme/p012_00109/weights/`。
- 远端 `sha256sum -c SHA256SUMS_weights.txt`：**9 枚 `.pt` 全部 OK**（另 frozen.json / weights_verified.json 也 OK）。未向远端写入任何 AWS 密钥。

### 2.2 S0 数据与核验设计

- 数据：冻结的 00109 37 点 S0 解码数组，读取自只读旧 run `/opt/dlami/nvme/p012_00109/runs/a1_00109_20261229T1125Z_e8392f4c435d/work/s0/*.npz`；与 A-1.5 新 run `work/s0` 的 37 个文件字节级完全一致（`s0_old_new_bytes_identical=true`）。37 个数组总有效像元 `V=505,433`，八类支持数 `[134500, 56858, 25530, 191230, 32152, 33705, 0, 31458]`；`V == (label!=0 & O.any(axis=(0,3)))` 逐像元一致；`season_order=[DJF,MAM,JJA,SON]`。
- **路径 A（原归档 S0 推理分支）**：将冻结 S0 数组导出为 `ForTyV72Dataset` 可读的本地 NPZ 验证清单（`s0_parity/staged37/parity_manifest.csv`，`split=validation`，仅本地一致性试验用途，不改变官方 split 归属），调用原冻结代码 `v72_eval_common.validation_data / evaluation_loader / load_checkpoint / infer`，`eval_v72.cloud_batch(batch, norm, "S0", None)`（返回 `batch["s2_clean"]`；`eval_ar_v72.evaluate` 的 S0 分支同样直接取 `batch["s2_clean"]`），`eval_v72.prediction_arrays`，`v72_metrics.Metrics` 汇总。
- **路径 B（P0-12 批推理封装）**：独立直接读取冻结解码 NPZ 的 `rho/O/label/V`，按 `NormStats` 同口径 float32 Z-score（O==0 在标准化后严格置 0），经 `forty_adapter.flatten_s2` 组批，独立以 `torch.load(weights_only=True)` + `forest_unet.ForestUNet`（strict state_dict）构建并批量前向，`forty_adapter.decode_predictions` 得原始 ID；独立 `np.bincount` 累加 9×9 混淆矩阵，再用原 `metrics_reference.summarize` 计算 3 类森林 Macro-F1 与 mIoU。A+R 行在路径 B 中额外调用 `eval_ar_v72.restore_cloudy_ref(rho, 全零云掩膜, O)` 以运行 Oracle-Median 恢复分支（S0 无云，恢复为恒等变换）。
- **云推理硬隔离**：脚本运行前将 `cloud_haze_v2.apply_eval_scene / apply_training_cloud / sample_training_cloud_params` 替换为抛异常的守卫函数；全程仅 S0，未调用任何云场景生成或云替换分支。运行参数：`batch_size=8`、`torch 2.7.1+cu126`、`NVIDIA A10G`、`cudnn.allow_tf32=True`、`matmul.allow_tf32=False`；`atol=rtol=1e-5`。

### 2.3 汇总结果（12/12 PASS）

每行：路径 A 与路径 B 对比。`input_z` / `optical` 为标准化输入与 `flatten_s2` 后模型输入；`logits_diff` 为逐元素最大绝对差。所有行：`input_z_max_abs_diff=0.0`（逐位相等、SHA256 相同）、`input_optical_max_abs_diff=0.0`（逐位相等、SHA256 相同）、`logits_max_abs_diff=0.0`（`allclose(atol=1e-5, rtol=1e-5)` numpy 与 torch 均为 True）、`argmax_diff_pixels_total=0`、`pred_raw_diff_pixels_total=0`、`confusion_equal=True`、`forest_macro_f1_abs_diff=0.0`、`miou_abs_diff=0.0`、`valid_pixels=505,433`、`support_ok=True`。

| model | family | checkpoint | seed | input_z diff | optical diff | logits diff | logits allclose (np/torch) | argmax diff pixels (total / V) | raw pred diff pixels (total / V) | confusion equal | forest Macro-F1 (A=B) | mIoU (A=B) | valid px | pass |
|---|---|---|---:|---:|---:|---:|---|---:|---:|---|---:|---:|---:|---|
| A13 | Clear-Only | A13.pt | 20261113 | 0.0 | 0.0 | 0.0 | True / True | 0 / 0 | 0 / 0 | True | 0.7474304519081691 | 0.6673255638747550 | 505,433 | True |
| A14 | Clear-Only | A14.pt | 20261114 | 0.0 | 0.0 | 0.0 | True / True | 0 / 0 | 0 / 0 | True | 0.7424705587169139 | 0.6629711873352802 | 505,433 | True |
| A15 | Clear-Only | A15.pt | 20261115 | 0.0 | 0.0 | 0.0 | True / True | 0 / 0 | 0 / 0 | True | 0.7547547991087086 | 0.6704734729041090 | 505,433 | True |
| DualSup13 | DualSup | DualSup13.pt | 20261113 | 0.0 | 0.0 | 0.0 | True / True | 0 / 0 | 0 / 0 | True | 0.7306514290778373 | 0.6552414972816883 | 505,433 | True |
| DualSup14 | DualSup | DualSup14.pt | 20261114 | 0.0 | 0.0 | 0.0 | True / True | 0 / 0 | 0 / 0 | True | 0.7377660168575869 | 0.6636338015250246 | 505,433 | True |
| DualSup15 | DualSup | DualSup15.pt | 20261115 | 0.0 | 0.0 | 0.0 | True / True | 0 / 0 | 0 / 0 | True | 0.7399645989202712 | 0.6473542220019876 | 505,433 | True |
| CACstar13 | CAC | CACstar13.pt | 20261113 | 0.0 | 0.0 | 0.0 | True / True | 0 / 0 | 0 / 0 | True | 0.7519648833772528 | 0.6631423503175898 | 505,433 | True |
| CACstar14 | CAC | CACstar14.pt | 20261114 | 0.0 | 0.0 | 0.0 | True / True | 0 / 0 | 0 / 0 | True | 0.7534908009995284 | 0.6580237548286014 | 505,433 | True |
| CACstar15 | CAC | CACstar15.pt | 20261115 | 0.0 | 0.0 | 0.0 | True / True | 0 / 0 | 0 / 0 | True | 0.7450064864074338 | 0.6671838698851319 | 505,433 | True |
| A+R_A13 | Oracle-Median (A+R) | A13.pt (复用) | 20261113 | 0.0 | 0.0 | 0.0 | True / True | 0 / 0 | 0 / 0 | True | 0.7474304519081691 | 0.6673255638747550 | 505,433 | True |
| A+R_A14 | Oracle-Median (A+R) | A14.pt (复用) | 20261114 | 0.0 | 0.0 | 0.0 | True / True | 0 / 0 | 0 / 0 | True | 0.7424705587169139 | 0.6629711873352802 | 505,433 | True |
| A+R_A15 | Oracle-Median (A+R) | A15.pt (复用) | 20261115 | 0.0 | 0.0 | 0.0 | True / True | 0 / 0 | 0 / 0 | True | 0.7547547991087086 | 0.6704734729041090 | 505,433 | True |

- **汇总**：`overall_pass=true`，`n_pass=12/12`；耗时 36.37 s；summary 生成时间 `2026-12-29T15:51:07Z`；staged manifest SHA256 `089a765f7338fde24a342fddfc4d45b24d3c2e77d7d4928db314a75aabca9684`；norm SHA256 `bbe9370b...`、cloud_haze_v2 SHA256 `19b34161...` 均与冻结值一致。
- **说明（非失败项）**：`confidence_max_abs_diff=2.384185791015625e-07`（各行相同），原因是路径 A 的 softmax 置信度在 GPU 上计算、路径 B 在 CPU 上计算；logits 本身逐位一致（最大差 0.0），argmax、原始预测、混淆矩阵与 Macro-F1 均完全一致。该差异不属于任务书要求的核验项，特此披露。
- A+R 三行在 S0 与对应 A 行完全相同（A13/A14/A15），符合 S0 晴空场景下 Oracle-Median 恢复为恒等变换的预期。

### 2.4 37 点 S0 成绩合理性检查

- 全部 12 行 `valid_pixels=505,433`，八类支持数与冻结解码计数逐类一致（含 class7 冰为 0），3 类森林（natural/planted/tree_crops）支持均 >0；`sanity.anomalies=[]`、`sanity.passed=true`。
- 森林 Macro-F1 范围 0.73065–0.75475，mIoU 0.64735–0.67047，ECE 0.01036–0.04072；与 Phase 1 官方全量 test_20148 S0 参考（A 70.85–71.08、DualSup 70.44–70.98、CACstar 70.56–71.34）处于同一合理量级，37 点子集略高属小样本波动，无崩塌/异常。**该 37 点结果仅用于推理路径一致性核验与合理性检查，不作为官方 test 成绩。**
- A13 的 8 类 F1 参考：natural 0.8445、planted 0.6025、tree_crops 0.7953、other_veg 0.8657、built 0.7751、water 0.9117、ice NA（support=0）、bare 0.7619。

### 2.5 产物

- 本地：`docs/final/p012_pilot_00109/s0_parity/s0_parity_summary.json`、`s0_parity_per_model.csv`、`s0_parity_check.py`、`run.log`（已从首尔拉回；CSV 与 JSON 已检视）。
- 首尔：`/opt/dlami/nvme/p012_00109/s0_parity_check.py`、`/opt/dlami/nvme/p012_00109/s0_parity/`（含 `staged37/`、summary、csv、run.log）；未写入 `src/` 或冻结 runs 目录。

---

## 3. 任务 3：弗吉尼亚 `g6.xlarge` Spot 环境初始化

### 3.1 独立 venv 与依赖（与首尔一致）

- 位置：`/opt/dlami/nvme/p012_venv`（Python 3.12.3；系统 Python 同版本）。
- **依赖口径说明**：仓库 `src/requirements-project.lock.txt` 仅包含 PyTorch 栈且写 `torch==2.13.0+cu126` / `numpy==2.5.4` 等，**并不包含** rasterio/pyproj/shapely/omnicloudmask，且与首尔实际运行环境不一致。为满足“与首尔一致”，采用首尔 A-1 冻结的 `runtime.freeze`（本地/首尔只读旧 run 原件）作为权威锁定清单，通过 `--extra-index-url https://download.pytorch.org/whl/cu126` 安装；安装完成后弗吉尼亚 `pip freeze` 与首尔 `runtime.freeze` **diff 行数 = 0**（逐包逐版本完全一致，已保存 `/opt/dlami/nvme/p012_00109/venv_freeze.txt`）。
- 关键版本：`torch==2.7.1+cu126`、`torchvision==0.22.1+cu126`、`numpy==2.6.0`、`protobuf==7.37.1`、`rasterio==1.5.2`、`pyproj==3.8.0`、`shapely==2.2.0`、`omnicloudmask==1.8.1`、`segmentation-models-pytorch==0.6.0`、`timm==1.0.32`、`triton==3.3.1` 等。

### 3.2 L4 GPU 与 OCM 1.8.1 验证

- `torch.cuda.is_available() == True`；设备 `NVIDIA L4`，compute capability `(8, 9)`；`torch.version.cuda == 12.6`；CUDA 张量运算自测通过（`(zeros+1).sum() == 4.0`）。
- OCM 1.8.1 模型：从 HuggingFace `NickWright/OmniCloudMask` 下载到 `/opt/dlami/nvme/p012_00109/models/ocm`，两个 safetensors 的 SHA-256 与首尔 `ocm_manifest.json` 完全一致：
  - `PM_model_OCM_7.97_R_G_NIR_3_smp_edgenext_small.usi_in1k_PT_state.safetensors`：30,711,472 B，`d5fe67ad00f6fdb73eb8382ad925849e97fb82cedb46225344afff1a734a9c1d`
  - `PM_model_OCM_7.97_R_G_NIR_3_smp_regnety_004.pycls_in1k_PT_state.safetensors`：27,094,520 B，`7f6e4202e17ee73efa4aba7abb5c34f4f90a9f7eb42480820714994dff2db660`
- 两个模型均经 `load_model_from_weights` 成功构建/加载到 L4 CUDA；对输入 `(1,3,128,128)` 的前向输出为 `(1,4,128,128)` 且全部有限（`OCM_LOAD_OK`）。

### 3.3 `spotwatch_va` 守护

- `src/spot_watch.py` 已复制到 `/opt/dlami/nvme/p012_00109/spot_watch.py`；以 `tmux` 会话 `spotwatch_va` 运行（`RUN=/opt/dlami/nvme/p012_00109`，日志 `/opt/dlami/nvme/p012_00109/spot_watch.log`）。
- 已确认 tmux 会话存活，`/opt/dlami/nvme/p012_00109/state/heartbeat.json` 持续更新且 `imds=ok`。

### 3.4 权重同步至弗吉尼亚与复核

- 9 枚 `.pt` + `frozen.json` + `weights_verified.json` + `SHA256SUMS_weights.txt` 已 SCP 到 `/opt/dlami/nvme/p012_00109/weights/`。
- 弗吉尼亚远端 `sha256sum -c SHA256SUMS_weights.txt`：**9 枚 `.pt` 全部 OK**；9 枚 SHA-256 与本地 weights_verified.json 一致。

### 3.5 清理

- 已删除本地临时探针脚本 `docs/final/p012_pilot_00109/va_probe_readonly.sh`（验证 `va_probe_removed=YES`）。

---

## 4. 产物与校验哈希

| 产物（本地，相对 `docs/final/p012_pilot_00109/`） | SHA-256 |
|---|---|
| `weights/weights_verified.json` | `f27e80d110a6b14747348693d0669fb42262ec42e7f89ddcaa476d2d780b7927` |
| `weights/frozen.json` | `545d5e4ae6717a773dbc8c93a54ca612941650c85f8c7a246f0a595d15752dd5` |
| `weights/SHA256SUMS_weights.txt` | `95f55cf3df64488ef74643ba0c41a8a6755a4ca1372f5a6eb8649955d716b5ba` |
| `s0_parity/s0_parity_summary.json` | `bc680ae62ca1489c3003eae7413c87d5c54bc2c7e342161d47ff26b2d65744b1` |
| `s0_parity/s0_parity_per_model.csv` | `1ff5b86ffcb1d1a24a4a52f1489b1c777bf14c1330a2ac654540deef5c04a156` |
| `s0_parity/s0_parity_check.py` | `fa2f045222727dc048edd634a660c14f3eea5b6735555a0b965356777f1eabec` |
| `s0_parity/run.log` | `a4ff0d64958e6ca8197400a210d5f174341150bb2d453802934218276f4a4882` |

---

## 5. 仍存在的缺口 / 注意事项

1. **E05 3 枚权重仍缺失**：状态 `MISSING_UPSTREAM`；继续等待上游提供后在 A-2 按完整 SHA-256 接入；未代填、未重训。
2. **弗吉尼亚与首尔均无 AWS 凭证**（首尔 A-1 已知；本阶段在弗吉尼亚复核仍为 NoCredentials、无 IMDS Role）；本阶段权重均由本地 Windows 具权限 CLI 拉取后再 SCP，未在远端写密钥。后续 Stage A-2/B 若需直接从 S3 拉数，须提前配置实例角色/临时凭证或预签名 URL。
3. **依赖 lock 文件差异**：`src/requirements-project.lock.txt` 与首尔实际 `runtime.freeze` 不一致且缺 geo/OCM 包；已按“与首尔一致”用 `runtime.freeze` 锁定并在弗吉尼亚验证 diff=0。后续如需以仓库 lock 为唯一真源，应先统一该文件（不应影响本次已冻结环境）。
4. 37 点 S0 对齐仅验证推理路径一致性与合理性，**不等于**官方 test_20148 全量评测；未运行任何 S1–S3 云场景或真实云替换窗口。
