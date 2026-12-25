# Q01d Phase-1 专项技术验收报告（OmniCloudMask + R）

- 生成时间（UTC）：2026-12-16T06:33:52Z
- 主机：ip-172-31-29-120 / GPU：NVIDIA A10G / torch 2.13.0+cu126
- omnicloudmask 版本：1.8.1，模型版本 4.0
- split=validation，official_test_accessed=false
- 工作目录：`/home/ubuntu/paper1-v72/ext_v31_ocm_r`

## Step 0 冻结文件 SHA-256 核验

| 文件 | 核验 |
|---|---|
| `cloud_haze_v2.py` | ✅ MATCH (`19b34161d244cd5c…`) |
| `validation_manifest.csv` | ✅ MATCH (`9e9f41aa8b377765…`) |
| `norm_stats.json` | ✅ MATCH (`bbe9370b99efc208…`) |
| `A13/best.pt` | ✅ MATCH (`85b61bb95665ae3a…`) |
| `A14/best.pt` | ✅ MATCH (`ab4985d937aa743f…`) |
| `A15/best.pt` | ✅ MATCH (`aa2c6d74cbfce904…`) |
| `CAC*13/epoch_5.pt` | ✅ MATCH (`178b0f9de2708bd9…`) |
| `CAC*14/epoch_5.pt` | ✅ MATCH (`a9d51b2538601b5b…`) |
| `CAC*15/epoch_5.pt` | ✅ MATCH (`cfd4e280d9a08eb7…`) |

- 清单行数：validation_manifest.csv = 19661 行，train_20k.csv = 20000 行
- 磁盘：`/home/ubuntu/paper1-v72/ext_v31_ocm_r` 可用 38.9 GB / 共 76.4 GB

### omnicloudmask 源码核查结论（1.8.1，模型 version 4.0）

- `predict_from_batch` 签名：`(data: Iterable[Any], batch_size: int = 1, load_func: Optional[Callable] = None, inference_device: Union[str, torch.device, NoneType] = None, inference_dtype: Union[torch.dtype, str] = torch.float32, export_confidence: bool = False, softmax_output: bool = True, no_data_value: int | float = 0, apply_no_data_mask: bool = True, export_to_disk: bool = False, output_dir: Union[str, pathlib.Path, NoneType] = None, overwrite: bool = True, custom_models: Union[list[torch.nn.modules.module.Module], torch.nn.modules.module.Module, NoneType] = None, destination_model_dir: Union[str, pathlib.Path, NoneType] = None, model_download_source: str = 'hugging_face', compile_models: bool = False, compile_mode: str = 'default', model_version: float | None = None) -> Union[numpy.ndarray, list[pathlib.Path]]`
- `predict_from_array` 签名：`(input_array: numpy.ndarray, patch_size: int = 1000, patch_overlap: int = 300, batch_size: int = 1, inference_device: Union[str, torch.device, NoneType] = None, mosaic_device: Union[str, torch.device, NoneType] = None, inference_dtype: Union[torch.dtype, str] = torch.float32, export_confidence: bool = False, softmax_output: bool = True, no_data_value: int | float = 0, apply_no_data_mask: bool = True, custom_models: Union[list[torch.nn.modules.module.Module], torch.nn.modules.module.Module, NoneType] = None, pred_classes: int = 4, destination_model_dir: Union[str, pathlib.Path, NoneType] = None, model_download_source: str = 'hugging_face', compile_models: bool = False, compile_mode: str = 'default', model_version: float | None = None) -> numpy.ndarray`
- `no_data_value` 默认值：**0**
- NoData 判定：is_nodata_torch: NaN is always NoData; if no_data_value is not None and not NaN, value == no_data_value is also NoData. Evaluated per band.
- 像素级 NoData 规则：predict_from_batch/_predict_batch: band_valid = ~is_nodata(per band); valid_mask = band_valid.any(dim=1) -> a pixel is NoData ONLY IF ALL 3 BANDS are NoData (not 'any band == 0'). Per-band NoData entries are excluded from the per-band channel_norm mean/std and zeroed after normalization.
- 归一化：channel_norm_torch: per image & per band z-score using only valid pixels (std==0 -> 1); NoData entries -> 0. Input scale is NOT fixed: multiplying all observed values by a constant cancels in the z-score.
- 支持负哨兵：True；支持 `no_data_value=None` 关闭值过滤：True；`apply_no_data_mask` 开关：exists (default True). False skips zeroing predictions at NoData pixels; normalization still excludes NoData entries.
- 首次下载权重文件：
  - `PM_model_OCM_7.97_R_G_NIR_3_smp_regnety_004.pycls_in1k_PT_state.safetensors`（27094520 B, sha256 `7f6e4202e17ee73e…`, tu-regnety_004/smp）
  - `PM_model_OCM_7.97_R_G_NIR_3_smp_edgenext_small.usi_in1k_PT_state.safetensors`（30711472 B, sha256 `d5fe67ad00f6fdb7…`, tu-edgenext_small/smp）

## 单测 A–D

### 单测 A：尺度等价性（[0,1] vs ×10000）

- 20 帧含云物理反射率 (20,3,128,128)，通道 [B4,B3,B8]
- 4 类逐像素一致率：全部 100.0000%（观测区 100.0000%），差异像素 0
- `class in {1,2}` 二值一致率：全部 100.0000%（观测区 100.0000%），差异像素 0
- 结论：✅ 逐像素完全一致

### 单测 B：`no_data_value=0` 专项防坑

- 测试图：样本 5808 S1 第 2 季；有效 0.0 反射率块 (40:56,40:56)=256 像素；受控缺失块 (80:96,80:96)=256 像素；该季原始缺失像素 0

| 配置 | 有效0被标NoData(波段) | 有效0被标NoData(像素) | 归一化与仅观测统计最大差 | 缺失块被标NoData像素 | mask开/关差异(有效0块) | 有效0被强制判晴数 |
|---|---:|---:|---:|---:|---:|---:|
| default nd=0 | 768 | 256 | 2.886e+00 | 256 | 0 | 0 |
| sentinel nd=-1 | 0 | 0 | 2.384e-07 | 256 | 0 | 0 |
| nan+None | 0 | 0 | 2.384e-07 | 256 | 0 | 0 |

- 默认 `no_data_value=0` 会把合法 0.0 反射率像元当作 NoData：有效0被标NoData波段数 = 768，像素数 = 256；其归一化被强制置 0（`valid_zero_norm_forced_to_zero`=True，本应 z=[-1.19, -1.279, -2.886]）
- 默认配置 vs 负哨兵：预测变化像素 86（有效0块内 0；块内 argmax 两版恰好同为 class 0，但 NoData 标记与归一化统计已被改变）
- 负哨兵方案：有效0不被误过滤（被标NoData 像素 0），缺失块全部标 NoData（256/256），归一化与仅观测统计最大差 2.38e-07（一致=True）
- **锁定唯一预处理方案**：通道 [2,1,6]（B4/B3/B8），物理反射率 [0,1] 原值；`obs==False` 逐波段填 `-1.0`；`no_data_value=-1.0`、`apply_no_data_mask=True`、`inference_dtype=float32`、TF32 关闭；整片 128×128 `predict_from_batch`

### 单测 C：Batch 独立性（缓存去重合法性）

- 32 帧（8 样本 × S1 四季）× batch_size 1 / 16 / 32（打乱顺序），逐像素比较（严格 fp32，已关闭 TF32）：
  - bs=16 vs bs=1：差异像素 0，差异帧 0
  - bs=32(打乱) vs bs=1：差异像素 0，差异帧 0
  - bs=1 重复两次：差异像素 0
  - （透明披露）若保持 PyTorch 默认 TF32：bs16 vs bs1 差异像素 22，差异帧 5 → 因此 Phase 2 必须固定 `cudnn.allow_tf32=False`
- 差异像素合计 = 0；**batch 独立性 ✅ 通过**；缓存去重 ✅ 允许

### 单测 D：128×128 视野检查与 A10G 吞吐

- 100 帧整片推理：类别集合 [0, 1, 2, 3]，越界/NaN 计数 0
- 有云帧（内部云覆盖率>5%）18/100：内部云覆盖率 29.65%，1px 边界云覆盖率 24.01%，边界−内部 -0.0563，比例 0.810
- 逐深度真值云 Recall（深度 0 → 7 / 内部≥8）：上 [0.168, 0.173, 0.178, 0.176, 0.182, 0.193, 0.193, 0.181] / 0.238；下 [0.348, 0.343, 0.331, 0.307, 0.291, 0.281, 0.276, 0.275]；左 [0.201, 0.2, 0.195, 0.188, 0.186, 0.179, 0.176, 0.179]；右 [0.174, 0.184, 0.182, 0.169, 0.171, 0.176, 0.175, 0.172]
- 固定宽度边界压制判定：{'top': False, 'bottom': False, 'left': False, 'right': False} → 存在=False；有云帧中 1px 外圈全晴帧数 0
- 视野结论：**NO_NAN_NO_FIXED_BORDER_OR_BOX_ARTIFACT**
- 吞吐：1000 帧 / 1.00 s = **1002.2 frames/s**（A10G float32, batch 32，预热 5 batch）；峰值显存 allocated 275 MB / reserved 412 MB
- 推算 Phase 2 去重后 432,542 帧耗时：**0.12 小时**
- 实现自检（predict_from_array vs predict_from_batch）：差异像素 0（一致=True）

## 100 图配对抽检（seed=20261216，train_20k 分层，S0–S3 × 4 季 × OCM）

- 共 1600 帧，耗时 16.4 s；每个样本的 S0/S1/S2/S3 全部 4 个季节均过 OCM（无去重、无跳帧）
- 真值云区阈：M ≥ 0.5；主掩膜：class∈{1,2}；统计区域：原始有效观测 O == 1

### S0 预测云覆盖率 FPR_S0：**3.18%** → 灯号 **GREEN**（阈值 ≤5% 绿 / 5–10% 黄 / >10% 红）
- 逐样本分布：均值 3.38%，中位 0.00%，p90 12.64%，max 43.85%；逐样本灯号 绿/黄/红 = 82/4/14

| 场景 | Recall | Precision | IoU | Recall 灯号 |
|---|---:|---:|---:|---|
| S1 | 21.48% | 34.46% | 15.25% | **RED** |
| S2 | 21.80% | 45.69% | 17.31% | **RED** |
| S3 | 23.21% | 46.46% | 18.31% | **RED** |
| S1–S3 均值 | 22.16% | 42.20% | 16.96% | |

- S1 逐样本 Recall：中位 10.19%，p10–p90 0.00%–63.01%，绿/黄/红 = 6/8/86，Recall<2% 样本数 = 28
- S2 逐样本 Recall：中位 19.00%，p10–p90 2.73%–48.45%，绿/黄/红 = 1/7/92，Recall<2% 样本数 = 9
- S3 逐样本 Recall：中位 14.21%，p10–p90 0.81%–57.92%，绿/黄/红 = 7/5/88，Recall<2% 样本数 = 19

### 精细分档诊断（S1–S3 合并，O==1）

- 厚云核（M≥0.95）Recall：**11.48%**
- 半透明羽化带（0.05<M<0.95）Recall：**40.87%**
- 云外晴区（M≤0.05）FPR：**3.02%**
- class 3（云影）像素占比：**0.52%**
- 各类像素占比：class0=90.93%, class1=6.46%, class2=2.09%, class3=0.52%

### 仅 class 1（厚云）敏感性

- FPR_S0：**0.09%** → 灯号 GREEN
- S1 / S2 / S3 Recall：21.48% / 21.80% / 23.21%（均值 22.16%）→ 灯号 RED / RED / RED

## 锁定预处理口径

- 通道：ForTy 0-based 索引 [2, 1, 6] = ['B4(Red)', 'B3(Green)', 'B8(NIR)']
- 输入尺度：physical reflectance in [0,1] read from raw npz s2 (after normalize_obs_mask; no x10000, no Z-score)
- 缺失位处理：where obs_mask==False -> -1.0 per band; sentinel -1.0 with no_data_value=-1.0 excluded from per-band z-score stats and masked to class 0
- `no_data_value` = -1.0，`apply_no_data_mask` = True，`inference_dtype` = float32，`cudnn.allow_tf32` = False，`matmul.allow_tf32` = False（严格 IEEE fp32），每帧整片 128×128（`predict_from_batch`，无 tiling），batch_size = 16
- TF32 说明：PyTorch default TF32 caused 22 pixel flips (bs16 vs bs1 in 32 frames, Unit C); strict IEEE float32 (allow_tf32=False) yields bit-identical predictions across batch sizes.

## Phase-1 闸门结论与停机

- 单测 A：PASS
- 单测 B：PASS（已锁定 sentinel_neg1）
- 单测 C：PASS（去重合法）
- 单测 D：NO_NAN_NO_FIXED_BORDER_OR_BOX_ARTIFACT，1002.2 frames/s
- 抽检灯号：FPR_S0=GREEN；S1 Recall=RED；S2 Recall=RED；S3 Recall=RED
- 红灯光号说明：S1–S3 Recall 偏弱属真实检测结果；已按指令书完成代码/输入/定标自检（Step 0 源码核查 + 单测 A–D + predict_from_array 跨接口一致性），**未改类别集合、未调阈值**。
- **按 07 指令书硬停机闸门：Phase 1 结束，未启动 Phase 2，等待用户/组长确认放行。**

