# Q01b 门禁报告：ForestUNet TENT-Episodic-PostUpdate（bs=32）与 PASTIS U-TAE 归一化层核查

- 生成时间（UTC）：2026-12-16T13:58:01Z
- 合规：`split=validation`、`official_test_accessed=false`、`test_20148_accessed=false`、`pastis_test_accessed=false`

## 一、ForestUNet TENT-Episodic-PostUpdate（bs=32，A13，A10G，严格 float32 / TF32 关）

- 峰值显存：allocated **948.0 MB**，reserved **1356.0 MB**（稳态基础 120.1 MB）
- 单批完整 episodic step（重置权重回源 + 新建 Adam + 第1遍前向/熵/反传/更新 + 第2遍 no_grad 前向）：P50 **49.68 ms**，P95 **49.79 ms**，mean 49.67 ms（n=20）
- 吞吐：**644.3 samples/s**（bs=32，20.13 steps/s）
- 可训练参数：18 个 BatchNorm2d 的 weight/bias，共 2,944 个标量；其余参数冻结
- 第 1 步诊断：loss=0.605759，grad_norm=0.271275，更新前后 argmax 变化像素比例=0.000639，logit MAE=0.002719，源 running stats 未改动=True
- 单种子预计纯 episodic GPU 耗时：7995 批 × 0.0497 s = 397.1 s ≈ **0.11 h**（13 场景 × 19661 样本 / bs=32；不含 CPU 场景生成与数据读取）

## 二、PASTIS U-TAE 归一化层清单（五折 A 权重，官方 utae-paps commit `987874e`）

| 折 | 权重 SHA-256 | best epoch | 总参数 | 归一化层计数 |
|---|---|---:|---:|---|
| fold1 | `c7983707c1395d8f937a293af0d27b9f3cd13e954925bb9218ac4cfdbb318b8b` | 75 | 1,087,545 | BatchNorm1d:1, BatchNorm2d:14, GroupNorm:13 |
| fold2 | `0ce356ef58566aea769cb4aba535b5a95bc210d96729bc677bc8958a0dd2d402` | 73 | 1,087,545 | BatchNorm1d:1, BatchNorm2d:14, GroupNorm:13 |
| fold3 | `77bc0a12687768d66c5db0ef1fa9184950156206f8f1b1ac6474daf6363bfa94` | 65 | 1,087,545 | BatchNorm1d:1, BatchNorm2d:14, GroupNorm:13 |
| fold4 | `d9eb0535903b6f95ec3c79c5b5b14ea8335f147ddb6254d66786cf4774b3492a` | 96 | 1,087,545 | BatchNorm1d:1, BatchNorm2d:14, GroupNorm:13 |
| fold5 | `c0a0dc779ac3c6d28d1dcc5053a89fb463b1735e842b22b2d1ad6b8ce4dc5b68` | 90 | 1,087,545 | BatchNorm1d:1, BatchNorm2d:14, GroupNorm:13 |

- **GroupNorm：13 层，仿射参数 2,176（占归一化仿射参数 59.0%）**，覆盖 in_conv (2), down_blocks encoder (9), temporal_encoder in_norm/out_norm (2)
- **BatchNorm2d：14 层，仿射参数 1,254（34.0%）**，覆盖 up_blocks decoder (12), out_conv (2)
- **BatchNorm1d：1 层**（temporal_encoder.mlp.1，num_features=128，256 仿射参数）；BatchNorm3d：0 层；五折归一化结构一致=True
- **Q01b 红灯：`groupnorm_dominant_over_bn2d = True`** — PASTIS U-TAE normalization main body is NOT predominantly BatchNorm2d: 13 GroupNorm layers (2,176 affine params, 59.0% of norm affine params) cover in_conv, all down_blocks encoder and temporal_encoder, vs 14 BatchNorm2d layers (1,254 affine params, 34.0%) only in up_blocks/out_conv, plus 1 BatchNorm1d (256 affine params, 6.9%). Per 08 §0.2-8 / §3.5: stop and confirm naming/adaptation before running E14 (e.g. TENT-GN adaptation) and whether only GroupNorm affine params or all norm affine params are updated.

### 归一化层明细（fold1；五折结构相同）

| 类型 | 层名 | 特征/通道 | 分组 | affine | track_running_stats | 仿射参数 |
|---|---|---:|---:|---|---|---:|
| GroupNorm | `in_conv.conv.conv.1` | 64 | 4 | True |  | 128 |
| GroupNorm | `in_conv.conv.conv.4` | 64 | 4 | True |  | 128 |
| GroupNorm | `down_blocks.0.down.conv.1` | 64 | 4 | True |  | 128 |
| GroupNorm | `down_blocks.0.conv1.conv.1` | 64 | 4 | True |  | 128 |
| GroupNorm | `down_blocks.0.conv2.conv.1` | 64 | 4 | True |  | 128 |
| GroupNorm | `down_blocks.1.down.conv.1` | 64 | 4 | True |  | 128 |
| GroupNorm | `down_blocks.1.conv1.conv.1` | 64 | 4 | True |  | 128 |
| GroupNorm | `down_blocks.1.conv2.conv.1` | 64 | 4 | True |  | 128 |
| GroupNorm | `down_blocks.2.down.conv.1` | 64 | 4 | True |  | 128 |
| GroupNorm | `down_blocks.2.conv1.conv.1` | 128 | 4 | True |  | 256 |
| GroupNorm | `down_blocks.2.conv2.conv.1` | 128 | 4 | True |  | 256 |
| BatchNorm2d | `up_blocks.0.skip_conv.1` | 64 |  | True | True | 128 |
| BatchNorm2d | `up_blocks.0.up.1` | 64 |  | True | True | 128 |
| BatchNorm2d | `up_blocks.0.conv1.conv.1` | 64 |  | True | True | 128 |
| BatchNorm2d | `up_blocks.0.conv2.conv.1` | 64 |  | True | True | 128 |
| BatchNorm2d | `up_blocks.1.skip_conv.1` | 64 |  | True | True | 128 |
| BatchNorm2d | `up_blocks.1.up.1` | 32 |  | True | True | 64 |
| BatchNorm2d | `up_blocks.1.conv1.conv.1` | 32 |  | True | True | 64 |
| BatchNorm2d | `up_blocks.1.conv2.conv.1` | 32 |  | True | True | 64 |
| BatchNorm2d | `up_blocks.2.skip_conv.1` | 64 |  | True | True | 128 |
| BatchNorm2d | `up_blocks.2.up.1` | 32 |  | True | True | 64 |
| BatchNorm2d | `up_blocks.2.conv1.conv.1` | 32 |  | True | True | 64 |
| BatchNorm2d | `up_blocks.2.conv2.conv.1` | 32 |  | True | True | 64 |
| GroupNorm | `temporal_encoder.in_norm` | 128 | 16 | True |  | 256 |
| GroupNorm | `temporal_encoder.out_norm` | 128 | 16 | True |  | 256 |
| BatchNorm1d | `temporal_encoder.mlp.1` | 128 |  | True | True | 256 |
| BatchNorm2d | `out_conv.conv.conv.1` | 32 |  | True | True | 64 |
| BatchNorm2d | `out_conv.conv.conv.4` | 19 |  | True | True | 38 |

**状态**：按 08 §0.2-8 / §3.5，发现 U-TAE 主体编码器/时间编码器为 GroupNorm 而非 BatchNorm2d，**已暂停 E14，不启动任何 PASTIS TENT 训练/评测**，等待确认是否改称 `TENT-GN adaptation` 及可训练参数口径。

