# E14 报告：PASTIS 5 折 val TENT-Norm adaptation（13 GN + 14 BN2d + 1 BN1d）

- 生成时间（UTC）：2026-12-16T14:06:05Z
- 合规：`split=validation`、`official_test_accessed=false`、`test_20148_accessed=false`、`pastis_test_accessed=false`
- 协议：**TENT-Norm adaptation (13 GN + 14 BN2d + 1 BN1d)**；bs=32、episodic=True、每批重置权重回源 checkpoint + 新 Adam(lr=1e-4, betas=(0.9,0.999))、更新全部 28 层归一化仿射参数 3,686 标量；GroupNorm 原生计算，BatchNorm2d/1d 批统计且不改写源 running stats；bs==1 尾批退源 running stats 保护；第1遍 logits_pre 记 BN-only 0-step，有效观测区熵反传更新后第2遍 no_grad logits_post 计分

## 一、单批更新前后预测差自检（fold1 val 第 1 批 cloud 视图，bs=32）

- 结果：**通过=True**；loss=1.443117，grad_norm=0.764147，可训练标量=3686，bs1_guard=False
- 更新前后：argmax 变化像素比例=0.001616，logit MAE=0.002041，logit max abs diff=0.167313；源 running stats 未改动=True
- 该批指标：BN-only 0-step mIoU=0.0565 / TENT-Norm post mIoU=0.0565（macro F1 0.0974 → 0.0975）

## 二、五折 val 结果（18 crop classes；mean ± SD across 5 folds）

| 视图 | 方法 | mIoU (%) | Macro F1 (%) |
|---|---|---:|---:|
| clean | 源 checkpoint eval（参考，校验 receipt） | 49.940 ± 0.846 | 62.603 ± 0.851 |
| clean | BN-only 0-step（logits_pre） | 49.511 ± 1.079 | 62.239 ± 1.160 |
| clean | **TENT-Norm post-update（logits_post）** | 49.512 ± 1.078 | 62.240 ± 1.159 |
| clean | TENT-Norm − BN-only (pp) | +0.001 ± 0.003 | +0.001 ± 0.003 |
| cloud | 源 checkpoint eval（参考，校验 receipt） | 6.450 ± 0.925 | 11.254 ± 1.402 |
| cloud | BN-only 0-step（logits_pre） | 7.448 ± 0.582 | 12.900 ± 0.812 |
| cloud | **TENT-Norm post-update（logits_post）** | 7.450 ± 0.582 | 12.902 ± 0.811 |
| cloud | TENT-Norm − BN-only (pp) | +0.002 ± 0.001 | +0.002 ± 0.002 |

## 三、逐折明细（mIoU % / Macro F1 %）

| 折 | val 折组 | patches | 视图 | BN-only 0-step | TENT-Norm post | Δ (pp) |
|---:|---|---:|---|---:|---:|---:|
| 1 | 4 | 482 | clean | 50.759 / 63.420 | 50.763 / 63.424 | +0.004 / +0.004 |
| 1 | 4 | 482 | cloud | 7.123 / 12.501 | 7.125 / 12.505 | +0.002 / +0.003 |
| 2 | 5 | 496 | clean | 49.775 / 62.745 | 49.778 / 62.746 | +0.003 / +0.001 |
| 2 | 5 | 496 | cloud | 6.734 / 11.881 | 6.735 / 11.883 | +0.001 / +0.002 |
| 3 | 1 | 487 | clean | 50.221 / 62.989 | 50.218 / 62.986 | -0.003 / -0.003 |
| 3 | 1 | 487 | cloud | 7.749 / 13.273 | 7.749 / 13.273 | +0.001 / +0.000 |
| 4 | 2 | 494 | clean | 48.236 / 60.705 | 48.239 / 60.707 | +0.002 / +0.002 |
| 4 | 2 | 494 | cloud | 8.250 / 14.037 | 8.252 / 14.038 | +0.002 / +0.001 |
| 5 | 3 | 474 | clean | 48.563 / 61.338 | 48.565 / 61.339 | +0.001 / +0.001 |
| 5 | 3 | 474 | cloud | 7.384 / 12.807 | 7.387 / 12.811 | +0.003 / +0.004 |

## 四、权重 SHA-256 与合规 / 资源

- fold1 best.pt: `c7983707c1395d8f937a293af0d27b9f3cd13e954925bb9218ac4cfdbb318b8b`（best_epoch=75；val manifest `7a875414ef98d1a0e9b7b547b5c2d1a0c52b921dce2894d97b952a296513d4d4`）
- fold2 best.pt: `0ce356ef58566aea769cb4aba535b5a95bc210d96729bc677bc8958a0dd2d402`（best_epoch=73；val manifest `8541a8fa68df7dcf175a5e0f64583de2d6c58281c378859adec76fcbd32d704d`）
- fold3 best.pt: `77bc0a12687768d66c5db0ef1fa9184950156206f8f1b1ac6474daf6363bfa94`（best_epoch=65；val manifest `ff3c73d339a7a1125ef119ad36603041b9573a67958730d0c9699835d84c86c4`）
- fold4 best.pt: `d9eb0535903b6f95ec3c79c5b5b14ea8335f147ddb6254d66786cf4774b3492a`（best_epoch=96；val manifest `0a17452fc1f61ae906b808ecf9cfd3ba71df4915fb8574c24f0d14350122fdba`）
- fold5 best.pt: `c0a0dc779ac3c6d28d1dcc5053a89fb463b1735e842b22b2d1ad6b8ce4dc5b68`（best_epoch=90；val manifest `df43ba32fe97bbe98b97dc9f3b0d5ec9fdb9bc886f4fc1c211964cc089564e2d`）
- 峰值显存：allocated 8147.8 MB / reserved 9570.0 MB；总耗时 134.6 s
- 逐折 bs==1 尾批保护命中次数：clean/cloud 见 JSON `bs1_guard_batches`（本次五折 val 计数均为 0，保护逻辑已启用）
- 每折 source checkpoint eval 参考指标与 receipt 最大差异：见 JSON `source_reference_abs_diff_vs_receipt`

