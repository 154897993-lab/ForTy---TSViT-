# E13 报告：ForTy 160k TENT-Episodic-PostUpdate + A13（seed 20261113）

- 生成时间（UTC）：2026-12-16T15:24:46Z；主机：ip-172-31-29-120
- 合规：`split=validation`、`official_test_accessed=false`、`test_20148_accessed=false`、`pastis_test_accessed=false`
- 协议：bs=32、episodic=True、每批重置权重回源 + 新 Adam(lr=1e-4, betas=(0.9,0.999))、18×BatchNorm2d affine 可训练（2,944 标量）、BN 批统计且不改源 running stats；第1遍 logits_pre 记 BN-only 0-step（`bn_only/`），有效观测区熵反传更新后第2遍 no_grad logits_post 计分
- 权重：`/home/ubuntu/paper1-v72/ext_v31_ocm_r/weights/A13/best.pt` SHA-256 `85b61bb95665ae3a33ca4a67eb93a98fffc55611cbed0e9ac8061b642a100098`；best_epoch=24；samples=19680；耗时 4453.6 s；峰值显存 900.0 / 1328.0 MB

| 指标 | S0 | S1 | S2 | S3 | F_cloud | SCG |
|---|---:|---:|---:|---:|---:|---:|
| TENT-post (%) | 68.312 | 52.510 | 40.927 | 43.834 | 45.757 | 43.733 |
| BN-only 0-step (%) | 68.309 | 52.509 | 40.921 | 43.834 | 45.755 | 43.728 |
| Δ (pp) | +0.002 | +0.001 | +0.006 | +0.000 | +0.002 | +0.004 |
| TENT-post planted F1 (%) | 52.801 | 35.777 | 25.159 | 27.894 | 29.610 | 26.356 |
| BN-only planted F1 (%) | 52.805 | 35.786 | 25.162 | 27.900 | 29.616 | 26.359 |

- 输出：`/home/ubuntu/paper1-v72/ext_v31_all/eval/E13_A13`（TENT-post 完整 6 文件）与 `/home/ubuntu/paper1-v72/ext_v31_all/eval/E13_A13/bn_only`（BN-only 0-step 完整 6 文件）
- 行数校验：block_confusions.csv=21,619；scg_block_summary.csv=4,989；每场景 blocks=1,663
- 诊断：entropy_loss_mean=0.72733，grad_norm_mean=0.35939，pred_changed_frac_mean=0.000454，源 running stats 未改动=True

