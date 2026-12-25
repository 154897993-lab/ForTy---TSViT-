# E13 报告：ForTy 160k TENT-Episodic-PostUpdate + A14（seed 20261114）

- 生成时间（UTC）：2026-12-16T16:42:00Z；主机：ip-172-31-29-120
- 合规：`split=validation`、`official_test_accessed=false`、`test_20148_accessed=false`、`pastis_test_accessed=false`
- 协议：bs=32、episodic=True、每批重置权重回源 + 新 Adam(lr=1e-4, betas=(0.9,0.999))、18×BatchNorm2d affine 可训练（2,944 标量）、BN 批统计且不改源 running stats；第1遍 logits_pre 记 BN-only 0-step（`bn_only/`），有效观测区熵反传更新后第2遍 no_grad logits_post 计分
- 权重：`/home/ubuntu/paper1-v72/ext_v31_ocm_r/weights/A14/best.pt` SHA-256 `ab4985d937aa743f9309ef115526c1e0c42298a60a65babbdab1c04eec7a61f2`；best_epoch=25；samples=19680；耗时 4544.2 s；峰值显存 900.0 / 1328.0 MB

| 指标 | S0 | S1 | S2 | S3 | F_cloud | SCG |
|---|---:|---:|---:|---:|---:|---:|
| TENT-post (%) | 67.962 | 55.816 | 45.988 | 46.009 | 49.271 | 48.889 |
| BN-only 0-step (%) | 67.959 | 55.817 | 45.988 | 46.010 | 49.271 | 48.886 |
| Δ (pp) | +0.003 | -0.001 | +0.000 | -0.000 | -0.000 | +0.003 |
| TENT-post planted F1 (%) | 51.960 | 39.116 | 29.710 | 30.664 | 33.163 | 33.213 |
| BN-only planted F1 (%) | 51.963 | 39.128 | 29.726 | 30.676 | 33.177 | 33.223 |

- 输出：`/home/ubuntu/paper1-v72/ext_v31_all/eval/E13_A14`（TENT-post 完整 6 文件）与 `/home/ubuntu/paper1-v72/ext_v31_all/eval/E13_A14/bn_only`（BN-only 0-step 完整 6 文件）
- 行数校验：block_confusions.csv=21,619；scg_block_summary.csv=4,989；每场景 blocks=1,663
- 诊断：entropy_loss_mean=0.70408，grad_norm_mean=0.32224，pred_changed_frac_mean=0.000474，源 running stats 未改动=True

