# E13 报告：ForTy 160k TENT-Episodic-PostUpdate + A15（seed 20261115）

- 生成时间（UTC）：2026-12-16T18:00:04Z；主机：ip-172-31-29-120
- 合规：`split=validation`、`official_test_accessed=false`、`test_20148_accessed=false`、`pastis_test_accessed=false`
- 协议：bs=32、episodic=True、每批重置权重回源 + 新 Adam(lr=1e-4, betas=(0.9,0.999))、18×BatchNorm2d affine 可训练（2,944 标量）、BN 批统计且不改源 running stats；第1遍 logits_pre 记 BN-only 0-step（`bn_only/`），有效观测区熵反传更新后第2遍 no_grad logits_post 计分
- 权重：`/home/ubuntu/paper1-v72/ext_v31_ocm_r/weights/A15/best.pt` SHA-256 `aa2c6d74cbfce9045035f0067aed244a20e20275c40e069dcd6654bad323c54d`；best_epoch=23；samples=19680；耗时 4531.5 s；峰值显存 900.0 / 1328.0 MB

| 指标 | S0 | S1 | S2 | S3 | F_cloud | SCG |
|---|---:|---:|---:|---:|---:|---:|
| TENT-post (%) | 67.838 | 52.862 | 43.013 | 44.847 | 46.907 | 43.633 |
| BN-only 0-step (%) | 67.836 | 52.861 | 43.009 | 44.846 | 46.906 | 43.631 |
| Δ (pp) | +0.002 | +0.001 | +0.003 | +0.000 | +0.002 | +0.001 |
| TENT-post planted F1 (%) | 51.747 | 37.247 | 29.436 | 31.316 | 32.666 | 29.369 |
| BN-only planted F1 (%) | 51.750 | 37.254 | 29.441 | 31.322 | 32.673 | 29.371 |

- 输出：`/home/ubuntu/paper1-v72/ext_v31_all/eval/E13_A15`（TENT-post 完整 6 文件）与 `/home/ubuntu/paper1-v72/ext_v31_all/eval/E13_A15/bn_only`（BN-only 0-step 完整 6 文件）
- 行数校验：block_confusions.csv=21,619；scg_block_summary.csv=4,989；每场景 blocks=1,663
- 诊断：entropy_loss_mean=0.70090，grad_norm_mean=0.30606，pred_changed_frac_mean=0.000470，源 running stats 未改动=True

