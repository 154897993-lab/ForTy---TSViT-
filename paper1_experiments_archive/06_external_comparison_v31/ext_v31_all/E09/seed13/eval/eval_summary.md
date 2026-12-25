# E09_seed13 标准 F 全量评测报告（TSViT）

- 生成时间（UTC）：2026-12-18T19:13:22Z；checkpoint `/home/ubuntu/paper1-v72/ext_v31_all/E09/seed13/best.pt`
- checkpoint SHA-256：`4b716b1015d33033f1d8d7a16f8b3b6531ef98df5d6a142fbf888ec2605b202e`；group=TSViT-CAC-LN seed=20261113 epoch=25
- 合规：`split=validation`、`official_test_accessed=false`、`test_20148_accessed=false`、`pastis_test_accessed=false`
- 推理：TSViTSeasonDense（patch=8，逐像素解包），单次前向，严格 float32（TF32 关闭），eval_batch_size=8

| 指标 | S0 | S1 | S2 | S3 | F_cloud | SCG |
|---|---:|---:|---:|---:|---:|---:|
| forest macro F1 (%) | 65.646 | 65.164 | 64.729 | 64.917 | 64.937 | 63.964 |
| planted F1 (%) | 52.089 | 51.298 | 50.863 | 51.329 | 51.163 | 49.584 |

- 耗时 4281.5s；峰值显存 224.6/292.0 MB；block_confusions 21619 行、scg_block_summary 4989 行、bins 4 档
