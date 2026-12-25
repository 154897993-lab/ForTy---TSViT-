# E08_seed14 标准 F 全量评测报告（TSViT）

- 生成时间（UTC）：2026-12-19T01:27:05Z；checkpoint `/home/ubuntu/paper1-v72/ext_v31_all/E08/seed14/best.pt`
- checkpoint SHA-256：`622096952b88640aa26c28a4cc593f285a1156ff0d572835bd63652e6e1ca00b`；group=TSViT-DualSup seed=20261114 epoch=24
- 合规：`split=validation`、`official_test_accessed=false`、`test_20148_accessed=false`、`pastis_test_accessed=false`
- 推理：TSViTSeasonDense（patch=8，逐像素解包），单次前向，严格 float32（TF32 关闭），eval_batch_size=8

| 指标 | S0 | S1 | S2 | S3 | F_cloud | SCG |
|---|---:|---:|---:|---:|---:|---:|
| forest macro F1 (%) | 65.229 | 64.763 | 64.146 | 64.213 | 64.374 | 63.591 |
| planted F1 (%) | 51.051 | 50.343 | 49.729 | 49.911 | 49.994 | 49.173 |

- 耗时 4144.6s；峰值显存 224.6/292.0 MB；block_confusions 21619 行、scg_block_summary 4989 行、bins 4 档
