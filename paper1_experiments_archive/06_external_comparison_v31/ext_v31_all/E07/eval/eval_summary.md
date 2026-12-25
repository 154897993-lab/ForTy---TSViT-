# E07_seed13 标准 F 全量评测报告（TSViT）

- 生成时间（UTC）：2026-12-19T09:34:50Z；checkpoint `/home/ubuntu/paper1-v72/ext_v31_all/E07/checkpoints/epoch_23.pt`
- checkpoint SHA-256：`2d6e7fe442adfe8ad422f4d56be22238f934be74eeb6e8d989e7b90fdb5dbf6d`；group=TSViT-A seed=20261113 epoch=23
- 合规：`split=validation`、`official_test_accessed=false`、`test_20148_accessed=false`、`pastis_test_accessed=false`
- 推理：TSViTSeasonDense（patch=8，逐像素解包），单次前向，严格 float32（TF32 关闭），eval_batch_size=8

| 指标 | S0 | S1 | S2 | S3 | F_cloud | SCG |
|---|---:|---:|---:|---:|---:|---:|
| forest macro F1 (%) | 65.093 | 55.994 | 47.902 | 52.844 | 52.247 | 50.898 |
| planted F1 (%) | 51.687 | 34.593 | 25.449 | 33.934 | 31.325 | 29.408 |

- 耗时 4308.2s；峰值显存 224.6/292.0 MB；block_confusions 21619 行、scg_block_summary 4989 行、bins 4 档
