# E09_seed15 标准 F 全量评测报告（TSViT）

- 生成时间（UTC）：2026-12-19T07:20:30Z；checkpoint `/home/ubuntu/paper1-v72/ext_v31_all/E09/seed15/best.pt`
- checkpoint SHA-256：`33ab4c53a26db8979c74633ea8f698d56585b82c1561a69c2ca389acff63f9df`；group=TSViT-CAC-LN seed=20261115 epoch=23
- 合规：`split=validation`、`official_test_accessed=false`、`test_20148_accessed=false`、`pastis_test_accessed=false`
- 推理：TSViTSeasonDense（patch=8，逐像素解包），单次前向，严格 float32（TF32 关闭），eval_batch_size=8

| 指标 | S0 | S1 | S2 | S3 | F_cloud | SCG |
|---|---:|---:|---:|---:|---:|---:|
| forest macro F1 (%) | 66.208 | 65.874 | 65.344 | 65.514 | 65.577 | 64.789 |
| planted F1 (%) | 52.197 | 51.759 | 51.010 | 51.446 | 51.405 | 50.453 |

- 耗时 4238.0s；峰值显存 224.6/292.0 MB；block_confusions 21619 行、scg_block_summary 4989 行、bins 4 档
