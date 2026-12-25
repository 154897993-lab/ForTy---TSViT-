# E09_seed14 标准 F 全量评测报告（TSViT）

- 生成时间（UTC）：2026-12-19T07:41:19Z；checkpoint `/home/ubuntu/paper1-v72/ext_v31_all/E09/seed14/best.pt`
- checkpoint SHA-256：`1da5a366a85d7815fb976e8c59f3ac3ab2af75fde616a09561ebb2e313d456f7`；group=TSViT-CAC-LN seed=20261114 epoch=24
- 合规：`split=validation`、`official_test_accessed=false`、`test_20148_accessed=false`、`pastis_test_accessed=false`
- 推理：TSViTSeasonDense（patch=8，逐像素解包），单次前向，严格 float32（TF32 关闭），eval_batch_size=8

| 指标 | S0 | S1 | S2 | S3 | F_cloud | SCG |
|---|---:|---:|---:|---:|---:|---:|
| forest macro F1 (%) | 66.027 | 65.516 | 64.870 | 65.233 | 65.206 | 64.137 |
| planted F1 (%) | 52.386 | 51.891 | 51.005 | 51.645 | 51.513 | 49.842 |

- 耗时 4218.0s；峰值显存 224.6/292.0 MB；block_confusions 21619 行、scg_block_summary 4989 行、bins 4 档
