# E08_seed15 标准 F 全量评测报告（TSViT）

- 生成时间（UTC）：2026-12-19T01:06:34Z；checkpoint `/home/ubuntu/paper1-v72/ext_v31_all/E08/seed15/best.pt`
- checkpoint SHA-256：`81b744b233a72f1589b00ea8e7927b54ea2fb1382daea58912fad34dc6405266`；group=TSViT-DualSup seed=20261115 epoch=24
- 合规：`split=validation`、`official_test_accessed=false`、`test_20148_accessed=false`、`pastis_test_accessed=false`
- 推理：TSViTSeasonDense（patch=8，逐像素解包），单次前向，严格 float32（TF32 关闭），eval_batch_size=8

| 指标 | S0 | S1 | S2 | S3 | F_cloud | SCG |
|---|---:|---:|---:|---:|---:|---:|
| forest macro F1 (%) | 65.864 | 65.476 | 64.728 | 64.977 | 65.060 | 64.158 |
| planted F1 (%) | 51.619 | 51.067 | 50.163 | 50.748 | 50.659 | 49.379 |

- 耗时 4212.8s；峰值显存 224.6/292.0 MB；block_confusions 21619 行、scg_block_summary 4989 行、bins 4 档
