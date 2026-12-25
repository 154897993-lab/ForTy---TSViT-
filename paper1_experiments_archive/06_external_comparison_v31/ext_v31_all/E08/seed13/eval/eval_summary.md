# E08_seed13 标准 F 全量评测报告（TSViT）

- 生成时间（UTC）：2026-12-19T08:02:23Z；checkpoint `/home/ubuntu/paper1-v72/ext_v31_all/E08/seed13/best.pt`
- checkpoint SHA-256：`5a47f9f8c3c3e13ec6495000c413125b368c642fb8dfe243d0c8b40a66780be9`；group=TSViT-DualSup seed=20261113 epoch=24
- 合规：`split=validation`、`official_test_accessed=false`、`test_20148_accessed=false`、`pastis_test_accessed=false`
- 推理：TSViTSeasonDense（patch=8，逐像素解包），单次前向，严格 float32（TF32 关闭），eval_batch_size=8

| 指标 | S0 | S1 | S2 | S3 | F_cloud | SCG |
|---|---:|---:|---:|---:|---:|---:|
| forest macro F1 (%) | 65.282 | 65.093 | 64.515 | 64.659 | 64.756 | 63.956 |
| planted F1 (%) | 50.904 | 50.596 | 49.645 | 49.955 | 50.065 | 49.086 |

- 耗时 4158.5s；峰值显存 224.6/292.0 MB；block_confusions 21619 行、scg_block_summary 4989 行、bins 4 档
