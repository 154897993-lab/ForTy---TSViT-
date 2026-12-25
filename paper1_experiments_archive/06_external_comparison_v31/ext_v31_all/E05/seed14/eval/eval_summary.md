# E05_seed14 标准 F 全量评测报告

- 生成时间（UTC）：2026-12-17T13:04:23Z；checkpoint `/home/ubuntu/paper1-v72/ext_v31_all/E05/seed14/epoch_5.pt`
- checkpoint SHA-256：`b33a7894c61dec81a3e5ceed2f6d398c868260579c657d181aae9843f57466f5`；group=DualSup seed=20261114 epoch=5
- 合规：`split=validation`、`official_test_accessed=false`、`test_20148_accessed=false`

| 指标 | S0 | S1 | S2 | S3 | F_cloud | SCG |
|---|---:|---:|---:|---:|---:|---:|
| forest macro F1 (%) | 69.525 | 69.060 | 68.530 | 68.448 | 68.680 | 63.371 |
| planted F1 (%) | 54.060 | 53.362 | 52.606 | 52.457 | 52.808 | 45.614 |

- 耗时 4169.8s；峰值显存 106.1/130.0 MB；block_confusions 21,619 行、scg_block_summary 4,989 行、bins 4 档
