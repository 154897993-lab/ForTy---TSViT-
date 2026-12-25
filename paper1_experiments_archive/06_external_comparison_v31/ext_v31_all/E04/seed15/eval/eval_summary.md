# E04_seed15 标准 F 全量评测报告

- 生成时间（UTC）：2026-12-18T06:58:18Z；checkpoint `/home/ubuntu/paper1-v72/ext_v31_all/E04/seed15/best.pt`
- checkpoint SHA-256：`0062e304cab66fe5777a6cc08341cf853671a7abe5950757ff9784d6c9427b6c`；group=MT-sup seed=20261115 epoch=24
- 合规：`split=validation`、`official_test_accessed=false`、`test_20148_accessed=false`

| 指标 | S0 | S1 | S2 | S3 | F_cloud | SCG |
|---|---:|---:|---:|---:|---:|---:|
| forest macro F1 (%) | 61.700 | 60.393 | 58.765 | 59.431 | 59.530 | 58.009 |
| planted F1 (%) | 43.584 | 41.826 | 39.309 | 40.178 | 40.437 | 42.572 |

- 耗时 4204.0s；峰值显存 106.1/130.0 MB；block_confusions 21,619 行、scg_block_summary 4,989 行、bins 4 档
