# E04_seed14 标准 F 全量评测报告

- 生成时间（UTC）：2026-12-18T01:00:41Z；checkpoint `/home/ubuntu/paper1-v72/ext_v31_all/E04/seed14/best.pt`
- checkpoint SHA-256：`df7c1103f5816d1d30b5c950659ad489b416b92c027f952c40dc981aa498a899`；group=MT-sup seed=20261114 epoch=23
- 合规：`split=validation`、`official_test_accessed=false`、`test_20148_accessed=false`

| 指标 | S0 | S1 | S2 | S3 | F_cloud | SCG |
|---|---:|---:|---:|---:|---:|---:|
| forest macro F1 (%) | 62.115 | 60.901 | 59.413 | 59.721 | 60.012 | 52.889 |
| planted F1 (%) | 45.311 | 43.362 | 40.897 | 41.232 | 41.830 | 34.649 |

- 耗时 4167.7s；峰值显存 106.1/130.0 MB；block_confusions 21,619 行、scg_block_summary 4,989 行、bins 4 档
