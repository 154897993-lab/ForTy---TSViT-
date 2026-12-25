# A13 标准 F 全量评测报告

- 生成时间（UTC）：2026-12-19T21:10:43Z；checkpoint `/home/ubuntu/paper1-v72/ext_v31_ocm_r/weights/A13/best.pt`
- checkpoint SHA-256：`85b61bb95665ae3a33ca4a67eb93a98fffc55611cbed0e9ac8061b642a100098`；group=A seed=20261113 epoch=24
- 合规：`split=validation`、`official_test_accessed=false`、`test_20148_accessed=false`

| 指标 | S0 | S1 | S2 | S3 | F_cloud | SCG |
|---|---:|---:|---:|---:|---:|---:|
| forest macro F1 (%) | 70.032 | 53.352 | 35.525 | 47.922 | 45.600 | 37.774 |
| planted F1 (%) | 55.697 | 35.782 | 17.290 | 31.220 | 28.097 | 17.514 |

- 耗时 1926.7s；峰值显存 106.1/134.0 MB；block_confusions 21,619 行、scg_block_summary 4,989 行、bins 4 档
