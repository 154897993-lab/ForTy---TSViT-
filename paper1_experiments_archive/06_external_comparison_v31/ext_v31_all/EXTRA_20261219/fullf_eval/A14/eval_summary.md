# A14 标准 F 全量评测报告

- 生成时间（UTC）：2026-12-19T21:43:17Z；checkpoint `/home/ubuntu/paper1-v72/ext_v31_ocm_r/weights/A14/best.pt`
- checkpoint SHA-256：`ab4985d937aa743f9309ef115526c1e0c42298a60a65babbdab1c04eec7a61f2`；group=A seed=20261114 epoch=25
- 合规：`split=validation`、`official_test_accessed=false`、`test_20148_accessed=false`

| 指标 | S0 | S1 | S2 | S3 | F_cloud | SCG |
|---|---:|---:|---:|---:|---:|---:|
| forest macro F1 (%) | 70.110 | 56.262 | 41.969 | 49.322 | 49.184 | 45.123 |
| planted F1 (%) | 55.362 | 36.720 | 19.136 | 29.451 | 28.435 | 21.074 |

- 耗时 1945.3s；峰值显存 106.1/134.0 MB；block_confusions 21,619 行、scg_block_summary 4,989 行、bins 4 档
