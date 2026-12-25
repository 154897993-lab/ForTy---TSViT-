# E03_seed15 标准 F 全量评测报告

- 生成时间（UTC）：2026-12-18T06:54:44Z；checkpoint `/home/ubuntu/paper1-v72/ext_v31_all/E03/seed15/best.pt`
- checkpoint SHA-256：`996ab65e16e77095cb1f836553eecbc2e0fc57daee4073206d97fc90c56734d5`；group=Cloud-JSD seed=20261115 epoch=23
- 合规：`split=validation`、`official_test_accessed=false`、`test_20148_accessed=false`

| 指标 | S0 | S1 | S2 | S3 | F_cloud | SCG |
|---|---:|---:|---:|---:|---:|---:|
| forest macro F1 (%) | 62.079 | 61.342 | 60.355 | 60.047 | 60.581 | 58.860 |
| planted F1 (%) | 42.106 | 40.834 | 38.750 | 37.827 | 39.137 | 38.062 |

- 耗时 4192.7s；峰值显存 106.1/130.0 MB；block_confusions 21,619 行、scg_block_summary 4,989 行、bins 4 档
