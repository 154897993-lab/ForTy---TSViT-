# E03_seed13 标准 F 全量评测报告

- 生成时间（UTC）：2026-12-17T19:02:41Z；checkpoint `/home/ubuntu/paper1-v72/ext_v31_all/E03/seed13/best.pt`
- checkpoint SHA-256：`392a7d86fa6dc69b2c7bf40540a038135f6aaedb1f9f23e3b6dd749790b31a6d`；group=Cloud-JSD seed=20261113 epoch=23
- 合规：`split=validation`、`official_test_accessed=false`、`test_20148_accessed=false`

| 指标 | S0 | S1 | S2 | S3 | F_cloud | SCG |
|---|---:|---:|---:|---:|---:|---:|
| forest macro F1 (%) | 61.142 | 60.492 | 59.715 | 59.710 | 59.972 | 57.022 |
| planted F1 (%) | 38.881 | 38.378 | 37.420 | 37.305 | 37.701 | 36.032 |

- 耗时 4195.3s；峰值显存 106.1/130.0 MB；block_confusions 21,619 行、scg_block_summary 4,989 行、bins 4 档
