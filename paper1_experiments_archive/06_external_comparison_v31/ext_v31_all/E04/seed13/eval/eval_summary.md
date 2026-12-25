# E04_seed13 标准 F 全量评测报告

- 生成时间（UTC）：2026-12-17T19:01:31Z；checkpoint `/home/ubuntu/paper1-v72/ext_v31_all/E04/seed13/best.pt`
- checkpoint SHA-256：`67e60c5877c06087480adfddc421c76d2c4a3132881ba665260d768b01d05ab4`；group=MT-sup seed=20261113 epoch=24
- 合规：`split=validation`、`official_test_accessed=false`、`test_20148_accessed=false`

| 指标 | S0 | S1 | S2 | S3 | F_cloud | SCG |
|---|---:|---:|---:|---:|---:|---:|
| forest macro F1 (%) | 59.560 | 58.680 | 57.603 | 57.960 | 58.081 | 54.341 |
| planted F1 (%) | 38.903 | 36.829 | 34.268 | 35.854 | 35.650 | 30.615 |

- 耗时 4135.2s；峰值显存 106.1/130.0 MB；block_confusions 21,619 行、scg_block_summary 4,989 行、bins 4 档
