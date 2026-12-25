# A+CloudAug_s13 标准 F 全量评测报告

- 生成时间（UTC）：2026-12-19T20:38:12Z；checkpoint `/opt/dlami/nvme/ext_v31_all/EXTRA_20261219/train/A_CloudAug_s13/best.pt`
- checkpoint SHA-256：`002f5de9a4f44d5fe216ac2ed29cbb682bda704bf32fe05bc3c0c51c25894238`；group=A-CloudAug seed=20261113 epoch=23
- 合规：`split=validation`、`official_test_accessed=false`、`test_20148_accessed=false`

| 指标 | S0 | S1 | S2 | S3 | F_cloud | SCG |
|---|---:|---:|---:|---:|---:|---:|
| forest macro F1 (%) | 60.093 | 59.564 | 58.789 | 58.949 | 59.101 | 56.226 |
| planted F1 (%) | 39.325 | 38.952 | 38.085 | 38.321 | 38.453 | 37.406 |

- 耗时 1932.1s；峰值显存 106.1/134.0 MB；block_confusions 21,619 行、scg_block_summary 4,989 行、bins 4 档
