# E05_seed15 标准 F 全量评测报告

- 生成时间（UTC）：2026-12-17T13:03:54Z；checkpoint `/home/ubuntu/paper1-v72/ext_v31_all/E05/seed15/epoch_5.pt`
- checkpoint SHA-256：`0aa48f40d9f469a51bb4d30e6afda870db4aa28bdb67b7d4936f4fbee05250c6`；group=DualSup seed=20261115 epoch=5
- 合规：`split=validation`、`official_test_accessed=false`、`test_20148_accessed=false`

| 指标 | S0 | S1 | S2 | S3 | F_cloud | SCG |
|---|---:|---:|---:|---:|---:|---:|
| forest macro F1 (%) | 70.401 | 70.044 | 69.631 | 69.551 | 69.742 | 66.145 |
| planted F1 (%) | 55.978 | 55.389 | 54.813 | 54.681 | 54.961 | 51.026 |

- 耗时 4190.8s；峰值显存 106.1/130.0 MB；block_confusions 21,619 行、scg_block_summary 4,989 行、bins 4 档
