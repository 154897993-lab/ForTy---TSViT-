# E05_seed13 标准 F 全量评测报告

- 生成时间（UTC）：2026-12-17T13:42:38Z；checkpoint `/home/ubuntu/paper1-v72/ext_v31_all/E05/seed13/epoch_5.pt`
- checkpoint SHA-256：`5b46a54c3cd78308936bef3dc3b63c9949e195f69c5405c1efe3c349a06be098`；group=DualSup seed=20261113 epoch=5
- 合规：`split=validation`、`official_test_accessed=false`、`test_20148_accessed=false`

| 指标 | S0 | S1 | S2 | S3 | F_cloud | SCG |
|---|---:|---:|---:|---:|---:|---:|
| forest macro F1 (%) | 70.555 | 70.145 | 69.694 | 69.685 | 69.841 | 65.872 |
| planted F1 (%) | 56.758 | 56.085 | 55.340 | 55.327 | 55.584 | 50.586 |

- 耗时 4253.8s；峰值显存 106.1/130.0 MB；block_confusions 21,619 行、scg_block_summary 4,989 行、bins 4 档
