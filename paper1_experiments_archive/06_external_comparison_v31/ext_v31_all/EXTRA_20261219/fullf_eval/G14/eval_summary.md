# G14 标准 F 全量评测报告

- 生成时间（UTC）：2026-12-19T23:20:21Z；checkpoint `/home/ubuntu/paper1-v72/ext_v31_all/EXTRA_20261219/weights/G14/best.pt`
- checkpoint SHA-256：`1a50c5aea857c5a762ea0322a79211bf431c243f378c8f096d1b0d92392a92ee`；group=G seed=20261114 epoch=24
- 合规：`split=validation`、`official_test_accessed=false`、`test_20148_accessed=false`

| 指标 | S0 | S1 | S2 | S3 | F_cloud | SCG |
|---|---:|---:|---:|---:|---:|---:|
| forest macro F1 (%) | 69.993 | 60.790 | 48.489 | 52.468 | 53.916 | 50.738 |
| planted F1 (%) | 55.989 | 45.560 | 30.322 | 36.541 | 37.474 | 33.908 |

- 耗时 1905.7s；峰值显存 106.1/134.0 MB；block_confusions 21,619 行、scg_block_summary 4,989 行、bins 4 档
