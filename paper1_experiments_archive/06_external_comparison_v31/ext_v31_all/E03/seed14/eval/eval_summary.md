# E03_seed14 标准 F 全量评测报告

- 生成时间（UTC）：2026-12-18T00:58:37Z；checkpoint `/home/ubuntu/paper1-v72/ext_v31_all/E03/seed14/best.pt`
- checkpoint SHA-256：`28681ddae8650d47d82b4d8b29affbd8c36e55c230731e8ee7dd1af58df22f3f`；group=Cloud-JSD seed=20261114 epoch=24
- 合规：`split=validation`、`official_test_accessed=false`、`test_20148_accessed=false`

| 指标 | S0 | S1 | S2 | S3 | F_cloud | SCG |
|---|---:|---:|---:|---:|---:|---:|
| forest macro F1 (%) | 61.267 | 60.754 | 60.179 | 60.064 | 60.332 | 57.229 |
| planted F1 (%) | 39.362 | 38.753 | 37.949 | 37.585 | 38.096 | 35.763 |

- 耗时 4189.9s；峰值显存 106.1/130.0 MB；block_confusions 21,619 行、scg_block_summary 4,989 行、bins 4 档
