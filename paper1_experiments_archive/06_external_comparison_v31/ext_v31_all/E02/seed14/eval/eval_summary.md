# E02_seed14 Cloud Dual-BN 全量 F 评测报告

- 生成时间（UTC）：2026-12-18T12:55:37Z；checkpoint `/home/ubuntu/paper1-v72/ext_v31_all/E02/seed14/best.pt`
- checkpoint SHA-256：`c0214df5f810b063c3acc2c8d7eb0e73ca2a05f6d94c18a553fa1e4d86a6f7c2`；group=Cloud-DualBN seed=20261114 epoch=25
- 合规：`split=validation`、`official_test_accessed=false`、`test_20148_accessed=false`、`pastis_test_accessed=false`
- 推理红线：主结果全场景固定走 `clean_bn`；附表全场景固定走 `cloud_bn`；不按真值场景切换

| 分支 | S0 | S1 | S2 | S3 | F_cloud | SCG |
|---|---:|---:|---:|---:|---:|---:|
| clean_bn (main) | 62.284 | 60.839 | 59.238 | 59.348 | 59.808 | 56.485 |
| cloud_bn (suppl) | 62.164 | 61.574 | 60.891 | 60.840 | 61.102 | 58.098 |

| 分支 | planted F1 S0 | planted F1 S1 | planted F1 S2 | planted F1 S3 | planted F1 F_cloud | planted F1 SCG |
|---|---:|---:|---:|---:|---:|---:|
| clean_bn (main) | 41.140 | 38.979 | 35.890 | 36.035 | 36.968 | 32.763 |
| cloud_bn (suppl) | 41.453 | 40.865 | 39.782 | 39.545 | 40.064 | 37.322 |

- 耗时 4518.6s；峰值显存 119.0/152.0 MB
