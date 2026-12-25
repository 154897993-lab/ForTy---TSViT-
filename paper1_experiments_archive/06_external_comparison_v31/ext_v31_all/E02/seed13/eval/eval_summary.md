# E02_seed13 Cloud Dual-BN 全量 F 评测报告

- 生成时间（UTC）：2026-12-18T12:55:46Z；checkpoint `/home/ubuntu/paper1-v72/ext_v31_all/E02/seed13/best.pt`
- checkpoint SHA-256：`2771fb39ba35ebd829ff725e54521d3dfe74a4620c2fd1189324d97c593f3110`；group=Cloud-DualBN seed=20261113 epoch=23
- 合规：`split=validation`、`official_test_accessed=false`、`test_20148_accessed=false`、`pastis_test_accessed=false`
- 推理红线：主结果全场景固定走 `clean_bn`；附表全场景固定走 `cloud_bn`；不按真值场景切换

| 分支 | S0 | S1 | S2 | S3 | F_cloud | SCG |
|---|---:|---:|---:|---:|---:|---:|
| clean_bn (main) | 62.408 | 60.889 | 58.980 | 59.390 | 59.753 | 53.650 |
| cloud_bn (suppl) | 62.071 | 61.748 | 61.113 | 61.033 | 61.298 | 55.699 |

| 分支 | planted F1 S0 | planted F1 S1 | planted F1 S2 | planted F1 S3 | planted F1 F_cloud | planted F1 SCG |
|---|---:|---:|---:|---:|---:|---:|
| clean_bn (main) | 42.906 | 41.130 | 38.418 | 39.288 | 39.612 | 27.704 |
| cloud_bn (suppl) | 41.594 | 41.762 | 41.371 | 41.089 | 41.407 | 31.079 |

- 耗时 4572.4s；峰值显存 119.0/152.0 MB
