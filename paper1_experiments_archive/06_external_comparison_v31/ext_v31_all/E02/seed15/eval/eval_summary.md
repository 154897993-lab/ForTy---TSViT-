# E02_seed15 Cloud Dual-BN 全量 F 评测报告

- 生成时间（UTC）：2026-12-18T18:53:42Z；checkpoint `/home/ubuntu/paper1-v72/ext_v31_all/E02/seed15/best.pt`
- checkpoint SHA-256：`1ca84f33f9532534623bf9c7d50e348a25939d84db107749d09cc3bd329b4450`；group=Cloud-DualBN seed=20261115 epoch=25
- 合规：`split=validation`、`official_test_accessed=false`、`test_20148_accessed=false`、`pastis_test_accessed=false`
- 推理红线：主结果全场景固定走 `clean_bn`；附表全场景固定走 `cloud_bn`；不按真值场景切换

| 分支 | S0 | S1 | S2 | S3 | F_cloud | SCG |
|---|---:|---:|---:|---:|---:|---:|
| clean_bn (main) | 63.114 | 61.200 | 58.745 | 59.438 | 59.794 | 56.958 |
| cloud_bn (suppl) | 63.543 | 62.957 | 62.172 | 62.168 | 62.432 | 60.031 |

| 分支 | planted F1 S0 | planted F1 S1 | planted F1 S2 | planted F1 S3 | planted F1 F_cloud | planted F1 SCG |
|---|---:|---:|---:|---:|---:|---:|
| clean_bn (main) | 43.426 | 40.303 | 35.371 | 36.971 | 37.548 | 36.943 |
| cloud_bn (suppl) | 45.007 | 44.423 | 43.360 | 43.431 | 43.738 | 43.366 |

- 耗时 4540.1s；峰值显存 119.0/152.0 MB
