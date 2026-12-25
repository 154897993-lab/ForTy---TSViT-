# E01_seed13 Cloud Dual-BN 全量 F 评测报告

- 生成时间（UTC）：2026-12-19T01:56:30Z；checkpoint `/home/ubuntu/paper1-v72/ext_v31_all/E01/seed13/best.pt`
- checkpoint SHA-256：`afb5167d53af2b36fad7e79f5108a41460de5a78757d0a97e682f73b771ce2c1`；group=Cloud-DualBN seed=20261113 epoch=25
- 合规：`split=validation`、`official_test_accessed=false`、`test_20148_accessed=false`、`pastis_test_accessed=false`
- 推理红线：主结果全场景固定走 `clean_bn`；附表全场景固定走 `cloud_bn`；不按真值场景切换

| 分支 | S0 | S1 | S2 | S3 | F_cloud | SCG |
|---|---:|---:|---:|---:|---:|---:|
| clean_bn (main) | 70.312 | 69.551 | 68.719 | 68.644 | 68.971 | 65.100 |
| cloud_bn (suppl) | 70.285 | 69.941 | 69.521 | 69.391 | 69.618 | 65.808 |

| 分支 | planted F1 S0 | planted F1 S1 | planted F1 S2 | planted F1 S3 | planted F1 F_cloud | planted F1 SCG |
|---|---:|---:|---:|---:|---:|---:|
| clean_bn (main) | 55.889 | 54.886 | 53.674 | 53.597 | 54.052 | 49.665 |
| cloud_bn (suppl) | 55.424 | 55.052 | 54.398 | 54.133 | 54.528 | 50.388 |

- 耗时 4609.0s；峰值显存 119.0/152.0 MB
