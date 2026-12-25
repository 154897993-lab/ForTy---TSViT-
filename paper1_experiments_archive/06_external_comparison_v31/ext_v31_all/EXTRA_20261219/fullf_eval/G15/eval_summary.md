# G15 标准 F 全量评测报告

- 生成时间（UTC）：2026-12-19T23:52:31Z；checkpoint `/home/ubuntu/paper1-v72/ext_v31_all/EXTRA_20261219/weights/G15/best.pt`
- checkpoint SHA-256：`0ee4405aa7231d5252a1f6923e10f7766eddf2ab40edea17202dc0b964fc7480`；group=G seed=20261115 epoch=23
- 合规：`split=validation`、`official_test_accessed=false`、`test_20148_accessed=false`

| 指标 | S0 | S1 | S2 | S3 | F_cloud | SCG |
|---|---:|---:|---:|---:|---:|---:|
| forest macro F1 (%) | 70.088 | 60.194 | 47.756 | 51.810 | 53.253 | 50.219 |
| planted F1 (%) | 55.870 | 43.120 | 26.552 | 32.514 | 34.062 | 29.993 |

- 耗时 1915.0s；峰值显存 106.1/134.0 MB；block_confusions 21,619 行、scg_block_summary 4,989 行、bins 4 档
