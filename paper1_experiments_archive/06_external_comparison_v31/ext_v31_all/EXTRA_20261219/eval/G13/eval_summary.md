# G13 标准 F 全量评测报告（Q01f 重跑验证）

- 生成时间（UTC）：2026-12-19T15:03:41Z；checkpoint `/home/ubuntu/paper1-v72/ext_v31_all/EXTRA_20261219/weights/G13/best.pt`
- checkpoint SHA-256：`8883df593dca09d7a83a3b2d9c07f8c62d156b6e69936ef55351c7bc8932a21c`；group=G seed=20261113 epoch=24
- 合规：`split=validation`、`official_test_accessed=false`、`test_20148_accessed=false`

| 指标 | S0 | S1 | S2 | S3 | F_cloud | SCG |
|---|---:|---:|---:|---:|---:|---:|
| forest macro F1 (%) | 69.0929 | 56.0428 | 41.4287 | 49.2775 | 48.9163 | 43.0669 |
| planted F1 (%) | 54.2255 | 37.4125 | 20.1165 | 30.0707 | 29.1999 | 23.3920 |

- 耗时 4919.6s；block_confusions 21,619 行、scg_block_summary 4,989 行
