# G13 标准 F 全量评测报告

- 生成时间（UTC）：2026-12-19T22:48:29Z；checkpoint `/home/ubuntu/paper1-v72/ext_v31_all/EXTRA_20261219/weights/G13/best.pt`
- checkpoint SHA-256：`8883df593dca09d7a83a3b2d9c07f8c62d156b6e69936ef55351c7bc8932a21c`；group=G seed=20261113 epoch=24
- 合规：`split=validation`、`official_test_accessed=false`、`test_20148_accessed=false`

| 指标 | S0 | S1 | S2 | S3 | F_cloud | SCG |
|---|---:|---:|---:|---:|---:|---:|
| forest macro F1 (%) | 69.093 | 56.043 | 41.429 | 49.277 | 48.916 | 43.067 |
| planted F1 (%) | 54.226 | 37.412 | 20.117 | 30.071 | 29.200 | 23.392 |

- 耗时 1953.1s；峰值显存 106.1/134.0 MB；block_confusions 21,619 行、scg_block_summary 4,989 行、bins 4 档
