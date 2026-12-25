# A15 标准 F 全量评测报告

- 生成时间（UTC）：2026-12-19T22:15:50Z；checkpoint `/home/ubuntu/paper1-v72/ext_v31_ocm_r/weights/A15/best.pt`
- checkpoint SHA-256：`aa2c6d74cbfce9045035f0067aed244a20e20275c40e069dcd6654bad323c54d`；group=A seed=20261115 epoch=23
- 合规：`split=validation`、`official_test_accessed=false`、`test_20148_accessed=false`

| 指标 | S0 | S1 | S2 | S3 | F_cloud | SCG |
|---|---:|---:|---:|---:|---:|---:|
| forest macro F1 (%) | 70.162 | 50.903 | 31.498 | 44.912 | 42.438 | 36.438 |
| planted F1 (%) | 55.776 | 33.505 | 14.065 | 26.816 | 24.795 | 16.696 |

- 耗时 1946.8s；峰值显存 106.1/134.0 MB；block_confusions 21,619 行、scg_block_summary 4,989 行、bins 4 档
