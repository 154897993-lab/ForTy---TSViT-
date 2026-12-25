# Cloud-DualBN 训练报告（20k seed=20261114）

- 生成时间（UTC）：2026-12-18T11:40:07Z；主机：ip-172-31-22-176
- 合规：`split=validation`、`official_test_accessed=false`、`test_20148_accessed=false`、`pastis_test_accessed=false`
- 协议：25 轮，bs=32，Adam(1e-3→1e-5, warmup 1ep+cosine, wd=0)，clip=10，严格 float32（TF32 关闭）；steps=15625（预期 15625），params=1972488
- 耗时 16890.7s；峰值显存 1870.6/2636.0 MB

| epoch | full val_19661 S0 forest macro F1 (%) |
|---:|---:|
| 23 | 61.8497 |
| 24 | 62.1834 |
| 25 | 62.2841 |

- 末三轮选模：epoch **25**, S0=62.2841%；`best.pt` SHA-256 `c0214df5f810b063c3acc2c8d7eb0e73ca2a05f6d94c18a553fa1e4d86a6f7c2`
