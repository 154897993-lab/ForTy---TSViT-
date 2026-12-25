# Cloud-DualBN 训练报告（20k seed=20261115）

- 生成时间（UTC）：2026-12-18T17:37:50Z；主机：ip-172-31-22-176
- 合规：`split=validation`、`official_test_accessed=false`、`test_20148_accessed=false`、`pastis_test_accessed=false`
- 协议：25 轮，bs=32，Adam(1e-3→1e-5, warmup 1ep+cosine, wd=0)，clip=10，严格 float32（TF32 关闭）；steps=15625（预期 15625），params=1972488
- 耗时 16910.9s；峰值显存 1870.6/2636.0 MB

| epoch | full val_19661 S0 forest macro F1 (%) |
|---:|---:|
| 23 | 63.0827 |
| 24 | 62.8613 |
| 25 | 63.1145 |

- 末三轮选模：epoch **25**, S0=63.1145%；`best.pt` SHA-256 `1ca84f33f9532534623bf9c7d50e348a25939d84db107749d09cc3bd329b4450`
