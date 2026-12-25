# Cloud-DualBN 训练报告（20k seed=20261113）

- 生成时间（UTC）：2026-12-18T11:39:19Z；主机：ip-172-31-17-24
- 合规：`split=validation`、`official_test_accessed=false`、`test_20148_accessed=false`、`pastis_test_accessed=false`
- 协议：25 轮，bs=32，Adam(1e-3→1e-5, warmup 1ep+cosine, wd=0)，clip=10，严格 float32（TF32 关闭）；steps=15625（预期 15625），params=1972488
- 耗时 17068.4s；峰值显存 1870.6/2636.0 MB

| epoch | full val_19661 S0 forest macro F1 (%) |
|---:|---:|
| 23 | 62.4080 |
| 24 | 61.4775 |
| 25 | 62.1260 |

- 末三轮选模：epoch **23**, S0=62.4080%；`best.pt` SHA-256 `2771fb39ba35ebd829ff725e54521d3dfe74a4620c2fd1189324d97c593f3110`
