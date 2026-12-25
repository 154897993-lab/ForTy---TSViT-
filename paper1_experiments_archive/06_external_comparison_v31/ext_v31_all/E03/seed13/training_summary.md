# Cloud-JSD 训练报告（20k seed=20261113）

- 生成时间（UTC）：2026-12-17T17:52:29Z；主机：ip-172-31-17-24
- 合规：`split=validation`、`official_test_accessed=false`、`test_20148_accessed=false`、`pastis_test_accessed=false`
- 协议：25 轮，bs=32，Adam(1e-3→1e-5, warmup 1ep+cosine, wd=0)，clip=10，严格 float32（TF32 关闭）；steps=15625（预期 15625），params=1969544
- 耗时 17144.4s；峰值显存 1877.9/2636.0 MB

| epoch | full val_19661 S0 forest macro F1 (%) |
|---:|---:|
| 23 | 61.1423 |
| 24 | 60.6796 |
| 25 | 60.7969 |

- 末三轮选模：epoch **23**, S0=61.1423%；`best.pt` SHA-256 `392a7d86fa6dc69b2c7bf40540a038135f6aaedb1f9f23e3b6dd749790b31a6d`
