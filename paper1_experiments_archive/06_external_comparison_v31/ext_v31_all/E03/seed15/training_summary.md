# Cloud-JSD 训练报告（20k seed=20261115）

- 生成时间（UTC）：2026-12-18T05:44:34Z；主机：ip-172-31-17-24
- 合规：`split=validation`、`official_test_accessed=false`、`test_20148_accessed=false`、`pastis_test_accessed=false`
- 协议：25 轮，bs=32，Adam(1e-3→1e-5, warmup 1ep+cosine, wd=0)，clip=10，严格 float32（TF32 关闭）；steps=15625（预期 15625），params=1969544
- 耗时 17089.2s；峰值显存 1877.9/2636.0 MB

| epoch | full val_19661 S0 forest macro F1 (%) |
|---:|---:|
| 23 | 62.0787 |
| 24 | 61.4434 |
| 25 | 61.8813 |

- 末三轮选模：epoch **23**, S0=62.0787%；`best.pt` SHA-256 `996ab65e16e77095cb1f836553eecbc2e0fc57daee4073206d97fc90c56734d5`
