# MT-sup 训练报告（20k seed=20261114）

- 生成时间（UTC）：2026-12-17T23:51:00Z；主机：ip-172-31-22-176
- 合规：`split=validation`、`official_test_accessed=false`、`test_20148_accessed=false`、`pastis_test_accessed=false`
- 协议：25 轮，bs=32，Adam(1e-3→1e-5, warmup 1ep+cosine, wd=0)，clip=10，严格 float32（TF32 关闭）；steps=15625（预期 15625），params=1969544
- 耗时 17242.1s；峰值显存 2761.7/3692.0 MB

| epoch | full val_19661 S0 forest macro F1 (%) |
|---:|---:|
| 23 | 62.1155 |
| 24 | 59.8078 |
| 25 | 60.1338 |

- 末三轮选模：epoch **23**, S0=62.1155%；`best.pt` SHA-256 `df7c1103f5816d1d30b5c950659ad489b416b92c027f952c40dc981aa498a899`
