# MT-sup 训练报告（20k seed=20261115）

- 生成时间（UTC）：2026-12-18T05:48:00Z；主机：ip-172-31-22-176
- 合规：`split=validation`、`official_test_accessed=false`、`test_20148_accessed=false`、`pastis_test_accessed=false`
- 协议：25 轮，bs=32，Adam(1e-3→1e-5, warmup 1ep+cosine, wd=0)，clip=10，严格 float32（TF32 关闭）；steps=15625（预期 15625），params=1969544
- 耗时 17212.5s；峰值显存 2761.7/3692.0 MB

| epoch | full val_19661 S0 forest macro F1 (%) |
|---:|---:|
| 23 | 61.6909 |
| 24 | 61.6999 |
| 25 | 61.4862 |

- 末三轮选模：epoch **24**, S0=61.6999%；`best.pt` SHA-256 `0062e304cab66fe5777a6cc08341cf853671a7abe5950757ff9784d6c9427b6c`
