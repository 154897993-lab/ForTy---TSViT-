# Cloud-JSD 训练报告（20k seed=20261114）

- 生成时间（UTC）：2026-12-17T23:48:27Z；主机：ip-172-31-17-24
- 合规：`split=validation`、`official_test_accessed=false`、`test_20148_accessed=false`、`pastis_test_accessed=false`
- 协议：25 轮，bs=32，Adam(1e-3→1e-5, warmup 1ep+cosine, wd=0)，clip=10，严格 float32（TF32 关闭）；steps=15625（预期 15625），params=1969544
- 耗时 17101.6s；峰值显存 1877.9/2636.0 MB

| epoch | full val_19661 S0 forest macro F1 (%) |
|---:|---:|
| 23 | 61.0191 |
| 24 | 61.2666 |
| 25 | 61.0166 |

- 末三轮选模：epoch **24**, S0=61.2666%；`best.pt` SHA-256 `28681ddae8650d47d82b4d8b29affbd8c36e55c230731e8ee7dd1af58df22f3f`
