# Cloud-DualBN 训练报告（160k seed=20261113）

- 生成时间（UTC）：2026-12-19T00:39:24Z；主机：ip-172-31-29-120
- 合规：`split=validation`、`official_test_accessed=false`、`test_20148_accessed=false`、`pastis_test_accessed=false`
- 协议：25 轮，bs=32，Adam(1e-3→1e-5, warmup 1ep+cosine, wd=0)，clip=10，严格 float32（TF32 关闭）；steps=125150（预期 125150），params=1972488
- 耗时 125744.5s；峰值显存 1871.4/2636.0 MB

| epoch | full val_19661 S0 forest macro F1 (%) |
|---:|---:|
| 23 | 69.8712 |
| 24 | 70.2936 |
| 25 | 70.3117 |

- 末三轮选模：epoch **25**, S0=70.3117%；`best.pt` SHA-256 `afb5167d53af2b36fad7e79f5108a41460de5a78757d0a97e682f73b771ce2c1`
