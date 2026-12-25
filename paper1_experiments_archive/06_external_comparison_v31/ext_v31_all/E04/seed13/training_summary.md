# MT-sup 训练报告（20k seed=20261113）

- 生成时间（UTC）：2026-12-17T17:52:13Z；主机：ip-172-31-22-176
- 合规：`split=validation`、`official_test_accessed=false`、`test_20148_accessed=false`、`pastis_test_accessed=false`
- 协议：25 轮，bs=32，Adam(1e-3→1e-5, warmup 1ep+cosine, wd=0)，clip=10，严格 float32（TF32 关闭）；steps=15625（预期 15625），params=1969544
- 耗时 17217.2s；峰值显存 2761.7/3692.0 MB

| epoch | full val_19661 S0 forest macro F1 (%) |
|---:|---:|
| 23 | 58.2304 |
| 24 | 59.5604 |
| 25 | 56.2180 |

- 末三轮选模：epoch **24**, S0=59.5604%；`best.pt` SHA-256 `67e60c5877c06087480adfddc421c76d2c4a3132881ba665260d768b01d05ab4`
