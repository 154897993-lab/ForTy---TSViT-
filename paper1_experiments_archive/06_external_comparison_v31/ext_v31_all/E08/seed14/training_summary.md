# TSViT-DualSup 训练报告（20k seed=20261114）

- 生成时间（UTC）：2026-12-19T00:17:54Z；主机：ip-172-31-17-24；patch=8
- 合规：`split=validation`、`official_test_accessed=false`、`test_20148_accessed=false`、`pastis_test_accessed=false`
- 协议：25 轮 × 625 步 = 15625 步；eff_bs=32（micro bs=8×grad_accum=4）；AdamW 5e-4→5e-6 wd=0.01 warmup 3ep+cosine；BF16；clip=1.0；无阶段二
- 损失：`CE_V(p_clean,y) + CE_V(p_cloud,y)`；官方 DeepSatModels commit `53e655936be088522ec419b3ead38684c20ae1ec`
- 耗时 18266.4s；峰值显存 2392.2/2562.0 MB；params=1182144

| epoch | full val_19661 S0 forest macro F1 (%) |
|---:|---:|
| 23 | 65.1402 |
| 24 | 65.2291 |
| 25 | 65.2194 |

- 末三轮选模：epoch **24**, S0=65.2291%；`best.pt` SHA-256 `622096952b88640aa26c28a4cc593f285a1156ff0d572835bd63652e6e1ca00b`
