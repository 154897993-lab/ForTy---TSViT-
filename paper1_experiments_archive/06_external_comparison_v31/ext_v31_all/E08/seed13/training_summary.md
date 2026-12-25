# TSViT-DualSup 训练报告（20k seed=20261113）

- 生成时间（UTC）：2026-12-19T06:52:52Z；主机：ip-172-31-29-120；patch=8
- 合规：`split=validation`、`official_test_accessed=false`、`test_20148_accessed=false`、`pastis_test_accessed=false`
- 协议：25 轮 × 625 步 = 15625 步；eff_bs=32（micro bs=8×grad_accum=4）；AdamW 5e-4→5e-6 wd=0.01 warmup 3ep+cosine；BF16；clip=1.0；无阶段二
- 损失：`CE_V(p_clean,y) + CE_V(p_cloud,y)`；官方 DeepSatModels commit `53e655936be088522ec419b3ead38684c20ae1ec`
- 耗时 17747.3s；峰值显存 2392.2/2562.0 MB；params=1182144

| epoch | full val_19661 S0 forest macro F1 (%) |
|---:|---:|
| 23 | 65.2587 |
| 24 | 65.2815 |
| 25 | 65.2590 |

- 末三轮选模：epoch **24**, S0=65.2815%；`best.pt` SHA-256 `5a47f9f8c3c3e13ec6495000c413125b368c642fb8dfe243d0c8b40a66780be9`
