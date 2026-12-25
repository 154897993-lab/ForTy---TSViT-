# TSViT-DualSup 训练报告（20k seed=20261115）

- 生成时间（UTC）：2026-12-18T23:56:15Z；主机：ip-172-31-22-176；patch=8
- 合规：`split=validation`、`official_test_accessed=false`、`test_20148_accessed=false`、`pastis_test_accessed=false`
- 协议：25 轮 × 625 步 = 15625 步；eff_bs=32（micro bs=8×grad_accum=4）；AdamW 5e-4→5e-6 wd=0.01 warmup 3ep+cosine；BF16；clip=1.0；无阶段二
- 损失：`CE_V(p_clean,y) + CE_V(p_cloud,y)`；官方 DeepSatModels commit `53e655936be088522ec419b3ead38684c20ae1ec`
- 耗时 18147.2s；峰值显存 2392.2/2562.0 MB；params=1182144

| epoch | full val_19661 S0 forest macro F1 (%) |
|---:|---:|
| 23 | 65.8547 |
| 24 | 65.8637 |
| 25 | 65.6428 |

- 末三轮选模：epoch **24**, S0=65.8637%；`best.pt` SHA-256 `81b744b233a72f1589b00ea8e7927b54ea2fb1382daea58912fad34dc6405266`
