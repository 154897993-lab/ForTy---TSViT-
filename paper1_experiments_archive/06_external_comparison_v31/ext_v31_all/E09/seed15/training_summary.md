# TSViT-CAC-LN 训练报告（20k seed=20261115）

- 生成时间（UTC）：2026-12-19T06:09:46Z；主机：ip-172-31-22-176；patch=8
- 合规：`split=validation`、`official_test_accessed=false`、`test_20148_accessed=false`、`pastis_test_accessed=false`
- 协议：25 轮 × 625 步 = 15625 步；eff_bs=32（micro bs=8×grad_accum=4）；AdamW 5e-4→5e-6 wd=0.01 warmup 3ep+cosine；BF16；clip=1.0；无阶段二
- 损失：`CE_V(p_c,y) + 0.2*CE_V(p_h,y) + 1.0*KL_V(sg(p_c)||p_h)`；官方 DeepSatModels commit `53e655936be088522ec419b3ead38684c20ae1ec`
- 耗时 18186.8s；峰值显存 2392.2/2564.0 MB；params=1182144

| epoch | full val_19661 S0 forest macro F1 (%) |
|---:|---:|
| 23 | 66.2077 |
| 24 | 66.1119 |
| 25 | 66.0660 |

- 末三轮选模：epoch **23**, S0=66.2077%；`best.pt` SHA-256 `33ab4c53a26db8979c74633ea8f698d56585b82c1561a69c2ca389acff63f9df`
