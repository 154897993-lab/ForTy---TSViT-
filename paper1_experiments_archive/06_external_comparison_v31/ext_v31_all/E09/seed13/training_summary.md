# TSViT-CAC-LN 训练报告（20k seed=20261113）

- 生成时间（UTC）：2026-12-18T18:01:49Z；主机：ip-172-31-17-24；patch=8
- 合规：`split=validation`、`official_test_accessed=false`、`test_20148_accessed=false`、`pastis_test_accessed=false`
- 协议：25 轮 × 625 步 = 15625 步；eff_bs=32（micro bs=8×grad_accum=4）；AdamW 5e-4→5e-6 wd=0.01 warmup 3ep+cosine；BF16；clip=1.0；无阶段二
- 损失：`CE_V(p_c,y) + 0.2*CE_V(p_h,y) + 1.0*KL_V(sg(p_c)||p_h)`；官方 DeepSatModels commit `53e655936be088522ec419b3ead38684c20ae1ec`
- 耗时 18335.7s；峰值显存 2392.2/2564.0 MB；params=1182144

| epoch | full val_19661 S0 forest macro F1 (%) |
|---:|---:|
| 23 | 65.5825 |
| 24 | 65.5523 |
| 25 | 65.6461 |

- 末三轮选模：epoch **25**, S0=65.6461%；`best.pt` SHA-256 `4b716b1015d33033f1d8d7a16f8b3b6531ef98df5d6a142fbf888ec2605b202e`
