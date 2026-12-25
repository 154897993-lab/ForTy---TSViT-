# E07 报告：TSViT-A（20k seed 20261113，固定 25 轮 / 15,625 步，BF16）

- 生成时间（UTC）：2026-12-17T05:31:04Z；主机：ip-172-31-29-120；patch=8
- 合规：`split=validation`、`official_test_accessed=false`、`test_20148_accessed=false`
- 协议：eff_bs=32（micro bs=8×grad_accum=4），25 轮 × 625 步 = 15625 步；AdamW lr=5e-4→5e-6 wd=0.01 warmup 3ep+cosine；BF16；grad clip 1.0；无阶段二
- 模型：官方 DeepSatModels TSViTdense 架构（commit `53e655936be088522ec419b3ead38684c20ae1ec`），仅日期编码替换为固定四季 nn.Embedding(4,128)；params=1182144；耗时 4.16 h

| epoch | S0 forest macro F1 (%) | planted F1 (%) | mIoU (%) | macro F1 (%) |
|---:|---:|---:|---:|---:|
| 21 | 64.3757 | 51.1147 | 58.4587 | 72.6957 |
| 22 | 65.3434 | 52.0111 | 58.8443 | 73.0619 |
| 23 | 65.0926 | 51.6873 | 58.6995 | 72.9285 |
| 24 | 64.7995 | 50.7927 | 58.7544 | 72.9395 |
| 25 | 65.0433 | 51.3021 | 58.8460 | 73.0327 |

- ep21–25 线性斜率 s = **+0.0791 pp/轮**；末三轮最高选模 epoch=23，S0=65.0926%；门禁建议：**GREEN**（需你方书面签发 `TSVIT_GATE_RELEASED` 后 E08/E09 才可启动）
- 峰值显存 allocated 1269.7 MB / reserved 1420.0 MB

