# A+CloudAug 训练报告（20k seed=20261113）

- 生成时间（UTC）：2026-12-19T19:43:51Z；主机：ip-172-31-29-120
- 合规：`split=validation`、`official_test_accessed=false`、`test_20148_accessed=false`、`pastis_test_accessed=false`
- 协议：单视图 ForestUNet A，输入为 frozen `cloud_haze_v2.apply_training_cloud` 默认参数生成的单云视图，仅对云视图做 masked CE；无 clean 分支/KL/双 BN。25 轮，bs=32，Adam(1e-3→1e-5, warmup 1ep+cosine, wd=0)，clip=10，严格 float32（TF32 关闭）；steps=15625，params=1969544
- 耗时 16660.5s；峰值显存 1060.9/2044.0 MB

| epoch | full val_19661 S0 forest macro F1 (%) |
|---:|---:|
| 23 | 60.0928 |
| 24 | 60.0477 |
| 25 | 59.9720 |

- 末三轮选模：epoch **23**, S0=60.0928%；`best.pt` SHA-256 `002f5de9a4f44d5fe216ac2ed29cbb682bda704bf32fe05bc3c0c51c25894238`
