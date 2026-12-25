# CAC*15（seed 20261115）交接单

- 生成时间（UTC）：2026-12-13T01:16:44Z
- stage1：`epoch_25.pt` SHA `aa73e192fe0a8242180920fb5bbc2020bc5cc5f58ed8f05b0ad64f3a4fb19c49`；`best.pt`（epoch 24）SHA `53b9165c1dda00d5aaabffc5d5507e312274d28b4d14d89664f790b9e1e2605a`
- stage2：`epoch_5.pt` SHA `cfd4e280d9a08eb750480785df4c4463b6419f1d7b9c2598aa3dc22d9bf360e7`；锚点 `A15/best.pt`（epoch 23）SHA `aa2c6d74cbfce9045035f0067aed244a20e20275c40e069dcd6654bad323c54d`
- 评测（全量 val_19661）：S0 **70.081%**、S1 69.594%、S2 68.860%、S3 68.719%、F_cloud **69.058%**、SCG **64.187%**（4989 blocks）
- 采样：cov U(0.20,0.65) + alpha {0.35,0.60,0.85}，粒度 per_sample；引擎 SHA `19b34161…`
- `split=validation`，`official_test_accessed=false`
