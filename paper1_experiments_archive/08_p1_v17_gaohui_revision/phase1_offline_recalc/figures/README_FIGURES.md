# Phase 1 纯 160K 图件数据说明

本目录为 Phase 1 图件输出位置。按执行指令书与运行环境约束（仅 Python 标准库 + numpy，未使用/安装 matplotlib 等绘图库），Phase 1 交付的是**纯 160K 图件数据表**（全精度 CSV），位于 `../tables/`：

- Fig 4a/b 曲线数据：`../tables/p01_fig4_curves_160k.csv`（55 行：5 家族 × coverage 0.2/0.4/0.6/0.8 的 S3；5 家族 × alpha 0.25…0.9 的 F_cloud；均含 `_pct` 与 `_pp` 全精度，已与 `T/forty/coverage` 原始文件回查，最大差 0）。
- Fig 4c 网格数据：`../tables/p01_fig4_grid_160k.csv`（28 个 4×7 格 = 3 个 CACstar 对 `ForTy_grid.csv` 84 行的 S3 均值；已核对全部 anchor/curve/heatmap 行，cloud_seed=20261201）。
- Fig 4d 云厚分档数据：`../tables/p01_fig4_bins_160k.csv`（7 法 × 4 档 = 28 行；n_pixels 与 `bins_by_seed.csv` 76 行核对一致；不含 20K/TSViT；M 为模拟/合成云强度分档，不当作真实云占比）。
- Fig 5 效率数据：`../tables/p01_fig5_latency_160k.csv`（仅 5 行 160K 模型；原 Fig 5a 的 20K TSViT 整组剔除；F_cloud 属 val_19661 诊断列，未混入 test）。

未在本目录生成 PDF/PNG 重绘图件：Phase 1 指令的任务交付物为上述全精度数据表；绘图复现留待 Phase 2 在允许的绘图环境中直接读取这些表。全部数据表校验和见 `../SHA256SUMS.json`。
