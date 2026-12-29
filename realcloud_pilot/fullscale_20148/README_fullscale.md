# ForTy `test_20148` 全量真实有云工程化扩展流水线

本目录（`fullscale_20148/`）将 20-patch 试点已验证的链路工程化扩展至全量官方 `test_20148`（或分层抽取的 2,000–4,000 块核心三类森林 patch），专为 **AWS `us-west-2`（与 Earth Search S3 桶同区、免跨区流量费）** 设计。

## 一、四阶段脚本一览

| 阶段 | 脚本 | 核心能力 | 预计耗时（AWS `us-west-2`） |
| :---: | :--- | :--- | :---: |
| **Stage A** | `stageA_index_test20148.py` | 只读遍历全部 `test-*.tfrecord`（支持本地与 `gs://`），提取 `id/lat/lon/block_id_100km` 与三类森林像素计数，支持 `--forest-only --sample-n 3000` 空间块分层抽样 | ~5 分钟 |
| **Stage B** | `stageB_block_stac_scl.py` | 按 `100 km`（`1°×1°`）空间块聚合 STAC 查询（请求量降 10–15×），64 并发读取 1.28 km 远程 `SCL.tif`，按块断点续跑，自动分离输出 Exp 1（2020 主表）、Exp 2（2019/2021 补缺）、晴空单景对照与 Exp 4（四季全云子集） | ~15–25 分钟 |
| **Stage C** | `stageC_download_ocm_crosscheck.py` | 16 并发下载 10 波段 `(10,128,128)` + `SCL`，强制锁定 **`omnicloudmask==1.8.1`** 做双掩膜交叉核对（输出 SCL vs OCM 云 IoU 与审阅 CSV） | ~30–50 分钟（3k patch） |
| **Stage D** | `stageD_eval_4exps_frozen.py` | 只读加载 12 个冻结 160k 权重（`Clear-Only / DualSup / DualSup-30ep / CAC-2Stage × 3 seeds`），校验权重与 `cloud_haze_v2` SHA-256，执行 4 组评测并计算 patch 级 + `100 km` 块级 5,000 次配对 Bootstrap 95% CI | ~1–2 GPU·h |

## 二、AWS 一键运行

```bash
pip install numpy pandas requests pyproj tifffile scipy tensorflow torch omnicloudmask==1.8.1
bash run_aws_fullscale.sh "/data/forty_v1/test-*.tfrecord" "./run_20148" 3000 64
```

## 三、如何推送到 GitHub 仓库 `154897993-lab/ForTy---TSViT-`

运行 `python prepare_github_staging.py` 会自动在 `github_push_pack/realcloud_pilot/` 生成轻量化、去除了大体积 `.npz` 与原始 STAC 缓存的推送包（约 3.5 MB，含全部脚本、CSV、统计、图文对比 PNG、PDF/MD 报告与 `CHECKSUMS.sha256`）。刷新本机 GitHub 凭证后（`gh auth login -h github.com`），执行脚本输出的 4 行 `git` 命令即可推送至 `154897993-lab/ForTy---TSViT-`。
