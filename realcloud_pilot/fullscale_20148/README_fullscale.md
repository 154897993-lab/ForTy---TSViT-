# ForTy `test_20148` 全量真实有云工程化扩展流水线

本目录（`fullscale_20148/`）将 20-patch 试点已验证的链路工程化扩展至全量官方 `test_20148`（或分层抽取的 2,000–4,000 块核心三类森林 patch），专为 **AWS `us-west-2`（与 Earth Search S3 桶同区、免跨区流量费）** 设计。

## 一、四阶段脚本一览

| 阶段 | 脚本 | 核心能力 | 实测 / 预计耗时 |
| :---: | :--- | :--- | :---: |
| **Stage A** | `stageA_index_test20148.py` /<br>`stageA_stream_gcs_20148.py` | 只读遍历官方 `test-*.tfrecord`（支持本地、`gs://` 及**零磁盘占用纯 Python HTTPS 流式解析**），提取 `id/lat/lon/block_id_100km` 与三类森林像素计数，支持 `--forest-only --sample-n` 空间块分层抽样 | AutoDL 64 分片实测 **20.3 min**（0 磁盘占用） |
| **Stage B** | `stageB_block_stac_scl.py` | 按 `100 km`（`1°×1°`）空间块多块并行聚合 STAC 查询，48–64 并发读取 1.28 km 远程 `SCL.tif`（单次 HTTP-Range 裁窗优化），按块断点续跑，自动分离输出 Exp 1（2020 主表）、Exp 2（2019/2021 补缺）、晴空单景对照与 Exp 4（四季全云子集） | AutoDL 509 块（35,050 景）实测 **~18 min** |
| **Stage C** | `stageC_download_ocm_crosscheck.py` /<br>`stageC_stratified_select_and_plot.py` | 24 并发下载 10 波段 `(10,128,128)` + `SCL`，强制锁定 **`omnicloudmask==1.8.1`** 做 GPU 双掩膜交叉核对（输出 SCL vs OCM 云 IoU 审阅 CSV 与 12 组四联对比图） | AutoDL 4090 300 景实测 **8.4 min**（OCM `14.2 patches/s`） |
| **Stage D** | `stageD_eval_4exps_frozen.py` | 只读加载 12 个冻结 160k 权重（`Clear-Only / DualSup / DualSup-30ep / CAC-2Stage × 3 seeds`），校验权重与 `cloud_haze_v2` SHA-256，执行 4 组评测并计算 patch 级 + `100 km` 块级 5,000 次配对 Bootstrap 95% CI | ~1–2 GPU·h（待对接 12 个 `.pt` 权重） |

## 二、AutoDL RTX 4090 64-Shard（1,272 Patch / 509 全球 100 km 块）实跑交付成果

成果全部归档于 [`autodl_run_64shards/`](autodl_run_64shards/)（详见 [`REPORT_64SHARDS_ZH.md`](autodl_run_64shards/REPORT_64SHARDS_ZH.md)）：
- **Stage A**：流式解析 64 个官方全球随机打乱分片（`00000..00063`）→ **1,272** 块官方 test patch，含三类森林 **1,009** 块，覆盖全球 **509** 个 `100 km` 空间块；
- **Stage B**：实测 **35,050** 个 1.28 km SCL 窗口（509/509 块全部成功、`fail=0`）→ **Exp 1（2020 主表）`3,854 / 4,036`（`95.5%`）**、**Exp 2（2019/2021 补缺）`81`（`2.0%`）**、**2020 晴空单景对照 `3,289`（`81.5%`）**、**Exp 4 四季全云 `915` 块 patch（`90.7%`）**；
- **Stage C**：确定性分层抽取 **300** 景（三档云量各 100 × 四季各 75）下载 `300/300`（`fail=0`），在 RTX 4090 上运行 **`omnicloudmask==1.8.1`** 完成双掩膜核对（数值有限率 `100%`、植被 `B8>B4=99.96%`、`>=50%` 档中位 IoU **`0.8976`**，并生成 12 组四联视觉对比图）。

## 三、AWS / AutoDL 一键运行

```bash
pip install numpy pandas requests pyproj tifffile scipy torch omnicloudmask==1.8.1
bash run_aws_fullscale.sh "/data/forty_v1/test-*.tfrecord" "./run_20148" 3000 64
```

## 三、GitHub 远端归档状态与复推说明

- **已推送并核验（38/38 文件）**：`main` 分支提交 `76b28dc640cc901e6ef2894081f5c37d87bb43ec`
  - Commit URL：`https://github.com/154897993-lab/ForTy---TSViT-/commit/76b28dc640cc901e6ef2894081f5c37d87bb43ec`
  - Tree URL：`https://github.com/154897993-lab/ForTy---TSViT-/tree/main/realcloud_pilot/fullscale_20148`
- **后续增量更新**：运行 `python prepare_github_staging.py` 重新生成轻量化 `github_push_pack/realcloud_pilot/`，拷贝至仓库 `realcloud_pilot/` 目录并 `git push origin main` 即可。

## 四、本机环境核查与全量 `20,148` 阻塞项清单（2026-12-30 实测）

- **已验证具备**：① GCS 公开桶 `gs://forest_typology/forty_v1/1.0.0/forty_v1-test.tfrecord-*` 可经 HTTPS 正常枚举（**1,024 分片，总计 102.39 GB**）；② Earth Search STAC 与 S2 L2A COG HTTP-Range 裁窗实测畅通；③ Stage A（本地 shard 索引）、Stage B（2 个 100 km 块实测 STAC+SCL）、Stage C（实测 10 波段裁剪下载）与 Stage D（`--selftest` 混淆矩阵与 100 km 块 Bootstrap 单测）均实跑通过。
- **本机无法直接跑完全量 `20,148` 的 4 项客观阻塞（需移至 AWS `us-west-2` GPU 节点执行 `run_aws_fullscale.sh`）**：
  1. **磁盘容量不足**：全量 1,024 个 test shard 共 **102.39 GB**，本机 `F:` 剩余 `60.1 GB`、`C:` 剩余 `44.0 GB`，无法本地完整落盘；
  2. **跨区网络代理带宽限制**：通过民用节点拉取 102.39 GB TFRecord 与数万景 COG 吞吐受限，而在 AWS `us-west-2` 同区节点读取 S3 COG 免跨区流量费且 64 并发约 15–25 分钟；
  3. **缺少固定版本 `omnicloudmask==1.8.1` 与本地 GPU**：本机 PyTorch 为 `2.12.0+cpu`（`cuda=False`），未安装 `omnicloudmask==1.8.1`；
  4. **缺少 12 个冻结 160k 模型权重（`*.pt`）与 `norm_stats.json`**：本机 `12.13` 目录下无任何 `.pt` 权重文件，权重归档在 AWS/S3 节点。
