# ForTy Test 真实有云 Sentinel-2 候选集试点（20-Patch Pilot）

本目录实现了从官方只读测试分片 `_build_jag/forty_sample/test-00000.tfrecord`（20 个官方 test patch）出发，经 Earth Search STAC 检索、1.28 km 窗口远程 SCL COG 像元计云分层、2019/2021 同季补缺机制，到 10 波段真实云裁剪下载与人工抽查校验的**全链路可复现试点**。

> **合规红线**：本目录所有脚本均为只读解析官方 test shard 与外部拉图，**不修改现有论文、不改动任何模型代码或冻结权重、不修改 ForTy 标签、不使用任何模型预测或误差挑图**。
>
> **GitHub 远端归档（已推送并核验 38/38 文件）**：
> - 仓库：`https://github.com/154897993-lab/ForTy---TSViT-`
> - 分支：`main`（`83fcf9d..76b28dc`）
> - 提交哈希：`76b28dc640cc901e6ef2894081f5c37d87bb43ec`
> - 提交 URL：`https://github.com/154897993-lab/ForTy---TSViT-/commit/76b28dc640cc901e6ef2894081f5c37d87bb43ec`
> - 目录 URL：`https://github.com/154897993-lab/ForTy---TSViT-/tree/main/realcloud_pilot`

---

## 一、试点实测核心结果（2026-12-29 实跑落盘）

| 指标 | 实测结果 | 对应文件 |
| :--- | :---: | :--- |
| 试点官方 patch 数量 | **20 / 20**（13/20 含三类森林像元） | `outputs/pilot_patches_20.csv` |
| 2020 STAC 索引去重景数（20/20 patch 零失败） | **1,693** 个 `(patch, date)` | `outputs/stac_2020_cache.json` |
| 已完成 1.28 km 窗口 SCL 实测景数 | **484**（失败 **0**；余 1,209 冗余日期记 pending） | `outputs/pilot_candidates_2020.csv`、`outputs/pilot_candidates_2020_pending.csv` |
| **2020-only 主候选命中率（`year_gap=0`）** | **80 / 80 槽位（100.0%）**；20/20 patch 四季全齐 | `outputs/candidates_primary.csv`、`outputs/pilot_stats.json` |
| **2019 / 2021 跨年补缺需求数** | **0 / 0**（本分片 2020 已满覆；代码补缺链路已就绪） | `outputs/gap_patches_need_2019_2021.csv` |
| 主候选三档云量分布（SCL 8–10） | `5–20%`: **14** ｜ `20–50%`: **10** ｜ `≥50%`: **56** | `outputs/pilot_stats.json` |
| 同地点 2020 `<5%` 晴空单景槽位 | **67 / 80** 槽位已命中 | `outputs/candidates_all.csv` |
| 2020 真实云 10 波段裁剪 + 目视抽查 | **8 / 8 PASS**（含 10 波段 `.npz` + RGB/NIR/SCL `.png`） | `outputs/download_verify.csv`、`downloads/` |
| **AutoDL RTX 4090 规模化扩展（64 官方分片）** | **1,272 patch → 1,009 森林 patch / 509 个 100 km 块**；Stage B 实测 **35,050** 景 → **3,854** 2020 主表槽位（`95.5%`）、**81** 跨年补缺（`2.0%`）、**3,289** 晴空对照、**915** 四季全云 patch；Stage C **300 / 300** 景完成 **`omnicloudmask==1.8.1`** GPU 双掩膜核对 + 12 组四联对比图 | `fullscale_20148/autodl_run_64shards/` |

---

## 二、目录结构与文件清单

```text
manuscript_JAG/realcloud_pilot/
├── cog_window.py                       # 纯 Python HTTP-Range 远程 COG 1.28km 窗口读取器（无需 rasterio）
├── step1_extract_shard.py              # Step 1：只读解析 test-00000.tfrecord 坐标与三类森林统计，核对 sample_points.json
├── step2_stac_scl_pilot.py             # Step 2：Earth Search STAC（[lon,lat]）+ 1.28km SCL 计云分层 + 2019/2021 补缺
├── step3_download_verify.py            # Step 3：确定性抽取 8 个 2020 真实云 10 波段裁剪、出图、定标核验与 OCM 钩子
├── plan_zh.md                          # 详细外审破局方案（4 组实验设计 + 全量 20,148 扩展 SOP + 边界与局限）
├── README.md                           # 本说明文档
├── CHECKSUMS.sha256                    # 全目录脚本、CSV、JSON、NPZ 与 PNG 的 SHA-256 校验清单
├── outputs/
│   ├── pilot_patches_20.csv / .json    # 20 个官方 test patch 原始 id/lat/lon 及只读林型统计
│   ├── stac_2020_cache.json            # 20/20 patch 的 2020 STAC 元数据缓存（1,693 去重日期）
│   ├── pilot_candidates_2020.csv       # 484 个已实测 1.28km SCL 的 2020 候选景全字段明细
│   ├── pilot_candidates_2020_pending.csv # 1,209 个已命中槽位的剩余 2020 冗余日期（支持断点续跑补全）
│   ├── candidates_all.csv              # 全部已评估候选日期总表（含 <5% 晴空单景对照）
│   ├── candidates_primary.csv          # 每 (patch, season) 最多 1 个主候选（80 行，全部 22 列完整）
│   ├── gap_patches_need_2019_2021.csv  # 需 2019/2021 补缺清单（本分片 2020 穷尽后为 0 缺口）
│   ├── pilot_stats.json                # 命中率、分档、分季汇总 JSON
│   └── download_verify.csv / .json     # 8 个 2020 真实云裁剪的数值定标、SHA-256 与校验记录
└── downloads/
    ├── patch_<id>_<season>_<date>.npz  # 8 个 1.28km 10 波段物理反射率 (10,128,128) + SCL (128,128)
    └── preview_patch_*.png             # 8 张 RGB / NIR 假彩 / SCL 掩膜三联人工抽查图
```

---

## 三、CSV 字段规范（`candidates_primary.csv` / `pilot_candidates_2020.csv`）

每行包含完整 22 列，覆盖所有硬性溯源与复现字段：
`patch_id, lat, lon, year, season, date, item_id, tile, source_collection, processing_baseline, cloud_frac_patch, shadow_frac_patch, valid_frac_patch, year_gap, season_gap, source, cloud_bin, selection_tier, scene_cloud_cover, asset_scl_url, asset_b04_url, stac_item_url`

- **云/云影定义**：严格采用 1.28 km 窗口内 ESA Sentinel-2 L2A `SCL` 有效像元（`SCL != 0`）统计：`cloud_frac_patch = count(SCL ∈ {8,9,10}) / count(SCL != 0)`，`shadow_frac_patch = count(SCL == 3) / count(SCL != 0)`；绝不使用整景 `eo:cloud_cover` 充当最终命中。
- **波段辐射基线**：`processing_baseline` 同时记录 `s2:processing_baseline` 与 `earthsearch:boa_offset_applied`（如 `05.00|boa_offset=True` vs `02.14|boa_offset=False`），防止跨基线偏移混淆。

---

## 四、一键复现命令

依赖：Python 3.10+、`numpy`、`pandas`、`requests`、`pyproj`、`tifffile`、`scipy`、`matplotlib`、`tensorflow`（仅 Step 1 读 TFRecord）；可选安装 `omnicloudmask==1.8.1` 自动启用 Step 3 双掩膜交叉核对。

```bash
# 1. 从官方只读 test-00000.tfrecord 拆出 20 个 patch 坐标并核对 sample_points.json
python -u step1_extract_shard.py

# 2. STAC 检索 + 1.28 km 窗口 SCL 统计（4 并发，先跑 360 轮询景）
python -u step2_stac_scl_pilot.py --mode 2020 --workers 4 --flush-every 80 --max-2020-scenes 360

# 3. 穷尽未命中槽位的全部 2020 景并自动对真缺口执行 2019/2021 同季补缺
python -u step2_stac_scl_pilot.py --mode finish_gaps --workers 4

# （可选）如需将 1,209 个已命中槽位冗余 2020 日期全部扫完（断点续跑）：
# python -u step2_stac_scl_pilot.py --mode 2020 --workers 4 --max-2020-scenes 0

# 4. 确定性下载并校验 8 个 2020 真实云 10 波段裁剪 + 输出抽查 PNG + 刷新 CHECKSUMS.sha256
python -u step3_download_verify.py
```

详细外审回应逻辑、4 组评测实验设计与全量 `20,148` 扩展方案见 [plan_zh.md](plan_zh.md)。
