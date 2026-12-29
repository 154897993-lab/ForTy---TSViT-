# ForTy Official Test 64-Shard（1,272 Patch / 509 全球 100 km 块）真实有云基准与 OmniCloudMask 1.8.1 双掩膜核验报告

> **执行环境**：AutoDL（`NVIDIA GeForce RTX 4090 24GB` / 128 vCPU / 1.0 TB RAM），全程只读解析官方 GCS 公开分片与 Earth Search Sentinel-2 L2A COG，**零模型预测挑图、零权重修改、零标签修改**。

---

## 一、三阶段实跑核心指标总览（0 失败全链路闭环）

| 阶段 | 执行范围 | 核心实测结果 | 产物文件 |
| :--- | :--- | :--- | :--- |
| **Stage A（零磁盘流式索引）** | 官方 GCS `forty_v1-test.tfrecord-00000..00063`（64 个 TFDS 全球随机打乱分片，耗时 `20.3 min`） | 共索引 **1,272** 块官方 test patch；筛选含三类森林 patch **1,009** 块（`79.3%`），覆盖全球 **509** 个 `100 km`（`1°×1°`）空间块（天然林 `818`、人工林 `572`、林木作物 `458`） | `stageA/test_index_full.csv`<br>`stageA/test_index_selected.csv`<br>`stageA/test_blocks_100km.json`<br>`stageA/stageA_summary.json` |
| **Stage B（100 km 块聚合 STAC + 1.28 km SCL）** | 全部 **509 / 509** 个 `100 km` 空间块（`1,009 × 4 = 4,036` 个 `(patch, season)` 槽位，实测 **35,050** 个 1.28 km SCL COG 窗口） | **Exp 1（2020 同季主表）命中 `3,854 / 4,036`（`95.5%`）**；<br>**Exp 2（2019/2021 跨年补缺）仅需 `81` 槽位（`2.0%`，2021 年 `41` + 2019 年 `40`）**，联合覆盖 **`3,935 / 4,036`（`97.5%`）**；<br>**2020 `<5%` 晴空单景对照**命中 **`3,289` 槽位（`81.5%`）**；<br>**Exp 4（四季全云子集）**命中 **`915 / 1,009` 块 patch（`90.7%`）** | `stageB/candidates_primary_2020.csv`<br>`stageB/candidates_gapfill_2019_2021.csv`<br>`stageB/candidates_clear_control_2020.csv`<br>`stageB/candidates_exp4_4seasons_2020.csv`<br>`stageB/stageB_summary.json` |
| **Stage C（10 波段裁剪 + RTX 4090 OCM 1.8.1 双掩膜核对）** | 确定性分层抽取 **300** 景 2020 真实云（三档云量各 100 景 × 四季各 75 景，覆盖 261 patch / 226 个 100 km 块；耗时 `8.4 min`） | **300 / 300 景下载与校验成功（`fail=0`）**：数值有限率 **`100.0%`**，植被像元 `B8 > B4` 满足率 **`99.96%`**（`n=189` 含林像元景）；<br>固定版本 **`omnicloudmask==1.8.1`**（RTX 4090 实测 `14.2 patches/s`）双掩膜核对完成并输出 12 组四联对比图 | `stageC/stageC_manifest_300.csv`<br>`stageC/ocm_crosscheck_summary.csv`<br>`stageC/stageC_audit.json`<br>`stageC/ocm_comparison_pngs/*.png` |

---

## 二、Stage B：2020 主表（Exp 1）分层分布统计

- **按三档 patch 级云量分布（`N = 3,854` 槽位）**：
  - `5–20%`：**648** 槽位（`16.8%`）
  - `20–50%`：**864** 槽位（`22.4%`）
  - `≥50%`：**2,342** 槽位（`60.8%`）
- **按四季分布（高度均衡）**：
  - `DJF`：**956** ｜ `MAM`：**968** ｜ `JJA`：**955** ｜ `SON`：**975**
- **跨年补缺（Exp 2，单独报告、不混入 2020 主表）**：
  - 共 **81** 槽位（2021 年 **41**、2019 年 **40**），仅占总槽位 **2.0%**，充分说明 ForTy 2020 同季本身即可在超过 95% 的全球三类林测试槽位上获取真实有云 Sentinel-2 单景。

---

## 三、Stage C：ESA SCL vs 固定版本 `omnicloudmask==1.8.1` 双掩膜核验发现（N = 300）

| SCL 云量档位 | 样本数 | SCL 云均占比 | OCM 1.8.1 云均占比 | SCL 云影均占比 | OCM 云影均占比 | 云掩膜均值 IoU | 云掩膜中位 IoU |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`5–20%`** | 100 | 11.65% | 30.68% | 12.59% | 13.35% | 0.3100 | 0.2909 |
| **`20–50%`** | 100 | 34.23% | 44.90% | 12.28% | 15.60% | 0.5124 | 0.5878 |
| **`≥50%`** | 100 | 87.94% | 74.73% | 3.93% | 7.39% | **0.7536** | **0.8976** |
| **全体合计** | **300** | **44.60%** | **50.11%** | **9.60%** | **12.11%** | **0.5253** | **0.5843** |

> **关键方法学启示（可直接回应外审云掩膜质疑）**：
> 1. 在重云（`≥50%`）场景下，ESA 20 m SCL 与深度学习模型 `omnicloudmask==1.8.1` 具有极高一致性（中位 IoU **`0.8976`**）；
> 2. 但在低云（`5–20%`）与中等云（`20–50%`）场景下，ESA SCL 系统性漏检薄云与云缘雾霾（OCM 检出均云量比 SCL 高出 `10.7–19.0` 个百分点，云影边缘亦更完整）；
> 3. 因此，本文评测协议强制采用 **SCL + 固定版本 OmniCloudMask 1.8.1 双掩膜交叉核对**（并在 Stage D 同时汇报 SCL 界定与 OCM 界定的云区/晴空区指标），完全规避了单一规则掩膜偏差。

---

## 四、代表性双掩膜视觉对比图（12 组全量已归档于 `stageC/ocm_comparison_pngs/`）

每张对比图均为 `True Color (B4/B3/B2) | False Color (B8/B4/B3) | ESA SCL | OCM 1.8.1` 四联视图，例如：
- `ocm_cmp_patch_61536_JJA_2020-06-01.png`（`20-50%` 档位，SCL 39.5% vs OCM 50.6%，IoU=0.67，可见 OCM 完整刻画薄云与云影边界）
- `ocm_cmp_patch_119291_MAM_2020-03-24.png`（`>=50%` 档位，SCL 100.0% vs OCM 99.9%，IoU=1.00）

---

## 五、后续 Stage D 冻结权重评测衔接说明

- 本次 AutoDL 实例为全新机器，不含 12 个冻结 160k 模型权重（`*.pt`）与 `norm_stats.json`，因此 Stage D 留待在存放 12 个冻结权重的 GPU 节点直接对接上述已落盘的 `stageB/` 清单与 `stageC/` 裁剪执行（完整只读评测框架见 `stageD_eval_4exps_frozen.py` 与 `eval_config.template.json`）。
- 300 景 10 波段真实云 `.npz` 原始裁剪（约 140 MB，含 `s2_10b`, `scl`, `ocm_mask`）保留于 AutoDL 数据盘 `/root/autodl-tmp/run_20148/stageC/cutouts_npz/`（未上传大体积二进制至 GitHub，SHA-256 校验值已全量记录于 `stageC/ocm_crosscheck_summary.csv`）。
