# CAC* 三种子 S1–S3 按 Q01e 口径重跑：四分箱 + 分块混淆矩阵

- 生成日期（UTC）：2026-12-19
- 合规：`split=validation`、`official_test_accessed=false`、`test_20148_accessed=false`、`pastis_test_accessed=false`
- 任务：对冻结的 160k `CAC*13/14/15` 权重，在 `val_19661` 上仅重跑 `S1/S2/S3 × 3 EVAL_CLOUD_SEEDS`（9 个云场景/种子），严格采用 Q01e 同一口径，输出四分箱宏 F1 与逐 1° 空间块混淆矩阵。
- 权重 SHA-256：`CACstar13` `178b0f9d…`、`CACstar14` `a9d51b25…`、`CACstar15` `cfd4e280…`（全部与任务 1 相同，校验通过）。
- 执行：独立新脚本 `EXTRA_20261219/scripts/eval_cacstar_blocks.py`；4 个 CPU worker 分片、每个 worker 载入 3 个冻结模型、严格 fp32/TF32 关、`eval_batch_size=8`、`pin_memory=False`；总耗时 **1,301.9 s ≈ 21.7 min**；未访问 `test_20148`、未改历史源码/权重。

## 一、S1–S3 场景级 forest macro F1（%）

| 模型 | S1 (mean 3 seeds) | S2 (mean 3 seeds) | S3 (mean 3 seeds) | **F_cloud (9 scenes)** |
|---|---:|---:|---:|---:|
| CAC*13 | 69.8736 | 68.9416 | 68.9827 | 69.2660 |
| CAC*14 | 69.4827 | 68.9643 | 68.9610 | 69.1360 |
| CAC*15 | 69.5939 | 68.8600 | 68.7193 | 69.0577 |
| **Mean (3 seeds)** | **69.6501** | **68.9219** | **68.8877** | **69.1532** |

> 与既有 CAC* 三种子 `F_cloud = 69.153%`（官方交接/总报告）完全一致；四分箱结果与任务 1 独立重跑逐值一致（最大绝对差 ≤ 2.8×10⁻⁸，仅 fp32/运算顺序量级）。

## 二、四分箱 macro F1（%）

| 模型 | `M ≤ 0.1` | `0.1 < M ≤ 0.5` | `0.5 < M ≤ 0.9` | **`M > 0.9`** |
|---|---:|---:|---:|---:|
| CAC*13 | 69.9451 | 69.5911 | 69.1815 | 68.4720 |
| CAC*14 | 69.6395 | 69.3602 | 69.0763 | 68.5514 |
| CAC*15 | 69.7334 | 69.4044 | 68.9757 | 68.2525 |
| **Mean ± SD** | **69.7727 ± 0.1565** | **69.4519 ± 0.1226** | **69.0778 ± 0.1029** | **68.4253 ± 0.1548** |

- 口径：`S1+S2+S3 × 3 cloud seeds` pooled，仅 `V==1`，`M_pix = max over 4 seasons soft_mask`；每箱像素数与 Q01e 一致。
- 完整四指标（forest_macro_f1 / miou / planted_f1 / planted_iou）见各模型 `cloud_mask_binned_metrics.json`，与任务 1 `extra_binned_summary.csv` 中 CAC* 行一致。

## 三、分块混淆矩阵产物

- 每个种子输出 `block_confusions.csv`：**14,967 数据行**（`S1/S2/S3 × 3 cloud seeds = 9` 场景 × `1,663` 个 1° 空间块；另加表头），列 `scene, cloud_seed, block_id, confusion`（9×9 JSON 矩阵，样本数按 `V==1` 累计）。
- 审计：每个场景 block 数均为 1,663；各场景所有 block 混淆矩阵求和 = `metrics_by_scene.csv` 的 `valid_pixels`（逐场景核对通过）。
- 同步产物：
  - `cacstar_s1s3_blocks/eval/CACstar{13,14,15}/block_confusions.csv`
  - `cacstar_s1s3_blocks/eval/CACstar{13,14,15}/cloud_mask_binned_metrics.json`
  - `cacstar_s1s3_blocks/eval/CACstar{13,14,15}/metrics_by_scene.csv`, `scene_summary.csv`, `eval_summary_S1S3.json`
  - `cacstar_s1s3_blocks/summary.json`
- 说明：本任务仅覆盖用户指定的 S1–S3 场景，未含 S0/SCG；S0/SCG 分块矩阵不在此文件内，也未触碰 `test_20148`。
