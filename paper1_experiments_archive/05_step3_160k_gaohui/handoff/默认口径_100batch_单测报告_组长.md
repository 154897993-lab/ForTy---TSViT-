# Step 3（160k）默认口径 100 batch 分布单测报告

- **汇报侧**：高辉 GPU-A 执行侧（`ubuntu@184.73.81.241`）
- **汇报对象**：组长
- **日期**：2026-12-11（UTC 结果时间 16:01:12）
- **结论**：关闭 `--rand-cloud-v81`、使用默认采样口径重跑 100 batch（3,200 样本），三项确认全部通过：**coverage 均值 0.424450（目标 0.425 ± 0.02）、范围 0.200281–0.649756（0.20–0.65）**；**alpha_op 严格只出现 {0.35, 0.60, 0.85} 三个值，无插值**；**`cloud_haze_v2.py` SHA 仍为 `19b34161…`**。

---

## 1. 测试目的与口径

本次测试**关闭** v8.1 随机采样开关 `--rand-cloud-v81`，使用 `ForTyV72Dataset` 的默认采样口径，验证锁定分布与冻结云引擎未被改动：

- 数据：160k `train_parent.csv`（160,191 行，SHA-256 `aa0adf990bd9f1fed917202e781b996ac98451fa9da7d9463dc51f5abe79270e`）
- 数据根：`/opt/dlami/nvme/p1-v73-160k-baselines/data_npz`（`--storage tar_npz --scale-mode reflectance --skip-sha256-check`）
- `rand_cloud_v81=False`；`mode="dual"`；`augment_geom=False`
- `batch_size=32`，遍历 **100 个 batch = 3,200 个样本**
- 训练种子 `20261113`，`epoch=1`
- 采样逻辑：直接调用 `cloud_haze_v2.apply_training_cloud` 默认参数（`coverage_range=(0.20,0.65)`、`alpha_choices=(0.35,0.60,0.85)`），不传任何外部随机范围。

---

## 2. 结果

### 2.1 coverage

| 指标 | 实测值 | 目标 | 判定 |
|---|---:|---:|---|
| 最小值 | **0.200281** | ≥ 0.20 | ✅ |
| 最大值 | **0.649756** | ≤ 0.65 | ✅ |
| 均值 | **0.424450** | 0.425 ± 0.02 | ✅ |

### 2.2 alpha_op

| 项 | 结果 |
|---|---|
| 期望值集合 | `{0.35, 0.60, 0.85}` |
| 实测唯一值 | **`[0.35, 0.60, 0.85]`**（恰好 3 个） |
| 各值计数 | 0.35：**1,088**；0.60：**1,101**；0.85：**1,011**（合计 3,200） |
| 插值检查 | **无插值**：3,200 个样本全部落在三个锁定值上（容差 1e-6） |

### 2.3 引擎与贴云比例

| 项 | 结果 |
|---|---|
| `cloud_haze_v2.py` SHA-256 | **`19b34161d244cd5c29e669d09a9b7f1e434d1cd7355f6edcad882312cccb81da`**（未变） |
| 训练清单 SHA-256 | `aa0adf990bd9f1fed917202e781b996ac98451fa9da7d9463dc51f5abe79270e`（未变） |
| 贴云比例 | **1.0**（3,200/3,200） |
| batch / 样本数 | 100 / 3,200 |
| 单测耗时 | **65.12 s** |

---

## 3. 硬断言结果

| 断言 | 结果 |
|---|---|
| `cloud_sha_frozen` | ✅ true |
| `train_sha_frozen` | ✅ true |
| `cov_min_ge_0.20` | ✅ true |
| `cov_max_le_0.65` | ✅ true |
| `cov_mean_within_0.02_of_0.425` | ✅ true |
| `alpha_exactly_three_locked_values` | ✅ true |
| `alpha_no_interpolation` | ✅ true |
| `applied_fraction_ge_0.999` | ✅ true |

**总体：passed = true（8/8 全部通过）。**

---

## 4. 证据文件

| 文件 | SHA-256 |
|---|---|
| 结果 JSON：`fastcheck/default_dist_test_100b.json` | **`080e87e745aaeab23f0a2147b71f2168404d14e6cd6ce8ba5927ff259a091c68`** |
| 测试脚本：`scripts/test_default_cloud_dist_100b.py` | `8163bf3ea2a7172eed8d5234bfe3ffcd9654da4307dac73318601e6f1865b86b` |
| 冻结云引擎：`repo/cloud_haze_v2.py` | `19b34161d244cd5c29e669d09a9b7f1e434d1cd7355f6edcad882312cccb81da` |

- 结果 JSON 已同步本地：`D:\zzzzz\Chong\第二周\项目工作区\step3_160k_gaohui\fastcheck\default_dist_test_100b.json`（本地/远程 SHA 一致）。
- 本报告为**默认口径基线单测**，与 v8.1 随机臂门禁（`v81_dist_test_100b.json`）相互独立；未启动任何正式训练。

---

## 5. 当前状态备注

- 固定版 `CAC*15` 阶段一已按 v3.0 主动止损（ep2 / step 7,800，注明非训练失败）；`CAC*13/14` 已归档 `archive_fixed_v73/`。
- v8.1 随机臂代码（默认关闭）已接线，`cloud_haze_v2.py` 零修改；门禁 ①（随机臂）与门禁 ②（R-CAC*13 smoke）此前已通过。
- 正式 `R-CAC*13` 25+5 **尚未启动**，等待组长确认。
