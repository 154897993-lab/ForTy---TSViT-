# Stage B-3200 最终独立审核请求（给 GPT，仅审核不写代码/正文）

Stage B-3200（3,200 全球分层概率样本 / 12,800 槽 / 双臂 S+C）已在弗吉尼亚 Spot 全部 50/50 批完成并回传本地。按用户要求，全部方案与实验目录已整理迁入 `项目工作区\p1_v17_revision\`；你只做**一次性最终独立技术审核**（不写论文正文、不连 SSH、不新开远端任务），将精炼、严谨的终审报告写入：

`D:\zzzzz\Chong\第二周\项目工作区\p1_v17_revision\audits\gpt_p012_stageB3200_终审报告.md`

## 一、待审文件位置（均已迁至新路径）
- 根目录：`D:\zzzzz\Chong\第二周\项目工作区\p1_v17_revision\experiments\p012_stageB_3200\`
  - 总回执：`B3200_RECEIPT.md`、`SHA256SUMS`（129 项）
  - 冻结样本：`b3200_manifest.csv`、`manifest_freeze.json`
  - 50 批原包：`batches\batch_000.tar.gz` .. `batch_049.tar.gz` + `.sha256`
  - 汇总结果：`summary\table_primary_2020_only.csv`、`table_fallback_2019_2021.csv`、`table_combined_all_years.csv`、`table_geometry_sensitivity_SC.csv`、`table_coverage_funnel_12800.csv`、`table_crossyear_sanity.csv`、`summary_stats.json`
  - 本地汇总脚本：`tools\summary_b3200.py`、`code\`
- 对照参考：`D:\zzzzz\Chong\第二周\项目工作区\p1_v17_revision\experiments\p012_stageB_prep\test_20148_metadata.csv`、`a2_00109_va\`

## 二、请重点核验的 4 项内容
1. **完整性与独立重算核对**：
   - 核验 `SHA256SUMS`（129 项）及 `b3200_manifest.csv`（10 个非空层配额、设计权重 `w_h=N_h/n_h`、3,200 唯一 ID、17 个 `V=0` 点是否在抽样框内、是否与 `test_20148_metadata.csv` 一致）。
   - 直接从 50 批 `batches\batch_*.tar.gz` 中的 `slot_records.csv` 与 `confusions.npz` 独立重算核心汇总数（12,771 selected / 29 no_candidate / 0 error；2020=12,726 / 2019=36 / 2021=9；`all_S_valid` / `all_S_cloud` / `all_S_clear_in_cloudy` / `all_S_ocm_cloud` / `fixed_S_cloud` 与三档云量的 4 方法未加权及设计加权 Macro-F1），核对是否与 `summary/` CSV 一致。
2. **统计口径与区间核查**：
   - 核查 `summary_b3200.py` 的两套 CI 实现是否无误：① 分层有限总体（FPC）设计加权 Taylor 线性化 95% CI；② 1° 空间块配对自助法 95% CI（`B=5,000`）；③ 双臂 `S/C` 几何敏感性同时 95% CI（`all_3200` 与 `exclude_dev` 均落入 `±1.0 / ±0.5 pp`，`max|G|≤0.039 pp`, `max|D|≤0.028 pp`）。
   - 核查 `table_coverage_funnel_12800.csv` 中像素级 `pixel_2x2_derived` 的近似说明是否诚实（SCL 2/7/11 处理）及 `table_crossyear_sanity.csv` 跨年晴空一致性数据是否准确。
   - 核查 `B3200_RECEIPT.md` 中的任何小笔误（例如回执抬头摘要里的“9层配额”实为 10 个非空层，请顺手指出以便入论文时不出错）。
3. **最终裁决**：
   - 给出明确的 `PASS` / `PASS_WITH_NOTES` / `NO_GO` 裁决：当前 Stage B-3200 数据是否可以正式写入 JAG 论文 §5.2（新 Table 5）、摘要与附录？
4. **论文写入硬边界清单（供我起草论文回填蓝图）**：
   - 用简洁条目列出入文必须守住的科学边界（例如：明确表述为 ForTy `test_20148` 上的 3,200 全球分层概率样本 / 12,800 槽及设计加权总体估计，不可冒充全量 20,148；明确 `CAC − DualSup` 在 1° 块自助法 95% CI 下跨 0 而在分层设计加权 Taylor CI 下为正，诚实呈现两套口径不夸大；明确名义分半球静态格网 + 3,142 点双臂控制日配对几何敏感性 ≤0.04 pp；明确 `E05` 缺失不入表；明确早停 SCL 在 00109 上 148/148 等价但 B-3200 不报告未选候选全量云直方图）。

## 完成回调
写完报告后直接通知主控：
`herdr agent prompt w3:p1 "Stage B-3200 终审完成。报告 D:\zzzzz\Chong\第二周\项目工作区\p1_v17_revision\audits\gpt_p012_stageB3200_终审报告.md。裁决：..."`
