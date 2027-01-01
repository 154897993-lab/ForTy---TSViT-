# 09_p1_v18_phase5d_gaohui_revision 归档说明

本目录归档 **P1 v18 最终论文（`paper_v18_final`）与 Phase 5B/5C/5D/5E 回执、数据汇总及验收材料**（2027-01-02），覆盖论文源稿/矢量图/48 页 `main.pdf`、`scan_v18.py` 与 `scan_v18_result.json`、GPT 终审报告及逐项修正状态、Phase 5D E01 Cloud Dual-BN 三种子评测汇总与 PASTIS 单日诊断、Phase 5E Stage B-3200 E05/G 汇总，以及 Phase 5B/5C 正式 test_20148 汇总。

- 原始工作区：`D:\zzzzz\Chong\第二周\项目工作区\p1_v17_revision\`
- 论文源目录：`D:\zzzzz\Chong\第二周\项目工作区\p1_v17_revision\paper_v18_final\`
- 本归档目录：`paper1_experiments_archive/09_p1_v18_phase5d_gaohui_revision/`
- 归档文件总数：**80**（含本说明）
- 归档总大小：**16,105,882 bytes**（约 **15.36 MiB** / 16.11 MB 十进制）
- 放行依据：`plans_and_briefs/agy_rewrite_status.md` 第 6 节、`audits/gpt_v18_final_audit_report.md`、`scan_v18_result.json`（`PASS=true`）与 `paper_v18_final/main.pdf`（48 页）

## 目录与文件清单

| 路径 | 文件数 | 大小 (bytes) | 内容 |
|---|---:|---:|---|
| `paper_v18_final/` | 31 | 11,995,235 | `main.tex`、`sections/`（10 个 `.tex`，含 `supplement.tex` 与 `highlights.tex`）、`figures/`（18 个矢量 PDF）、`references.bib`、`main.pdf`（48 页）；不含 `.aux/.log/.bbl/.blg/.out/.spl` 与编译日志 |
| `phase5_v18_scripts/` | 7 | 443,051 | `scan_v18.py`、`scan_v18_result.json`、`extract_v18_numbers.py`、`make_v18_figures.py`、`print_v18_tables.py`、`v18_tables_digest.txt`、`v18_all_numbers.json.gz` |
| `phase5b_test20148_full/` | 9 | 412,670 | `PHASE5B_RECEIPT.md`、`SHA256SUMS.txt`、`summary/` 全部 8 份汇总（Table 4 汇总 CSV/JSON、Fig. 4a–d 扫描 CSV、parity JSON） |
| `phase5c_e05_retrain/` | 4 | 26,418 | `PHASE5C_RECEIPT.md`、`SHA256SUMS.txt`、`summary/` 的 E05 三种子 test_20148 汇总 CSV/JSON |
| `phase5d_e01_dualbn/` | 7 | 279,385 | `PHASE5D_RECEIPT.md`、`LAUNCH_RECEIPT.md`、`SHA256SUMS.txt`、`summary/` 的 `phase5d_test20148_summary.csv/.json`、`pastis_single_day/` 官方 Fold-1 单日诊断结果 JSON 与日志 |
| `phase5e_stageB3200_e05_g/` | 11 | 2,859,561 | `STAGEB3200_E05_G_RECEIPT.md`、`SHA256SUMS.txt`、`summary/` 全部 9 份表（大 CSV/JSON 已无损 gzip，见下） |
| `phase5_us_rerun.csv` | 1 | 15,758 | Table 6b 美国 CAC−DualSup 重算/区间汇总输入（`scan_v18.py` 直接引用） |
| `plans_and_briefs/` | 8 | 53,939 | `agy_rewrite_status.md`（含第 6 节逐项修正对照）、`muse_overnight_20270102_brief.md`、`phase5_master_plan_tracks123.md`、Phase 5A–5E 任务书 5 份 |
| `audits/` | 1 | 11,091 | `gpt_v18_final_audit_report.md`（独立终审报告，裁决“需修正后放行”，修正已落实） |
| `ARCHIVE_NOTES.md` | 1 | — | 本说明 |

### `phase5e_stageB3200_e05_g/summary/` 细目

- 未压缩保留：`summary_stats.json`、`table_coverage_funnel_12800.csv`、`table_crossyear_sanity.csv`、`table_geometry_sensitivity_SC.csv`。
- 确定性 gzip（`mtime=0`、无内嵌文件名）：`table_primary_2020_only.csv.gz`、`merged_primary_contrasts_ci.csv.gz`、`table_combined_all_years.csv.gz`、`table_fallback_2019_2021.csv.gz`、`merged_primary_contrasts_ci.json.gz`。

### 压缩文件校验（原始内容 SHA-256 与 gz 文件 SHA-256）

| 文件 | 原始 bytes | gz bytes | 原始内容 SHA-256 | gz 文件 SHA-256 |
|---|---:|---:|---|---|
| `phase5e.../table_fallback_2019_2021.csv.gz` | 1,186,377 | 327,222 | `0f7dd6ec17360932702dcd62fca8660936a900376f8221aa350409e8bca9cdd9` | `00b6d59f745074ec92a37161a3b8808d977e43415033c126f0591921e84ee633` |
| `phase5e.../table_combined_all_years.csv.gz` | 1,581,961 | 551,027 | `3a0480d6ac9ce74b65642c50d6c2bec97bac6283f6fe91af5de2a4c7e4636aa1` | `df2b921615bed1bbd27c714cc38ba1e8cdabcb5a8ee214dc55dad53338a5b6c0` |
| `phase5e.../merged_primary_contrasts_ci.csv.gz` | 1,623,268 | 578,210 | `11d9416fe2d06f72fd81d122329f10d3c7af4a7ff95ef85f91ffbc020c8d1887` | `0437d5ee35954bc4ff73e1f70b5c927a9abc24c96f69cab076de7fc3818de247` |
| `phase5e.../table_primary_2020_only.csv.gz` | 1,623,268 | 578,210 | `11d9416fe2d06f72fd81d122329f10d3c7af4a7ff95ef85f91ffbc020c8d1887` | `0437d5ee35954bc4ff73e1f70b5c927a9abc24c96f69cab076de7fc3818de247` |
| `phase5e.../merged_primary_contrasts_ci.json.gz` | 7,220,359 | 731,040 | `a317cd92172858f48c106916c644f719b22c088349bfe566520b58211204be86` | `adceaa9eba8eb40d85ca657e17ef08abb6a737e2f77abfecef82f1b92b7b8394` |
| `phase5_v18_scripts/v18_all_numbers.json.gz` | 2,924,704 | 339,851 | `4485bf585b1396df81a6380292f83f3c3a6cb5a5a13808455a3b43307d06b2cf` | `e96b7a0d2937b2d36d33d137c7ab4af4a15cce75734092914ab5abddae49af1c` |

> 注：`merged_primary_contrasts_ci.csv` 与 `table_primary_2020_only.csv` 在源目录中字节相同；为保持源汇总目录完整均予保留，解压后内容 SHA-256 相同。gzip 解压命令示例：`gzip -dc table_primary_2020_only.csv.gz > table_primary_2020_only.csv`，随后按上表核对原始内容 SHA-256。

## 已排除的重型文件、二进制与敏感项（保留本地，不进入 Git）

按仓库 `.gitignore` 与任务红线，本归档**严格排除**模型权重（`*.pt`/`*.pth`）、原始影像/栅格、`*.npz`/`*.tfrecord`、`__pycache__`、AWS 凭证、预签名 URL 文件、`.env`、密钥及大型训练/评测中间产物。以下内容保留在本地原工作区，本目录仅收录其回执、汇总与校验清单：

| 本地位置（保留不归档） | 大小/说明 |
|---|---|
| `experiments/phase5b_test20148_full/` 的 `runtime.tar.gz`、`results/`、`test_20148_manifest.csv`（4.9 MB 原始清单）及评测输出 | 整目录约 372 MB；本归档只收回执、`SHA256SUMS.txt` 与 `summary/` 8 份汇总 |
| `experiments/phase5c_e05_retrain/` 的 `E05/` 训练权重与流式 test 输出、`E05_s13_stream_check/`（含 7.1 MB `block_confusions.csv`）、`logs/` | 整目录约 368 MB；本归档只收回执、`SHA256SUMS.txt` 与 `summary/` 2 份汇总 |
| `experiments/phase5d_e01_dualbn/` 的 `E01/seed{13,14,15}/` 权重与 test 评测输出、`work/` 中训练/汇总脚本与同步产物 | 整目录约 511 MB；本归档只收回执、Launch 回执、`SHA256SUMS.txt`、`summary/` 2 份汇总与 PASTIS 单日诊断 2 文件 |
| `experiments/phase5e_stageB3200_e05_g/` 的 `batches/` 50 批 `batch_*.tar.gz/.sha256`（约 27 MB，含每批 `confusions.npz`）与 `work/` 脚本 | 整目录约 102 MB；本归档只收回执、`SHA256SUMS.txt` 与 `summary/` 全部 9 份表 |
| `experiments/phase5_v18_scripts/` 中已归档之外的临时产物 | 本归档已含全部 6 个 v18 脚本/摘要文件与 `v18_all_numbers.json.gz` |
| `paper_v18_final/` 的 `.aux/.log/.bbl/.blg/.out/.spl`、`compile_*.log`、`author_information_template.tex` | 编译临时/模板文件未归档；归档保留完整可复现源稿与终稿 `main.pdf` |
| 本地 `docs/paper/` v17 基线 | 未被覆盖、未修改；本目录仅归档 v18 新目录 |

- **安全扫描**：提交前对归档目录全部文件扫描 AWS 访问密钥、私有密钥块、签名 URL 查询参数、禁止的权重/数组/影像扩展名（`*.pt`/`*.pth`/`*.npz`/`*.npy`/`*.tfrecord`/原始影像）与 `.env`：**0 命中**。回执/任务书中出现的 “presigned URL” 文字仅为“临时列表已删除/未上传 AWS 凭证”的记录，不含任何实际签名 URL 或凭证。

## 校验与复现提示

1. **论文终稿**：`paper_v18_final/` 在 MiKTeX 下按 `pdflatex → bibtex → pdflatex → pdflatex` 四步编译；本归档 `main.pdf` 为 48 页，SHA-256 `f9ee5361780e6478b4f9074cacc507339950970cea76a7cc8c406b8348f0b7ea`。`paper_v18_final/sections/` 含 GPT 终审报告第一节全部修正（详见 `plans_and_briefs/agy_rewrite_status.md` 第 6 节）。
2. **自动审计**：`phase5_v18_scripts/scan_v18_result.json` 为 `PASS=true`、`failures=[]`；摘要 249 词、Table 2/4/5a/5b/6b/S6c/S8 分别核验 70/86/192/192/18/56/96 项、LaTeX 错误/未定义引用/overfull/underfull 均为 0、`v17_untouched=true`。
3. **源回执校验清单**：各 Phase 目录的 `SHA256SUMS.txt` 为源交付时的完整校验清单（包含未归档的重型权重/批次条目）；归档内已保留的轻量文件均为源文件原样复制或上表所列确定性 gzip。
4. **归档完整性复核**：复制后已逐文件核对：全部非 gz 文件与源文件 SHA-256 一致；全部 gz 文件解压后的字节数与 SHA-256 与源文件一致（79/79 通过；加入本说明后共 80 文件）。
5. **红线**：本归档未修改 v17 基线、未改 DualSup 命名、未纳入权重/原始影像/AWS 凭证/预签名 URL；未 stop AWS 实例。
