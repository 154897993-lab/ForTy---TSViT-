# 08_p1_v17_gaohui_revision 归档说明

本目录归档 **P1 v17 论文重构与 P0-12 同场景真实云 ForTy 实验** 的完整可复现轻量资料（2026-12-30），覆盖论文终稿源码/矢量图/PDF、全部方案与审核记录、Phase 1 离线复算、Phase 2 绘图与清查脚本、Stage B-3200 全量轻量结果包（50 批 tar.gz + 校验），以及 Stage A-1/A-1.5/A-1.6/A-2/B0 的轻量核心凭证与汇总。

- 原始工作区：`D:\zzzzz\Chong\第二周\项目工作区\p1_v17_revision\`
- 论文源目录：`D:\zzzzz\Chong\第二周\docs\paper\`
- 本归档目录：`paper1_experiments_archive/08_p1_v17_gaohui_revision/`
- 归档文件总数：**328**（含本说明与 23 份方案、6 份审核报告、论文 PDF、50 批 tar.gz 及配套轻量凭证）
- 归档总大小：**68,177,176 bytes**（约 **65.02 MiB** / 68.18 MB 十进制）

## 目录与文件清单

| 路径 | 文件数 | 大小 (bytes) | 内容 |
|---|---:|---:|---|
| `高辉组_P1论文重构与P012真实云实验工作报告_2026-12-30.md` | 1 | 12,355 | 高层工作报告（论文重构 + P0-12 真实云实验总览） |
| `plans_and_briefs/` | 23 | 464,322 | 全部方案与指令书（含 Phase 1/2/4 蓝图、A-1/A-1.5/A-1.6/A-2/B0/B-3200 briefs、GPT 审核 briefs、执行回执与总计划） |
| `audits/` | 6 | 110,854 | 全部 6 份 GPT 独立审核报告（Stage A1/A15/A16+B0/IV100/Phase1/Stage B-3200 终审） |
| `paper_v17/` | 31 | 11,943,453 | `main.tex`、`sections/`（10 个 `.tex`）、`figures/`（18 个矢量 PDF，含新 `fig06_forty_real_cloud_3200.pdf` 与原 `fig06_real_cloud.pdf`）、`references.bib`、`main.pdf`；不含 `.aux/.log/.bbl/.blg/.out` 等编译临时文件 |
| `phase1_offline_recalc/` | 35 | 2,266,938 | Phase 1 离线复算全部脚本、CSV 表、checks JSON、`PHASE1_RECEIPT.md`、`SHA256SUMS.json` 与图件说明 |
| `phase2_figures_scripts/` | 6 | 69,346 | 全部绘图/扫描脚本（`make_fig_p012_real_cloud.py`、`make_phase2_figures.py`、`scan_phase2.py`、`scan_phase4.py`）及 `scan_phase4_result.json`、`scan_result.json` |
| `p012_stageB_3200/` | 125 | 50,860,037 | Stage B-3200 完整轻量归档：`B3200_RECEIPT.md`、`SHA256SUMS`、`b3200_manifest.csv`、`manifest_freeze.json`、50 批 `batches/batch_*.tar.gz`（50）与 `.sha256`（50）、`summary/` 全部 7 份表、`tools/` 3 个脚本、`code/` 11 个文件 |
| `p012_pilot_and_prep_summary/` | 100 | 2,440,959 | Stage A-1/A-1.5/A-1.6/A-2/B0 轻量核心凭证、汇总、gzip 测试元数据与代码（清单见下） |
| `ARCHIVE_NOTES.md` | 1 | — | 本说明 |

### `p012_pilot_and_prep_summary/` 细目

- `receipts/`（7 份回执）：`A1_RECEIPT.md`、`A15_RECEIPT.md`、`A16_RECEIPT.md`、`A2_S0_PARITY_RECEIPT.md`、`B0_S0_RECONCILIATION_RECEIPT.md`、`B0_PREP_RECEIPT.md`、`A2_00109_RECEIPT.md`。
- 核心汇总与凭证：`weights_verified.json`、`s0_parity/`（4 文件：`run.log`、`s0_parity_check.py`、`s0_parity_per_model.csv`、`s0_parity_summary.json`）、`grid_h4_audit.csv`、`ocm_divergence_audit.csv`、`s0_full_20148_reconciliation.csv`、`s0_full_20148_reconciliation.json`、`tf32_vs_fp32_shard00109.json`、`independent_grid_val_manifest.csv`。
- `test_20148_metadata.csv.gz`：由 `p012_stageB_prep/test_20148_metadata.csv` 确定性 gzip（`mtime=0`）；解压还原原 CSV 后 SHA-256 为 `a6ca96168078302ce8c1ff4ac65f9942fbe4f09e47b61cfcb143df7cf87d930c`，gz 文件 SHA-256 为 `76eb9e0c91c7a761b5e810f44abbdda4568d2cbee802b55a96ed6777d78e3179`。
- `iv100_8c61a4dd_single_va/`：仅 `verdict.json`、`grid_stats.csv`、`points.csv`（不含 `seoul/`、`va/` 与 `bundle.tar.gz`）。
- `a2_00109_va/output/`：全部顶层 `*.csv`/`*.json` 共 18 个文件；不含 `point_confusions.npz`、`eval/*.npz` 与 `slot_logs/`。
- `tools/`：`p012_stageB_prep/tools/` 的全部 15 个轻量脚本/说明（`a2_core.py`、`a2_runner.py`、`a2_windows.py`、`b0_*`、`independent_grid_val.py`、`reconcile_s0.py`、`stageb_policy.py` 等）。
- `src/`：`p012_stageB_prep/src/` 的 `cloud_haze_v2.py`、`forest_unet.py`、`forty_adapter.py`、`metrics_reference.py`、`norm_stats.json`、`record_io.py`、`v72_data.py`。
- `pilot_src/`：`p012_pilot_00109/src/` 的全部 38 个 `.py`/`.sh` 代码文件（A15/A16 选片、审计、封装、驱动与 Stage A 复现脚本；已排除 `__pycache__`）。

## 已排除的重型原始二进制/缓存（保留在本地工作区）

按 `.gitignore` 与仓库 README 归档红线，本归档**严格排除** `*.pt`/`*.pth`/`*.npz`/`*.tfrecord`、原始大包、STAC 缓存及全部密钥/凭证。以下重型目录保留在本地 `D:\zzzzz\Chong\第二周\项目工作区\p1_v17_revision\experiments\`，未复制入 Git；同时给出源校验清单与目录清单 SHA-256（目录清单 SHA-256 定义为：对目录内全部文件（排除 `__pycache__`）按相对 POSIX 路径排序，逐行 `<文件 SHA-256>  <相对路径>\n` 拼接后取 SHA-256）。

| 本地位置（保留不归档） | 文件数 / 大小 | 目录清单 SHA-256 | 现有校验清单 |
|---|---:|---|---|
| `p012_pilot_00109/`（原始 pilot 包 + 9 枚权重，约 1.83 GiB / 1.96 GB） | 3,560 / 1,960,215,013 B | `a3b61112683fd458e698545d5786cea8ae59e16aa702585c14a42d4525efe6f1` | `p012_pilot_00109/SHA256SUMS`（173 行，SHA-256 `1fa2d01c672e9348577b527f672011e2e9da89b933cfa84899253da5fc705d47`）；`weights/SHA256SUMS_weights.txt`（SHA-256 `95f55cf3df64488ef74643ba0c41a8a6755a4ca1372f5a6eb8649955d716b5ba`） |
| └ `p012_pilot_00109/runs/`（A1/A15/A16 原始包） | 3,471 / 1,745,724,961 B | `4de42341b0f7ef532c0ceb3da70768b047ddfebf49659eb225034a9c5ef9d030` | 同上 |
| └ `p012_pilot_00109/weights/`（`*.pt` 等） | 12 / 213,518,929 B | `6ea2811ea6f0a19ae145b827ad96fcda0e318a6e7b71d16863870c0f7ce531ec` | 同上 |
| `p012_stageB_prep/stac/`（STAC 缓存，约 554.9 MiB / 581.8 MB） | 2,049 / 581,839,903 B | `ea46596f84fce1dbe54111f550365542e6ec44d4a63b5912937eeb7c943e7ea2` | `p012_stageB_prep/SHA256SUMS` 中 2,049 条 `stac/` 条目；清单 SHA-256 `f598b23fb12190148a976889fc59d93b7f04a7068836bb05ec96053f9a1421e6` |
| `p012_stageB_prep/received/`（原始 bundles/meta/conf） | 2,179 / 378,918,032 B | `e82597477f8bb8bdf3af8acbfbc59eec018b15ad57f3edad3fcd7854e5338184` | 同上 |
| `p012_stageB_prep/iv100_8c61a4dd_single_va/`（完整目录，含 bundle/seoul/va） | 204 / 155,930,456 B | `b154a20b64a8ca086207108196e5419ed93f7a9d3b2d97811ffc15c99e1a7f5f` | 仅归档 `verdict.json`/`grid_stats.csv`/`points.csv` |
| `p012_stageB_prep/a2_00109_va/output/` 中 `*.npz`、`eval/`、`slot_logs/` | 仅保留 18 个顶层 CSV/JSON | — | 均未纳入归档 |
| `p012_stageB_3200/inputs/` 与 `logs/` | 5 / 8,171,124 B；10 / 24,750 B | `inputs`: `b7ec2cb81965df19b68adf9b56d0f71034f043d19cc12d53adc64bb5ab34c1e9`；`logs`: `535ffb93bbe59e43907e3123c12d4d014f4577873f954e51b0d3195cf6a9584f` | Stage B-3200 归档按清单仅包含回执/manifest/50 批/summary/tools/code；`SHA256SUMS` 中对应 excluded 条目不随包 |

> 说明：`p012_pilot_00109/SHA256SUMS` 与 `p012_stageB_prep/SHA256SUMS` 为源目录全量校验清单，其中部分条目指向本地保留的重型文件（包/packets/stac 等），不表示这些文件在本归档中；归档内已保留的轻量文件均由原样复制或显式 gzip 生成。

## 校验与复现提示

1. **B-3200 批次完整性**：在 `p012_stageB_3200/` 下对 50 个 `.sha256` 逐一执行 `sha256sum -c batches/batch_*.sha256`（`sha256sum -c` 支持 `.sha256` 文件名或按同目录名解析；也可 `for f in batches/batch_*.sha256; do sha256sum -c "$f"; done`）。
2. **论文复现**：`paper_v17/main.tex` + `sections/` + `figures/` + `references.bib` 在 MiKTeX 下按 `pdflatex → bibtex → pdflatex → pdflatex` 可复现 `main.pdf`；本归档已含编译终稿 PDF（43 页，已移除行号并按表注规则加粗最优值；详见 `plans_and_briefs/PHASE4_FINAL_RECEIPT.md`）。
3. **gzip 元数据还原**：
   ```bash
   gzip -dc p012_pilot_and_prep_summary/test_20148_metadata.csv.gz > test_20148_metadata.csv
   sha256sum test_20148_metadata.csv  # a6ca96168078302ce8c1ff4ac65f9942fbe4f09e47b61cfcb143df7cf87d930c
   ```
4. **安全扫描**：提交前已对全部暂存文件扫描（私钥块、`AKIA...`、`aws_secret_access_key`、`BEGIN ... PRIVATE KEY`、`*.pt/*.pth/*.npz/*.tfrecord`、`__pycache__`、>50MB 文件、临时预览/编译文件），结果 0 命中；未写入任何密钥或凭证。
5. **来源可追溯**：`paper_v17/` 复制自 `docs/paper/`（不含 `.aux/.log/.bbl/.blg/.out`、`.spl` 等临时文件）；`phase1_offline_recalc/`、`phase2_figures_scripts/`、`plans_and_briefs/`、`audits/` 均为源目录原样复制（仅排除 `__pycache__`）；所有原始重型二进制保留于本地工作区。
