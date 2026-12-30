# Phase 2 论文彻底重构与纯 160K 绘图编译回执

- 日期：2026-12-29
- 主目录：`D:\zzzzz\Chong\第二周\docs\paper`
- 备份目录：`D:\zzzzz\Chong\第二周\docs\paper_v16_backup`
- 蓝图：`D:\zzzzz\Chong\第二周\docs\final\phase2_论文彻底重构蓝图_for_claude.md`
- 数值来源：`D:\zzzzz\Chong\第二周\docs\final\phase1_offline_recalc\tables\` 全精度 CSV
- 绘图环境：`D:\Anaconda\envs\chong-paper1\python.exe`（numpy 2.5.4 / matplotlib 3.11.2）
- 编译环境：MiKTeX 25.12，`pdflatex.exe` + `bibtex.exe`

---

## 1. 执行前备份核验

- 修改 `docs/paper` 之前已完整只读备份至 `docs/paper_v16_backup`。
- 备份核验：**30 个文件，合计 11,807,988 bytes**；之后未对备份目录做任何写入或删除。
- 原始 `docs/paper/P1_JAG_v16.pdf` 与 `author_information_template.tex` 保留未改；`sections/protocol.tex` 已从工作目录移除（旧版备份仍在 `paper_v16_backup` 中）。

---

## 2. 详细改动清单

### 2.1 `main.tex`
- 添加 `\usepackage{lineno}` 与 `\linenumbers`（正文连续行号）。
- 更新标题为蓝制定稿标题。
- 新增宏 `\Fbar`、`\CE`、`\sg` 与表注命令 `\tnote`。
- 章节输入顺序改为：`front → introduction → related_work → datasets → methods → results → discussion → declarations → bibliography → supplement`。

### 2.2 `sections/front.tex`
- 新标题、摘要与关键词（6 个关键词）全部按蓝图重写。
- 摘要保留 `% [P0-12 SLOT: ...]` 插槽注释，未编造真实云结果。
- 摘要长度 **239 词（≤250）**；数值全部由 Phase 1 全精度 CSV 计算并统一 2 位小数：
  - `46.77% → 69.97%`、`+23.20 pp`、超过 Oracle-Median `5.64 pp`；
  - clear 代价 `0.24 pp` / `0.08 pp`；
  - planted cloud F1 `56.53–56.71%`、natural `78.71–78.98%`、tree crops `74.40–74.49%`；
  - 等轮次验证 CAC `−0.27 pp`，SD `0.11 vs 0.64 pp`；
  - 法国/美国云像元 `+31.56 pp` / `+12.40 pp`，法国低云未过 `−0.50 pp` 非劣效界；
  - 420 ROI 持续云 `85.69% → 15.64%`。
- 摘要明确外部迁移为 **binary forest F1, tree crops treated as non-forest**，未暗示跨区真实云验证三类林型。

### 2.3 `sections/highlights.tex`（新增）
- 5 条独立 highlights，字符数（含空格）分别为 **74 / 59 / 73 / 72 / 64**，全部 ≤85（第 2 条已改为 “Paired models lose only 0.08--0.24 pp on clear ForTy stacks.”）。
- 该文件作为独立审稿参考页保存，不插入正文排版页。

### 2.4 `sections/introduction.tex`
- 标准 4 段倒金字塔，无零碎小节；提出 RQ1、RQ2、RQ3 递进结构。
- 融入 Fig. 1 及 cleaned caption（不含内部代号）。
- 删除所有 20K/TSViT 铺垫与工程流水账。

### 2.5 `sections/related_work.tex`（新增）
- 3 个小节：多季相林型制图、云检测/重建/TTA、多视图与一致性学习。
- 删除 `TSViT` 字样，改为“temporal–spatial vision transformers \citep{tarasiou}”。
- 保留 `% [INTERFACE P0-4/P0-5: ...]` 合入位注释。

### 2.6 `sections/datasets.tex`（新增，替换旧 `protocol.tex`）
- 新 Table 1（ForTy / FLAIR-HUB / Annual NLCD / PASTIS），无 CloudSEN12 行。
- 3.1 ForTy 8 类→3 类端点与本地 `1°` 分块审计：明确官方 100 km 设计与本地 1° 网格含 1 个共享边界格（54°N, 115°E）的如实表述。
- 3.2 模拟云协议与 4 个语义情景命名；明确 $M$ 为模拟参数而非实测大气光学厚度。
- 3.3 P0-12 同场景真实云补测协议完整写明（2020 优先、2019/2021 fallback、SCL 5–20/20–50/≥50% 分层、OmniCloudMask 交叉、37 点 pilot、主表 2020-only 等），并附 `% [INTERFACE P0-12: ...]`。
- 3.4 法国 520→424→420 漏斗与 13/83/4 排除原因、420/100 特征对比、美国 1,045/560；首句明确外部迁移为 binary forest F1 且 tree crops 非林；附 `% [INTERFACE P0-7: ...]`。
- 3.5 PASTIS 跨任务诊断与统计口径（3 seeds、5,000 次空间重采样、法国 520/518、美国 130/105、地点等权与 16 部门留一、−0.50 pp 非劣效界、US CAC−DualSup 仅点差）。
- 更新 Fig. 2 caption，无内部代号。

### 2.7 `sections/methods.tex`
- 4 小节：40 通道 U-Net（1.97M 参数）、云模拟器、DualSup/CAC（Eq. 1–4）、全量 160K 基线与推理对照。
- 明确不将 CAC 增益归因于单一 loss/BN/KL 组件，不宣称 CAC 稳定优越；保留 `% [INTERFACE P0-4: ...]`、`% [INTERFACE P0-5: ...]`。
- 删除全部 20K、TSViT、MT-sup、CloudAug、Cloud-JSD 叙述；OCM 全管线 16.37M 参数以 M 表示；详细仿射/优化细节放入 Supplement。
- Fig. 3 caption 改为标准名称（含唯一允许的 A→Clear-Only 表述清理）。

### 2.8 `sections/results.tex`（全面重写）
- 5.1 RQ1：Table 2（5 个 160K 全量测试模型，2 位小数、同行 mean±SD）、Table 3（15 行 forest 类别 P/R/F1 双场景 + 5 类非林 FP 占比/来源率）、Table 4（11 行 160K 验证对照/修复/TTA，物理独立于测试，含 `% [INTERFACE P0-6]`）、Fig. 4、Fig. 5 引用。
- 5.2 RQ2：P0-12 专用占位节；Table 5 为明确 `\fbox{\parbox{...}{[Pending P0-12 execution on cloud GPU ...]}}` 占位表，**无任何模拟/猜测数字**。
- 5.3 RQ3 Part 1：Table 6 升级（法国 520/518 全列 mean±SD、vs Clear-Only 与 CAC−DualSup CI；美国 1,045/560；US CAC−DualSup 只报点差并注明 block-joint 表缺失）；地点等权与 16 部门 LOO 范围；PASTIS Table 7（CAC (Stage 1)）；Fig. 6–8 引用与处理；SCL 探索性结果只定位于 Supplement。
- 5.4 RQ3 Part 2：Table 8 漏斗与 420 vs 100 选择偏差；Fig. 9 新图；100→420 排除原因、+8.26 pp forest share、4.54 vs 7.30 天等全部来自 Phase 1 `p08` CSV；JJA 单季替换下降最大（CAC/DualSup）。
- 所有正文结果数值均来自 Phase 1 全精度 CSV 计算后 2 位小数舍入；唯一 4 位小数保留项为 TENT-1step − BN-Recal = `+0.0012 pp` 并已注明原因；PASTIS 辅助表来源单独说明。

### 2.9 `sections/discussion.tex`
- 6.1 信号存活与逐类脆弱性：人工林低召回、树作物高精确率中等召回、非林 FP 由其他植被/建成区主导；P0-12 待验证。
- 6.2 方法边界：+23.20 pp 属于完整 paired pipeline；等轮次 CAC 均值低 0.27 pp、SD 小仅描述性（n=3）、需额外冻结锚点成本；OCM-Median 与 TENT-1step 失效原因；保留 `% [INTERFACE P0-4/P0-6]`。
- 6.3 业务含义：报告像元级可用晴空季数；≤1 可用晴季需暂缓判读或引入 SAR 等。
- 6.4 局限：模拟云二维软透射、无云影/未定标；外部仅二值森林；420 ROI +8.26 pp 选择偏差；ForTy 本地 1° 一格共享；PASTIS 单日 proxy 局限。
- §7 Conclusion 三段收束 RQ1–RQ3；删除原 CloudSEN12 定量段与“云有没有影响”独立卖点段。

### 2.10 `sections/declarations.tex`
- Data and code availability 删除 CloudSEN12；保留 AI 使用声明并更新数据可得性文字（P0-12 完成后随复现包发布）。
- AI 声明已如实补充 Anthropic Claude，与 OpenAI Codex、Google Gemini 并列。

### 2.11 `sections/supplement.tex`
- Table S1 升级为完整 160K 设置（删除 20K、TSViT、MT-sup、CloudSEN12 行；TENT/OCM 参数与耗时细节保留在附录）。
- 新增 Table S2：规范名 ↔ 内部归档标签 ↔ 角色/配置 ↔ 种子/实现 ID 对照（含 20261113–20261115、评估 20261201–20261203、S0–S3 情景别名）。内部代号仅允许出现在该复现映射表。
- 删除 CloudSEN12 段落及旧 CloudSEN12 图；删除旧 Fig. S7（升格为正文 Fig. 9）。
- 重排附录图号：旧 S2→S1、旧 S3→S2、旧 S4→S3、旧 S5→S4、旧 S6→S5、旧 S8→S6、旧 S9→S7、旧 S10→S8；全部 `\ref` 与 caption 同步更新为标准模型名。
- 新增 Table S5：法国 site-equal-weight 敏感性与美国 1,045 plots SCL 探索性结果（值直接读 Phase 1 `p09` CSV）。
- 所有引用标签改为 `tab:supp*` / `fig:supp*`，避免与正文 S0–S3 情景码在源码正则扫描中混淆。

### 2.12 `references.bib`
- 新增 `ronneberger`（U-Net 2015）、`strath_scg`（SatelliteCloudGenerator 仓库/修订）、`zanaga`（ESA WorldCover 2021 v200）。
- 将 Hendrycks 2020、Lee 2024、Wang 2021 规范为 `@inproceedings`（ICLR）；Tarvainen 2017、Wang 2025 条目类型/会议信息保持一致规范。
- BibTeX 运行无错误；仅 3 条 `Warning--empty pages`（Hendrycks/Lee/Wang21 的 ICLR 条目无页码字段），不影响引用输出；正文无未定义 citation。

### 2.13 图件与目录清理
- 新增 `figures/fig04_cloud_stress_160k.pdf`、`fig05_class_and_efficiency_160k.pdf`、`fig09_persistent_cloud_420roi.pdf`。
- 从工作目录移除未再引用的旧图文件：`fig04_cloud_stress_7series.pdf`、`fig05_tsvit_pareto.pdf`、`figS1_cloudsen.pdf`、`figS7_France_seasons.pdf`（均仍保存在 `paper_v16_backup/figures`）。
- 新增绘图脚本目录及脚本：
  - `docs/final/phase2_figures_scripts/make_phase2_figures.py`
  - `docs/final/phase2_figures_scripts/scan_phase2.py`
  - `docs/final/phase2_figures_scripts/scan_result.json`

---

## 3. 新绘制 160K 矢量图检查

脚本只读取 Phase 1 全精度 CSV；matplotlib `pdf.fonttype=42`，全部为矢量 PDF。

| 图文件 | 文件大小 (bytes) | SHA-256 | 输入 CSV | 面板与检查 |
|---|---:|---|---|---|
| `figures/fig04_cloud_stress_160k.pdf` | 37,287 | `B10B72A1655F0CC726B7A9FFAE5725500AF4323BB84AE7D09277B944445F52D8` | `p01_fig4_curves_160k.csv`; `p01_fig4_grid_160k.csv`; `p01_fig4_bins_160k.csv` | (a) 两季重叠云覆盖率扫描，0.60 不透明度，标 65% 训练覆盖上限；(b) 40% 覆盖的不透明度扫描，标 0.35/0.60/0.85 训练不透明度；(c) CAC 覆盖–不透明度网格热图（深紫格内数值已改白色提高对比度）；(d) 7 个 160K 方法 × 4 个 M 强度箱。全部使用规范名；无内部代号；误差棒为 seed SD（Dual-BN n=1 无误差棒）。 |
| `figures/fig05_class_and_efficiency_160k.pdf` | 30,906 | `DAF44A0E0D8E23D67E09FFCB297E8851B87A640DFDDA399B8484FA5C5A2295D1` | `p03_test20148_class_scores.csv`; `p03_test20148_fp_sources.csv`; `p01_fig5_latency_160k.csv` | (a) 左：Forest-class F1 Clear（斜线）vs Simulated cloud（实心），三方法；右：5 类非林的 non-forest→forest 来源率（log）；(b) 5 个定时 160K 模型的验证 F̄_cloud vs 单片中位延迟（log 轴，batch=1）；已微调 CAC 与 OCM-Median + Clear-Only 标注位置并增加左右留白，防止贴边。 |
| `figures/fig09_persistent_cloud_420roi.pdf` | 31,498 | `ED18ECB24700FC0A80355C7ACEE3BB69F70970EA65C40C890CCEDB84817CB4D4` | `p08_france_16combo_levels.csv` | (a) 0→4 季真实云替换二值森林 F1 曲线（CAC 85.69→75.10→57.30→35.58→15.64；DualSup 85.57→14.32；Clear-Only 85.70→0.40），5,000 次 region bootstrap 95% 带；(b) 16 个季节组合热图，按 Clear/单季/两季/三季/四季排序，突出 JJA 单季替换。共 2,080,204 固定位置。 |

- 新图文本自动扫描：`scan_result.json` 中 `new_figure_banned_hits: {}`，3 张新图均无内部代号/种子/站点/TSViT/20k/CloudSEN12。
- 视觉检查：使用 `mgs.exe` 转 PNG 逐一检查并修正了 fig04 图例遮挡、fig05 log 轴刻度重叠、fig09 16 组合排序；最终版本文字/图例/刻度清晰无重叠。
- 图件数值抽查示例：fig04(a) Clear-Only 20/80% coverage = 59.33/19.75%，DualSup 80% = 67.67%，CAC 80% = 66.64%；fig04(c) 最大 69.88（20%,0.25）、最小 62.63（80%,0.90）；fig05(b) CAC 1.87 ms / 69.15%，OCM-Median + CAC 48.07 ms / 67.51%；fig09 CAC 85.69→15.64%，与 Phase 1 表一致。

---

## 4. 编译日志摘要

在 `D:\zzzzz\Chong\第二周\docs\paper` 执行：

```text
pdflatex -interaction=nonstopmode main.tex   -> phase2_compile_final.log
bibtex main                                  -> 0 errors; 3 "empty pages" warnings (Hendrycks/Lee/Wang21)
pdflatex -interaction=nonstopmode main.tex
pdflatex -interaction=nonstopmode main.tex
```

最终日志 `phase2_compile_final.log` 统计：

- **Errors: 0**
- **Undefined references/citations: 0**
- **Overfull \hbox: 0**
- Underfull \hbox: 3（仅 Table 5 占位 tabularx 的窄列因长词/长表头产生，非错误，不影响版面）
- 输出：**`main.pdf`，35 页，6,029,989 bytes**
- `main.pdf` SHA-256：`875F756C3618742674EB1C7AB60E38A310FFEAA1D7A93AE83032CC912D2881D9`

### 自动正则扫描结果（`scan_phase2.py` / `scan_result.json`）

- **`main_tex_banned_total = 0`**（扫描 `main.tex`、`front`、`highlights`、`introduction`、`related_work`、`datasets`、`methods`、`results`、`discussion`、`declarations` 的非注释源码；禁用令牌清单包括 A/G/A+R/CACstar/CAC*/DualSup+FT/OCM-R+A/OCM-R+CAC/BN-only+A/TENT+A/MT-sup/CAC-LN/CloudAug/Cloud-JSD/S0–S3/20k/TSViT/CloudSEN12/historical/日期种子/站点编码/原始参数量，并新增 P0-12、test_20148、val_19661、*.csv 文件名检查）。
- **`main_pdf_question_marks = 0`**（渲染正文无 `??` 未定义引用）。
- **`main_pdf_nonlegacy_hits = {}`**（排除参考文献与附录后，渲染正文的非旧图文本无禁用代号；亦无 P0-12/test_20148/val_19661/.csv）。
- **`new_figure_banned_hits = {}`**。
- 摘要 239 词；Highlights 5 条，长度 74/59/73/72/64 字符，全部通过。
- 说明：渲染 PDF 的主文文本抽取仍会在**旧图嵌入文字**中遇到 A、S0–S3 和旧站点编码（见 §5）；这些不是正文源码残留，正文源码为 0。若期刊要求 PDF 嵌入图文字层也完全清除，需要另行重绘旧 Fig. 1/3/6/7/8 及附录旧图。
- 渲染 PDF 中旧图嵌入标签扫描摘要（已按 `scan_result.json` 记录）：A 9 次、S0–S3 8 次、日期种子 1 次、旧站点编码若干（来自旧 Fig. 3/6/7/8 与附录旧图）；全部归入“遗留旧图内部标签清单”。

---

## 5. 遗留旧图内部标签清单

以下通过 `pdftotext -layout` 对 `paper_v16_backup/figures/` 全部 18 个旧 PDF 扫描得到，列出实际抽取到的内部/遗留标签（未列出的说明无匹配）。标“仍用”表示当前工作稿仍引用，标“已移除”表示已从工作目录删除但备份保留。

| 旧图文件 | 当前状态 | 抽取到的内部/遗留标签 |
|---|---|---|
| `fig01_protocol.pdf` | 仍用（正文 Fig. 1） | `S0`, `S1`, `S2`, `S3` |
| `fig02_datasets.pdf` | 仍用（正文 Fig. 2） | 无 |
| `fig03_method.pdf` | 仍用（正文 Fig. 3） | `A`（图内 “Frozen A” 标签） |
| `fig04_cloud_stress_7series.pdf` | 已移除（由新 fig04 替代） | `A`, `G`, `A+R`, `DualSup+FT`, `OCM-R+A`, `OCM-R+CAC`, `BN-only+A`, `TENT+A`, `S1`, `S3` |
| `fig05_tsvit_pareto.pdf` | 已移除（由新 fig05 替代） | `A`, `A+R`, `OCM-R+A`, `OCM-R+CAC`, `CAC-LN`, `S0`, `S1`, `S2`, `S3`, `20k`, `TSViT` |
| `fig06_real_cloud.pdf` | 仍用（正文 Fig. 6） | `A` |
| `fig07_domains.pdf` | 仍用（正文 Fig. 7） | `A`; `D075-2021`, `D026-2020`, `D076-2019`, `D084-2021`, `D085-2019`, `D071-2020`, `D012-2019`, `D015-2020`, `D064-2021`, `D068-2021`, `D022-2021`, `D061-2020`, `D069-2020`, `D083-2020`, `D036-2020`, `D073-2022` |
| `fig08_cloudy_predictions.pdf` | 仍用（正文 Fig. 8） | `A`; `20261113`; `S1`（来自站点字符串）; `D026-2020_NF-S1-32`, `D084-2021_FA-S1-6`, `D015-2020_NA-S1-35`, `D022-2021_UF-S1-19`, `US21_18SUG_0523`, `US21_16SDD_0606`, `US21_15SUS_0916`, `US21_15SWB_0106` |
| `figS1_cloudsen.pdf` | 已移除（CloudSEN12 删除） | `A`, `CloudSEN12` |
| `figS2_transfer_errors.pdf` | 仍用（附录新 Fig. S1） | `A` |
| `figS3_US_observations.pdf` | 仍用（附录新 Fig. S2） | `US21_18SUG_0523`, `US21_16SDD_0606`, `US21_15SUS_0916`, `US21_15SWB_0106` |
| `figS4_reference_predictions.pdf` | 仍用（附录新 Fig. S3） | `A`; `20261113`; `S1`（来自站点字符串）; 8 个旧站点编码（同 fig08） |
| `figS5_cloudy_errors.pdf` | 仍用（附录新 Fig. S4） | `A`; `S1`（来自站点字符串）; 8 个旧站点编码（同 fig08） |
| `figS6_France_matched.pdf` | 仍用（附录新 Fig. S5） | `A` |
| `figS7_France_seasons.pdf` | 已移除（升格为正文新 Fig. 9） | `A` |
| `figS8_US_season_removal.pdf` | 仍用（附录新 Fig. S6） | 无 |
| `figS9_paired_effects.pdf` | 仍用（附录新 Fig. S7） | `A` |
| `figS10_repeated_flags.pdf` | 仍用（附录新 Fig. S8） | `A` |

补充说明：
- 旧 Fig. 7/8 与附录旧 Fig. S3–S5 中的站点/部门年份编码属于旧图内嵌文字；正文与表注中已删除，这些编码仅保留在附录复现表 `tab:supp4` 与旧图嵌入层中。
- 旧 `fig04_cloud_stress_7series.pdf`、`fig05_tsvit_pareto.pdf`、`figS1_cloudsen.pdf`、`figS7_France_seasons.pdf` 已不在工作稿中引用，但备份 `paper_v16_backup/figures` 保留原件。
- 工作稿当前保留的旧图内嵌标签清单即上表“仍用”行；若需要彻底消除 PDF 文字层中的内部标签，需要获得旧图原始数据/绘图脚本后重绘这些旧图（本轮只按任务要求新绘了 Fig. 4/5/9）。

---

## 6. 数值来源与诚实边界声明

1. **正文主数值**全部由 `phase1_offline_recalc/tables/` 全精度 CSV 计算后按 2 位小数呈现；差值先以全精度计算再舍入。Table 2/3/4/6/8 以及摘要/Results/Discussion/Conclusion 的数值均按此规则。
2. **唯一非 Phase 1 CSV 的正文数值表**是 Table 7（PASTIS 5 折 18 类 mIoU）：来自归档 `F/PASTIS_by_fold.csv`；已在表注与正文注明其辅助诊断定位及 CAC 为 Stage 1、仅支持 within-model 比较。补充材料中的历史补充诊断（PASTIS single-date、US season-removal ablation 等）保留自原稿附录归档，未冒充 Phase 1 重算结果。
3. **P0-12**：正文 §5.2 与 Abstract 仅保留协议、占位框与插槽注释，无任何 P0-12 数字；Table 5 所有数值格为 `---` 或占位说明。
4. **美国 CAC−DualSup**：仅报点差（+0.81/+1.77/+0.13 pp for full cohort; +0.74/+1.63/+0.03 pp nested），不编造 block-joint CI，并在 Table 6 表注与正文注明分块联合区间待上游。
5. **TENT-1step − BN-Recal**：Full-scale 验证差异 `+0.0012 pp` 以 4 位小数保留并注明；其余百分比统一 2 位。Abstract 中 planted CAC `56.53%` 是按 Phase 1 全精度 CSV 纠正后的值（蓝图示例 `56.54` 未采用）。
6. **ForTy 空间审计**：正文明确官方 100 km 分块设计与本地 1° 网格审计的区别，并明确保留 1 个共享边界格（54°N, 115°E）的如实说明；未宣称官方 100 km 无重叠已验证。
7. **CloudSEN12**：主文彻底删除；补充材料删除 CloudSEN12 段落与图；旧图文件仅保留在备份。
8. **P0-4/P0-5/P0-6/P0-7 接口注释**已保留在相关 tex 源码中（related_work、methods、results、datasets、discussion），便于队友后续合入。
9. **生成式 AI 声明**保留原作者信息模板；已如实列出 OpenAI Codex、Anthropic Claude 与 Google Gemini 的使用；仅按蓝图删除 CloudSEN12 数据可得性文字，未改动作者署名信息。

---

## 7. 终审 9 项修订复编记录（最终版）

收到终审意见后已完成以下 9 项精确修订并重新生成图件、复编与重跑 `scan_phase2.py`：

1. `sections/highlights.tex` 第 2 条方向修正为 “Paired models lose only 0.08--0.24 pp on clear ForTy stacks.”，长度 59 字符（≤85）。
2. `sections/results.tex` §5.4 逻辑修正为 “Clear-Only fell below 40% for three of the four single-season replacements (MAM 37.31%, JJA 36.76%, SON 29.00%; DJF 59.83%)”。
3. `sections/results.tex` Table 8 备注 “16-country coverage retained” 更正为 “all 16 groups retained”。
4. 正文可见文本内部任务号与工程文件名清理：
   - `datasets.tex` Table 1 删除 “(P0-12)”、将 “(dates not stored locally)” 改为 “(source dates unarchived)”；正文 `\texttt{block\_id}` 改为 “block identifier”。
   - `results.tex` Table 2/3/4 与 Fig. 5 caption 的 `\texttt{test\_20148}` / `\texttt{val\_19661}` 全部改为 “ForTy test split (20,148 patches)” / “ForTy validation split (19,661 patches)”（Table 2 为 “Formal ForTy test split (20,148 patches), 160K results”）。
   - Table 3 与 Table 8 表注中的内部 CSV 文件名删除，改为 `% Source CSVs: ...` LaTeX 注释；Table 7 表注 “Phase 1” 字样改为 “archived five-fold evaluation table”。
   - `results.tex` §5.2、Table 5 占位框/表注与 `discussion.tex` §6.4 末句的可见 “P0-12” 全部改为 “same-scene real-cloud ForTy evaluation”/等价表述；P0-12 仅保留在 `% [INTERFACE P0-12: ...]` 与 `% [P0-12 SLOT: ...]` 等 LaTeX 注释中。
5. `sections/results.tex` Fig. 5 caption 与图中 panel a 右侧的 y 轴口径统一为 “non-forest-to-forest false-positive source rate (%) by true non-forest class”。
6. `sections/front.tex` Abstract 首现 Clear-Only 处补全为 “from 46.77% for the clear-sky baseline (Clear-Only)”；修改后摘要 239 词（≤250）。
7. `sections/declarations.tex` AI 声明补充 Anthropic Claude（与 OpenAI Codex、Google Gemini 并列）。
8. 用 `chong-paper1` 重跑绘图脚本：fig04 Panel (c) 深紫格数值改为白色（亮度自适应）提高对比度；fig05 Panel (b) 微调 CAC 与 OCM-Median + Clear-Only 标注位置、增加右侧留白（x 轴上限 78）并保持左侧不贴边；已重新目视检查通过。
9. `scan_phase2.py` 新增对正文 `P0-12`、`test_20148`、`val_19661`、`*.csv` 文件名的检查，并同步重新生成 `scan_result.json`。

最终复编与扫描结果见 §4：Errors 0、Undefined 0、Overfull 0、`main_tex_banned_total = 0`、`main_pdf_nonlegacy_hits = {}`、`new_figure_banned_hits = {}`、`PASS = true`。
