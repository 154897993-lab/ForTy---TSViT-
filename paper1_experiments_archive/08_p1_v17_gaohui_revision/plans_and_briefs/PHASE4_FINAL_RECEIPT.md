# Phase 4 论文终版回填、新矢量图绘制与编译回执（修订版：细节收尾 + 排版精修完成）

- 日期：2026-12-30
- 依据：`plans_and_briefs/phase4_论文终稿回填与打磨蓝图_for_claude.md`；GPT Stage B-3200 终审 `PASS_WITH_NOTES`（`audits/gpt_p012_stageB3200_终审报告.md`）
- 范围：仅修改 `docs/paper/` 与 `p1_v17_revision/experiments/phase2_figures_scripts/` 及本回执；**未向 `docs/final/` 写入任何文件**；未改动冻结原包、B3200 输出与 AWS Spot。

## 1. 交付物与关键校验

| 项目 | 结果 |
|---|---|
| 新矢量图 | `docs/paper/figures/fig06_forty_real_cloud_3200.pdf`（43,605 B；脚本 `make_fig_p012_real_cloud.py`，3 面板，直接读取已审核 CSV） |
| 旧图保留 | `docs/paper/figures/fig06_real_cloud.pdf` 保持原位；正文自动顺延：新图 Fig. 6，原 Fig. 6→Fig. 7，原 Fig. 7→Fig. 8，原 Fig. 8→Fig. 9，原 Fig. 9→Fig. 10；所有 `\ref{}` 自动更新 |
| 论文 PDF | `docs/paper/main.pdf` **43 页**，6,105,621 B；SHA256 `864757185bbe6f1306fbad13279c8e5c7fbdd4c8a41d5c8b375be2d5552dab42` |
| 新图 SHA256 | `c35419d9a1dd7936bf82e8c120d552b0a41e86b0a21e3547fce984f9c99c63d2` |
| 新图脚本 SHA256 | `bef3dfc4f1e82fda4225a5f63f80e5036764783a5449b89c74b8c7e260a4369e` |
| 编译 | MiKTeX `pdflatex → bibtex → pdflatex → pdflatex`；**0 Errors、0 Undefined refs/citations、0 Overfull、0 Underfull**（log 最后写入 43 页） |
| 自动清查 | `experiments/phase2_figures_scripts/scan_phase4.py` → `scan_phase4_result.json`：**`PASS = true`，`failures = []`**；SHA256 `760378983db639791be7472cdc5c9e3c4f2b39a16d25ffddd856ad20734dbfe7` |
| 临时文件 | 已删除 `_preview_fig6.png`、`_phase4_*.tex` 与临时建表脚本；扫描确认无残留临时图片/测试文件 |

## 2. 逐文件修改

- `sections/front.tex`：重写 Abstract，加入 ForTy 真实云核心结果（3,200 分层概率样本、12,800 槽/12,726 个 2020 槽、`SCL cloud+shadow` 设计加权 +14.90/+14.49 pp、未加权 +15.29/+14.93 pp、几何敏感性点差 <0.04 pp、CAC−DualSup 双区间与跨零说明）；**Abstract 的 DualSup 增益已由 14.50 改为 14.49 pp，与 Table 5 及原始 CSV 差值 +14.494603 pp 精确一致**；删除 `% [P0-12 SLOT]`；**245 words ≤250**。
- `sections/highlights.tex`：更新为 5 条，加入 ForTy 真实云 +14.90 pp；5 条字符数（含空格）依次 **74 / 73 / 69 / 72 / 64 ≤85**。
- `sections/datasets.tex`：Table 1 ForTy 行改为 3,200 分层概率样本同场景真实云验证；§3.3 改为过去时完整协议（10 个非空半球×15°纬带层、`N_h/n_h`、全取层、17 个零有效点保留与 3 个入样、2020→2019→2021、`D_s≥95%`/`q_scl≥5%`/十带交集≥95%、同锚点距离层完备早停、37 点试点 148/148 等价、静态分半球名义格网未过 100 点 0.5 px 绝对定位门槛、C 臂配对校准、`raw256` 单帧 OCM、9 枚严格 FP32 权重、DualSup-Matched 缺失、两套不确定性口径）；删除全部占位注释与“pending upstream metadata”措辞。
- `sections/results.tex`：完全替换 §5.2 占位文字与占位 Table 5；新增完整 **Table 5（a 宏平均/正支持计数与 3 档 SCL；b 四差值×四域×两套区间）**、**Fig. 6** 与完整分析（覆盖漏斗、正支持与登记数区分、人工林最弱类、有云景内晴空零退化、OCM 交叉核验、CAC−DualSup 两套区间诚实并列、Oracle-Median 物理领先、双臂 S/C 几何敏感性、稀疏补年与跨年 sanity 边界），删除所有 `% Source CSVs` 与 `P0-*` 注释。**§5.2 正文、Table 5、Fig. 6 caption 中的带下划线字段名已全部替换为干净学术名称**：`all_S_valid`→Whole cloudy scene，`all_S_cloud`→SCL cloud+shadow，`all_S_clear_in_cloudy`→Clear in cloudy，`all_S_ocm_cloud`→OCM cloud+shadow，`fixed_S_cloud`→Paired cloud+shadow，`all_3200`→full 3,200 sample，`Macro3`→three-class forest macro-F1；Table 5 脚注保留五个域的清晰定义。
- `sections/discussion.tex`：§6.1 增加真实云人工林最弱类验证与模拟/真实云 Oracle-Median 反转物理解释；§6.2 增加真实云 CAC−DualSup 双区间克制表述；§6.3 新增 **Table 9** Operating-Regime & Evidence-Boundary Synthesis Table（晴空/模拟云/真实单季云/持续 3–4 季云四工况）；§6.4 与 §7 删除“尚未执行”表述，改为已完成 Stage B-3200 的诚实边界收口。
- `sections/supplement.tex`：清理第 161 行 `p09_*.csv` 文件名；Table S2 `CAC / CACstar`→`CAC`；新增 **Table S6（a/b/c）** 与 **Table S7（8 类完整 P/R/F1，5 模型×8 类，共 240 个 mean±SD 单元）**。
- `sections/declarations.tex`、`introduction.tex`、`methods.tex`、`related_work.tex`：删除 pending/INTERFACE/内部注释，更新研究现状与数据可用性表述。
- `main.tex`：加入 `longtable` 宏包（最终 S6/S7 以普通表格实现，log 无 longtable 警告）。
- `make_fig_p012_real_cloud.py`（本次收尾修订）：① Panel (c) 横轴改为 `C - S / method-difference contrast (pp)`；② Panel (c) 纵轴内部代号 `A`/`A+R` 全部改为规范名（`G: Clear-Only`, `G: Oracle`, `G: DualSup`, `G: CAC`, `D: Oracle - Clear`, `D: DualSup - Clear`, `D: CAC - Clear`, `D: CAC - DualSup`, `D: DualSup - Oracle`）；③ Panel (b)/(c) 标题与标注去掉 raw 下划线列名（`all_S_cloud`→`SCL cloud+shadow`、`all_3200`→`full 3,200 sample`、`common`→`Whole scene (common)`、`fixed_S_cloud`→`Cloud+shadow (fixed S)`）；Panel (c) 改为正规图例（带边框、留白，不贴边），删除旧 text 注记；预览图检查无重叠后已删除。
- `scan_phase4.py`（本次收尾更新）：新增 Abstract 14.49 精确校验、主文 PDF 无 raw 下划线字段名校验、results.tex 干净名称与 Table 5 脚注定义校验、Fig. 6 横轴/纵轴规范名/标题/图例/无 raw 下划线校验。

## 3. GPT 终审红线逐条核对

1. **禁用 `pixel_2x2_derived`**：全文 TeX/PDF 零出现；仅报告 4 个精确像素域支持数（`all_S_valid` 178,240,532；`all_S_cloud` 148,416,739；`all_S_clear_in_cloudy` 18,281,791；`all_S_ocm_cloud` 141,395,287；均注明为全部入选槽 2020+fallback）与注明分母 12,771 的槽级 SCL×OCM 交叉计数（11,838/933 与 11,644/1,127）；正文明确不计算像素级 IoU/一致率/误检率。
2. **稀疏补年分档 NA**：45 个补年槽（2019:36，2021:9；分档 3/4/38）；Table S6 中三档的 Macro3 DW/UW 一律 `\texttt{---}`，并注明低/中档缺至少一类森林真值、高档严格晴区缺人工林；仅报告补年合并 `all` 档描述性 three-class forest macro-F1（无正式 CI，明确不是 2020-only）及全年份合并敏感性。
3. **正支持 vs 登记数**：正文与 Table 5 逐行标明正支持地点/槽：Whole cloudy scene 3,197/12,719、SCL cloud+shadow 3,197/12,713、Clear in cloudy 2,317/3,668、OCM cloud+shadow 3,195/11,788、Paired cloud+shadow 3,140/12,487；Table 5 脚注明示登记数为 3,199/12,726（前四域）与 3,142/12,500（Paired cloud+shadow）。几何敏感性正文单独说明 3,140 正支持点/12,542 配对槽（含补年）及剔除开发点后 3,111 点/12,428 槽。
4. **CAC−DualSup 两套区间诚实并列**：SCL cloud+shadow 设计加权 +0.41 pp [FPC Taylor +0.06,+0.76]，未加权 +0.36 pp [1°块 −0.09,+0.82] 跨零，设计加权 1°块敏感性 [−0.06,+0.86] 亦跨零；严格晴区两套区间均跨零（设计 −0.11 [−0.63,+0.40]，未加权 +0.005 [−0.62,+0.62]）；全文无“CAC 稳定优于 DualSup”结论。Oracle-Median 真实重云下高 9.9–10.4 pp 的掩膜/三季晴空供体原因已写明。
5. **抽样框与几何边界**：明确为 ForTy test 抽样框（20,148）上的 3,200 地块全球分层概率样本（10 非空半球×15°纬带层、12,800 槽、设计权重 `N_h/n_h`），非 20,148 全量实测；静态分半球名义格网未通过 100 点双日 0.5 px 绝对定位门槛；几何点差 `|G|≤0.038 pp`、`|D|≤0.027 pp`（剔除开发点 ≤0.039/0.028 pp），同时 95% 区间半径 ≤0.035 pp，全部落入 ±1.0/±0.5 pp；**明确区分点估计 <0.04 pp 与同时区间上端 0.072 pp（剔除后 0.073 pp）**；只报告入选日期三档分布 941/1,245/10,540（≥50% 82.82%）而非未选候选直方图；`DualSup-Matched` 缺失未入表；9 枚权重严格 FP32 已写明；跨年晴空仅 18 个 S 臂槽（13/5）已写明。
6. **零内部残留**：所有 TeX（含 supplement 与模板）及完整 PDF 扫描 0 命中 `P0-12`、`P0-*`、`SLOT`、`[INTERFACE`、`pending execution`、`not yet executed`、`test_20148`、`val_19661`、`CACstar`、`E05`、`p09_`、`pixel_2x2_derived`、`.csv`、`Source CSV`、`docs/final`、`项目工作区`、`p012_`、`b3200`、`Stage B-3200`；PDF 无 `??`。**主文 PDF（Supplementary material 之前）与 results.tex 均 0 命中 `all_S_`、`fixed_S_`、`all_3200`、`Macro3` 等 raw 下划线字段名。**

## 4. Table 5 / Fig. 6 / Table S6 / Table S7 数值清查

扫描脚本从 PDF 紧凑文本抽取并逐单元比对 CSV（显示精度下最大舍入误差见下）：

- Table 5：96 项数值检查全部通过（40 个 2020-only 宏平均单元 + 24 个 SCL 分档单元 + 32 个差值/区间单元）；最大显示舍入误差 **0.004986 pp < 0.01 pp**；干净名称齐全、脚注五域定义齐全。
- 新 Fig. 6：存在、已包含、旧图仍在位；PDF 中 Fig. 6 为新图、原跨区图顺延为 Fig. 7；图内文本含 `+14.90 pp`、`+15.46 pp`、`Planted weakest`；**Panel (c) 横轴为 `C - S / method-difference contrast (pp)`，纵轴为规范方法名（无 `A`/`A+R`），Panel (b)/(c) 标题/图例无 raw 下划线列名，图例为 `Whole scene (common)`、`Cloud+shadow (fixed S)`、`±0.5 pp tolerance`**。
- Table S6：176 项检查全部通过（10 层 `N_h/n_h/w_h`、覆盖漏斗、4 像素域支持、槽级交叉、primary 72 个类级单元、fallback/combined 宏平均、全部 36 行几何敏感性与 6 行跨年范围）；几何 4 位显示最大舍入误差 **0.00005**；稀疏分档 `---` 校验通过。
- Table S7：248 项检查全部通过（240 个 mean±SD 单元 + 8 个类别名）；最大显示舍入误差 **0.004955 pp < 0.01 pp**。
- Abstract 245 words，且含 `14.90 and 14.49 pp design-weighted`、不含 `14.50 pp`；Highlights 5 条均 ≤85 字符；编译 0 errors / 0 undefined / 0 overfull / 0 underfull；主文 raw 字段名 0；临时文件残留 0；`scan_phase4_result.json` 的 **PASS = true**。

## 5. 备注

- `SCL cloud+shadow` 的 `DualSup − Clear-Only` 设计加权原始 CSV 差值为 **+14.494603 pp**，Abstract 与 Table 5 现均为 **+14.49 pp**（误差 0.0046 pp <0.01 pp）；CAC 对应原始差值 +14.8998 pp → +14.90 pp。
- Panel (c) 纵轴采用用户示例的简洁规范名（`G: Oracle`、`D: Oracle - Clear` 等），以保证纵轴标签与左面板不重叠；图例/标题采用 `Whole scene (common)` 与 `Cloud+shadow (fixed S)`。
- 本回执只记录 Phase 4 本地工作；远端 Virginia Spot 与 `spotwatch_va` 未由本次操作改动。
- DualSup 命名本轮按用户要求暂不修改，待用户确认命名建议后再动。

**结论：Phase 4 细节收尾完成，自动清查 PASS。**


## 6. 排版精修（行号删除 + 表格最优值加粗）

### 6.1 删除 PDF 左侧行号
- `docs/paper/main.tex` 已删除 `\usepackage{lineno}` 与 `\linenumbers`；四步重编译后 PDF 左侧无行号，log 0 Errors / 0 Undefined / 0 Overfull / 0 Underfull。

### 6.2 表格最优值加粗规则与落位
- **Table 2**：每个性能指标列（Clear ref.、1-Season、2-S Disjoint、2-S Overlap、$\bar F_{\rm cloud}$、Ext. simulator）跨方法最优加粗；并列最优同加粗（Clear ref. 的 Clear-Only/Oracle 70.98 与 $\bar F_{\rm cloud}$ 的 DualSup/CAC 69.97 均并列加粗）。元数据列不加粗。
- **Table 3a**：每个森林类（Natural、Planted、Tree crops）内，5 方法比较的每个 P/R/F1 列最优加粗；Clear 参考中 Clear-Only 与 Oracle-Median 完全相同的 P/R/F1 并列加粗；面板 (b) 非森林误报分解不加粗。
- **Table 4**：Clear reference、$\bar F_{\rm cloud}$、Ext. sim.、$M>0.9$ 四个性能指标列跨方法最优加粗（Dual-BN 单种子参考在 Clear reference 为列最优也加粗；DualSup-Matched 在 $M>0.9$ 为列最优加粗）。
- **Table 5a**：每行在 Design-weighted 组与 Unweighted 组各自 4 方法内最优加粗（本表各行两组最优均为 Oracle-Median）；同时在每组内给最优无掩膜方法加下划线 `\underline{...}`（多数行 CAC，Clear in cloudy DW 与 SCL 20–50% 为 DualSup）；Table 5 脚注写明“bold marks the best of the four methods within each domain/stratum and weighting group; underline marks the best mask-free method (excluding Oracle-Median). Panel (b) reports paired contrasts and is not bolded.”。
- **Table 6a**：France 520 / US 1,045 / US 560 三个区块内，每个指标列（Clear、Cloudy scene、Clear in cloudy、Cloud pixels）区块内最优加粗；Panel (b) 差值表不加粗。
- **Table 7**：仅 Clear median 与 Cloudy 两列最优加粗（Clear median 为 Clear-Only 49.95；Cloudy 为 DualSup 21.20）；$\Delta$ 列不加粗。
- **Table S3**：每个 cohort × view 行内，Prec. 列组三方法最优与 Recall 列组三方法最优分别加粗；表注说明规则。
- **Table S5**：S5a 每个视图行内三个绝对 F1 方法列最优加粗（Clear-Only 80.07 / CAC 73.01 / 77.19 / 70.29），差值列不加粗；S5b 每个指标列跨变体最优加粗（含 $\Delta$ cloudy、$\Delta$ cloud pixels 列的最大增益；Routing 与 Routing+fusion 并列处同加粗）。
- **Table S7**：8 个类别各自 5 方法内每个 Clear/Simulated-cloud 的 P/R/F1 列最优加粗；并列最优同加粗（如 Clear P/R/F1 的 Clear-Only 与 Oracle-Median 相同值）；表注说明规则。
- **未加粗**：Table 5b/6b 差值表、Table 8 漏斗表、Table S6 配额/覆盖/几何敏感性/跨年范围表等纯元数据或差值表均不加粗。
- 全表注均加入简洁英文加粗规则（results.tex 6 条 “Bold marks …”/“bold marks …”，supplement.tex 4 条）；Table 5 脚注另含下划线规则。

### 6.3 编译、扫描与数值兼容
- 四步重编译 `main.pdf`：**43 页，0 Errors、0 Undefined refs/citations、0 Overfull、0 Underfull**（log 最终写入 43 页）。
- `scan_phase4.py` 新增 `typesetting_refinement` 校验并复跑：`lineno_removed=true`；results.tex 中 `\mathbf{}` 61 处、`\underline{}` 16 处；supplement.tex 中 `\mathbf{}`/`\textbf{}` 130 处；规则表注 results 6 条、supplement 4 条；`table5_underline_rule_note=true`；`typesetting_refinement.ok=true`。
- `\mathbf{}` 与 `\underline{}` 未影响 PDF 文本抽取：Table 5 96 项、Table S6 176 项、Table S7 248 项数值验证仍全部通过（最大显示舍入误差分别 0.004986 pp、0.00005、0.004955 pp）；主文 raw 下划线字段名 0；Figure 6 全部新标签/图例检查通过；`PASS=true`，`failures=[]`，临时文件残留 0。
