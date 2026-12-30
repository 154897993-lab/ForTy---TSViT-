# Phase 4：P0-12 终审数据回填、新矢量图绘制与论文终版编译蓝图（给 Claude）

GPT 已完成 Stage B-3200 最终独立技术审核，裁决 **`PASS_WITH_NOTES`**（报告：`D:\zzzzz\Chong\第二周\项目工作区\p1_v17_revision\audits\gpt_p012_stageB3200_终审报告.md`）。**注意：所有方案与实验目录均已迁至 `D:\zzzzz\Chong\第二周\项目工作区\p1_v17_revision\experiments\`**（`docs/final/` 已清理干净，请勿再向 `docs/final/` 写入任何中间产物！）。

请你一次性完成 Phase 4 论文终版回填、新矢量图绘制、零算力附录补全、自动化清查与 MiKTeX 编译，使 [docs/paper/main.pdf](file:///D:/zzzzz/Chong/第二周/docs/paper/main.pdf) 达到可直接投稿 JAG 的终稿水准。

---

## 一、绝对不可违背的终审红线（来自 GPT 终审报告）

1. **严禁引用 `pixel_2x2_derived` 像素四格表**：只可引用 4 个精确像素域支持数（`all_S_valid`, `all_S_cloud`, `all_S_clear_in_cloudy`, `all_S_ocm_cloud`）及注明分母的槽级 `SCL × OCM` 交叉表，不得据此算像素级 IoU / 一致率 / 误检率。
2. **严禁报告稀疏补年（2019/2021）分档的 Macro3**：补年仅 45 槽（分档 3 / 4 / 38），低档与中档缺至少一类森林真值、高档严格晴区缺人工林——稀疏分档 Macro3 一律标 `---`（NA），仅描述性报告补年合并 `all` 档（且注明无正式 CI，不可冒充 `2020-only`）。
3. **严格区分“登记地点/槽”与“正支持地点/槽”**（2020-only S 臂）：
   - `all_S_valid`：`3,197` 点 / `12,719` 槽（登记 3,199 / 12,726）；
   - `all_S_cloud`：`3,197` 点 / `12,713` 槽；
   - `all_S_clear_in_cloudy`：`2,317` 点 / `3,668` 槽；
   - `all_S_ocm_cloud`：`3,195` 点 / `11,788` 槽；
   - `fixed_S_cloud`：`3,140` 点 / `12,487` 槽（含 C 臂有效交集）。
4. **诚实呈现 `CAC − DualSup` 两套区间，严禁宣称“CAC 稳定优于 DualSup”**：
   - 在 `all_S_cloud` 上，设计加权差 `+0.41 pp`（分层 FPC Taylor 95% CI `[+0.06, +0.76]` 为正），但未加权差 `+0.36 pp` 的 1° 空间块自助 95% CI `[-0.09, +0.82]` 跨零（设计加权 1° 块 CI 亦跨零）；严格晴区两套区间均跨零；且 `Oracle-Median` 在真实重云下高于 `CAC`/`DualSup`（因使用真实目标 SCL 掩膜与三季晴空供体）。
5. **严禁宣称“全球亚像元配准已通过”或“冒充全量 20,148 实测”**：
   - 明确表述为 **ForTy test 抽样框（20,148 地块）上的 3,200 地块全球分层概率样本（10 个非空半球×15°纬带层，12,800 个季节槽位，设计权重 `N_h/n_h`）**；
   - 明确静态分半球名义格网（北 `H4b` / 南 `H1_round`）未通过独立 100 点双日 0.5 px 绝对定位门槛，但 3,140 正支持地点（12,487 槽）的双臂 `S/C` 配对几何敏感性证明总体分数与方法差值对观测亚像元偏移不敏感（点差 `|G| ≤ 0.038 pp`，`|D| ≤ 0.027 pp`，同时 95% 区间半径 `≤ 0.035 pp`，剔除 29 个开发点后仍 `≤ 0.039 / 0.028 pp`，全部严格落入 `±1.0 / ±0.5 pp` 容差；注意区分点估计 `≤0.04 pp` 与同时区间上界 `0.072 pp`）；
   - 明确使用锚点距离层完备早停 SCL（在 37 点试点 `148/148` 严格等价于穷举），报告入选日期分布而非未选候选全量云直方图；明确 `DualSup-Matched`（E05）权重本地缺失，未纳入本表。
6. **严禁任何内部文件名、内部代号、占位符出现在正文中**（顺手清理 `supplement.tex` 第 161 行残留的 `p09_france_intervals_and_sensitivity.csv`、`p09_us_statistics_status.csv` 文本！）。

---

## 二、新建矢量图（由脚本直接从已审核 CSV 生成）

脚本保存到：`D:\zzzzz\Chong\第二周\项目工作区\p1_v17_revision\experiments\phase2_figures_scripts\make_fig_p012_real_cloud.py`
图片输出到：`D:\zzzzz\Chong\第二周\docs\paper\figures\fig06_forty_real_cloud_3200.pdf`（放在 §5.2，LaTeX 自动顺延后续图编号，无需手改编号；请确认 `fig06_real_cloud.pdf` 仍在原位给 §5.3 用，文件名不冲突！）。

**三面板高颜值出版级矢量图（300+ dpi 矢量字体、色盲友好配色、与 Fig. 4/5/9 风格完全统一、无文字重叠）**：
- **Panel (a)**：`2020-only` ForTy 真实云 3 类森林 Macro-F1（设计加权均值 ± SD，`n=3` seeds）跨 4 评价域分组柱状图：`Clear in cloudy`、`Whole cloudy scene`、`SCL cloud+shadow`、`OCM cloud+shadow`（4 方法：`Clear-Only`、`DualSup`、`CAC`、`Oracle-Median`），标清各域正支持地点数与 `+14.90 pp` / `+15.46 pp` 关键增益标注；
- **Panel (b)**：左半/上部展示 `all_S_cloud` 随 **SCL 云量三档（`5–20%`, `20–50%`, `≥50%`）** 的衰减曲线（4 方法，设计加权），右半/下部展示 `all_S_cloud` 下的 **3 类森林分项 F1（Natural, Planted, Tree crops）**（从 `table_primary_2020_only.csv` 直接读取），直观呈现人工林（Planted）在真实云下同样是最弱类；
- **Panel (c)**：双臂几何敏感性森林图（`table_geometry_sensitivity_SC.csv`，`all_3200`，`common` 与 `fixed_S_cloud` 两个主域的 4 个 `G_m` 与 5 个 `D_m` 点估计 + 同时 95% 区间，虚线标出 `±0.5 pp` 方法差容差边界，视觉震撼地展示所有区间紧贴零轴 `< ±0.08 pp`！）。

请用 `read_file` 或自检脚本渲染 PNG 预览（测完删除临时 PNG！）肉眼确认无标签裁切/重叠后才定稿。

---

## 三、逐文件精确修改清单（`D:\zzzzz\Chong\第二周\docs\paper\`）

### 1. `sections/front.tex` 与 `sections/highlights.tex`
- **`front.tex`**：填充 `% [P0-12 SLOT]`，精准浓缩加入 ForTy 同场景真实云核心结论（3,200 分层概率样本、2020-only 12,726 槽、`all_S_cloud` 设计加权 `+14.50 / +14.90 pp`、未加权 `+14.93 / +15.29 pp`、几何敏感性点差 `< 0.04 pp`），确保 **Abstract 总词数严格 ≤ 250 words**（推荐 235–248 words）！删除 `% [P0-12 SLOT...]` 注释。
- **`highlights.tex`**：更新第 3 条或统筹 5 条，把 ForTy 同地块真实云 `+14.90 pp` 也放进 Highlights，确保 **5 条每条含空格均严格 ≤ 85 characters**！

### 2. `sections/datasets.tex`（§3.3 与 Table 1）
- **Table 1**：更新 ForTy 行的 `Spatial unit` / `Labels and reference input` 简要体现 3,200 分层概率样本的同场景真实云验证。
- **§3.3 `Same-scene real-cloud ForTy evaluation protocol`**：从将来时改为精准过去时，完整写清：
  - 3,200 点全球分层概率抽样（10 非空半球×15°纬带层、`N_h/n_h` 设计权重、75–90°N 与 45–60°S 全取、17 个零有效点留在抽样框中不丢弃）；
  - 2020 优先 → 2019 → 2021 顺序补缺、同锚点距离层完备后的早停 SCL 选片（`D_s≥95%`、`q_scl≥5%`、10 带交集 `≥95%`，37 点试点 148/148 等价）；
  - 名义分半球静态格网（北 `H4b` / 南 `H1_round`，坦诚独立 100 点静态绝对定位未过 95% 双日 0.5 px 门槛）+ 独立低云控制日配对校准臂（C 臂）实测几何敏感性（预注册容差 `±1.0 / ±0.5 pp`）；
  - OCM 1.8.1 `raw256`（未裁剪浮点 BOA B4/B3/B8，中心裁 128 与分割共用中心像元，单帧模式）独立交叉核验；
  - 9 枚验证权重严格 FP32 同设备成对推理（`DualSup-Matched` 本地缺失未入表）；
  - 两套不确定性口径（分层 FPC Taylor 设计加权 95% CI vs 未加权 1° 空间块配对自助 95% CI `B=5,000`，明确区分估计对象）。
  - 删除 `% [INTERFACE P0-12...]` 占位注释。

### 3. `sections/results.tex`（§5.2 新 Table 5 + 新 Fig. 6 + 完整分析）
- 完全替换原 §5.2 占位文字与占位 Table 5：
  - **正文**：清晰叙述覆盖漏斗（12,771/12,800 命中、29 无候选含 23 极夜槽、0 槽错误、12,726 为 2020-only、36/9 跨年补缺）、主表 2020-only 设计加权与未加权结果、3 类森林分项表现（确认人工林在真实云下仍是最弱类！直接从 `table_primary_2020_only.csv` 提取精确数值）、有云景内晴空零退化、OCM `raw256` 独立掩膜交叉验证一致、`CAC − DualSup` 两套区间诚实对照、`Oracle-Median` 领先 `+9.90 pp`（设计加权）的物理原因、双臂 `S/C` 几何敏感性全部通过（含剔除开发点 `exclude_dev`）、以及稀疏 2019/2021 补年与跨年晴空一致性的审慎摘要（指向 Supplementary Table S6）。
  - **新 Table 5（`tab:5`）**：
    - Panel (a)：`2020-only` S 臂 4 方法 3-class forest Macro-F1（`mean ± SD`，并列 **Design-weighted** 与 **Unweighted**），包含 4 个核心评价域（逐行标明正支持地点/槽数）+ `all_S_cloud` 下的 3 个 SCL 云量档（`5–20%`、`20–50%`、`≥50%`）；
    - Panel (b)：4 个核心配对差值（`DualSup − Clear-Only`, `CAC − Clear-Only`, `CAC − DualSup`, `DualSup − Oracle-Median`）在 4 个核心域上的 **Design-weighted [FPC Taylor 95% CI]** 与 **Unweighted [1° block 95% CI]**；
    - 表格脚注严谨写清：8 类混淆矩阵上算 3 类森林 Macro-F1、正支持数 vs 登记数、两套 CI 估计对象不同、`Oracle-Median` 使用目标 SCL 掩膜、`DualSup-Matched` 缺席。
  - 插入新图 `figures/fig06_forty_real_cloud_3200.pdf`（`\label{fig:forty_real_cloud}`）。

### 4. `sections/discussion.tex`（§6 讨论 + §6.3 综合边界表 + §7 结论）
- **§6.1**：补入真实云下的两大核心洞察：① 人工林在真实 Sentinel-2 云下依然是最弱类，验证了模拟云的类级诊断；② 深入解释“模拟云 vs 真实云上 `Oracle-Median` 反转”的物理机制（60% 不透明度模拟云保留约 40% 地表残余信号，使配对监督超过中位修复 +5.64 pp；而真实重云 `≥50%` 含大量厚不透明云和云影，几乎完全遮挡地表，此时拥有真实 SCL 掩膜与三季晴空供体的 `Oracle-Median` 反而高出约 9.9–10.2 pp，但无掩膜配对训练仍能挽回约 60% 的退化、比 `Clear-Only` 高 `+14.90 pp`！）。
- **§6.3**：新增一张精炼高信息密度的 **Operating-Regime & Evidence-Boundary Synthesis Table**（如 `Table 9`），一目了然汇总 4 种运行工况（晴空参考 / 模拟单双季云 / 真实单季云 [ForTy 3 类 & 法美二分类] / 持续 3–4 季云）的数据域、核心表现、主导失效边界与工程建议。
- **§6.4 局限性与未来工作** 及 **§7 结论**：
  - 删除所有“ForTy 真实云尚未执行”的旧表述，改为诚实报告 Stage B-3200 已完成及其科学边界（3,200 全球分层概率样本而非 20,148 全量实测；名义分半球静态格网 + 双臂配对几何敏感性 `<0.04 pp` 点差但未证全球绝对 0.5 px 定位；早停 SCL 不报未选候选云分布；`DualSup-Matched` 缺失；跨年晴空仅 18 槽）；
  - 结论部分同步补入 ForTy 真实云 3 类森林 `+14.50 / +14.90 pp`（设计加权）与持续云失效边界的完整闭环。

### 5. `sections/supplement.tex`（新增 2 张高质量附录表 + 清理残留文件名）
- **清理第 161 行** `\tnote` 中残留的 `p09_france_intervals_and_sensitivity.csv` 与 `p09_us_statistics_status.csv` 文件名！
- **新增 Supplementary Table S6**（Stage B-3200 扩展验证与敏感性明细）：
  - (a) 10 个纬带层配额、权重、12,800 槽覆盖漏斗（`12,771` 命中 / `29` 无候选 / `0` 错误；`2020/2019/2021` = `12,726 / 36 / 9`）、4 个精确像素域支持数与槽级 `SCL × OCM` 交叉计数（**严禁放入 `pixel_2x2_derived`！**）；
  - (b) 3 类森林分项 P/R/F1（`2020-only`, `all_S_cloud`, 设计加权 & 未加权）与稀疏补年 `2019/2021` 合并 `all` 档（低/中档严格标 `---`）+ 全年份合并敏感性；
  - (c) 双臂 `S/C` 几何敏感性全表（`all_3200` 与 `exclude_dev`，点差与同时 95% 区间）及跨年晴空逐波段 MAE/Bias 范围摘要（注明 2019/2021 仅 13/5 槽）。
- **新增 Supplementary Table S7**（ForTy 正式测试集 20,148 地块完整 8 类 P/R/F1，直接由 `项目工作区/p1_v17_revision/experiments/phase1_offline_recalc/tables/p03_test20148_confusion_long.csv` 计算导出！覆盖全部 8 类：Natural, Planted, Tree crops, Other vegetation, Built areas, Water, Ice, Bare ground，彻底消除“8 类做了没全展示”的审稿隐忧）。

---

## 四、编译、全量自动化清查与验收要求

1. 用本地 `D:\MiKTeX\miktex\bin\x64\pdflatex` + `bibtex` 完整编译 `D:\zzzzz\Chong\第二周\docs\paper\main.tex`（`pdflatex → bibtex → pdflatex → pdflatex`），确保 **0 Errors、0 Undefined references/citations、0 Overfull \hbox 溢出严重项**。
2. 更新并运行自动化清查脚本（保存到 `项目工作区\p1_v17_revision\experiments\phase2_figures_scripts\scan_phase4.py`，结果写入 `scan_phase4_result.json`）：
   - 验证 Abstract 词数 `≤ 250`；
   - 验证 5 条 Highlights 每条含空格 `≤ 85` 字符；
   - 验证全文 PDF/TeX **零残留**：`P0-12`、`SLOT`、`pending execution`、`not yet executed`、`test_20148`、`val_19661`、`CACstar`、`E05`、`p09_`、`pixel_2x2_derived`、内部路径等；
   - 验证 Table 5 / Fig. 6 / Table S6 / Table S7 全部核心数值与源 CSV 误差 `< 0.01 pp`；
   - 清理任何临时图片预览或测试文件！
3. 写出 Phase 4 完成回执至：
   `D:\zzzzz\Chong\第二周\项目工作区\p1_v17_revision\plans_and_briefs\PHASE4_FINAL_RECEIPT.md`
4. 完成后直接通知主控：
   `herdr agent prompt w3:p1 "Phase 4 论文终版回填、新矢量图绘制与 PDF 编译全部完成！回执 D:\zzzzz\Chong\第二周\项目工作区\p1_v17_revision\plans_and_briefs\PHASE4_FINAL_RECEIPT.md。摘要：..."`
