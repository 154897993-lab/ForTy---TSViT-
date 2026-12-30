# Phase 2 论文彻底重构执行蓝图（交付 Claude 执行，待 Phase 1 经 GPT 审核通过后启动）

- **方案制定与审核**：Antigravity（总体框架、逻辑递进与文字质量终审）
- **数值溯源基准**：Phase 1 经 GPT 审核封存的全精度 CSV（`docs/final/phase1_offline_recalc/tables/`）
- **执行者**：Claude（`w3:p7`）
- **绘图与编译环境**：
  - Python 绘图：`D:\Anaconda\envs\chong-paper1\python.exe`（已装 `numpy 2.5.4`、`matplotlib 3.11.2`）
  - LaTeX 编译：`D:\MiKTeX\miktex\bin\x64\pdflatex.exe` & `bibtex.exe`（或 `latexmk.exe`）

---

## 一、执行前强制安全与质量铁律

1. **先完整备份原稿**：在改动 `docs/paper/` 任何文件之前，先将当前 `docs/paper/` 完整只读备份至 `docs/paper_v16_backup/`（切勿删改原备份）。
2. **彻底清除内部代号与工程流水账（零容忍清单）**：
   全文正文、摘要、标题、图注、表头、表注中，**禁止出现**以下内部代号或工程痕迹：
   - 禁用单字母/内部模型名：`A`、`G`、`A+R`、`CACstar`、`CAC*`、`DualSup+FT`、`OCM-R+A`、`OCM-R+CAC`、`BN-only+A`、`TENT+A`、`MT-sup`、`CAC-LN`、`CloudAug`、`Cloud-JSD`
   - 禁用内部场景/历史/种子/站点代号：`S0`、`S1`、`S2`、`S3`（改为语义名）、`20k subset`、`historical`、`20261113`、`20261114`、`20261115`、`20261201`、`D026-2020_NF-S1-32`、`D075-2021`、`US21_18SUG_0523`（具体日期种子、ROI 编号和 SHA-256 仅允许放在补充材料复现附表中）
   - 禁用裸工程碎数：`16,370,688`、`2,944`、`3,686`（参数量统一以 `M` 表示，如 `1.97M`、`16.37M`；仿射参数细节移入 Supplement）
3. **强制统一标准学术命名表**：

| 内部原名 | 正文/图表唯一标准名 | 表格紧凑名（必要时配表注） |
|---|---|---|
| `A` | `Clear-Only` | `Clear-Only` |
| `G` | `Random-Erase` | `Random-Erase` |
| `A+R` | `Oracle-Median` | `Oracle-Median` |
| `OCM-R+A` / `OCM-R+CAC` | `OCM-Median + Clear-Only` / `OCM-Median + CAC` | `OCM-Med + Clear` / `OCM-Med + CAC` |
| `DualSup` | `DualSup` | `DualSup` |
| `DualSup+FT` | `DualSup-Matched` | `DualSup-Matched` |
| `CAC` / `CACstar` | `CAC` | `CAC` |
| `Cloud Dual-BN` | `Dual-BN` | `Dual-BN` |
| `BN-only+A` / `TENT+A` | `BN-Recal` / `TENT-1step` | `BN-Recal` / `TENT-1step` |
| `S0` | `Clear reference` | `Clear` |
| `S1` | `Single-season cloud` | `1-Season` |
| `S2` | `Two-season disjoint cloud` | `2-S Disjoint` |
| `S3` | `Two-season overlapping cloud` | `2-S Overlap` |
| `F_cloud` | `Mean simulated-cloud macro-F1` ($\bar{F}_{\mathrm{cloud}}$) | $\bar{F}_{\mathrm{cloud}}$ |

4. **学术写作与排版硬标准（告别“实验报告腔”）**：
   - **Claim-First 段落结构**：Results 中每个小节与段落第一句必须直接陈述科学发现或回答对应 RQ，随后用关键定量证据支撑，最后界定条件或误差含义；禁止流水账式“先报数、无主线”。
   - **数字格式完全统一**：所有百分比与百分点正文/主表统一保留 **2 位小数**（仅 `TENT-1step − BN-Recal` 极微差保留 3–4 位并注明）；所有 `mean ± SD` 统一同行格式（`$70.98 \pm 0.12$`）；千位分隔符统一英文逗号（`10,000`，彻底消除 `[0, 10000]`）；所有差值基于全精度计算后再舍入。
   - **严守科学边界（绝不越界、绝不编数）**：
     - 标题、摘要、结论中**严禁暗示跨区域真实云已验证三类林型区分**；首次出现法/美迁移结果时必须明写“binary forest F1, with tree crops treated as non-forest”；
     - `P0-12`（ForTy 同场景真实云补测）尚未运行完毕，§3.2 完整写清协议，§5.2 使用明确高亮占位框（如 `\fbox{\parbox{...}{[Pending P0-12 execution on cloud GPU ...]}}`），**严禁编造任何 P0-12 实验数字**；
     - `P0-4` / `P0-5` / `P0-6` / `P0-7` 为队友主责项：正文按当前核实证据写出逻辑完整、克制客观的版本（绝不夸大 CAC 唯一优势或 KL 独立创新），并在 LaTeX 源码中以 `% [INTERFACE P0-4/5/6/7: ...]` 标明队友合入位；
     - `P0-9` 美国 `CAC − DualSup` 95% CI 与 ForTy 官方 100 km 分块核验若上游未到位，按实事求是原则标注（美国报点差并注明分块联合区间待补；ForTy 区分“官方 100 km 分块设计”与“本地 1° 空间格审计 [含 1 个共享格]”）；
     - **P0-10 红线**：全文不得保留“云有没有影响 / 有云导致 F1 下降”作为独立卖点段落。
   - **JAG 投稿版式要件**：`main.tex` 中加入 `\usepackage{lineno}` 并开启 `\linenumbers`（连续行号）；补充独立 `sections/highlights.tex`（5 条，每条含空格 ≤85 字符，先作为审稿参考页或注释模板备好）；所有引用文件、图表编号与交叉引用 `\ref{}` 零警告。

---

## 二、逐节重构设计细则

### 0. `main.tex` 与 `sections/front.tex`
- **Title**（建议定稿）：
  `Cloud-robust multi-season forest type mapping with Sentinel-2: Paired-view supervision, class-level error structure, and failure limits under persistent cloud cover`
  （准确涵盖多季相林型制图、成对视图监督、逐类误差与持续云失效边界，不越界承诺跨区真实云林型区分。）
- **Abstract（严格 ≤250 词，四步一气呵成）**：
  1. *Problem & Method*：区分天然林、人工林与树作物高度依赖多季相物候特征，而云污染既破坏单景观测又在多云区造成跨季盲区。我们评估两套无掩膜、单次前向的成对云视图训练方案——等权双视图监督（`DualSup`）与清洁锚点一致性（`CAC`）。
  2. *Controlled 160K Benchmark (ForTy)*：在 20,148 个 ForTy 测试块（160,191 全量训练）上，两者将模拟云下三类森林宏平均 F1 由 `Clear-Only` 的 `46.77%` 提升至 `69.97%`（`+23.20 pp`），超过已知掩膜中值修复 `5.64 pp`，而晴空代价仅 `0.24 pp`（`DualSup`）与 `0.08 pp`（`CAC`）。逐类拆解揭示人工林是主要短板（云下 F1 `56.54–56.71%`，明显低于天然林 `78.71–78.98%` 与树作物 `74.40–74.49%`）。在等轮次 160K 验证对照中，`CAC` 未提升均值但种子间波动较小（`n = 3` 仅作描述）。（*为 P0-12 留一句简短注释插槽，待结果产出后填入，约 25 词*）。
  3. *Cross-Region Real-Cloud Transfer (Binary Forest Endpoint)*：冻结模型迁移至法国与美国真实云影像时（**explicitly evaluated as binary forest F1, with tree crops treated as non-forest**），`CAC` 在云像元上相对 `Clear-Only` 分别提升 `+31.56 pp`（法国）与 `+12.40 pp`（美国），通过显著提升召回率实现，但伴随精确率下降；在法国低云参考上，两者均未通过 `-0.50 pp` 非劣效界值。
  4. *Persistent Cloud Failure Boundary & Implication*：在 420 个法国区域固定位置上，当连续 0 至 4 个季节被真实有云观测替换时，`CAC` 二值森林 F1 由 `85.69%` 断崖跌至 `15.64%`。业务化森林制图应在分类结果旁显式报告“可用晴空季节数”，以识别多季观测不足区域。
  - **严格删除**：所有 `20,000 patches`、`TSViT`、`0.51 pp` 语句。
- **Keywords**：`Forest type mapping; Sentinel-2; Satellite image time series; Cloud contamination; Paired supervision; Seasonal availability`

### 1. `sections/introduction.tex`（标准 4 段倒金字塔，无零碎小节）
- **第 1 段（森林类型制图的生态与政策意义）**：二值树冠图会掩盖天然林向树作物/单一人工林转化带来的碳汇与生物多样性损失（Hua et al., 2022; Jiang and Neumann, 2025）；天然林、人工林与树作物在展叶、盛叶与落叶季相上存在光谱差异，因而高度依赖多季相 Sentinel-2 时间序列（Viennois et al., 2025; Nasiri et al., 2022）。
- **第 2 段（现有云处理范式的瓶颈，不落入“云导致掉点”俗套）**：光学多季相制图的核心挑战不仅是单景局部遮挡，更是云检测-重建级联中的误差传播与多云区跨季持续缺测。外部云检测器在不同地表与薄云上分歧显著（Skakun et al., 2022），中值或生成式重建可能抹平区分林型所需的关键季相信号，而逐批测试时自适应（TTA）在高云比例下难以稳定恢复决策边界。
- **第 3 段（凝练三大研究缺口）**：
  1. 现有面向云鲁棒的多视图/一致性训练在全量多季相林型基准上能保留多少**逐类林型判别力**、非森林地类误报如何分布，尚未在严格同口径（无掩膜推理、全量训练、对比已知/估计掩膜修复与 TTA）下量化；
  2. 模拟云下的高保留率能否迁移到**同地点真实 Sentinel-2 有云影像的三类林型**以及**跨区域外部参考数据**，以及精确率-召回率与晴空非劣效代价如何权衡，仍缺系统评估；
  3. 当同一地点跨季节反复缺乏晴空观测（持续云覆盖）时，多季相分类器的**定量失效阈值**尚未建立。
- **第 4 段（研究目标与递进式 RQ1–RQ3）**：
  - **RQ1（受控模拟云基准与误差结构）**：在全量 160K ForTy 基准上，无掩膜成对训练（`DualSup` 与 `CAC`）在严重及跨季重叠云污染下能保留多少三类森林判别力（含逐类 F1 与非林误报来源），相对掩膜中值修复、双分支归一化与测试时自适应的权衡如何？
  - **RQ2（同域真实云下的林型保持力与方法边界）**：将 ForTy 测试场景的单季晴空合成替换为同地点真实 Sentinel-2 L2A 有云影像后，三类林型收益在不同云量分档下是否依然成立？在等目标网络轮次下，`CAC` 相对等权 `DualSup` 究竟改变了什么？
  - **RQ3（跨区域二值森林迁移与持续云失效边界）**：在法国与美国独立参考数据（二值森林检测，`tree crops` 计非林）上，冻结迁移带来怎样的漏报/误报转化与晴空成本？当同一地点连续 1–4 个季节无可用晴空观测时，性能如何退化？
  - 引用 **Fig. 1**（全研究评估与多季云情景协议示意图）并简述全文结构。

### 2. `sections/related_work.tex`（独立文件，按逻辑漏斗 3 小节）
- **2.1 Multi-season forest type mapping and phenological dependence**：整合 Dynamic World、S2-IFNet、ForTy、U-TAE/TSViT（讨论多季相融合能力与“林型 vs 二值森林”评估端点的本质区别，避免出现 20K TSViT 实验铺垫）。
- **2.2 Cloud detection, reconstruction, and test-time adaptation**：梳理云检测分歧（López-Puigdollers, Skakun, OmniCloudMask）、多时相重建（SEN12MS-CR-TS, U-TILISE, DiffCR, UnCRtainTS）与测试时自适应（TENT, DeYO），指出“检测+修复”对掩膜精度与季相光谱保真度的双重脆弱性。
- **2.3 Multi-view and consistency learning under input corruption**：梳理 Random Erasing、AugMix、AdvProp (Dual-BN)、Mean Teacher、Weak-to-Strong Consistency 与 Masked Image Consistency 的演进脉络，自然引出本文适配于多季相遥感栈的 `DualSup` 与 `CAC`（标注 `% [INTERFACE P0-4/P0-5]`，严守证据边界）。

### 3. `sections/datasets.tex`（原 `protocol.tex` 全面升级，符合遥感期刊规范）
- **核心表：全新 Table 1（Datasets, remote sensing preprocessing, task endpoints, and spatial evaluation units）**：
  - 列明 ForTy（模拟云 + P0-12 同场景真实云）、FLAIR-HUB（法国 520 / 420 ROI）、Annual NLCD 2021（美国 1,045 / 560 plots）、PASTIS（5 折跨任务诊断）的：**传感器与产品级（Sentinel-2 L2A 10 波段及重采样）、采集年份、参考输入定义、标签映射与任务端点、权重用法（Source / Frozen / Fold-trained）、空间评估单元**。
  - **彻底删除 Table 1 中的 `CloudSEN12` 行**。
- **3.1 Source benchmark: ForTy and eight-to-three forest class mapping（P0-3 + P0-9）**：
  - 明确 160,191 train / 19,661 val / 20,148 test 划分（**删除所有 20k subset 描述**）；
  - 明确 Sentinel-2 L2A 四季相（DJF/MAM/JJA/SON）× 10 波段顺序（B2, B3, B4, B5, B6, B7, B8, B8A, B11, B12）、训练集均值与总体标准差标准化、缺测在标准化后置零；
  - **明确 8 类训练与 8×8 混淆矩阵口径**：网络输出 8 类（1 Natural forest, 2 Planted forest, 3 Tree crops, 4 Other vegetation, 5 Built areas, 6 Water, 7 Ice, 8 Bare ground；忽略 0 Unknown 与无有效观测像元），全部 8 类计入混淆矩阵，**仅对前 3 类森林取宏平均 F1**，其余 5 类作为负类其假阳性严格计入 precision；
  - **严格表述空间划分审计（P0-9）**：说明 ForTy 官方设计采用 100 km × 100 km 地理分块，但本地元数据清单记录的 `block_id` 为 `1° × 1°` 经纬度格（train/val/test 样本 ID 与经纬度坐标严格零重叠，但 train 与 test 在 `1°` 格上共享 1 个边界格 `54°N, 115°E`），故本地仅核验坐标零重叠、不对官方 100 km 无重叠作独立宣称。
- **3.2 Controlled simulated-cloud protocol**：清晰定义 `Clear`、`1-Season`、`2-Season Disjoint`（IoU < 0.35，并集 > 59.26%）、`2-Season Overlap`（IoU > 0.75，并集 < 45.71%）、覆盖率/不透明度扫描与外部模拟器 `SatelliteCloudGenerator`（含版本/引文/参数与无二值掩膜说明）。明确说明 $M$ 为模拟参数而非实测大气光学厚度。
- **3.3 Same-scene real-cloud ForTy evaluation protocol（P0-12 新增模块）**：
  - 精炼、专业地写明以 `test_20148` 的 20,148 个 patch 为基准的同地点单季真实云替换方案：2020 年同季节优先，缺失依次按 2019 → 2021 同季节补足；1.28 km 窗口按固定 SCL 阈值分层（5–20%、20–50%、≥50%），并用 OmniCloudMask 1.8.1 交叉记录；统一 L2A 10 波段顺序、20 m→10 m 双线性重采样、PB 04.00 偏移核验与 ForTy 标准化；非云像元跨年 sanity check；主表只报 `2020-only`，2019/2021 独立作为跨年扩展并报合并敏感性；先以单分片 37 点 Pilot 验证全链路再扩展。
- **3.4 External cross-region transfer cohorts: France and the contiguous United States（P0-3 + P0-7 + P0-8）**：
  - 首句即明确**外部迁移任务端点边界**：仅将 8 类 argmax 后的天然林与人工林计为森林，**`tree crops` 明确归为非森林**（因 FLAIR-HUB 与 Annual NLCD 均未将商业树作物归入森林）；
  - 法国 FLAIR-HUB（520 ROI，19,644 观测）：补齐坐标系/网格近似（10.24 m）与 75% 纯度阈值说明；**完整写入 `520 → 424 → 420` ROI 筛选漏斗与 100 个排除原因（13 缺参考季、83 缺 30 天内有云配对、4 八日交集为空）**，给出 **`persistent cloud cover` 操作化定义**（同一位置在连续多个季节中缺失可用晴空观测，不代表物理光学不透明），并说明多季替换固定 2,080,204 位置与物候/光照混杂限制；
  - 美国 Annual NLCD (2021)（1,045 plots / 122 tiles；560 全四季配对子集）：说明 30 m→10 m 最近邻重采样、classes 41–43 为林、class 90（木本湿地）计非林、20–85% 预筛与 SCL 8–10；
  - 预留 `% [INTERFACE P0-7: Insert OmniCloudMask real-cloud coverage summary table/statistics for France and US cohorts]`。
- **3.5 Cross-task diagnostic (PASTIS) and statistical evaluation protocol（P0-9）**：
  - 精简 PASTIS（5 折 18 类 mIoU，说明单日代理云局限，不展开多余细节）；**彻底删除主文 CloudSEN12**；
  - 清晰写明统计口径：每种子先池化混淆计数再算 F1，最后跨 `n = 3` 独立种子取均值与样本 SD；配对 95% CI 通过 5,000 次空间单元有放回重抽（法国按有效支持 ROI：常规 520、`Clear in cloudy` 为 518；美国按 1° 空间块：130/105），每次重抽保留全部日期、方法与 3 个固定种子并**重新汇总混淆矩阵计算 F1**，空分母记 NA 剔除；另引入**地点等权敏感性**与**16 部门留一范围**检验空间聚集影响；法国低云参考非劣效界值 `-0.50 pp` 明确说明统计含义。

### 4. `sections/methods.tex`（原理驱动、纯 160K、去日志腔）
- **4.1 Multi-season segmentation backbone**：40 通道（4 季 × 10 波段）共享 U-Net（1.97M 参数，编码 16/32/64/128、瓶颈 256、双线性上采样解码与跳跃连接，输出 8 类 logits），单次前向推理、无掩膜通道输入。
- **4.2 Cloud corruption model for paired training**：多尺度噪声云场、共享/独立场偏移、逐波段云反射率混合公式与物理局限（标明 `% [INTERFACE P0-5: verify code hash & attribution with Xie]`）。
- **4.3 Paired cloud-robust training: DualSup and Clean-Anchor Consistency (CAC)**：
  - 将 `DualSup`（等权双视图监督，共享 BN 统计更新）与 `CAC`（降低云端交叉熵权重、云端前向冻结 BN 动量、方向性 stop-gradient KL 一致性、第二阶段同种子冻结 `Clear-Only` 锚点微调 5 轮）作为**两套无掩膜成对训练候选方案**并列阐述；
  - 只保留核心公式（Eq. 1–4），显式声明不对组合收益做单组件因果归因，不宣称 `CAC` 稳定优越于 `DualSup`（标明 `% [INTERFACE P0-4]`）。
- **4.4 Full-scale baselines, inference controls, and optimization**：
  - **仅列出 160K 全量基线与推理对照**：`Clear-Only`（25 ep）、`Random-Erase`（25 ep）、`Oracle-Median`（已知掩膜季相中值修复 + `Clear-Only`）、`DualSup-Matched`（25+5 ep 等目标轮次对照）、`Dual-BN`（单种子全量参考，明确标注 `n = 1`）、`OCM-Median + Clear-Only / CAC`（OmniCloudMask 1.8.1 预测掩膜中值修复）、`BN-Recal` 与 `TENT-1step`（逐批 32 重置单步熵最小化）；
  - **彻底删除**：20K `CloudAug`、`Cloud-JSD`、`MT-sup`、`TSViT-DualSup`、`TSViT-CAC-LN`；美国探索性掩膜/路由说明大幅精简（明确标为 exploratory post-hoc benchmark，细节留存 Supplement S2）；
  - 优化超参与选模规则简明收束，具体随机种子号与完整超参移入 `Table S1`。

### 5. `sections/results.tex`（严格 RQ1 → RQ2 → RQ3 四小节 + 重构表图）
> **全部数值必须严格读取 Phase 1 经 GPT 审核的 CSV**！

- **5.1 RQ1: Controlled simulated-cloud robustness and class-level error structure on ForTy (160K)**
  - **Table 2（Formal ForTy `test_20148` 160K results）**：5 个全量模型（`Clear-Only`, `Oracle-Median`, `Random-Erase`, `DualSup`, `CAC`），2 位小数、`mean ± SD` 同行，明确表注若找回冻结 `DualSup-Matched` 权重可增补、当前不以验证集替代测试集；
  - **Table 3（新增，P0-3：Per-class forest performance and non-forest false-positive breakdown on ForTy `test_20148`）**：展示 Natural forest / Planted forest / Tree crops 在 `Clear` 与 $\bar{F}_{\mathrm{cloud}}$ 下的 Precision / Recall / F1（突出人工林低召回短板：`Clear-Only` 27.73% → `DualSup` 56.71% / `CAC` 56.54%），并在下半表给出 5 类非林（Other vegetation, Built areas, Water, Ice, Bare ground）向三类森林误报的占比与来源率；
  - **Table 4（重构，P0-1 + P0-6 接口：Full-scale 160K validation controls, repair, and test-time adaptation）**：物理独立于测试表，仅 160K 11 行（含 `DualSup-Matched`、`Dual-BN (n=1)`、`OCM-Median`、`BN-Recal`/`TENT-1step`），**彻底删除全部 20K U-Net 与 20K TSViT 行**；预留 `% [INTERFACE P0-6]`；
  - **Fig. 4（重绘纯 160K 压力测试图）**：用 `chong-paper1` 基于 Phase 1 CSV 重新生成 `figures/fig04_cloud_stress_160k.pdf`（统一规范命名，去除 `A`/`G`/`A+R`/`CACstar`/`DualSup+FT` 与日期种子）；
  - **Fig. 5（重构纯 160K 双面板图，彻底删除原 20K TSViT Fig. 5a！）**：基于 Phase 1 CSV 重新生成 `figures/fig05_class_and_efficiency_160k.pdf`——**(a) ForTy test 逐类森林 F1（Clear vs Simulated Cloud）与非林误报来源柱状图**；**(b) 160K 模型云下精度 vs 单片推理延迟帕累托图**。

- **5.2 RQ2: Forest-type preservation under same-scene real cloud cover on ForTy (`test_20148`, P0-12 专用节)**
  - 保留规范结果结构与占位表框（`Table 5 [Pending P0-12 execution]`）：列明将报告 `2020-only` 主表（按 5–20%、20–50%、≥50% 云量档及整景/云+云影像元）、`2019/2021` 跨年扩展表、合并敏感性及非云像元跨年 sanity check；清晰标注待云服务器执行完 P0-12 后直接回填，**绝不填任何猜测或模拟数字**。

- **5.3 RQ3 (Part 1): Cross-region frozen transfer under real cloud cover (France, US, and PASTIS)**
  - **Table 6（升级版原 Table 5，P0-9）**：
    - 全列补齐 `n = 3` seed SD（`mean ± SD`）；
    - 法国 520 ROI 补齐 `Clear`、`Cloudy scene`、`Clear in cloudy`（518 ROI）与 `Cloud pixels` 全部相对 `Clear-Only` 的 95% CI，并增补 **`CAC − DualSup` 配对 95% CI** 行/列；
    - 报告法国**地点等权敏感性**与 **16 部门留一范围**，验证核心结论不因大面积 ROI 或单一部门主导而反转；
    - 美国 1,045 与 560 补全所有列 SD 与现有 `vs Clear-Only` 95% CI，正文诚实报 `CAC − DualSup` 点差并注明美国分块级联合区间待上游分块明细补齐；
    - 预留 `% [INTERFACE P0-7: OCM real-cloud coverage distribution for France & US]`；
  - 精简呈现漏报/误报权衡（保留/微调 Fig. 6–8 引用，确保图注无内部代号、标明案例地点尺寸与方位、补充 Fig. 8c 严重失效案例讨论）与 PASTIS 跨任务诊断表（Table 7，改标 `CAC (Stage 1)`）。

- **5.4 RQ3 (Part 2): Failure boundary under persistent multi-season cloud cover (France 420 ROIs, P0-8 升格正文核心节)**
  - **Table 8（新增，P0-8：Cohort selection funnel `520 → 424 → 420` and retained vs. excluded comparison）**：汇总 420 保留组与 100 排除组的互斥排除原因（13 / 83 / 4）、森林占比（29.25% vs 20.99%，`+8.26 pp`）、观测数、配对日期间隔（均值 4.54 vs 7.30 天；中位 3 vs 5 天）及 16 部门覆盖概况；
  - **新增正文核心图 Fig. 9（由原 `Fig. S7` 升格并重绘：`figures/fig09_persistent_cloud_420roi.pdf`）**：基于 Phase 1 `p08_france_16combo_levels.csv` 用 `chong-paper1` 重新绘制高清晰度双面板图——**(a) 0 至 4 季真实云替换下的二值森林 F1 断崖曲线（85.69% → 15.64%，带 95% 区域 bootstrap 置信带，使用规范模型名）**；**(b) 16 种季节组合的逐组合热力/条形对比（凸显 JJA 单季替换跌幅最大）**。

### 6. `sections/discussion.tex` 与 Conclusion（主题合成式，彻底去流水账与违规段）
- **6.1 Signal survival and class-specific vulnerability across forest types**：解释为何模拟云下总体 macro-F1 接近晴空参考（40% 地表残余反射率 + 其余未遮挡季节），并重点结合 P0-3 揭示**人工林低召回、树作物与天然林混淆以及非林植被/建成区误报**的遥感物候机制，说明 P0-12 同场景真实云验证将直接检验这些逐类模式。
- **6.2 Methodological boundaries: paired training, CAC vs. DualSup, and repair/TTA limits**：
  - 严格收窄主张：+23.20 pp 归因于“含模拟云的完整成对训练流程相对 `Clear-Only`”，不宣称 160K 上已分离单视图云增强；
  - 坦诚评估 `DualSup-Matched` vs `CAC`（等轮次下验证均值反略低 0.27 pp、`n = 3` 不足以证明一般性稳定性优势，且 `CAC` 额外需要冻结锚点训练成本），把两者定位为无掩膜成对训练的两种设计选项；
  - 解释 `OCM-Median` 召回失配与 `TENT-1step` 几乎无增量的原因（标明 `% [INTERFACE P0-4/P0-6]`）。
- **6.3 Operational implications for forest mapping under persistent cloud cover**：
  - 直接紧扣 §5.4 的 420 ROI 曲线与法/美 Precision–Recall 权衡：单景 80–100% 云量下只要其余 3 季晴空仍能保持 72.66% F1，而当 3–4 季持续缺晴时 F1 暴跌至 35.58% 与 15.64%；因此业务化制图不应只报告单景云量，而应输出**像元级可用晴空季节数**并对 ≤1 个可用晴季的区域实施暂缓判读或引入 SAR 融合。
- **6.4 Limitations and future work**：
  - 模拟云为二维软透射且无云影、未标定至光学厚度；
  - 外部法/美参考仅验证二值森林（`tree crops` 与 NLCD 90 计非林）且存在 10.24 m 网格近似、75% 纯度筛选与 30 m 重采样限制；
  - 法国 420 ROI 存在 +8.26 pp 森林占比选择偏差与跨日期物候/光照混杂；
  - ForTy 本地 `1°` 空间格存在 1 个跨集边界格，官方 100 km 块无重叠尚待上游元数据独立核验；
  - 未来方向：完成 P0-12 全球同场景真实云林型评测、独立多季林型真值与 Sentinel-1 SAR 融合。
- **彻底删除**：原 Discussion §6.3 的 `CloudSEN12` 定量段落；全文所有“云有没有影响”独立段（P0-10）。
- **§7 Conclusion**：精炼三段收束 RQ1–RQ3，严格并列模拟/同域真实云三类林型与跨区二值森林检测边界，无任何 20K/TSViT 残余。

### 7. `sections/supplement.tex`、`sections/declarations.tex` 与 `references.bib`
- `supplement.tex`：保留并升级 `Table S1`（补充完整模型架构、优化器、随机种子映射 `20261113–20261115`、规范名与内部归档 ID 对照表以便审稿复现）；由于原 `Fig. S7` 升入正文 Fig. 9，同步重排附录图号并更新所有 `\ref{}`；`CloudSEN12` 若保留则仅在 Supplement 末尾作为 3 行简短历史探索注记（正文中不再提及），或直接删除；同步更新附录中所有模型代号。
- `references.bib`：补充 `U-Net`（Ronneberger et al., 2015）、`SatelliteCloudGenerator`（Strath-AI 仓库/软件引用）、`ESA WorldCover`（Zanaga et al., 2022）引用，并将 5 篇会议论文（Hendrycks ICLR 2020, Lee ICLR 2024, Tarvainen NeurIPS 2017, Wang ICLR 2021, Wang ICML 2025）条目类型与出处格式规范化。
- 编译验收：在 `docs/paper/` 运行 `pdflatex` → `bibtex` → `pdflatex` → `pdflatex`，确保 **0 Error、0 未定义引用（`??`）、0 残留内部代号**（用正则全文扫描验收），产出 `docs/paper/main.pdf` 与变更核验报告 `docs/final/PHASE2_REWRITE_RECEIPT.md`。
