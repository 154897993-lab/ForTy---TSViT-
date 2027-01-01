# paper_v18_final 独立终审报告

2027-01-02 · w3:p6 · 依据 plans_and_briefs/muse_overnight_20270102_brief.md 第 6–10 行。

**裁决：需修正后放行。** 核心主表、两套 CI、Dual-BN 分支和最终 LaTeX 日志通过核查。当前稿存在组合收益拆功、摘要错用云量档数字、真实云掩膜及晴区定义不准、几何上界和区间解释不严等问题。无需追加训练或改变评测协议。以下只列审核意见，不提供替换稿。

审查版本为 paper_v18_final/main.pdf，48 个物理页，SHA256 为 `6cdd375dd7e12921a912b4add595a2e8c0b5529bb756d790cba4c0c7ada083f4`。下文 tex 行号相对 paper_v18_final/sections，实验路径相对 experiments。读取 main.tex、sections 中 10 个 tex、逐页 PDF 文本及渲染缩略图、四阶段回执和汇总材料。只读检查，未改稿、未覆盖原扫描结果，也未重新编译。

## 一、放行前需修正

|优先级与位置|发现与核对依据|验收要求|
|---|---|---|
|P0 · results.tex:112，discussion.tex:16，PDF 15、27|两处把防止真实云性能漂移归给 clean anchor，分别用了 “prevents” 和 “guards against”。methods.tex:25–34、discussion.tex:14 已说明 CAC 还同时改变云视图损失权重、方向性一致性、BN 和第二阶段目标。匹配 25+5 轮只匹配目标网络训练轮数。|删除单组件因果判定。保留完整 CAC 与 DualSup-Matched 的对比、25 轮 DualSup 的限定。不能用正 CI 证明 anchor 单独有效。|
|P0 · front.tex:5，PDF 1|“under heavy cloud (66.33%)”取错行。Phase 5E 的 2020 S 臂、设计加权、SCL 云影像元上，Oracle-Median **全部云量档 66.3271%**，**≥50% 档 66.4209%**。results.tex:127、134、108 已正确区分。|摘要若保留重云限定用 66.42%，若保留 66.33% 则限定为全部档的 SCL 云影域。后文 +0.90、+0.41 同样是全部档的云影域差值。|
|P0 · datasets.tex:32、34，results.tex:148，supplement.tex:230、388|Table 5 注把 Clear in cloudy 写成原合成和替换日均晴。实际评分是 V、替换日十带有效、SCL 4/5/6 且 OCM=0；两种掩膜均在替换日。跨年 sanity 额外要求原季十带有观测，没有独立的原季逐像元晴空判定。详见 p012_stageB_3200/code/b3200_runner.py:892–904、1162–1183。raw256 的关键是 BOA 未裁剪数值范围，现文 “uncropped” 容易混成未做空间裁切。|统一主表与附表定义，区分评分和辐射检查。说明 OCM 输入保留未 clip 的反射率，256 窗口裁回中心 128。|
|P0 · results.tex:112、181，discussion.tex:9、33、46，PDF 15、17、26、28、29|真实 SCL 被称为 “true target SCL mask”，另称修复是上界、重云档就是不透明云、其他三季是已确认晴空供体。SCL 是自动分类，≥50% 指局部云影面积，供体按可观测性取中位数。模拟器中原信号系数为 1−0.60M，仅 M=1 时为 40%（datasets.tex:23）。discussion.tex:9 的 “only effective option” 也与 Random-Erase 在云影域 +5.34 pp [4.84,5.84] 冲突。|拆开模拟已知掩膜和真实 SCL 辅助参照，不把面积档解释为透射率，不宣称严格上界、唯一有效或已证实的物理机制。|
|P1 · results.tex:114，discussion.tex:33、39、46，front.tex:5；supplement.tex:312、327、353、368、388|“全部 56 项 ≤0.042”与剔除开发点后的 +0.0425773 冲突；全样本最大绝对 D=0.0271236，严格地说也不满足 ≤0.027。Phase 5E 回执:159–164 和表 S6c 的逐项数值正确。|分开全部抽样与排除开发点两组，各 28 项。四位小数近似值见下表。若对 56 项合写严格上界，G 用 ≤0.043、D 用 ≤0.028 pp。0.042 只可限定全样本点估计。明确区间同时性在每个样本、每个域内的 14 项，非 56 项共同覆盖。|
|P1 · results.tex:108、193，discussion.tex:9、46|晴区差值 CI 跨零不能证明“无实质退化”。例如 DualSup-Matched 的加权区间下限为 −0.99 pp。法国 “violated the … margin” 也把未证实非劣误写成已证明越过界值。法国两条区间都包含 −0.50 pp，点差为 −0.39、−0.40。|限于点估计和不确定性，法国结论仅能是未达到预设非劣判据。勿将法国界值借用于 ForTy。|
|P1 · supplement.tex:463，PDF 48，Table S8|clean_bn 的 planted F_cloud 样本 SD 原值为 **0.1349773786… pp**，显示成 0.14。PHASE5D_RECEIPT.md:107 已先舍入为 0.1350，从该值二次舍入会错。|按 phase5d_test20148_summary.csv:13 全精度直接保留两位，**55.49 ± 0.13**。|

另有两处易引起歧义。results.tex:3 的 “Matching … directly on the test split” 可能被理解为在 test 上做轮数选择，须与 methods.tex:41 的验证选模、固定终测一致。results.tex:106 的 23 个极夜槽可核到 N_75_90、DJF、early_n=0，单靠槽记录不能证明每个缺测原因，若无独立太阳高度或原因日志，应限定为高纬冬季无候选。

## 二、核心表与证据链

|表与物理页|源码行与对照|核查结果|
|---|---|---|
|Table 2，10|results:6–19；5B table4_test20148_summary、5C e05_3seed_test20148_summary|70 个均值/SD 数值通过。DualSup 69.9704716、CAC 69.9698911，显示均为 69.97±0.32%。仅报告精度持平，未做统计等效检验。E05 用 5C 的 69.859956±0.499667，未误用 5B 旧单种子 70.114617。|
|Table 4，14|results:78–96；5B、5C、5D 三表|86 个数值通过。11 法均 n=3，Oracle-Median 无 SCG。Dual-BN 主口径固定 clean_bn，S0 / 云均值 / SCG / M>0.9 为 70.84 / 69.42 / 65.79 / 68.74。|
|Table 5a/b，16–17|results:119–181；5E table_primary_2020_only.csv、merged_primary_contrasts_ci.csv/.json|5a 的 192 个数值、5b 的 192 个差值和端点通过。3,200 是分层概率样本，主结果来自 2020 的 12,726 槽。云影域实际贡献 3,197 点、12,713 槽；严格晴区 2,317 点、3,668 槽。|
|Table 6b，20|results:215–226；phase5_us_rerun.csv 及 phase1_offline_recalc/tables/p09_france_intervals_and_sensitivity.csv|独立逐项复核 30 个差值及其端点，共 90 数，均按两位小数吻合。法国云像元 CAC−DualSup +2.06 [1.54,2.55]，美国 1,045 点 +1.77 [1.22,2.37]，560 子集 +1.63 [1.06,2.25]。美国新增区间已有 rerun，不能再引用早期缺失状态。|
|Table S6c，45–46|supplement:301–388；5E table_geometry_sensitivity_SC.csv|56 行槽数、点估计、区间、半径核对通过。全体及剔除开发点两组的所有区间均在 ±1.0/±0.5 pp 内。须纠正的是正文上界和区间范围。|
|Table S8，48|supplement:451–475；5D 两分支与 5B OCM 两种掩膜|96 数按原扫描阈值通过，直接四舍五入有上述 1 项。两行各 6 个 cloud−clean 差值另按全精度相减，12/12 正确。F_cloud 差为 +0.771547 pp，显示 +0.77 合理，不能由表内 70.20−69.42 反算。|

**Phase 5D 专项**。PHASE5D_RECEIPT.md:13–20、51–68、70–107、109–121 与 JSON 主副标记及选模一致。107/107 个交付文件哈希匹配。seed 13/14/15 分别选 25/25/23，按末三轮验证 S0、固定 clean_bn。seed13 复现零差只对应验证对账。cloud_bn 固定全场景，云均值 70.195267±0.160947，作为敏感性保留，不可与 clean_bn 分场景择优。PASTIS 已执行的配对方法单日诊断限官方 Fold 1 的 496 个 patch，results:235、supplement:64 保留了这个限制。5B/5C/5D 中可用的三种子汇总分别 102/10/32 行，按各 seed 重算均值、ddof=1 SD 均与 CSV 相符。5E summary_stats.json 的 A13 全 50 批 exact=true，适用的是守门模型的复核，不代表新增方法与 A13 得分相同。

**CI 与表述边界**。2020 SCL 云影域 CAC−DualSup 的设计加权差 +0.40516 [0.05515,0.75517]，未加权 +0.36101 [−0.09394,0.81795]。前者为分层有限总体 Taylor，后者为 1° 块配对自助。不能把一种 CI 接到另一种点估计。CAC−DualSup-Matched 对应 +0.89858 [0.56339,1.23378] 与 +0.81947 [0.35908,1.28514]。两套区间都为正，支持完整方法差异，不支持单独归因。法国 518/520 ROI 与美国 130/105 块口径明确。

|几何样本|最大绝对 G，pp|最大绝对 D，pp|
|---|---:|---:|
|all_3200|0.04165|0.02712|
|exclude_dev|0.04258|0.02775|

原格网门禁失败的限定在 datasets:34、results:114、discussion:39、46 已保留。几何区间来自未加权、全选中年份共同支持，与 2020-only 主表不同。点差小不能替代绝对定位达标。

## 三、红线、PDF 与自动检查

- DualSup 名称保留。未发现正式表混入 20K、TSViT，或 first 研究优先权、novel、superior、superiority 主张。unique 只指 ID 和槽位。仍有第一节列出的非关键词式过度主张。results:3、75 和 discussion:16 已交代 n=3 与描述性 SD，建议只在报告精度意义下使用“持平”。
- datasets:4、9–14、18、37、43，results:191、198 与 discussion:48 支持八类混淆→三类森林宏平均→外部二值映射。ForTy 同地真实云是三类端点；仅法国、美国迁移为二值，树作物及 NLCD 90 计非森林。front:5 已标 binary，但未在摘要明写 tree crops 排除；若摘要需独立满足任务书映射红线，需在 250 词内补此限定。
- 原封不动执行 scan_v18.py，写出重定向至内存。退出码 0，结果与 scan_v18_result.json 完全相同。**PASS=true、摘要 250 词**可复核，按脚本第 44–53 行的 TeX 清理与空白切词口径；并非通用计词保证。第 146–148 行容许 0.011，S6c 用 0.00015，均宽于显示末位半单位。收紧至 0.005 / 0.00005 后仅发现 S8 上述一项。第 292–312 行只校验美国 CAC−DualSup 的 18 数，未覆盖法国和其他对照；本次另核全表 6b。
- main.log:1534、compile_pass3.log:129 与实物均为 48 页，主稿 32 页、补充 16 页。最终日志未见 LaTeX 错误、undefined、overfull 或 underfull。未重新编译。**BibTeX 有 3 个 empty pages 警告**，main.blg:9–11，涉及 references.bib:50、95、199。核实相应文献的页码或文章号，不可把“最终 LaTeX 无错”扩大为“所有阶段无警告”。
- PDF 物理页 32 仅余最后一条 DOI 和页码，宜回收此孤行。第 17 页 Table 5b 主体约 6.9 pt，建议检查最终缩印可读性。highlights.tex:4–8 的五条长度通过，但 main.tex:36–54 未载入该文件，PDF 不含 Highlights；若单独提交，应另核附件。
- v18 与 ../../docs/paper 分目录，v17 PDF 仍为 43 页，主结果等文件内容不同，未见基线被覆盖。scan_v18.py:418–423 只比修改时间，不能证明历史逐字节不变。main.tex 相同是共用入口；introduction.tex、related_work.tex、highlights.tex、declarations.tex 与 v17 字节相同，故不能凭该扫描确认“逐节全文重写”。

**交付判断**：数值主体可保留，先处理第一节，再由主控核定放行。未修改论文、回执、扫描脚本或 PDF。
