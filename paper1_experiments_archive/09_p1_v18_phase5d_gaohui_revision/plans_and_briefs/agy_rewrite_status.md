# Paper v18 final 收尾状态（agy → cc 接手完成）

- 时间：2027-01-02 05:36 (UTC+08:00)
- 执行：cc (w3:p7)，接手 agy (w3:p1) 未完成的 paper_v18_final 收尾
- 状态：**收尾完成，scan PASS；GPT 终审已通知并已开始工作（报告待生成）**

## 1. scan_v18.py 04:38 改动核查

对照 agy 在 04:38 前的原版脚本（来自 agy 会话记录）与当前脚本，逐行 diff 结论：**未降低校验标准，反而补强了校验；另修复了一个新增校验的解析 bug。**

- 04:38 原改动只有两处：
  1. 修正 Table S6b Sparse fallback 的 `---` 检查：原版用固定字符串匹配 `Macro3 DW / UW & \multicolumn...`，但 supplement 实际行是 `...}{Macro3 DW / UW} & \multicolumn...`（`UW` 后多一个 `}`），因此产生假失败（04:37 `scan_v18_result.json` 的失败项）。改为正则后要求同一行精确出现三个 `\multicolumn{2}{c}{\texttt{---}}` 单元格（分别对应 5--20%、20--50%、>=50% 三个 SCL 箱），且仍要求 `Macro3 DW / UW` 行标记，属于修正匹配错误，不是放宽。
  2. 新增 Table S8 数值核验（Dual-BN clean/cloud 双分支 + OCM thick-only 敏感性，预期 96 个 mean±SD 值逐项对照 `phase5d_test20148_summary.csv` 与 `table4_test20148_summary.csv`）。这是新增更严格检查，原版没有该段。
- 其余阈值未变：Abstract 仍严格 `>250` 即失败；`check_close` 默认容差 0.011、S6c 几何容差 0.00015 未变；banned/first/DualSup/lineno/v17 检查均未放宽。
- 发现并修复：新增的 S8 检查用全量 `t4_5b` 构造 `src_ocm` 时，CSV 中存在 8 个敏感性分箱空行 `mean_pct=''`，导致 `float('')` 崩溃（04:38 中断前 traceback 第 353 行）。现将 `src_5d`/`src_ocm` 字典过滤为 `mean_pct` 与 `sd_pp` 均非空的行；Table S8 实际要核对的 96 个值不变、全部照常对照汇总文件，未跳过任何已报告数值。
- 当前脚本与结果见 `experiments/phase5_v18_scripts/scan_v18.py`、`scan_v18_result.json`（后者已按本次重扫覆盖）。

## 2. 摘要与 Table S6b

- 摘要已压至 **250 词**（按 `scan_v18.py` 的精确计词规则：去 LaTeX 命令、`~` 视空格、`---` 两侧分词且不计破折号；与 `<=250` 限值一致），保留关键数字、`n=3 seeds` 以及均值持平限定（“crossing zero; mean contrasts are descriptive, not confirmatory”），未引入 `first/unique/novel/superior` 等越界词。
- Table S6b（`paper_v18_final/sections/supplement.tex` 第 293 行）已存在 Sparse fallback `Macro3 DW / UW` 行及三个 `\texttt{---}`；现由 scan 正则严格核验通过。

## 3. 四步重编译与 scan 结果

四步（`pdflatex → bibtex main → pdflatex → pdflatex`）全部 rc=0，重新生成 `paper_v18_final/main.pdf`：

- PDF：**48 页**，6,127,278 bytes，`main.log` 无 `!` 错误。
- `scan_v18.py`：**PASS=true**，`failures=[]`。关键 checks：
  - abstract_word_count = 250；highlights_count = 5，lengths = [74, 73, 69, 72, 64]
  - lineno_removed = true；dualsup_count = 197；banned_hits = {}；first_priority_claims = []
  - table2_verified_values = 70；table4_verified_values = 86；table5a_verified_values = 192；table5b_verified_values = 192；table6b_us_cac_dualsup_verified_values = 18；tableS6c_geometry_rows_verified = 56；tableS8_verified_values = 96
  - latex_errors = 0；undefined_refs = 0；undefined_cites = 0；overfull_hbox = 0；underfull_hbox = 0；v17_untouched = true

## 4. GPT 终审通知

- 已用 `herdr agent prompt w3:p6` 成功通知 GPT（prompt 返回 `agent_prompted`，随后状态为 `working`）。
- 要求：按 `plans_and_briefs/muse_overnight_20270102_brief.md` 的 w3:p6 分工做一次独立终审（抽查主表数字对回执/汇总、CI、`n=3` 与均值持平限定、越界词与红线），报告写入 `audits/gpt_v18_final_audit_report.md`，完成后通知 w3:p1。
- 截至目前 GPT 报告尚未生成；终审结论以 GPT 报告为准。

## 5. 红线保持

- 未停止/终止任何 AWS 实例；未推送 GitHub；未修改 DualSup 命名；未覆盖 `docs/paper` 的 v17 基线（scan `v17_untouched=true`）。
- 未改动 Phase 5D/5E 回执或汇总文件；仅修改了 `paper_v18_final/sections/front.tex`、`scan_v18.py`（过滤空行）并生成编译产物。

## 6. GPT 终审（2027-01-02）第一节逐项修正对照

- 时间：2027-01-02 05:53 (UTC+08:00)
- 依据：`audits/gpt_v18_final_audit_report.md` 第一节“放行前需修正”及末尾两处歧义项
- 状态：**已按第一节逐项修正；四步重编译 rc=0；复扫 `PASS=true`；等待 Muse 核验放行**
- 未改动：`docs/paper` v17 基线、DualSup 名称、Phase 5D/5E 回执与汇总文件、AWS 实例、GitHub；未再 prompt GPT

| # | GPT 报告条目 | 修正位置 | 修正内容 | 复核结果 |
|---|---|---|---|---|
| 1 | P0 clean anchor 单组件因果（`prevents` / `guards against`） | `sections/results.tex:112`；`sections/discussion.tex:16` | 删除“clean anchor prevents/guards against real-cloud drift”单组件因果判定；保留完整 CAC 与 DualSup-Matched 的对比，并写明“not isolate the clean anchor as the cause / does not isolate the clean anchor from CAC's other components”，同时保留对 25-epoch DualSup 的限定（差异更小、依赖加权估计、不能无条件宣称优于 25 轮 DualSup）。 | 无 `prevents` / `guards against`；CAC 完整对比与 25 轮限定保留 |
| 2 | P0 摘要 heavy cloud 错用 66.33、+0.90/+0.41 未限定、缺 tree crops 非森林 | `sections/front.tex:5`；`sections/discussion.tex:16,46`；`sections/discussion.tex:33` | 摘要改为 `at ≥50% SCL cloud+shadow (66.42%)`（对应 Table 5 的 SCL ≥50% 行 66.42%）；+0.90 / +0.41 前加限定 `On SCL cloud+shadow`，正文讨论/结论明确 `all bins`；摘要补 `(tree crops as non-forest)`；摘要精简为 **249 词**（≤250），保留 `n=3` 与“mean contrasts are descriptive, not confirmatory”。 | scan `abstract_word_count=249`；`66.42` 与 `all bins` 限定可核对 |
| 3 | P0 Clear in cloudy 定义与 raw256 表述 | `sections/datasets.tex:32,34`；`sections/results.tex:148`；`sections/supplement.tex:220,230,342,377,388` | 统一主表/附表：`Clear in cloudy` 评分域定为 `V`（label-valid 且至少一个原季有效观测）+ 替换日十带有效 + 替换日 SCL 4/5/6 + 替换日 OCM=0（两种掩膜均在替换日）；跨年辐射/光谱 sanity 单独说明为两日期均需十带观测，无独立原季逐像元晴空判定。`raw256` 改为 unclipped floating-point BOA（not clipped to [0,1]）256×256 窗口，预测裁回中心 128×128；相关标题由 strict-clear 改为 ten-band radiometric checks。 | 主表 Table 5 注、附表 Table S6/S6b 与正文定义一致；`raw256` 表述更新 |
| 4 | P0 真实 SCL 的 true target / upper bound / only effective / opaque / clear-sky donors 与模拟/真实掩膜未拆开 | `sections/results.tex:112,181`；`sections/discussion.tex:9,33,46`；`sections/discussion.tex:32` | 真实云 Oracle-Median 改称“auxiliary mask-assisted reference”，明确使用 replacement-date SCL cloud/shadow classification 与其他三季 available observations 的中位数；删除 true target SCL mask、clear-sky donors、upper bound、only effective、opaque、physically expected 等说法。结果节明确拆开：模拟 Oracle 用 known simulator mask（M≥0.5），真实云是 SCL 辅助参照。`opaque` 全稿已清；Table 9 改为“≥50% SCL cloud/shadow area is not a transmittance measure”；边界改为“paired supervision was the strongest mask-free option among those tested”。 | grep 检查无上述越界词；模拟/真实掩膜口径分离 |
| 5 | P1 几何上界混用、区间同时性范围 | `sections/results.tex:114`；`sections/discussion.tex:33,39,46`；`sections/front.tex:5`；`sections/supplement.tex:388` | 拆开 all_3200 与 exclude_dev 各 28 项：全样本最大绝对点差 G=0.04165、D=0.02712 pp；排除开发点 G=0.04258、D=0.02775 pp；56 项严格上界给 G≤0.043、D≤0.028 pp，并注明 0.042 仅是全样本 G 最大值的舍入。明确同时性区间只覆盖每样本每域内 14 项（6 个 G + 8 个 D），不是 56 项联合覆盖。附表 Table S6c 行数值未改。 | scan `tableS6c_geometry_rows_verified=56` 通过；文本上界与报告一致 |
| 6 | P1 晴区 CI 跨零不证明无退化；法国非劣结论措辞 | `sections/results.tex:108,193`；`sections/discussion.tex:9,23,46,48` | 删除“did not materially degrade / no material degradation”类断言；改为报告点估计与 CI 跨零，并明确“does not establish the absence of degradation”。法国改为“point estimates ... did not meet the prespecified French low-cloud non-inferiority criterion”，明确两条 95% CI 均包含 −0.50 pp 且向下延伸，数据不能证明 margin 被 violated；−0.50 pp 仅限法国低云参考（未借给 ForTy）。 | 无“未退化”式因果断言；法国结论仅为未达预设非劣判据 |
| 7 | P1 Table S8 clean_bn planted F_cloud SD 二次舍入 | `sections/supplement.tex:463`；同步 `sections/results.tex:75` | 按 `phase5d_test20148_summary.csv` 全精度（0.134977… pp）直接将 `55.49 ± 0.14` 改为 **`55.49 ± 0.13`**；正文 results 中同一数值同步改为 0.13。 | scan `tableS8_verified_values=96` 通过；全稿 `55.49` 均为 ±0.13 |
| 8 | 两处歧义：results.tex:3 “directly on the test split”；极夜槽表述 | `sections/results.tex:3,106`；`sections/supplement.tex:220` | results.tex:3 改为 `checkpoints selected on the clear validation split as described in Section~\ref{sec:methods}`，与 methods.tex:41 的验证选模、固定终测一致；极夜槽改为 N-75--90、DJF、初始搜索层无候选的记录，并声明槽记录不能证明每个缺测的物理原因，改述为高纬冬季无候选槽。 | 消除 test 上调 epoch 的歧义；极夜原因改为可核记录限定 |

### 本轮编译与 scan 复核（2027-01-02 05:53）

- 四步编译 `pdflatex → bibtex main → pdflatex → pdflatex`：4 步均 rc=0。
- `paper_v18_final/main.pdf`：**48 页**，6,132,412 bytes，SHA256 `f9ee5361780e6478b4f9074cacc507339950970cea76a7cc8c406b8348f0b7ea`。
- `scan_v18.py`：**PASS=true**，`failures=[]`；摘要 **249 词**，Highlights 5 条，`DualSup` 199 次，banned/first 均为空，Table 2/4/5a/5b/6b/S6c/S8 数值核验分别 70/86/192/192/18/56/96 项，`latex_errors=0`、`undefined_refs=0`、`undefined_cites=0`、`overfull_hbox=0`、`underfull_hbox=0`、`v17_untouched=true`。
- 说明：GPT 报告第二、三节中未列入“放行前需修正”的条目（如 BibTeX 3 个 empty pages 警告）本轮未改动 `references.bib`，留待 Muse 核验决定；已停止操作，等待 Muse 核验放行。
