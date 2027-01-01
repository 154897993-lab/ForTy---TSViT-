# Muse 夜间接手任务书（2027-01-02，用户已确认）

用户（高辉）已确认四点，全体按此执行，不要再问用户：
1. 论文以最新 v17 源稿（`D:\zzzzz\Chong\第二周\docs\paper\`）为基线全文重写；v16 只是展示旧稿多差，不作基线。
2. DualSup 暂不改名（组长未回复，留给组长决定）。
3. AWS 只 stop、不 terminate；只停 Phase 5D 三台 A10G，其他实例不动。
4. GPT（w3:p6）用量已恢复，可直接用；汇报时间取决于组长何时问，产物先备好。

## 分工与门禁
- 总原则（用户 01:15 补充）：Muse 像用户一样做协调、给想法和决定、审慎把关门禁，不亲自下场做执行活；执行直接派给对应 agent，除非该 agent 没额度或卡死，Muse 才接手那一步。不可逆/高风险决定（停机时机、推送内容、数值口径、跳过某项实验）由 Muse 核验证据后拍板，不让执行 agent 自行决定。
- w3:p7 claude（cc，执行）：守 Phase 5D 三颗训练结束（epoch_25/best.pt/last.pt/run_summary.json 全部回传本地并核对大小/SHA）→ seed13 val_19661 clean_bn 对账 → 三机并行 test_20148 流式评测（clean_bn 主 + cloud_bn 副）→ 若 oregon-1 上 PASTIS 5 折权重齐全，顺带跑官方 test 单日诊断（不可行则在回执里记录跳过原因，不阻塞主线）→ 写 `experiments\phase5d_e01_dualbn\PHASE5D_RECEIPT.md` → 用 `herdr agent prompt w3:p1` 通知 agy 开工重写，并把回执路径写进通知。后续 GitHub 归档推送与 AWS stop 也由 p7 执行，但必须等 Muse 核验后明确下令才动手。
- w3:p1 agy/Gemini（写作）：收到 p7 通知后，以 `docs\paper\` v17 源稿为基线全文重写：回填 5B/5C/5D/5E 结果（Table 2/4/5/6b、Fig.4/5b、附录 S1/S6 等），落实老师 10 项问题与蓝图红线（源码与结果强绑定；无 first/unique/独特优于/稳定优越；组合收益不拆功；保留 n=3 与均值持平限定；20K 不混入正式表；8→3→2 类映射写清；真实云二值端点与 tree crops=非森林明写）。重写稿放新目录（不要覆盖 v17 源稿），编译出 main.pdf，完成后 `herdr agent prompt w3:p6` 请 GPT 终审，并通知 Muse 的值守检查（在回执/报告文件里留状态即可）。
- w3:p6 codex/GPT（终审，省额度只做一次）：对重写稿做独立数值与证据边界终审（抽查主表数字对回执、CI、n=3 表述、越界词），报告写入 `audits\`，完成后通知 w3:p1。
- Muse（协调/决定/核验，不做执行）：定时检查 Herdr 与本地回传；核验 PHASE5D_RECEIPT 与重写稿/GPT 终审；审慎决定每个门禁是否放行；放行后把 GitHub 归档推送（仓库 `154897993-lab/ForTy---TSViT-` 新目录 09_…，权重 .pt 与原始影像不进仓库）与 AWS stop 派给 w3:p7 执行，并读回结果确认（远程提交号、三台 stopped）；最后在本 side chat 留给组长的汇报摘要。仅当对应 agent 没额度/卡死时 Muse 才亲自执行那一步。

## AWS 三台（只 stop，EBS 保留；NVMe 实例存储 stop 后清空，所以必须先全量回传校验）
- oregon-1 seed13：us-west-2 `i-035f2e175a56f2cb4`（34.216.142.28）
- oregon-2 seed14：us-west-2 `i-0752e96095b15c3ef`（54.191.90.17）
- va-g5 seed15：us-east-1 `i-0ca0077db5dc46ad5`（98.93.228.132）
- GPU #1 Spot 已终止；其他任何实例不动。

## 红线
- test_20148 只做冻结权重评测，不回看调参；不改冻结协议参数；不上传 AWS 凭证到远端；预签名 URL 用后删除。
- 数值只引用回执/汇总文件，不凭记忆写数字；对不上的地方在回执里如实标注，不要抹平。
