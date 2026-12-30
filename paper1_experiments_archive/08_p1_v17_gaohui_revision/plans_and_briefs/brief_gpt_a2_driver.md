# Stage A-2（00109 双口径几何敏感性与弗吉尼亚吞吐压测）驱动编写与自检请求（给 GPT）

主控正式批准你《IV100 独立格网审核与 P0-12 技术决策》（`gpt_iv100_audit_and_unblock_plan.md`）中的 **路线 A（立即在弗吉尼亚运行 00109 双口径 A-2 工程诊断与吞吐压测）**，并**先于查看任何 A-2 分割成绩冻结以下协议参数**：

## 1. 冻结协议参数（写入配置与哈希）
- **原格网门禁状态保留 `FAIL`**（不动 `iv100_8c61a4dd_single_va/verdict.json`）；本次定位为**名义格网下配对评测 + 独立低云控制日几何敏感性诊断 + 弗吉尼亚真实端到端并发吞吐压测**。
- **隔离目录**：
  - 本地：`D:\zzzzz\Chong\第二周\docs\final\p012_stageB_prep\a2_00109_va\`
  - 弗吉尼亚远端：`/opt/dlami/nvme/p012_stageB_prep/a2_00109_va/`（复用远端已有的 `/opt/dlami/nvme/p012_venv/bin/python`、`/opt/dlami/nvme/p012_00109/weights/` 9 枚已验权重、`/opt/dlami/nvme/p012_00109/models/ocm`、`/opt/dlami/nvme/p012_stageB_prep/stac/shard_00109.jsonl.gz`；**严禁改动**任何冻结父目录 `a1_* / a15_* / a16_* / iv100_* / B0`）。
- **双臂定义**：
  - **S 臂（主名义格网）**：北 `H4b`（`H1_round` + `top+5 m`）、南 `H1_round`。
  - **C 臂（配对几何敏感性）**：每点仅用按 A-1.6 冻结顺序（原日优先、再补采）得到的**首个可靠低云控制日**求得 `e1=(dx1, dy1)`，平移 `left'=left+10*dx1`、`top'=top-10*dy1`（执行前必须通过合成 `±0.5 px` 符号自检，并在有第二可靠控制日的点上实测留出日重投影验证）；缺可靠第一日标 `missing_calibration`，保留覆盖表，S 臂照常；双臂比较在共同可测队列与全 S 队列分开报告。
- **选片与早停等价验证**：
  - 由 S 臂按冻结 2020→2019→2021、完整过境归并（恢复感测起始时间/PB 追溯）、UTC 日去重、局部 SCL 与 10 带有效率选片，并排除控制日；C 臂严格沿用 S 臂锁定的同一目标日与影像源，共享带足够余量的原生源窗各单次重投影。
  - **额外必含**：在 `00109` 148 槽上离线回放对比 **“完整过境 SCL 扫描” vs “预注册同距离层完备后的锚点早停 SCL 扫描”**，逐槽断言选出的 `item_id / date / bin / fallback / no_candidate` 100% 一致（为 Stage B 是否启用早停提供实证依据）。
- **共享中心与 OCM `raw256`**：
  - 直接复用你已写好的 `B/tools/stageb_policy.py`：每臂三带外扩 `256×256`（未裁剪浮点 BOA B4/B3/B8，缺测 `-1`，关 TF32/AMP）+ SCL + 另 7 带 `128×128`，中心 `[64:192, 64:192]` 与分割模型严格共用（先验 6 个跨带例中心一致与批次守卫，batch 不一致时整条 OCM 路径回退单帧）。
- **冻结 160K 严格 FP32 推理**：
  - 关闭 `cudnn.allow_tf32`、`cuda.matmul.allow_tf32` 与 autocast，`eval()` + `inference_mode()` + `batch=16`。
  - 9 枚已验权重（`A13–15`、`DualSup13–15`、`CACstar13–15`，启动前复核完整 SHA-256）+ `Oracle-Median (A+R)`（复用 `A13–15`，在各自臂 Z 标准化前用本臂 SCL 3/8/9/10 与其余可观测季中位恢复，记录 donor 变化）。
  - **S0 与替换同设备同路径成对计算**：先对 `00109` 37 点 S0 做双路径对齐（逐位输入、`logits atol=rtol=1e-5`、argmax 与 9×9 混淆精确吻合 `received/va/s0_conf/shard_00109.json`），每例仅换 1 季（其余 30 通道逐位一致）。
- **预注册容差与配对检验**：
  - 绝对分数容差 `|G_m| ≤ 1.0 pp`，核心方法差容差 `|D_m| ≤ 0.5 pp`（主域：共同有效整景 & 固定 S 臂云影域；同时补报双臂云交集、各自天然支持与变动像元数；按地点联合配对重抽 `B=5,000`）。
- **弗吉尼亚并发吞吐压测（先于读分数完成并入账）**：
  - 在同一 37 点（或其明确全覆盖路径）上实测 `4 / 8 / 16` 有界并发（每 worker 独立连接/GDAL 会话、单 GPU 消费队列，核验不同并发下选片 ID/q/矩阵完全一致，遇 429/长尾恶化记录降级建议），精确记录 `slots/sec`、p50/p95、SCL/光学/控制/OCM/推理/回传各段墙钟与字节，用于给 Stage B 规模（默认 **3,200 分层概率样本** vs 升级全量 `20,148`）提供硬实测依据。

## 2. 交付要求（纯本地编写 + 自检，不连 SSH）
1. 在 `D:\zzzzz\Chong\第二周\docs\final\p012_stageB_prep\tools\` 下直接编写隔离、可续跑、Spot 安全增量回传的 A-2 驱动与一键入口（如 `a2_pilot_driver.py`、`run_a2_va.sh`、`run_a2_va.ps1`），内置 `--selftest`（含符号方向检验、共享中心、早停等价逻辑、双臂配对计数与重抽、伪推理端到端自检），在本地 `D:\Anaconda\envs\chong-paper1\python.exe -B` 跑通（不留临时测试文件，不改动任何冻结目录）。
2. 将脚本清单、自检摘要与 Claude 一键在弗吉尼亚执行的命令写入：
   `D:\zzzzz\Chong\第二周\docs\final\p012_stageB_prep\tools\A2_VA_READY.md`
3. 完成后用一条命令通知主控：
   `herdr agent prompt w3:p1 "Stage A-2（00109 双口径与吞吐压测）驱动已就绪并通过本地自检。入口说明见 D:\zzzzz\Chong\第二周\docs\final\p012_stageB_prep\tools\A2_VA_READY.md。摘要：..."`
