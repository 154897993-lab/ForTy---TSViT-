# Phase 5 总体执行计划（单机弗吉尼亚 L4 Spot 串行流水线：Tracks 1 → 2 → 3）

- **可用 GPU**：仅 1 台弗吉尼亚 `g6.xlarge` Spot（`i-0ad275353414100d2`，`54.236.11.198`，NVIDIA L4 24GB，NVMe 229GB，保留 `spotwatch_va` 监控）。
- **核心原则**：高论文价值优先、严守 Spot 防丢（每轮落盘 `last.pt`/`epoch_k.pt` 并增量回传本地、全程支持 `--resume`）、不上传 AWS 凭证（通过本地临时 pre-signed URL 拉取 S3 预打包分片）。

## 全网权重排查定案（已 100% 查清）
| 区域 / 仓库 | 已排查目标 | 结论 |
|---|---|---|
| `us-east-1` | `i-08783d0a958c050b6`（已关机，无 GPU 启动）、`i-073151d1565d3964e`（已关机，无 GPU 启动）、`i-0ca0077db5dc46ad5`（`98.93.228.132` 只读排查） | 找回 **`E05/seed13/epoch_5.pt`**（SHA `5b46a54c…`）、**`G13–15`**、**`20k A/DualSup/CAC/G × 3`** 与 `E07`；确认 `E01` 原为 NVMe 软链接，12/28 重启已清空 |
| `us-west-2` | `i-035f2e175a56f2cb4`（`34.216.142.28`）、`i-0752e96095b15c3ef`（`54.191.90.17`）只读排查；`i-01700bf98e9e33378`（`vla-key` 无私钥）；未挂卷 `vol-03584…`（11/27 创建） | 两台俄勒冈机器正是当年训 `E05 s14/s15` 及 `E02–04/E08–09` 的原机，但均指向 `/opt/dlami/nvme/`，12/30 `07:00Z` 重启时已清空（仅剩 9.6MB 日志 tar，无 `.pt`） |
| `eu-central-1` / `ap-northeast-2` | 0 台 / 仅 `3.36.56.195`（12/30 新开，无本地私钥） | 无历史权重 |
| S3 & GitHub | `s3://paper1-forty-20261125-7a4c` 全桶；`ForTy---TSViT-` 工作树 + 全分支历史 | S3 仅含 12 枚核心 160K 权重（`A/DualSup/CAC*/G`）；GitHub 历史 0 个 `.pt` 文件 |

## 串行执行顺序（全部在一台弗吉尼亚 L4 上无缝衔接）

### 阶段 5B（Track 1，运行中）— 全量纯推理迁至正式 `test_20148`（约 2–4 h）
- 指令：[phase5b_test20148_inference_brief.md](file:///D:/zzzzz/Chong/第二周/项目工作区/p1_v17_revision/plans_and_briefs/phase5b_test20148_inference_brief.md)
- 内容：Table 4 全部纯推理项（`OCM-Median + Clear-Only/CAC`、`BN-Recal`、`TENT-1step`、`E05_s13`）+ 全模型云厚四分箱（含 `Oracle-Median` / `DualSup` 的 `M>0.9`）+ **Fig. 4a/b/c/d** 全套云压测曲线 + **Fig. 5b** 全部转上正式 `test_20148`。
- 完成后：保留 `/opt/dlami/nvme/phase5b_test20148/shards/`（~22 GB），立刻切入阶段 5C。

### 阶段 5C（Track 2，紧接 5B 自动跑）— 补训 `E05 DualSup-Matched` `s14` & `s15` 并测 `test_20148`（约 12–14 h）
- 数据：从 S3 `v72-staging-20261130/{manifests,train,validation}/` 通过本地 pre-signed URL 拉取 160K `tar_npz` 分片至弗吉尼亚 NVMe（核对 `train_parent.csv` SHA `aa0adf99…`、`val_2000.csv` SHA `17119879…`）。
- 训练：严格复用冻结 `train_dualsup_matched.py`（5 轮，Adam `5e-5 -> 1e-5`，strict FP32，deterministic）分别从已验 `DualSup14/best.pt` 和 `DualSup15/best.pt` 微调 `s14`、`s15`；**每轮落盘并增量回传本地** `experiments/phase5c_e05_retrain/`。
- 评测：每训完 1 颗，立刻在 `test_20148` 跑全套 `S0 / S1–S3 × 3 / SCG × 3 / 4 档云厚分箱 / block_confusions`，与抢救的 `E05/seed13` 合并为完整 **`n=3` `DualSup-Matched` 正式测试集结果**！

### 阶段 5D（Track 3A，紧接 5C 自动跑）— 补训 `E01 Cloud Dual-BN` 160K `s13 → s14 → s15` 并测 `test_20148`（约 30–35 h/颗）
- 严格复用冻结 `train_standard_method.py --method dualbns` + `dualbn_model.py`（25 轮，strict FP32，deterministic，ep 23–25 在 `val_19661` S0 选最优），**每轮原子落盘 `last.pt` 并增量回传本地支持 Spot `--resume`**。
- **里程碑节点**：`seed13` 训完并测完 `test_20148` 后，**论文主文 Table 2 / Table 4 / Fig. 4 / Fig. 5b 即已 100% 全部迁至 `test_20148`（0 个验证集主表项！）**，可立即先行编译一版全测试集论文交组长审阅，同时后台继续跑 `seed14`、`seed15` 将 `Dual-BN` 升级为完整 `n=3`！

### 阶段 5E（用户拍板取消所有 20k 实验；改为 160K 真实云与主文收口补齐）
- **20k 实验全部跳过**（`E02–E04`、`E06`、`E07–E09 TSViT`、`E12 U-TILISE 20k` 均不做，100% 聚焦 160K 主尺度论文主表与核心真实云验证）。
- **5C（`E05 s14/15`）与 5D（`E01 Dual-BN s13/14/15`）完成后，顺带补齐 3 项低耗时高价值主文缺口**：
  1. **Table 5（Stage B-3200 ForTy 真实云）补入 `DualSup-Matched (E05)` 完整 `n=3`**（复用已锁定的 3,200 点 12,771 选定影像清单，免去 STAC/SCL 搜索，纯拉片推理约 ~1–2 h，消除 Table 5 表注中“缺 DualSup-Matched”的遗憾；若需要可同步附跑 `Dual-BN` `n=3`）；
  2. **Table 6b 美国 `CAC − DualSup` 全部 6 处 95% CI 补齐**（已拉回 `phase5_us_rerun.csv`，零算力）；
  3. **附录 S1 PASTIS 5 折官方 test 单日诊断补跑**（`oregon-1/2` 盘上已有全 5 折权重，纯推理 ~10 分钟，消除 val/test 折不一致说明）。

## 论文回填与 GPT 独立终审节奏
- **第 1 次论文大更新（5C 完成后，约 16–18 小时后）**：先基于 Track 1 + Track 2 全量 `test_20148` 结果 + Table 6b 美国 CI 补齐，让 GPT (`w3:p6`) 做一次独立数值核审，立刻产出干净的 `test_20148` 论文更新版（此时仅剩 `Dual-BN` 还在后台跑）。
- **第 2 次终版定稿（5D/5E 全部完成后）**：回填 `Dual-BN` 完整 `n=3` 测试集数据（及附录 `E12` 深度去云对照），GPT 终审、编译无行号+列最优加粗 `main.pdf`、更新工作报告并推送 GitHub。
