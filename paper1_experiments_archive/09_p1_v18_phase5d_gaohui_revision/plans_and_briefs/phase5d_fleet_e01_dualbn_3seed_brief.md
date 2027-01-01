# Phase 5D 多机并行任务指令：3 台闲置 On-Demand A10G 同时开训 `E01 Cloud Dual-BN`（160K × 3 seeds）并评测正式 `test_20148`

## 1. 背景与舰队分工
用户授权**全面动用 AWS 全部可用服务器并行加速**，将所有此前未跑/缺种子/仅在验证集的实验全部补齐并迁至正式测试集 `test_20148`！
当前 4 台运行中 24GB GPU 的分工：
- **GPU #1 (`184.198.220.99`, L4 Spot, `forest-key.pem`)**：正在运行 **Phase 5C (`E05 DualSup-Matched s14/s15`)** —— **严禁干扰！**
- **GPU #2 (`34.216.142.28`, `oregon-1`, `g5.xlarge` A10G On-Demand, `us-west-2`, `ken-oregon-key.pem`)**：**0% 闲置** → 承接 **`E01 Cloud Dual-BN` `seed13` (`20261113`)**
- **GPU #3 (`54.191.90.17`, `oregon-2`, `g5.xlarge` A10G On-Demand, `us-west-2`, `ken-oregon-key.pem`)**：**0% 闲置** → 承接 **`E01 Cloud Dual-BN` `seed14` (`20261114`)**
- **GPU #4 (`98.93.228.132`, `va-g5-29-120`, `g5.xlarge` A10G On-Demand, `us-east-1`, `forest-key.pem`)**：**0% 闲置** → 承接 **`E01 Cloud Dual-BN` `seed15` (`20261115`)**

> 3 台全为 **On-Demand A10G**（零 Spot 回收风险，且 `oregon-1/2` 与 S3 同在 `us-west-2` 同区极速拉数据），3 颗种子同时并行，预计 **~26–30 小时墙钟时间** 全部训完并跑完 `test_20148`！

## 2. 安全与磁盘红线
1. **绝对禁止删除 `/home/ubuntu` 下任何文件**（仅清理临时盘 `/opt/dlami/nvme/`）。
2. 三台 A10G 根盘 `/` 剩余仅 `2.8–6.6 GiB`，因此**所有 Phase 5D 代码、数据、日志、权重一律写入 `/opt/dlami/nvme/phase5d_e01/`**，严禁往 `/home/ubuntu` 或 `/tmp` 写大文件！
3. 清理 `/opt/dlami/nvme/ruan_*` 前，先逐机确认 `tmux ls` 为空且 `pgrep -af python` 无正在运行的训练/推理进程（已核实三机均 0% GPU、全部 `*.done` 且结果已上 S3 `v3/`），清理后确认每机 `/opt/dlami/nvme` 可用空间 `> 220 GiB`。
4. **严禁上传 AWS 凭证到远端**；通过本地 `aws s3 presign --expires-in 21600` 生成临时 URL 列表并发下载 S3 分片，下载完成后删除远端与本地 URL 列表文件。

## 3. 统一数据与环境准备（三机并行）
1. **数据落盘**（`/opt/dlami/nvme/phase5d_e01/data_root/`）：
   - `train/*.tar`（来源 `s3://paper1-forty-20261125-7a4c/forty_v1/v72-staging-20261130/train/`，1,024 分片，`176.2 GiB`）
   - `validation/*.tar`（来源 `s3://paper1-forty-20261125-7a4c/forty_v1/v72-staging-20261130/validation/`，1,024 分片，`21.6 GiB`）
   - 冻结 manifests（强制校验 SHA-256）：
     - `train_parent.csv`：`aa0adf990bd9f1fed917202e781b996ac98451fa9da7d9463dc51f5abe79270e`
     - `validation_manifest.csv`：`9e9f41aa8b3777654bf44f20ea3abecd3e509706541ea4ed33e8caef7ed24ac3`
     - `val_2000.csv`：`17119879c9bbc2975885c1f46a20334c1c6f90e6be0b7d284d350a39e212c2d8`
     - `norm_stats.json`：`bbe9370b99efc208be45b0b609eacc99093e1a6d633f2d8caeeb7e158023d6a0`
     - `cloud_haze_v2.py`：`19b34161d244cd5c29e669d09a9b7f1e434d1cd7355f6edcad882312cccb81da`
2. **代码与环境**：
   - 严格复用本地归档脚本 `ForTy---TSViT-\paper1_experiments_archive\06_external_comparison_v31\ext_v31_all\scripts\` 中的 `train_standard_method.py`、`dualbn_model.py`、`novel_losses.py`、`eval_forty_dualbns.py` 以及冻结 `v72` repo（`runtime.tar.gz` 中的 `work/repo/`，仅将硬编码路径指向 `/opt/dlami/nvme/phase5d_e01/`）。
   - 三台 A10G 均曾直接运行过 `ext_v31_all`，请核实各自 Python/PyTorch 虚拟环境（`torch.cuda.is_available()==True`、严格 FP32 `allow_tf32=False`、`cudnn.benchmark=False`）。

## 4. 冻结训练协议（`train_standard_method.py --method dualbns`）
- 架构：`ForestUNetDualBN`（全共享 conv/enc/dec/head，全部 `BatchNorm2d` 独立拆分为 `clean_bn` 与 `cloud_bn`）。
- 超参：25 epochs，`batch_size=32`，`Adam(lr=1e-3 -> 1e-5, warmup 1ep + cosine, wd=0.0)`，`grad_clip=10.0`，严格 FP32，`deterministic=True`，支持 `--resume`。
- 选模：末三轮（ep 23, 24, 25）在全量 `val_19661` 纯晴空 `S0` 上**统一走 `clean_bn`** 选最高者（同分取较早轮），保存 `epoch_23.pt`、`epoch_24.pt`、`epoch_25.pt`、`best.pt`、`last.pt`、`run_summary.json`。
- 三机种子分配（分别跑在独立 `tmux` 会话 `e01_s13` / `e01_s14` / `e01_s15`）：
  - `oregon-1` (`34.216.142.28`)：`--seed 20261113`
  - `oregon-2` (`54.191.90.17`)：`--seed 20261114`
  - `va-g5-29-120` (`98.93.228.132`)：`--seed 20261115`
- **评测计划（自动编排在训练完成后的同 tmux 链中，但仅等训完 `best.pt` 并备份后才清理 `train/`）**：
  - 每颗种子训完 25 轮生成 `best.pt` 后，**立刻通过自动链**（或由本地 sync 确认拉回 `best.pt` + `epoch_23..25.pt` + `run_summary.json` 至 `experiments/phase5d_e01_dualbn/E01/seed{13,14,15}/` 后）：
    1. 顺带先在已留盘的 `val_19661` 上为 `seed13` 做 1 次 `clean_bn` 复现性对账（对比历史 `S0 70.312% / F_cloud 68.971%`）；
    2. 清理本机 `train/`（176 GiB）并拉取 `test_20148` 1,024 分片（23 GiB，或用流式分片评测）；
    3. 严格按 Phase 5B Wave 1 同一 `test_20148_manifest.csv`（`valid_pixels = 281,982,992`、严格 FP32、同 3 云种子 `20261201..20261203`）评测 `best.pt` 的 **`clean_bn`（主口径）** 与 **`cloud_bn`（附表敏感性）** 全套 `S0 / S1–S3 × 3 / SCG × 3 / 4 档云厚分箱 / block_confusions / scg_block_summary`！

## 5. 本轮立即执行与非阻塞回调要求（非常重要！）
1. 请立即并行完成三台 A10G 的 NVMe 清理、数据拉取、SHA-256 校验，并在三机 `tmux` 中启动 `e01_s13`、`e01_s14`、`e01_s15` 训练（每机同时保留训练日志与自动增量落盘）。
2. **不要在前端傻等 28 小时！** 只要确认**三台 A10G 全部进入 Epoch 1 稳定训练**（`nvidia-smi` GPU 满载、首数百 step 吞吐与预计总耗时打印正常、NVMe 剩余空间健康、无报错），立刻写一份简短启动回执 `D:\zzzzz\Chong\第二周\项目工作区\p1_v17_revision\experiments\phase5d_e01_dualbn\LAUNCH_RECEIPT.md` 并用 `herdr agent prompt w3:p1 "..."` 通知我！
3. 之后你即可释放出来，并行监控 Phase 5C（预计 ~10h 完成）以及部署后续 20k/TSViT/U-TILISE/PASTIS 实验，待三台 A10G 陆续跑完再统一汇总 `PHASE5D_RECEIPT.md`！
