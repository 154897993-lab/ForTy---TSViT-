# Phase 5C 回执（PHASE5C_RECEIPT）

- 生成时间（UTC）：2027-01-01 00:15 UTC 前后（2026-12-31 18:xx UTC 完成评测）
- 执行节点：GPU #1 — 弗吉尼亚 L4 Spot `i-0e69e75f0d1f7c4a1`（`184.198.220.99`，us-east-1b，g6.xlarge L4）
- 任务：清 NVMe → 拉取 160K train+val（S3，预签名 URL，无水凭证）→ 严格复用 `train_dualsup_matched.py` 补训 `E05 DualSup-Matched` seed14/seed15（各 5 轮、严格 FP32）→ 流式 `test_20148` 全量评测（E05 s14/s15 + s13 同程自检）→ `val_19661` 复现性对账 → n=3 汇总 → 本地落盘校验
- 数据/代码合规：`/opt/dlami/nvme/phase5_train_data/{train,validation}/` 全部 2,048 个分片（train 1,024 个 189,150,105,600 B；validation 1,024 个 23,188,992,000 B）**保留未删**，供 Phase 5D 复用；所有预签名 URL 文件（远端/本地）已删除；未上传任何 AWS 凭证；未干扰三台 On-Demand A10G Phase 5D 训练；未终止 GPU #1。

## 1. 训练结果（严格冻结协议）

- 初始权重：`DualSup14.pt` SHA `5ce24cfed2bb145b41be72d58cc6c3b70cf8cb63d1046f731682f7718816d3b0`；`DualSup15.pt` SHA `6718816da097b0ef3218b9824154cef691c078d5359e261c5151ebd9f7e5041b`（开训前已重算核对）
- 协议：`train_dualsup_matched.py`（仅改目录常量 + 增加 strict FP32 flags：`cudnn.allow_tf32=False`、`matmul.allow_tf32=False`、`cudnn.benchmark=False`），25+5 轮数据流 `set_epoch(25+epoch)`、shuffle seed `seed+25+epoch`、bs=32、Adam lr 5e-5→1e-5 step-wise cosine、wd=0、grad_clip=10、DualSup 原生共享 BN `CE_V(p_clean,y)+CE_V(p_cloud,y)`（无 KL/anchor/clean_bn）、`--resume`、严格 FP32、deterministic=True。
- 训练日志与每轮 checkpoint 已增量回传本地；最终本地文件齐全（`epoch_1..5.pt`、`last.pt`、`ft_summary.json`、`seed{14,15}.log`）。

| seed | 实际 `epoch_5.pt` SHA-256 | 历史 A10G SHA-256（仅记录，不要求相同） | 5 轮 wall time |
|---|---|---|---|
| seed14 (20261114) | `84c477543e25cb6b9f574b4b50feb686e038f6bc151ebab307069a1ba0f2293b` | `b33a7894c61dec81a3e5ceed2f6d398c868260579c657d181aae9843f57466f5` | 20,083.8 s（~5.58 h） |
| seed15 (20261115) | `123b4ac59c3862c6e53acdf35ce4830d28df4fce71283c35c4356ef3db2ecb10` | `0aa48f40d9f469a51bb4d30e6afda870db4aa28bdb67b7d4936f4fbee05250c6` | 19,989.9 s（~5.55 h） |

- 本地 `epoch_5.pt` 实测 SHA 与各自 `ft_summary.json` 的 `epoch_5_sha256` **完全一致**。
- `val_2000` 监控趋势与历史归档一致（A10G vs L4 跨架构允许微小浮点差异；loss 最大差 <3e-6）：

| seed | 新训 val_2000 S0 (%) | 历史 val_2000 S0 (%) | 最大差 |
|---|---|---|---:|
| seed14 | [70.724, 71.149, 71.110, 71.445, 70.700] | [70.725, 71.147, 71.112, 71.444, 70.701] | 0.002 pp |
| seed15 | [71.620, 71.329, 71.811, 70.658, 71.397] | [71.619, 71.329, 71.812, 70.655, 71.397] | 0.003 pp |

## 2. `test_20148` 流式正式评测 + E05_s13 0 差异自检

- 评测环境：`/opt/dlami/nvme/p012_venv`（torch 2.7.1+cu126，omnicloudmask 1.8.1），Phase 5B Wave 1 同一 `test_20148_manifest.csv`（SHA `d2424f23b4b79a92b355d451f55c5675ef190d1b97ac4281dd357ff39aa5ac44`）、`valid_pixels = 281,982,992`、样本 20,148、13 场景（S0 + S1–S3×3 云种子 20261201..20261203 + SCG×3）、4 档云厚分箱、block_confusions、scg_block_summary。
- 严格 FP32（TF32 关闭、cudnn.benchmark=False），batch=32，流式 8 分片/组（每组临时分片 <0.4 GB）；1,024/1,024 分片逐一校验 `shard_checksums.json` 的字节数与 SHA-256，每组加载后立即删除临时分片，峰值额外占盘 <0.4 GiB；结束时 `tmp_dir_empty=True`。test_stream 实测耗时 2,173 s（~36.2 min），20,148/20,148 样本，630 个 batch；远端 URL 文件已删除。
- **E05_s13 全量 0 差异自检**：将同程评测的 `E05_s13` 输出与 Phase 5B Wave 1 冻结参考目录（`phase5b_test20148_full/results/wave1/models/E05_s13`）逐项比对：
  - `headline` / `forest_macro_f1_by_scene` / `F_cloud` / `SCG...` / `scenarios`（2,756 个数值）/ `bins`（112 个数值）**max abs diff = 0，mismatch = 0**；
  - `block_confusions.csv`、`metrics.csv`、`scene_summary.csv`、`scg_block_summary.csv`、`cloud_mask_binned_metrics.json` **5 个文件 SHA-256 逐字节相同**；`exact_all_scientific_outputs_equal=true`（详见 `work/stream_selfcheck_e05_s13.json`）。
- **n=3 合并结果（seed13 来自 Phase 5B 抢救原版 + seed14/15 本次新训）**：完整逐种子与 4 档分箱见 `summary/e05_3seed_test20148_summary.csv` / `.json`。

| 指标 | s13 (%) | s14 (%) | s15 (%) | n=3 Mean ± SD (pp) |
|---|---:|---:|---:|---:|
| S0 | 70.813 | 70.277 | 70.857 | **70.649 ± 0.323** |
| S1 | 70.429 | 69.715 | 70.511 | **70.218 ± 0.438** |
| S2 | 69.949 | 69.081 | 70.033 | **69.688 ± 0.527** |
| S3 | 69.967 | 69.058 | 69.998 | **69.674 ± 0.534** |
| F_cloud | 70.115 | 69.284 | 70.181 | **69.860 ± 0.500** |
| SCG | 66.140 | 63.770 | 66.501 | **65.471 ± 1.483** |
| M ≤ 0.1 | 70.475 | 69.802 | 70.612 | **70.296 ± 0.433** |
| 0.1 < M ≤ 0.5 | 70.166 | 69.397 | 70.212 | **69.925 ± 0.458** |
| 0.5 < M ≤ 0.9 | 69.972 | 69.099 | 69.969 | **69.680 ± 0.503** |
| M > 0.9 | 69.780 | 68.779 | 69.807 | **69.455 ± 0.586** |

> 注：s13 的 S0/SCG 等数值与 Phase 5B 正式表一致（S0 70.8126 / F_cloud 70.1146 / SCG 66.1405）；s14 表现略低、s15 较高，n=3 给出完整方差。所有数值来自本地 eval_summary.json，无伪造。

## 3. `val_19661` 复现性对账（新训权重 vs 历史 A10G 归档）

- 在保留的 `/opt/dlami/nvme/phase5_train_data/validation/`（1,024 分片）上，对 `E05_s14/s15` 的 `epoch_5.pt` 以 Phase 5B 同一 val 协议（19,661 样本、batch=8、S0 + S1–S3×3 + SCG×3、严格 FP32）完整评测；耗时 1,921 s；输出含全部 6 件套 + `repro_comparison.json`。

| seed | 指标 | 历史 ext_v31_all (%) | 本次复现 (%) | 差值 (pp) |
|---|---|---:|---:|---:|
| seed14 | S0 | 69.5252 | 69.5236 | -0.0017 |
| seed14 | F_cloud | 68.6796 | 68.6776 | -0.0020 |
| seed14 | SCG | 63.3705 | 63.3688 | -0.0017 |
| seed15 | S0 | 70.4005 | 70.4012 | +0.0007 |
| seed15 | F_cloud | 69.7421 | 69.7430 | +0.0009 |
| seed15 | SCG | 66.1446 | 66.1462 | +0.0016 |

- 全部 13 场景指标浮点最大绝对差：seed14 `0.00228 pp`，seed15 `0.00203 pp`（跨 A10G→L4 架构浮点差异，均 <0.01 pp；`repro_comparison.json` 已保存完整逐场景对比，原始混淆计数逐像素存在极少差异属预期）。S0/F_cloud/SCG 均在 ±0.003 pp 内，复现性通过。

## 4. 交付文件与 SHA-256 校验

- 本地根目录：`D:\zzzzz\Chong\第二周\项目工作区\p1_v17_revision\experiments\phase5c_e05_retrain\`
  - `E05/seed14/{epoch_1..5.pt, last.pt, ft_summary.json, seed14.log, test20148_eval/, val19661_repro_check/}`
  - `E05/seed15/{epoch_1..5.pt, last.pt, ft_summary.json, seed15.log, test20148_eval/, val19661_repro_check/}`
  - `E05/seed{14,15}/test20148_eval/` 与 `val19661_repro_check/` 每目录均含标准 6 件套（`eval_summary.json`, `metrics.csv`, `scene_summary.csv`, `block_confusions.csv`, `scg_block_summary.csv`, `cloud_mask_binned_metrics.json`）；val 目录另含 `repro_comparison.json`
  - `E05_s13_stream_check/`（E05_s13 流式 0 差异自检完整 6 件套）
  - `summary/e05_3seed_test20148_summary.csv` 与 `.json`
  - `work/seed14_15_history_compare.json`、`work/stream_selfcheck_e05_s13.json`、`work/scripts/`（适配训练/评测/汇总脚本）、`logs/phase5c_eval_{test,val}.log` 与 exit 文件
  - `SHA256SUMS.txt`（全部交付文件逐项 SHA-256，生成后已本地 `sha256sum -c` 通过）
- 远端保留：`/opt/dlami/nvme/phase5_train_data/`（train+val）与 Phase 5B runtime/weights 未清理；GPU #1 Spot 实例仍运行（待 Phase 5E 完成后才终止）；三台 Phase 5D A10G 不受影响继续运行。

## 5. 过程说明（如实记录）

- 训练期间本地网络多次间歇性断连（SSH 连接被重置）；期间修复了本地同步脚本的 `FILE` 解析缺陷（原脚本会把 `FILE=name` 当作整字段导致不落盘），修复后 seed14/15 各轮 checkpoint 均及时回传；seed15 最后 `ft_summary.json` 因本地网络抖动由人工补拉并核对 SHA，`sync.log` 保留失败/重试/补拉记录。
- seed15 tmux 会话名为 `phase5c_seed15_chain`（由 `phase5c_seed15_chain` 自动等待 `seed14.exit==0` 后接续启动，执行与 `phase5c_seed15` 相同的冻结训练命令）。
- GPU #1 为 L4，历史 `ext_v31_all/E05` 为 A10G；checkpoint SHA 与微小浮点差异属跨架构预期，未改动冻结协议，未伪造任何数值或哈希。
- 下一步：立即开始 Phase 5E（Stage B-3200 冻结槽位重放：A13 守门 + E05 s13/s14/s15 + G13/14/15；50 批校验回传并汇总；完成后仅终止 `i-0e69e75f0d1f7c4a1`）。
