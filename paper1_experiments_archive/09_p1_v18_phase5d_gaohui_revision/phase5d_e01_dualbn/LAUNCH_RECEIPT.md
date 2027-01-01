# Phase 5D 启动回执（LAUNCH_RECEIPT）

- 生成时间（UTC）：2026-12-31 07:15 UTC
- 范围：3 台闲置 On-Demand A10G（g5.xlarge）并行启动 `E01 Cloud Dual-BN` 160K × 3 种子 25 epoch 训练
- Phase 5C（184.198.220.99 L4 Spot，E05 s14/s15）**未受任何干扰**，继续运行中（seed14 已进入 epoch2，本地已回传 epoch_1.pt/last.pt；seed15 自动链就绪）
- 本回执仅覆盖“三机全部进入 Epoch 1 稳定训练”的启动阶段；训练完成后将按计划执行 `val_19661`（seed13 clean_bn 复现性对账）与 `test_20148` 全套评测，并另行提交 `PHASE5D_RECEIPT.md`

## 1. 节点分工与训练启动状态（全部 Epoch 1 稳定运行）

| 节点 | IP | Key | GPU / 区域 | 分工 | tmux 会话 | venv / torch | 状态 |
|---|---|---|---|---|---|---|---|
| oregon-1 | 34.216.142.28 | `ken-oregon-key.pem` | A10G 23028 MiB / us-west-2 | E01 `seed13` (20261113) | `e01_s13` | `/home/ubuntu/paper1-forty-v54-eval/.venv-exact/bin/python` — torch 2.13.0+cu126, CUDA True | RUNNING |
| oregon-2 | 54.191.90.17 | `ken-oregon-key.pem` | A10G 23028 MiB / us-west-2 | E01 `seed14` (20261114) | `e01_s14` | `/home/ubuntu/paper1-forty-v54/.venv/bin/python` — torch 2.8.0+cu128, CUDA True | RUNNING |
| va-g5-29-120 | 98.93.228.132 | `forest-key.pem` | A10G 23028 MiB / us-east-1 | E01 `seed15` (20261115) | `e01_s15` | `/home/ubuntu/paper1-v72/ext_v31_ocm_r/venv/bin/python` — torch 2.13.0+cu126, CUDA True | RUNNING |

- 三机均已实测：`torch.cuda.is_available()==True`；脚本导入后 `cuda.matmul.allow_tf32=False`、`cudnn.allow_tf32=False`、`cudnn.benchmark=False`；frozen `cloud_haze_v2` SHA 校验通过。
- oregon-2 的既有 venv 缺 `google.protobuf`；已通过 `pip install --no-cache-dir --target /opt/dlami/nvme/phase5d_e01/pylibs protobuf` 安装 protobuf 7.37.1 到 NVMe 专用目录（未写 `/home`），并在 `run_train.sh` 中以 `PYTHONPATH=/opt/dlami/nvme/phase5d_e01/pylibs` 引入；其余两机 venv 直接可用。
- 三机 `nvidia-smi` 显存占用均为 **2947 MiB / 23028 MiB**，进程存活，无报错；GPU 利用率采样呈 0–100% 间歇峰值（该冻结协议的 CPU 云端数据加载 `num_workers=2` 为吞吐瓶颈，workers 各约 85–93% CPU；未改动任何冻结协议参数）。

### Epoch 1 首批 step 实测（严格按 `train_standard_method.py --method dualbns`）

| 节点/种子 | START (UTC) | step 200 (UTC) | step 400 (UTC) | 200→400 实测 | 当前 loss (step400) | lr (step400) |
|---|---|---|---|---|---|---|
| oregon-1 / s13 | 07:05:14 | 07:08:55 | 07:12:19 | 204 s（~1.02 s/step） | 3.4853（ce_clean 1.8598 / ce_cloud 1.9013） | 8.010e-05 |
| oregon-2 / s14 | 07:05:21 | 07:08:51 | 07:12:09 | 198 s（~0.99 s/step） | 3.1687（ce_clean 1.7142 / ce_cloud 1.7769） | 8.010e-05 |
| va-g5 / s15 | 07:05:29 | 07:09:13 | 07:12:37 | 204 s（~1.02 s/step） | 3.3446（ce_clean 1.7846 / ce_cloud 1.8584） | 8.010e-05 |

- 模型：`ForestUNetDualBN(40→8, base_channels=16)`；`params.total=1,972,488`（`bn_affine_total=5,888`，`shared_non_bn=1,966,600`）；`train_len=160,191`；`steps/ep=5,006`；`total_steps=125,150`；`warmup=5,006`（1 epoch）；25 epochs；batch 32；Adam lr 1e-3→1e-5 warmup+cosine，wd=0，grad clip=10。
- 按实测 ~1.0 s/step 估计：单 epoch 约 **84–85 min**；25 epoch 训练约 **35–36 h**（另加 epoch 23–25 的 val_19661 选模时间），预计训练完成约 **2027-01-01 19:00 UTC 前后**（较 brief 的 26–30 h 乐观估计偏慢，原因是冻结 DataLoader/云生成 CPU 限速；按实测如实记录，未改协议）。

## 2. NVMe 清理与磁盘安全（未触碰 /home/ubuntu）

清理前均确认：`tmux ls` 无运行会话、无训练/推理 python 进程、GPU 0% 闲置；仅删除 `/opt/dlami/nvme/ruan_*` 缓存目录：

| 节点 | 清理前 `/opt/dlami/nvme` | 清理的 `ruan_*` | 清理后可用（精确字节 / df -h） |
|---|---|---|---|
| oregon-1 | 159,660,797,952 B 已用 / 72,759,042,048 B 可用 | `ruan_p1_diag_v2`(62G)、`ruan_p1_rc_42adf48`(584M)、`ruan_realcloud_20148_bc1b45e`(87G) | 232,419,811,328 B = **216.46 GiB**（df -h 217G） |
| oregon-2 | 161,991,512,064 B 已用 / 70,428,327,936 B 可用 | `ruan_p1_diag_v2`(63G)、`ruan_p1_rc_42adf48`(601M)、`ruan_realcloud_20148_bc1b45e`(88G) | 232,419,811,328 B = **216.46 GiB**（df -h 217G） |
| va-g5-29-120 | 203,495,374,848 B 已用 / 28,924,465,152 B 可用 | `ruan_p1_1229`(127G)、`ruan_p1_diag_v2`(6.1G)、`ruan_p1_rc_42adf48`(831M)、`ruan_realcloud_20148_bc1b45e`(57G) | 232,419,811,328 B = **216.46 GiB**（df -h 217G） |

- 说明：该盘总容量 244,936,478,720 B（228.1 GiB），清理后最大可用 232,419,811,328 B（216.46 GiB），受文件系统本身限制无法达到 brief 中“>220 GiB”；已确认足够容纳 160K train+val（197.75 GiB）并余约 **19 GiB**。
- 数据落盘后三机均 `229G total / 198G used / 19G avail (92%)` 健康；全部 Phase 5D 代码/数据/日志/权重均位于 `/opt/dlami/nvme/phase5d_e01/`；`/home/ubuntu` 未删除或写入大文件。

## 3. 数据与冻结输入校验（三机逐字节/逐 SHA 一致）

- 拉取方式：本地 boto3 生成 6 小时预签名 GET URL（us-west-2，本地执行，**未上传任何 AWS 凭证**）；三机 `stage_download.sh` 以 16 并发下载，每片完成后校验精确字节数；远端与本地 URL 列表均已删除（远端 `_presigned_trainval.tsv` 不存在，local `work/bundle/presigned_trainval.tsv` 已删除）。
- 三机精确统计（stage_done.json）：
  - `train`: **1,024** 个 `.tar`，总字节 **189,150,105,600 B**（精确匹配）
  - `validation`: **1,024** 个 `.tar`，总字节 **23,188,992,000 B**（精确匹配）
- 三机 manifests / norm / cloud SHA-256 实测完全一致：
  - `manifests/train_parent.csv` = `aa0adf990bd9f1fed917202e781b996ac98451fa9da7d9463dc51f5abe79270e`
  - `manifests/validation_manifest.csv` = `9e9f41aa8b3777654bf44f20ea3abecd3e509706541ea4ed33e8caef7ed24ac3`
  - `manifests/val_2000.csv` = `17119879c9bbc2975885c1f46a20334c1c6f90e6be0b7d284d350a39e212c2d8`
  - `manifests/train_20k.csv` = `f854b2e2c65461cec2f043d57249310fae7cd681a6c70a12dd592a4e90af9229`（归档脚本 `check_frozen_inputs` 会校验该文件，额外从 S3 `v72-step2-data-20261130/manifests/train_20k.csv` 拉取并校验）
  - `manifests/norm_stats.json` = `bbe9370b99efc208be45b0b609eacc99093e1a6d633f2d8caeeb7e158023d6a0`
  - `runtime/work/repo/cloud_haze_v2.py` = `19b34161d244cd5c29e669d09a9b7f1e434d1cd7355f6edcad882312cccb81da`
- `runtime.tar.gz` SHA = `772d49751292ca53e6117b6dc8a020367aabc1abcb68a6021d14bf4d4f0e46a3`（Phase 5B 冻结 runtime）；解压到 `/opt/dlami/nvme/phase5d_e01/runtime`，含 `work/repo`、`work/scripts`、`vendor`、`test_20148_manifest.csv`（SHA `d2424f23...`）、`shard_checksums.json`。

## 4. 代码与复现协议

- `train_standard_method.py`：从归档 `ext_v31_all/scripts/train_standard_method.py` 严格复制，**仅修改路径常量**（`RT=/opt/dlami/nvme/phase5d_e01/runtime`、`REPO=RT/work/repo`、`OUT=/opt/dlami/nvme/phase5d_e01`、`DATA_ROOT=OUT/data_root`、`MAN_ROOT=OUT/manifests`，并将 `RT/work/scripts` 加入 sys.path）；适配后 SHA-256 `7f9ddf5103d3ea09ee597bf15bf3366b75ba72c65dd60343902d9eb7b3fffc03`。
- `dualbn_model.py` SHA `ce03fa793738b57f4b27ea921b24a9f9021655b69c41893c8cfe26d5b9264de2`；`novel_losses.py` SHA `8b29a599c070395fb9c58d2bf211726f19c9c34cd708662da91b10b36da5ba5f`（归档原样）。
- 启动命令（封装在 `run_train.sh`，每个 tmux 会话独立执行）：
  `python scripts/train_standard_method.py --method dualbns --scale 160k --seed <seed> --output /opt/dlami/nvme/phase5d_e01/E01/seed<tag> --resume`
- 训练日志与退出状态：远端 `/opt/dlami/nvme/phase5d_e01/logs/e01_s{13,14,15}.log` / `.exit`；本地增量同步目录 `experiments/phase5d_e01_dualbn/E01/seed{13,14,15}/`。
- 已启动本地 3 个后台同步 watcher（`work/sync_e01.sh`），每 60s 同步日志，训练结束后拉取 `best.pt`、`epoch_23/24/25.pt`、`last.pt`、`run_summary.json`、`training_summary.md`；本地已确认三机 `train.log` 同步到 step 400。
- 后续评测脚本 `phase5d_eval.py` 已上传三机并通过冒烟测试（随机权重 + 8 样本 validation，成功输出 `clean_bn` 主目录与 `cloud_bn/` 子目录各 6 件套 + md；无报错）；支持：
  - `--mode val`：全量 val_19661 双分支（用于 seed13 `clean_bn` 与历史 S0 70.312% / F_cloud 68.971% 对账）
  - `--mode test_stream`：基于本地新生成预签名 URL 的 8 分片流式 test_20148 双分支评测（每批临时分片 <0.4GB 并在评估后立即删除；同一 manifest、严格 FP32、3 云种子、4 档云厚分箱、block_confusions/scg_block_summary；不清理 176GiB train 数据，保护 Phase 5D 后续复用与磁盘安全）
- 评测自动编排计划：训练结束 → 本地 sync 回传并核对 `best.pt`/`epoch_23..25.pt`/`run_summary.json` SHA → seed13 先做 val_19661 对账 → 本地生成新 6h 预签名 test URL 列表并上传各节点 → 三机并行流式 test_20148 评测（clean_bn 主 + cloud_bn 副）→ 删除 URL 列表 → 回传本地并统一写 `PHASE5D_RECEIPT.md`。

## 5. 关键远端路径（供后续监控）

- 代码/数据根：`/opt/dlami/nvme/phase5d_e01/`
  - `runtime/`（冻结 repo+runtime）、`scripts/`、`manifests/`、`data_root/{train,validation}/`、`logs/`
  - 训练输出：`/opt/dlami/nvme/phase5d_e01/E01/seed{13,14,15}/`（当前仅训练进程/日志，`last.pt` 将在首轮结束生成）
- 本地路径：`D:\zzzzz\Chong\第二周\项目工作区\p1_v17_revision\experiments\phase5d_e01_dualbn\`
  - `work/scripts/`（适配训练脚本、dualbn/novel_losses、phase5b_common.py、phase5d_eval.py、run_train.sh、sync_e01.sh）
  - `E01/seed{13,14,15}/train.log`（本地日志同步已运行）

- 合规声明：未上传 AWS 凭证到任何远端；未删除 `/home/ubuntu`；未触碰 Phase 5C 节点上的进程/数据；三机全部为 On-Demand A10G（无 Spot 回收风险）；所有数值、SHA 与吞吐均为实测记录，无伪造。
