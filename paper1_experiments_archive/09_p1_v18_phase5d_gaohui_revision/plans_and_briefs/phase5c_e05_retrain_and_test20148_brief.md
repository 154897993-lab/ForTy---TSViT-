# Phase 5C 任务指令（Track 2）：补训 `E05 DualSup-Matched` (`seed14`, `seed15`) 并全量评测 `test_20148`

## 1. 目标与背景
紧接 Phase 5B，在当前运行的弗吉尼亚 L4 Spot（`i-0e69e75f0d1f7c4a1`，IP **`184.198.220.99`**，`us-east-1b`，`forest-key.pem`）上按原 `ext_v31_all` 冻结协议补训因 AWS NVMe 重启丢失的 **`E05 DualSup-Matched` `seed14` 与 `seed15`**（5 轮微调），并在正式 **`test_20148`** 上跑齐 `S0 / S1–S3 × 3 / SCG × 3 / 4 档云厚分箱 / block_confusions`，与已抢救并完成测试的 `E05_s13` 凑齐完整 **`n=3` `DualSup-Matched` 正式测试集结果**。

## 2. NVMe 磁盘空间规划（229 GiB 总容量，严防爆盘）
- 当前 `p012_venv` + 基础文件约 `7.5 GiB`。
- Phase 5B 结束后，请**先清理 `/opt/dlami/nvme/phase5b_test20148/shards/`（~22 GiB）**及 OCM 临时缓存，确认可用空间 `> 215 GiB`（保留 `runtime.tar.gz` 解压后的代码与 `test_20148_manifest.csv`）。
- 从 S3（本地 `aws s3 presign --expires-in 21600` 生成临时 URL 列表并发拉取，**严禁上传 AWS 凭证**，拉完删 URL 列表）拉取至 `/opt/dlami/nvme/phase5_train_data/`：
  1. `s3://paper1-forty-20261125-7a4c/forty_v1/v72-staging-20261130/train/*.tar`（1,024 个分片，`176.2 GiB`）
  2. `s3://paper1-forty-20261125-7a4c/forty_v1/v72-staging-20261130/validation/*.tar`（1,024 个分片，`21.6 GiB` — 5C 监控 `val_2000` 及紧接的 5D `E01 Dual-BN` ep23–25 选模共用，**5C 完成后严禁删除 `train/` 和 `validation/`，直接留给 5D 复用！**）
  3. 冻结 manifest 文件（并强制校验精确 SHA-256）：
     - `train_parent.csv`（来源 `v72-staging-20261130/manifests/train_manifest.csv`）：SHA `aa0adf990bd9f1fed917202e781b996ac98451fa9da7d9463dc51f5abe79270e`
     - `validation_manifest.csv`（来源 `v72-staging-20261130/manifests/validation_manifest.csv`）：SHA `9e9f41aa8b3777654bf44f20ea3abecd3e509706541ea4ed33e8caef7ed24ac3`
     - `val_2000.csv`（来源 `v72-step2-data-20261130/manifests/val_2000.csv`）：SHA `17119879c9bbc2975885c1f46a20334c1c6f90e6be0b7d284d350a39e212c2d8`
     - `norm_stats.json`：SHA `bbe9370b99efc208be45b0b609eacc99093e1a6d633f2d8caeeb7e158023d6a0`
     - `cloud_haze_v2.py`：SHA `19b34161d244cd5c29e669d09a9b7f1e434d1cd7355f6edcad882312cccb81da`
- 拉完后 `df -h /opt/dlami/nvme` 应仍有 **~20+ GiB 余量**。

## 3. 严格复现训练协议（`train_dualsup_matched.py`）
严格复用 `ForTy---TSViT-\paper1_experiments_archive\06_external_comparison_v31\ext_v31_all\scripts\train_dualsup_matched.py`（仅修改目录常量适配弗吉尼亚路径）：
- **初始权重**（请使用当前替代 Spot 上 Phase 5B 已验好的权重目录，若已清理则从本地 `experiments\p012_pilot_00109\weights\` 重新上传，开训前务必重算核对 SHA-256）：
  - `seed14`: `DualSup14/best.pt`（seed=`20261114`，SHA `5ce24cfed2bb145b41be72d58cc6c3b70cf8cb63d1046f731682f7718816d3b0`）
  - `seed15`: `DualSup15/best.pt`（seed=`20261115`，SHA `6718816da097b0ef3218b9824154cef691c078d5359e261c5151ebd9f7e5041b`）
- **超参数与随机流（严禁改动）**：
  - `epochs=5`，`batch_size=32`，`Adam(lr=5e-5 -> 1e-5 step-wise cosine, wd=0.0)`，`grad_clip=10.0`
  - 严格 FP32（`allow_tf32=False`, `cudnn.benchmark=False`, `deterministic=True`）
  - 与 `CAC*` Stage-2 完全对齐的数据与云流：`dataset.set_epoch(25 + epoch)`，shuffle seed `seed + 25 + epoch`
  - Loss：DualSup 原生共享 BN `CE_V(p_clean, y) + CE_V(p_cloud, y)`（无 KL、无 anchor、无 clean_bn）
- **Spot 防丢硬性要求**：
  - **每完成 1 个 epoch**（约 ~1.2–1.4 h），立即将 `epoch_k.pt`、`last.pt` 与 `ft_summary.json` / 日志**增量回传到本地** `D:\zzzzz\Chong\第二周\项目工作区\p1_v17_revision\experiments\phase5c_e05_retrain\E05\seed{14,15}\`（脚本启用 `--resume`，即使 Spot 被回收也能从已完成轮次无损续训！）。
  - 训完后保留最终 `epoch_5.pt` 及全 5 轮记录，核对本地 `val_2000` 与历史 `ext_v31_all/E05/seed{14,15}/ft_summary.json` 趋势一致（注意跨 GPU 架构 A10G vs L4 允许微小浮点差异，如实记录实际 SHA-256 与数值，严禁伪造）。

## 4. `E05 s14/s15` 正式 `test_20148` 全量评测（流式分片、不删 176 GiB 训练集！）
为避免删除 176 GiB `train/`（下阶段 5D `E01 Dual-BN` 马上要直接复用！），请采用**流式小批量分片评测**（每次并发从临时 pre-signed URL 拉取 8–16 个 `test_20148` `.tar` 分片 `<400 MB` → 同时对 `E05_s14` 和 `E05_s15` 跑齐 `S0 / S1–S3 × 3 / SCG × 3 / 4 档云厚分箱 / block_confusions` → 立即删除该批临时分片，峰值额外占盘 `<1 GiB`！）：
- 严格 FP32、复用 Phase 5B Wave 1 经对账验证的完全一致评测逻辑（同时用 `E05_s13` 在首片做 0 差异自检，确保流式评测与 Wave 1 逐像素等价！）。
- 同时顺带在已留盘的 `validation/`（`val_19661`）上跑一次 `E05_s14` & `E05_s15` 的 `S0 / F_cloud / SCG` 与历史 `ext_v31_all/E05` 做复现性对账，写入回执（展示新训 `s14/s15` 与原 A10G 版本的一致度！）。

## 5. 产物与回调
- 本地目录：`D:\zzzzz\Chong\第二周\项目工作区\p1_v17_revision\experiments\phase5c_e05_retrain\`
  - `E05/seed14/epoch_5.pt` & `ft_summary.json` & `test20148_eval/` & `val19661_repro_check/`
  - `E05/seed15/epoch_5.pt` & `ft_summary.json` & `test20148_eval/` & `val19661_repro_check/`
  - `summary/e05_3seed_test20148_summary.csv` & `.json`（合并 Phase 5B 的 `E05_s13` + 本次 `E05_s14/s15`，给出完整 `n=3` Mean ± SD！）
  - `SHA256SUMS.txt` 与 `PHASE5C_RECEIPT.md`
- 保留 `/opt/dlami/nvme/phase5_train_data/`（`train/` + `validation/`）与 `spotwatch_va` 不动，删除临时 presigned URL 文件，完成后用 `herdr agent prompt w3:p1 "<简明摘要与回执路径>"` 通知我，我将立即无缝启动 Phase 5D（`E01 Dual-BN`）！
