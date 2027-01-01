# Phase 5A 任务指令：无 GPU 启动两台已关机 us-east-1 EC2，排查并拉回缺失权重（E05 / E01 / 20k 等）

## 1. 背景与目标
用户指示：排查已关机的 AWS 服务器上是否仍保留 `DualSup-Matched (E05)`、`Cloud Dual-BN (E01)` 及其他外部对比实验的 `.pt` 权重；若未被删除，以**无 GPU 便宜 CPU 机型**临时启动拉回本地，校验 SHA-256 后立即关机并恢复原机型。

## 2. 允许操作的目标实例（仅限以下两台已关机 us-east-1 实例）
1. **`i-08783d0a958c050b6`**（Region: `us-east-1`，AZ: `us-east-1a`，Tag Name: `ken-ondemand-gpu`，原机型: `g5.xlarge`，Key: `forest-key`，300 GB EBS Root Volume）— **最高优先级**：`E05/seed13/ft_summary.json` 明确记录路径 `/home/ubuntu/paper1-v72/ext_v31_all/E05/seed13/epoch_5.pt`！
2. **`i-073151d1565d3964e`**（Region: `us-east-1`，AZ: `us-east-1d`，原机型: `g6.xlarge`，Key: `forest-key`，80 GB EBS Root Volume）— 次高优先级排查。

> **红线约束**：
> - 严禁触碰任何正在运行的实例（`i-0ad275353414100d2`、`i-0ca0077db5dc46ad5`、`i-08fb1d303a6f240ed`、`us-west-2` 所有实例）。
> - 严禁触碰 `i-01700bf98e9e33378`（`vla-key`，无私钥）。
> - 全程只读排查远端文件，严禁删除/修改远端任何实验文件。
> - 严禁泄露任何 SSH 私钥或 AWS Secret Key，严禁把 AWS 凭证传到远端实例。

## 3. 目标 SHA-256 清单（重点匹配）
- `E05/seed13/epoch_5.pt` (`DualSup-Matched` s13): `5b46a54c3cd78308936bef3dc3b63c9949e195f69c5405c1efe3c349a06be098`
- `E05/seed14/epoch_5.pt` (`DualSup-Matched` s14): `b33a7894c61dec81a3e5ceed2f6d398c868260579c657d181aae9843f57466f5`
- `E05/seed15/epoch_5.pt` (`DualSup-Matched` s15): `0aa48f40d9f469a51bb4d30e6afda870db4aa28bdb67b7d4936f4fbee05250c6`
- `E01/seed13/best.pt` (`Cloud Dual-BN` 160k s13): `afb5167d53af2b36fad7e79f5108a41460de5a78757d0a97e682f73b771ce2c1`
- `E02/seed13/best.pt` (`Cloud Dual-BN` 20k s13): `2771fb39ba35ebd829ff725e54521d3dfe74a4620c2fd1189324d97c593f3110`
- `E02/seed14/best.pt` (`Cloud Dual-BN` 20k s14): `c0214df5f810b063c3acc2c8d7eb0e73ca2a05f6d94c18a553fa1e4d86a6f7c2`
- `E02/seed15/best.pt` (`Cloud Dual-BN` 20k s15): `1ca84f33f9532534623bf9c7d50e348a25939d84db107749d09cc3bd329b4450`
- 同时记录找到的所有其他 `*.pt` / `*.pth` / `*.ckpt`（如 `E03/E04/E07/E08/E09`、`20k` 的 `A/DualSup/CAC*`、`G13–15`、`E05/epoch_1..4.pt`、`E01/last.pt` 等）。

## 4. 执行步骤
AWS CLI 路径：`C:\Users\lenovo\AppData\Local\Programs\Amazon\AWSCLIV2\aws.exe`
SSH 私钥：`C:\Users\lenovo\.ssh\forest-key.pem`（用户 `ubuntu`）
本地落盘目录：`D:\zzzzz\Chong\第二周\项目工作区\p1_v17_revision\experiments\phase5_recovered_weights\`

对两台目标实例（可并行或逐台执行）：
1. **核实状态与原机型**：确认处于 `stopped`，记录原 `InstanceType`（`g5.xlarge` / `g6.xlarge`）。
2. **改 CPU 机型并启动**：
   - `aws ec2 modify-instance-attribute --region us-east-1 --instance-id <ID> --instance-type "{\"Value\":\"t3.medium\"}"`（若 `t3.medium` 不兼容则改用 `m5.large` 或 `c5.large`）。
   - `aws ec2 start-instances --region us-east-1 --instance-ids <ID>`，等待 `running` 并获取 `PublicIpAddress` 及 SSH 就绪。
3. **只读全盘扫描权重与实验目录**：
   - 在 `/home/ubuntu`、`/data`、`/mnt`、`/opt`、`/var` 等挂载盘下 `find` 全部 `*.pt`、`*.pth`、`*.ckpt`（忽略系统 conda/site-packages/cache 目录），统计大小并计算 `sha256sum`。
   - 查看 `/home/ubuntu` 顶层目录、`df -h`、以及是否存在 `ext_v31_all`、`paper1-v72`、训练脚本或 `tar_npz` 160K 数据（只记录路径与容量，不下载大数据集）。
4. **拉回缺失权重并校验**：
   - 将命中的缺失权重（尤其是 `E05`、`E01`、`E02–E09`、`20k A/DualSup` 等；与本地 `experiments\p012_pilot_00109\weights` 9 枚核心权重重复的可跳过）通过 `scp` 拉回 `D:\zzzzz\Chong\第二周\项目工作区\p1_v17_revision\experiments\phase5_recovered_weights\<instance_id>\`（保留相对目录结构）。
   - 本地重算 `SHA-256` 并与远端及目标清单逐一比对。
5. **立即关机并恢复原机型（强制）**：
   - `aws ec2 stop-instances --region us-east-1 --instance-ids <ID>`，等待进入 `stopped` 状态；
   - `aws ec2 modify-instance-attribute --region us-east-1 --instance-id <ID> --instance-type "{\"Value\":\"<原机型>\"}"`；
   - `describe-instances` 最终确认两台实例均已 `stopped` 且 `InstanceType` 已恢复为 `g5.xlarge` / `g6.xlarge`。
6. **写出回执并回报 `w3:p1`**：
   - 写 `D:\zzzzz\Chong\第二周\项目工作区\p1_v17_revision\experiments\phase5_recovered_weights\RESCUE_RECEIPT.md`（含两台机器的磁盘目录摘要、所有发现的 `.pt` 清单与 SHA-256 命中情况、已拉回本地的权重及本地校验、两台实例恢复停止状态确认）。
   - 完成后直接用 `herdr agent prompt w3:p1 "<简明摘要与回执路径>"` 通知我。
