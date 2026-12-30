# Stage 0 弗吉尼亚机器探针 + 剩余冻结权重 S3/本地清点（给 Claude）

在 GPT 审核 Stage A-1.5 期间，请你并行完成两项**纯只读、零重训**的前置准备任务，将结果写入同一份报告：

`D:\zzzzz\Chong\第二周\docs\final\phase3_va_probe_and_weights_inventory.md`

> **安全红线**：严禁在报告、日志或终端回显任何 SSH 私钥内容或 AWS Secret Access Key / Session Token。不要修改或终止首尔 Spot 实例，也不要改动旧 A-1 / A-1.5 产物目录。

## 任务一：弗吉尼亚 `g6.xlarge` 只读探针

- 连接方式：`ssh -i C:\Users\lenovo\.ssh\forest-key.pem ubuntu@54.236.11.198`（合理设置 `ConnectTimeout=15`、`BatchMode=yes`）。
- 采集以下信息：
  1. 硬件与系统：`hostname`、`uname -a`、`nvidia-smi`（GPU 型号/显存/CUDA 版本）、`nproc`、`free -h`、实例元数据（如 IMDSv2 实例类型、AZ、计费方式是否 Spot 还是 On-Demand：`instance-life-cycle`）。
  2. 存储空间：`df -h`、`lsblk`，重点确认 NVMe / 大容量数据盘是否已挂载、剩余空间多少。
  3. 已有环境与文件：检查 `~`、`/opt/dlami/nvme`、`/data`（如有）是否存在已有代码、Python/conda/venv 环境（检查 `torch`/`rasterio`/`pyproj`/`omnicloudmask`）、或者**已有的 ForTy 数据 / 160K 权重 `.pt` 文件**。
  4. AWS 凭证/权限：检查 `aws sts get-caller-identity`、IMDSv2 是否有 IAM Role（只查 role 名称，不打印凭证）、以及是否能 `aws s3 ls s3://paper1-forty-20261125-7a4c/`。
  5. 外网可达性与延迟（3 次以内轻量 HEAD/GET）：
     - Earth Search STAC (`https://earth-search.aws.element84.com/v1`)
     - GCS ForTy (`https://storage.googleapis.com/forest_typology/forty_v1/1.0.0/dataset_info.json`)
     - Sentinel-2 COG（用 A-1.5 中任一 `sentinel-cogs.s3.us-west-2.amazonaws.com` URL 做 1 次 `HEAD` 测延迟，确认跨区到 us-east-1 延迟）。

## 任务二：定位全部所需 160K 冻结权重（S3 + 本地日志核对）

我们 Stage A-2 / Stage B 必需的 9 个核心权重（及可选的 3 个 `E05 DualSup-Matched`）：
- `Clear-Only`：`A13`, `A14`, `A15`（此前已在 `s3://paper1-forty-20261125-7a4c/forty_v1/checkpoints/ruan-v54-oregon/plain-A-val19661/` 看到）
- `DualSup`：`DualSup13`, `DualSup14`, `DualSup15`（此前已在 `s3://paper1-forty-20261125-7a4c/forty_v1/checkpoints/ruan-v54-oregon/` 看到）
- `CAC`：**`CACstar13`, `CACstar14`, `CACstar15`**（**待定位！**）
- 可选 `DualSup-Matched`：**`E05` 3 seeds**（**待定位！**）

请执行以下只读排查（使用本地 AWS CLI `C:\Users\lenovo\AppData\Local\Programs\Amazon\AWSCLIV2\aws.exe`）：
1. 读取 `D:\zzzzz\Chong\第二周\docs\final\p012_pilot_00109\inputs\expected_weights.csv`（或 `ForTy---TSViT-` 中的 `checkpoint_manifest` / `handoff` 文件），确认所有 9+3 个权重预期的文件名、原路径线索与完整 SHA-256。
2. 对 `s3://paper1-forty-20261125-7a4c/` 做**分层定向列举**（先列根前缀、再列 `forty_v1/`、`forty_v1/checkpoints/` 及每个子目录、再列 `external-forest/` 及 `external-forest/ruan-p1-1229/v3/`；**禁止对全桶无过滤 `--recursive`** 防止卡死），精确找出 `CACstar13–15`、`E05` 是否存在于桶内其他前缀下，并记录所有已找到 `.pt` 的完整 S3 URI、文件大小与 LastModified。
3. 同时顺带列出 `s3://paper1-forty-20261125-7a4c/external-forest/ruan-p1-1229/v3/` 中的文件清单与大小（只列清单，不下载），方便后续对接阮的 P0-7 / P0-9 US CI 产物。
4. 如果弗吉尼亚机器上已有某些权重，也一并记录路径与大小（不要在此阶段大流量跨区下载）。

## 报告要求与完成回调

将两项任务的清晰表格与明确缺口清单写入：
`D:\zzzzz\Chong\第二周\docs\final\phase3_va_probe_and_weights_inventory.md`

完成后直接通知主控：
`herdr agent prompt w3:p1 "弗吉尼亚探针与权重S3清点完成。报告 D:\zzzzz\Chong\第二周\docs\final\phase3_va_probe_and_weights_inventory.md。摘要：..."`
