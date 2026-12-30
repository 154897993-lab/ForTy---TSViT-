# Phase 3 (P0-12) Stage 0 云端只读探针与资产盘点报告

- 执行时间：2026-12-29 11:16–11:21 UTC（首尔 AWS Spot 实例时钟）
- 目标服务器：`ubuntu@3.35.135.220`（g5.xlarge，IP `3.35.135.220`）
- 本地 SSH 密钥：`C:\Users\lenovo\.ssh\ken-spot-key.pem`（仅在本地 SSH 命令中引用，未写入或输出私钥内容）
- 操作性质：**只读探针**；未安装大包、未修改远端文件、未下载大文件、未运行训练或推理

---

## 0. 总体结论（Readiness Summary）

| 项目 | 结果 | 备注 |
|---|---|---|
| SSH 连通性 | **通过** | `ubuntu` 登录成功；`ec2-user` 登录失败（Permission denied publickey） |
| GPU / 驱动 | **可用** | NVIDIA A10G 23,028 MiB，驱动 595.91.07，CUDA 13.2；无运行中 GPU 进程 |
| CPU / 内存 | 4 vCPU AMD EPYC 7R32 / 15 GiB | 空闲 |
| 磁盘 | **有充足高速盘** | `/` 72G（23G 可用）；`/opt/dlami/nvme` 229G（217G 可用，已挂载） |
| Python / conda | 仅系统 Python 3.12.3 | **无 conda/mamba/venv**；无 torch、rasterio、pyproj、shapely、pystac、omnicloudmask 等 |
| 已有数据/工作区 | **无** | `/home/ubuntu`、`/opt/dlami/nvme`、`/mnt` 等均无项目数据或代码 |
| AWS 凭证与 S3 | **阻断（NoCredentials）** | 未配置凭证、无环境变量、无 IAM role、无 `~/.aws/config`/`credentials`；S3 私有桶无法列举 |
| Earth Search STAC | **连通（HTTP 200）** | 3 次请求总耗时 0.18–0.43 s |
| GCS ForTy | 桶可达，**指定目录 URL 返回 404** | bucket root 与前缀列举 200；实际对象 `forty_v1/1.0.0/dataset_info.json`、`features.json`、`forty_v1-test.tfrecord-*` 存在且可读 |

**Stage 0 判断**：GPU 与高速本地盘就绪，SSH 与外部 STAC/GCS 网络可用；但 **AWS S3 访问凭证缺失**是当前唯一硬阻断，导致 P0-12 所需的原始分片、冻结权重、stats/缓存/元数据均无法在云端盘点或校验。需要先给实例附加有 S3 只读权限的 IAM Role，或在云端放置最小权限 AWS 凭证（不要把密钥写入本报告）。

---

## 1. SSH 连通性与登录用户

执行的连接方式：

```text
ssh -i C:\Users\lenovo\.ssh\ken-spot-key.pem -o StrictHostKeyChecking=accept-new -o ConnectTimeout=15 -o BatchMode=yes ubuntu@3.35.135.220
```

结果：

- `ubuntu@3.35.135.220`：**成功**，`whoami=ubuntu`，hostname `ip-172-31-0-63`（私网 IP 172.31.0.63）。
- `ec2-user@3.35.135.220`：**失败**，`Permission denied (publickey)`（该实例默认用户为 ubuntu）。
- 首次连接已接受 ED25519 主机密钥并记录在本地 known_hosts。

---

## 2. 主机、GPU、CPU、内存与磁盘盘点

### 2.1 OS 与内核

- Ubuntu **24.04.4 LTS (Noble Numbat)**
- Kernel：`Linux ip-172-31-0-63 6.17.0-1020-aws #20~24.04.1-Ubuntu SMP Mon Jul 13 20:40:21 UTC 2026 x86_64`
- 运行时长：约 18 分钟（本次探针时刚启动）；负载很低（load average 0.13/0.05/0.05）

### 2.2 GPU 与 CUDA

- `nvidia-smi`：**NVIDIA A10G**，显存 **23,028 MiB**，Persistence-M On，当前显存 0 MiB、GPU-Util 0%、无运行进程。
- Driver Version：**595.91.07**；Driver 报告 CUDA Version：**13.2**。
- `lspci`：NVIDIA GA102GL [A10G]（Bus 00:1e.0）。
- CUDA Toolkit：`/usr/local/cuda-13.2/bin/nvcc`，**Cuda compilation tools release 13.2, V13.2.51**。
- `GPU UUID`：`GPU-4fa32cf4-b45f-7cdd-db06-dfc72760514c`（仅硬件标识，不含密钥）。

### 2.3 CPU 与内存

- CPU：4 个逻辑核（AMD EPYC 7R32，2 socket? 实际 1 socket × 2 core × 2 thread，x86_64）。
- 内存：总计 **15 GiB**，已用 743 MiB，可用 14 GiB；Swap 0 B。
- GPU 机器 g5.xlarge 的形态与 `nvidia-smi` 一致。

### 2.4 磁盘与挂载（含 NVMe 检查）

`df -hT` 摘要：

| 文件系统 | 类型 | 容量 | 已用 | 可用 | 挂载点 |
|---|---|---:|---:|---:|---|
| `/dev/root` | ext4 | 72G | 49G | **23G** | `/` |
| `/dev/mapper/vg.01-lv_ephemeral` | ext4 | 229G | 28K | **217G** | `/opt/dlami/nvme` |
| `/dev/nvme0n1p16` | ext4 | 881M | 198M | 622M | `/boot` |
| `/dev/nvme0n1p15` | vfat | 105M | 6.2M | 99M | `/boot/efi` |
| tmpfs | tmpfs | 7.8G | 0 | 7.8G | `/dev/shm` |

`lsblk` 与 `blkid` 关键结果：

- `nvme1n1`：**232.8G disk，LVM2_member，Amazon EC2 NVMe Instance Storage**（序列号 `AWS3DE2556C44AECBF2B`）；已组成 LVM 逻辑卷 `vg.01-lv_ephemeral`（ext4，UUID `9d9a0d67-d776-4095-a000-6f2b253195f2`），并**已经挂载在 `/opt/dlami/nvme`**。
- `nvme0n1`：75G EBS 根卷（`Amazon Elastic Block Store`, `vol09caf2e2a0a8da411`），分区 `nvme0n1p1` 挂载 `/`，`p15/p16` 挂载 `/boot/efi`、`/boot`。
- **没有发现未挂载的 NVMe 本地盘**；整块 232.8G 本地 NVMe 已通过 LVM 挂到 `/opt/dlami/nvme`，当前仅含 `lost+found`，可用 217G。
- `nvme` 命令未安装（`nvme: command not found`），但 `lsblk/blkid` 已确认盘状态。

---

## 3. 云端软件环境、已有目录与工作区

### 3.1 Python / conda / 工具

- 系统 Python：`/usr/bin/python3`，**Python 3.12.3**；`pip` / `pip3` 为 `/usr/local/bin/pip`（pip 26.2.1，指向系统 Python 3.12）。
- **无 conda / mamba / micromamba**（`command -v` 均 NOT_FOUND；`find / -maxdepth 4` 未发现 conda 或 `pyvenv.cfg`）。
- 无 `/opt/conda`、无用户虚拟环境。
- CLI 工具：
  - `aws`：`/usr/local/bin/aws`，**aws-cli/2.36.33**（自带 Python 3.14.6）；
  - `curl`、`wget`、`git`、`rsync`、`tmux`、`screen` 已安装；
  - `gsutil`、`gcloud` **未安装**。

### 3.2 Python 包盘点（`/usr/bin/python3`）

已安装（OK）：

| 包 | 版本 |
|---|---|
| numpy | 2.5.2 |
| boto3 / botocore | 1.43.82 / 1.43.82 |
| fsspec | 2026.7.0 |
| tifffile | 2026.8.23 |
| pillow (PIL) | 12.3.0 |
| opencv-python (`cv2`) | 5.0.0.93 |
| scikit-learn | 1.9.0 |
| scikit-image | 0.26.0 |
| scipy | 1.18.1 |
| pandas | 3.0.5 |
| matplotlib | 3.11.1 |
| dask | 2026.8.0 |
| tqdm | 4.70.0 |
| pyyaml | 6.0.3 |
| requests | 2.34.2 |
| httpx | 0.28.1 |
| aiohttp | 3.14.3 |
| boto | 2.49.0 |

**缺失 / 无法 import（关键）**：

- **torch: MISSING**；torchvision: MISSING
- **rasterio: MISSING**；**pyproj: MISSING**；**shapely: MISSING**
- **pystac / pystac_client: MISSING**
- **omnicloudmask: MISSING**
- s3fs: MISSING；gcsfs: MISSING
- geopandas、rasterstats、planetary_computer、stackstac、odc、rioxarray、xarray、zarr: MISSING

因此当前无法在云端直接执行 torch 推理/GPU 训练，也无法运行依赖 rasterio/pyproj/shapely/pystac/omnicloudmask 的 P0-12 数据管线；需要后续 Stage 1 安装依赖（本轮未安装）。

### 3.3 已有目录 / 工作区 / 数据

- `/home/ubuntu`：仅系统默认文件、许可证文件、`nvidia-acknowledgements`、`.aws`、`.ssh` 等；**无项目代码、无数据目录、无工作区**。
- `/opt/dlami/nvme`：仅 `lost+found`，**空**（217G 可用）。
- `/mnt`、`/srv`、`/data`、`/workspace`：空或不存在。
- `/opt` 下为系统组件（amazon、aws、cni、containerd、dlami、nvidia），无项目环境。
- `find /home /opt /mnt /srv /tmp /var/tmp` 搜索 forty/paper1/sentinel/pastis/flair/cloud/shard/data/model/weight/checkpoint 等关键词，未发现项目数据或模型目录。
- `tmux` 无运行会话。
- 结论：**这是一个干净的 GPU 实例，尚未预置任何 P0-12 数据、模型权重、缓存或代码工作区。**

---

## 4. AWS 凭证与 S3 桶权限核查

### 4.1 客户端与凭证状态

执行 `aws sts get-caller-identity` 结果：

```text
An error occurred (NoCredentials): Unable to locate credentials. You can configure credentials by running "aws login".
```

`aws configure list`（无密钥值输出）：

```text
profile    : <not set>   : None : None
access_key : <not set>   : None : None
secret_key : <not set>   : None : None
region     : ap-northeast-2 : imds : 
```

其他只读诊断：

- 环境变量名称检查：无 `AWS*`、`S3*`、`GOOGLE*`、`GCS*` 相关变量（仅检查变量名，未读取任何值）。
- `/home/ubuntu/.aws` 目录下仅有 `cli/cache/session.db`（CLI 缓存）；**没有 `config`，没有 `credentials`**。
- EC2 IMDSv2 token 可取得（token_len=56），但 `iam/security-credentials/` 返回 **404**（该实例**未附加 IAM Role / Instance Profile**）。
- 匿名访问测试：
  - `aws s3 ls s3://paper1-forty-20261125-7a4c/ --no-sign-request` → **AccessDenied**（exit 254）；
  - `aws s3api head-bucket --bucket paper1-forty-20261125-7a4c --no-sign-request` → **403 Forbidden**（exit 254）。
- 结论：**当前无法执行任何 S3 列举、读取、HEAD 或 SHA256 校验**。未在报告中写入任何密钥/凭证内容（实际也不存在任何可用 AWS Secret Key）。

### 4.2 任务要求的 S3 资产盘点状态

以下均为 **BLOCKED / NOT VERIFIED（因 NoCredentials/AccessDenied）**，不能在报告中臆测为存在或不存在：

| 目标资产 | 期望核查内容 | 云端结果 |
|---|---|---|
| `shards/00109.tar` 或 TFRecord 原始分片 | 是否存在、大小、与本地对应关系 | **无法列举/校验**（S3 无凭证） |
| A13-15 冻结权重 | 路径、文件大小、SHA256 与本地对应线索 | **无法列举/校验** |
| DualSup13-15 冻结权重 | 同上 | **无法列举/校验** |
| CACstar13-15 冻结权重 | 同上 | **无法列举/校验** |
| E05 DualSup+FT 三枚权重 | 同上 | **无法列举/校验** |
| `norm_stats.json` | 路径/可用性 | **无法列举/校验** |
| OmniCloudMask 缓存 | 路径/大小/完整性 | **无法列举/校验** |
| ForTy 官方 100 km 分块元数据 | 版本/路径/是否含 block_id | **无法列举/校验** |
| 美国 1° 块联合计数表 | 是否存在及路径 | **无法列举/校验** |

同时服务器本地没有任何已下载的权重、分片或 SHA256 清单可供对照；本轮也没有从本地向服务器上传任何文件。

**解除阻断所需动作（留待用户/后续 Stage 1）**：
1. 为该 EC2 实例附加具备 `s3:ListBucket`、`s3:GetObject`（至少围绕 `paper1-forty-20261125-7a4c` 前缀的只读权限）的 IAM Role；或
2. 在云端配置最小权限的临时 AWS 凭证（如通过安全的 `aws configure` 或环境变量注入；**不要把 Secret Key 写入报告或提交到仓库**）；或
3. 若 bucket 属其他账号，提供允许该实例角色访问的 bucket policy / 跨账号角色。

---

## 5. 外部 HTTP 连通性与延迟（云端实测）

### 5.1 Earth Search v1 STAC

URL：`https://earth-search.aws.element84.com/v1/collections/sentinel-2-c1-l2a`

| 请求 | HTTP | DNS (s) | Connect (s) | TLS (s) | TTFB (s) | Total (s) | 响应大小 (bytes) |
|---|---:|---:|---:|---:|---:|---:|---:|
| try 1 | **200** | 0.000955 | 0.001897 | 0.027060 | 0.430455 | **0.430510** | 12,048 |
| try 2 | **200** | 0.001001 | 0.002057 | 0.026726 | 0.214884 | **0.214917** | 12,048 |
| try 3 | **200** | 0.001131 | 0.002016 | 0.027050 | 0.178148 | **0.178176** | 12,048 |

- 响应头 `content-type: application/json; charset=utf-8`、`content-length: 12048`；CloudFront 节点 `ICN57-P6`（首尔/仁川边缘）。
- 结论：**STAC API 连通性良好**；连接/TLS 约 2–27 ms，总延迟约 0.18–0.43 s（首包缓存未命中稍慢，后两次稳定在约 0.18–0.21 s）。

### 5.2 GCS ForTy

任务指定 URL：`https://storage.googleapis.com/forest_typology/forty_v1/1.0.0/`

| 请求 | HTTP | Connect (s) | TLS (s) | Total (s) | 大小 (bytes) | 说明 |
|---|---:|---:|---:|---:|---:|---|
| 指定目录 URL try 1 | **404** | 0.003458 | 0.039994 | **0.207310** | 195 | `NoSuchKey`：`No such object: forest_typology/forty_v1/1.0.0/` |
| 指定目录 URL try 2 | **404** | 0.002125 | 0.038417 | **0.189467** | 195 | 同上 |
| 指定目录 URL try 3 | **404** | 0.002072 | 0.038424 | **0.188618** | 195 | 同上 |
| Bucket 根路径 | **200** | 0.002015 | 0.038479 | 0.859470 | 280,778 | XML 对象列表 |
| 前缀列表 `?prefix=forty_v1/1.0.0/&max-keys=20` | **200** | — | — | — | — | 返回该前缀下对象列表 |
| `forty_v1/1.0.0/dataset_info.json` | **200** | — | — | 0.0435–0.0455 | 44,866 | `content-length: 44866`，可读 |
| `forty_v1/1.0.0/features.json` | **200** | — | — | 0.0416–0.2705 | 5,521 | 可读 |

关键观察：

- GCS 网络本身连通良好（connect ~2 ms, TLS ~38–40 ms；对象请求约 40–45 ms）。
- **目录 URL 末尾加 `/` 的“目录列举”返回 404**（GCS 没有该目录对象），但 bucket 根与前缀 XML 列表可访问；实际公开对象存在，例如：
  - `forty_v1/1.0.0/dataset_info.json`
  - `forty_v1/1.0.0/features.json`
  - `forty_v1/1.0.0/forty_v1-test.tfrecord-00000-of-01024` 起的一系列 TFRecord 分片（前缀列举可见，最大列出 20 条；bucket 中该前缀下对象可正常访问）。
- 建议后续 P0-12 数据链接时不要依赖目录 URL 的 200 状态，而应基于 `dataset_info.json` / 实际对象键访问；GCS 的 TFRecord 命名与 AWS S3 计划中的 `shards/00109.tar` 可能是不同套打包格式，需在 S3 恢复可读后核对。

---

## 6. 对 Stage 1 的只读建议（本轮未执行）

1. **先解决 AWS 权限**：给实例附加只读 S3 Role 或临时凭证，然后重跑第 4 节清单，优先确认 `shards/00109.tar`、三组冻结权重（A13-15 / DualSup13-15 / CACstar13-15 / E05 DualSup+FT）、`norm_stats.json`、OmniCloudMask 缓存、ForTy 官方 100 km 元数据及美国 1° 块联合计数表。
2. **数据盘规划**：`/opt/dlami/nvme` 已挂载 217G 可用；`/` 仅 23G 可用（系统与 pip 包会消耗根盘，建议大数据/缓存/权重优先放 `nvme` 并在必要时创建软链或环境变量指向）。
3. **Python 环境**：需新装 PyTorch（适配 CUDA 13.2 驱动，或选择可用轮子）、rasterio、pyproj、shapely、pystac/pystac-client、omnicloudmask、s3fs 等；本轮未安装任何包，且无 conda，建议确认是否用 venv 或系统 pip 安装及网络/编译依赖。
4. **GCS/STAC 使用**：Earth Search STAC 已可用；GCS 建议直接使用对象 URL（先读 `dataset_info.json`）或安装 `gcsfs`/`gsutil` 后用前缀列举，避免请求目录路径导致 404。
5. **注意**：本轮没有下载大文件、没有改动云端环境、没有运行 P0-12 训练/推理；所有结论仅来自只读命令与 HTTP HEAD/GET 探测。

---

## 7. 安全与隐私说明

- 报告未包含本地 SSH 私钥内容，也没有输出任何 AWS Access Key / Secret Key / Session Token（实际云端无可用凭证）。
- 仅记录了实例 ID/主机名/硬件 UUID、系统目录、包版本和权限状态等基础设施信息。
- `/home/ubuntu/.aws` 仅检查了文件名与密钥字段是否设置，未读取/转储 `session.db` 内容；`aws configure list` 只显示 `<not set>` 状态。
