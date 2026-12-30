# Stage 0 弗吉尼亚 g6.xlarge 只读探针 + 160K 冻结权重 S3/本地清点报告

- 执行时间（UTC）：`2026-12-29T15:25:32Z`（S3 清单为该时刻快照）
- 执行方式：纯只读探针；未安装/修改弗吉尼亚环境；未重启/终止首尔 Spot；未改动旧 A-1 / A-1.5 产物目录；未下载任何权重或 v3 数据对象。
- 安全声明：本报告不含任何 SSH 私钥内容、AWS Secret Access Key、Session Token 或凭证文件内容。
- 配套明细：v3 前缀 1559 个对象的完整清单（key,size,last_modified_utc）见 `docs/final/phase3_va_s3_v3_listing.csv`。

## 0. 结论摘要

1. **弗吉尼亚实例可用且基本为空**：`54.236.11.198`（`ip-172-31-36-118`）是 `g6.xlarge` Spot 实例，位于 `us-east-1b`，1× NVIDIA L4 24 GB（23,034 MiB），4 vCPU，15 GiB 内存；系统盘可用 53 GB，NVMe 数据盘 229 GB 已挂载 `/opt/dlami/nvme`、可用 217 GB。系统为干净的 Ubuntu 24.04.5 DLAMI 基底，仅有系统 Python 3.12.3（含 numpy 2.5.5），**没有 torch / rasterio / pyproj / omnicloudmask / shapely，没有 conda/venv，没有已有代码、ForTy 数据或任何 `.pt` 权重**。
2. **弗吉尼亚本机没有 AWS 凭证，也没有 IMDS IAM Role**：`aws sts get-caller-identity` 返回 `NoCredentials`，`aws s3 ls s3://paper1-forty-20261125-7a4c/` 失败，IMDS `iam/info` 与 `iam/security-credentials/` 均 404。后续要从 S3 拉权重必须另行提供凭证/实例角色或预签名 URL。
3. **网络连通性正常**：Earth Search STAC GET 200（0.132 s），GCS ForTy `dataset_info.json` GET 200（0.203 s），真实 `sentinel-cogs` B04.tif HEAD 200（0.250 s）；跨区到 `us-west-2` 的 A-1.5 实际资产主机 HEAD 200（0.220 s）。延迟水平约 0.13–0.25 s。
4. **9 枚核心 160K 权重在 S3 中全部可定位**：
   - 6 枚在既有规范前缀：`forty_v1/checkpoints/ruan-v54-oregon/` 下的 `plain-A-val19661/A13|A14|A15/best.pt` 与 `DualSup13|14|15/best.pt`；
   - 3 枚 `CACstar13|14|15` 位于同一 bucket 的 **`forty_v1/checkpoints/ruan-v54-oregon/scan-v2-source/CACstar13|14|15/best.pt`**（此前未被索引 csv 的 `s3_best_pt` 列出，但对象确实存在，字节数与 CACstar13/14 handoff 的 `bytes=23,734,675` 一致）；
   - 另有 `external-forest/ruan-p1-1229/v3/relay_oregon_v1/` 下 **9 个 `A13.pt … DualSup15.pt`**，字节数与上述 9 枚逐一相同，并带 `frozen.json`（1,431 B）；该前缀为 2026-12-29T13:11Z 新写入的 relay 包，是 9 枚核心权重的单一来源候选。
   - **关键限制**：本阶段仅做对象清单，未下载任何 `.pt`，因此**上述对象均尚未回读重算 SHA-256**；A-2 必须在下载后逐个完整 SHA-256 比对后才能加载/使用。
5. **E05（DualSup-Matched 3 seeds）在 S3 与本地均未找到权重文件**：
   - 本地 `ext_v31_all/E05/seed13–15` 只有 `eval_summary.json`、`ft_summary.json`、日志和 `SHA256SUMS_e05_seed*.txt`，`.pt` 数量为 **0**；
   - 对 bucket 全部顶/次级前缀做定向扫描（未做全桶无过滤 recursive）后，文件名含 `E05` / `epoch_5.pt` / `dualsup_matched` / `matched_160k` 的对象数为 **0**；`relay_oregon_v1` 也只含 9 枚核心权重，不含 E05。
   - 因此 E05 3 枚为当前唯一权重缺口；缺该组时，可选 FT 组不能进入主比较（不得用 DualSup 或 CACstar stage1 代填）。
6. **`external-forest/ruan-p1-1229/v3/` 是阮的 P0-7/P0-9 US CI 等产物大目录，且探针时仍在活动写入**：快照共 1559 个对象、42,779,104,226 B（约 42.78 GB / 39.84 GiB），最新 LastModified 为 `2026-12-29T15:24:08Z`（仅比快照早约 1 分钟），其中 relay 的 `v*.zst` 最新到 `15:01:52Z`。消费前应确认上传已封口。

---

## 1. 任务一：弗吉尼亚 `g6.xlarge` 只读探针

连接方式：`ssh -i C:\Users\lenovo\.ssh\forest-key.pem -o ConnectTimeout=15 -o BatchMode=yes ubuntu@54.236.11.198`；只读脚本经 stdin 执行，未在远端落盘。

### 1.1 硬件与系统

| 项目 | 实测值 |
|---|---|
| hostname | `ip-172-31-36-118` |
| 公网 / 内网 IP | `54.236.11.198` / `172.31.36.118` |
| uname | `Linux ip-172-31-36-118 7.0.0-1021-aws #22~24.04.1-Ubuntu SMP PREEMPT Wed Dec 2 14:32:18 UTC 2026 x86_64` |
| OS | Ubuntu 24.04.5 LTS |
| nproc | 4 |
| 内存（free -h） | total 15 GiB；used 749 MiB；available 14 GiB；swap 0 |
| GPU | NVIDIA L4，1 卡，显存 23,034 MiB（约 24 GB 标称） |
| GPU 状态 | 驱动 620.70.10；CUDA UMD 13.5；显存占用 0 MiB；GPU-Util 0%；27 W / 72 W（空闲） |
| nvidia-smi 可见进程 | 无 |

### 1.2 IMDSv2 实例元数据

| 元数据项 | 值 |
|---|---|
| instance-type | `g6.xlarge` |
| placement/availability-zone | `us-east-1b` |
| instance-life-cycle | `spot`（Spot，不是 On-Demand） |
| instance-id | `i-0ad275353414100d2` |
| local-ipv4 | `172.31.36.118` |
| public-ipv4 | `54.236.11.198` |
| iam/info | HTTP 404（无 IAM Role） |
| iam/security-credentials/ | HTTP 404（无实例角色） |

### 1.3 存储空间

| 挂载点 / 设备 | 容量 | 已用 | 可用 | 使用率 | 说明 |
|---|---:|---:|---:|---:|---|
| `/`（`/dev/root` / `nvme0n1p1`） | 77 GB | 24 GB | 53 GB | 31% | 系统盘，`nvme0n1` 为 80 GB 盘 |
| `/opt/dlami/nvme`（`/dev/mapper/vg.01-lv_ephemeral`） | 229 GB | 28 KB | 217 GB | 1% | `nvme1n1` 232.8 GB 整盘 LVM；已挂载、权限 `drwxrwxrwt`，仅含 `lost+found` |
| `/boot`（`nvme0n1p16`） | 881 MB | 200 MB | 619 MB | 25% | — |
| `/boot/efi`（`nvme0n1p15`） | 105 MB | 6.2 MB | 99 MB | 6% | — |

- `/data`：**不存在**。
- 结论：NVMe 大容量数据盘已挂载且几乎全空；系统盘剩余 53 GB 足够安装 venv/依赖，数据与缓存应放 `/opt/dlami/nvme`。

### 1.4 已有环境与文件

| 检查项 | 结果 |
|---|---|
| `~` 内容 | 基础镜像文件（LICENSE、`Nvidia_Cloud_EULA.pdf`、`gds-nvidia-fs/`、`tools/GPUCloudWatchMonitor/`、`.aws/cli/` 等）；无用户代码、无项目目录 |
| `/opt/dlami/nvme` | 仅 `lost+found`，无任何环境/数据/权重 |
| `/data` | 不存在 |
| Python | `/usr/bin/python3`，Python 3.12.3；无其他 venv/conda（`conda` 不在 PATH） |
| numpy | 2.5.5（已装） |
| torch / torchvision | **未安装** |
| rasterio / pyproj / shapely | **未安装** |
| omnicloudmask | **未安装** |
| torch.cuda | 不可检查（torch 未安装）；GPU 驱动可见（L4） |
| AWS CLI | `aws-cli/2.44.0 Python/3.14.10 Linux/7.0.0-1021-aws exe/x86_64.ubuntu.24` 已装 |
| `.pt` / `.pth` / `.ckpt` 文件 | 在 `~`、`/opt/dlami/nvme`、`/data` 下按 maxdepth 6 搜索：**0 个** |
| ForTy / P0-12 / weights / checkpoint 目录 | 按 maxdepth 4 搜索：**0 个** |
| 已有代码目录线索 | 仅 `~/gds-nvidia-fs/src`（NVIDIA 基础组件）与 `~/tools`（云监控），无项目代码 |

### 1.5 AWS 凭证 / 权限

| 检查 | 结果 |
|---|---|
| `aws sts get-caller-identity` | 失败：`An error occurred (NoCredentials): Unable to locate credentials` |
| `aws s3 ls s3://paper1-forty-20261125-7a4c/` | 失败：`NoCredentials` |
| 凭证/配置文件 | `~/.aws/credentials` 不存在；`~/.aws/config` 不存在；`~/.aws` 下仅有 `cli/` 目录 |
| 环境变量 | 无任何 `AWS_*` 环境变量 |
| IMDS IAM Role | 无（见 1.2） |

### 1.6 外网可达性与延迟（弗吉尼亚 → 目标）

| 目标 | 方法 | HTTP | time_total | time_connect | time_appconnect | 备注 |
|---|---|---|---:|---:|---:|---|
| Earth Search STAC `https://earth-search.aws.element84.com/v1` | GET | 200 | 0.1324 s | 0.0206 s | 0.0388 s | 下载 3,369 B |
| GCS `https://storage.googleapis.com/forest_typology/forty_v1/1.0.0/dataset_info.json` | GET | 200 | 0.2032 s | 0.0046 s | 0.0228 s | 下载 44,866 B |
| `https://sentinel-cogs.s3.us-west-2.amazonaws.com/sentinel-s2-l2a-cogs/19/G/CN/2020/12/S2B_19GCN_20201231_0_L2A/B04.tif` | HEAD | 200 | 0.2501 s | 0.0644 s | 0.1375 s | 真实 STAC `sentinel-2-l2a` 资产 URL；`size_download=0` |
| （补充对照）A-1.5 实际资产主机 `https://e84-earth-search-sentinel-data.s3.us-west-2.amazonaws.com/sentinel-2-c1-l2a/19/G/CN/2020/12/S2B_T19GCN_20201231T143655_L2A/B04.tif` | HEAD | 200 | 0.2199 s | 0.0637 s | 0.1301 s | A-1.5 使用的是 Earth Search `sentinel-2-c1-l2a` 集合的 S3 资产，不是 `sentinel-cogs` 主机 |

- 说明：最初按猜测拼接的 `sentinel-cogs` URL 返回 404（未计入结论）；上表为该集合经 STAC 返回的真实资产 URL，重新 HEAD 得 200。
- 跨区 `us-east-1 → us-west-2` 到 S3 的 TTFB 约 0.22–0.25 s，属可用范围；后续若批量读取 COG/权重，应评估是否需要在 `us-west-2` 侧执行或使用同区加速。

---

## 2. 任务二：160K 冻结权重定位（S3 + 本地日志核对）

### 2.1 预期清单与本地双源核对

读取 `docs/final/p012_pilot_00109/inputs/expected_weights.csv`（12 行：9 主必需 + 3 可选 FT），并与以下本地归档源交叉核对：

- 9 枚主权重：`ForTy---TSViT-/paper1_experiments_archive/07_ruan_merged/07_ruan_transfer/data/weight_sha256.csv` → **9/9 SHA-256 一致**；
- 3 枚 E05：`项目工作区/step3_160k_gaohui/ext_v31_all/E05/seed13|14|15/ft_summary.json` 的 `epoch_5_sha256` 与各自 `eval/eval_summary.json` 的 `checkpoint_sha256` → **3/3 两处均一致**；
- CACstar13/14/15 的 `handoff/CACstar*_handoff.json` 中 `checkpoint_sha256` 与预期一致；CACstar13/14 handoff 记录 `bytes=23,734,675`。

| family | model | seed | 预期 SHA-256（完整） | 原路径线索（训练机） | 归档相对名 / 本地回执 |
|---|---|---|---|---|---|
| Clear-Only | A13 | 20261113 | `85b61bb95665ae3a33ca4a67eb93a98fffc55611cbed0e9ac8061b642a100098` | `/home/ubuntu/paper1-v72/step3_160k_gaohui/train/A13/best.pt` | `forty-zero/A13.pt`；handoff bytes 23,716,991 |
| Clear-Only | A14 | 20261114 | `ab4985d937aa743f9309ef115526c1e0c42298a60a65babbdab1c04eec7a61f2` | `/home/ubuntu/paper1-v72/step3_160k_gaohui/train/A14/best.pt` | `forty-zero14/A14.pt`；handoff bytes 23,716,991 |
| Clear-Only | A15 | 20261115 | `aa2c6d74cbfce9045035f0067aed244a20e20275c40e069dcd6654bad323c54d` | `/home/ubuntu/paper1-v72/step3_160k_gaohui/train/A15/best.pt` | `forty-zero15/A15.pt`；handoff bytes 23,716,991 |
| DualSup | DualSup13 | 20261113 | `5c8159d9254fba1bff175da18dfde6e4ff02bdb0b32724216040783e67cc50d2` | `/home/ubuntu/paper1-v72/ext_v31_all/weights/DualSup160k/DualSup13/best.pt`（E05 init_ckpt 线索） | `six/DualSup13.pt` |
| DualSup | DualSup14 | 20261114 | `5ce24cfed2bb145b41be72d58cc6c3b70cf8cb63d1046f731682f7718816d3b0` | `/home/ubuntu/paper1-v72/ext_v31_all/weights/DualSup160k/DualSup14/best.pt`（E05 init_ckpt 线索） | `six/DualSup14.pt` |
| DualSup | DualSup15 | 20261115 | `6718816da097b0ef3218b9824154cef691c078d5359e261c5151ebd9f7e5041b` | `/home/ubuntu/paper1-v72/ext_v31_all/weights/DualSup160k/DualSup15/best.pt`（E05 init_ckpt 线索） | `six/DualSup15.pt` |
| CAC | CACstar13 | 20261113 | `178b0f9de2708bd98949b9c8153018b4b2278cdcdbdb969220e4c8adeb0d2e85` | `/home/ubuntu/paper1-v72/step3_160k_gaohui/train/CACstar13_ft/epoch_5.pt` | `forty-zero/CACstar13.pt`；handoff bytes 23,734,675 |
| CAC | CACstar14 | 20261114 | `a9d51b2538601b5b73b4153eebf1d9a39ec491d5f783d1dab3d7e5db4fda4678` | `/home/ubuntu/paper1-v72/step3_160k_gaohui/train/CACstar14_ft/epoch_5.pt` | `forty-zero14/CACstar14.pt`；handoff bytes 23,734,675 |
| CAC | CACstar15 | 20261115 | `cfd4e280d9a08eb750480785df4c4463b6419f1d7b9c2598aa3dc22d9bf360e7` | `/home/ubuntu/paper1-v72/step3_160k_gaohui/train/CACstar15_v53_ft/epoch_5.pt` | `forty-zero15/CACstar15.pt` |
| DualSup-Matched (E05) | E05_seed13 | 20261113 | `5b46a54c3cd78308936bef3dc3b63c9949e195f69c5405c1efe3c349a06be098` | `/home/ubuntu/paper1-v72/ext_v31_all/E05/seed13/epoch_5.pt` | `E05/seed13/ft_summary.json` + `eval/eval_summary.json` |
| DualSup-Matched (E05) | E05_seed14 | 20261114 | `b33a7894c61dec81a3e5ceed2f6d398c868260579c657d181aae9843f57466f5` | `/opt/dlami/nvme/ext_v31_all/E05/seed14/epoch_5.pt` | `E05/seed14/ft_summary.json` + `eval/eval_summary.json` |
| DualSup-Matched (E05) | E05_seed15 | 20261115 | `0aa48f40d9f469a51bb4d30e6afda870db4aa28bdb67b7d4936f4fbee05250c6` | `/opt/dlami/nvme/ext_v31_all/E05/seed15/epoch_5.pt` | `E05/seed15/ft_summary.json` + `eval/eval_summary.json` |

### 2.2 S3 定向列举结果（`s3://paper1-forty-20261125-7a4c/`）

- Bucket region：`us-west-2`（俄勒冈）。
- 根前缀：`external-forest/`、`forty_v1/`、`pastis/` 与一个 PDF；无其他顶层目录。
- 方法：先 `s3 ls` 逐层 delimiter 列举，再对每个目标子前缀做带名称过滤的列举；**未对全桶做无过滤 `--recursive`**。时间均为 UTC（`list-objects-v2` / `head-object` 的 `LastModified`）。
- `forty_v1/checkpoints/` 下仅 `ruan-v54-oregon/` 一个子前缀；该前缀递归共 1347 objects / 25,974,367,002 B（约 25.97 GB / 24.19 GiB），其中 `.pt` 共 77 个（含 resume 快照、G13/G14/G15、A 的 source 副本等），本任务目标 9 枚如下。

#### 2.2.1 9 枚核心权重：规范来源对象

| model | S3 key（相对 `s3://paper1-forty-20261125-7a4c/`） | bytes | LastModified UTC | ETag（非 SHA-256） |
|---|---|---:|---|---|
| A13 | `forty_v1/checkpoints/ruan-v54-oregon/plain-A-val19661/A13/best.pt` | 23,716,991 | 2026-12-13T16:38:55Z | `05956e35e0c059cca4596503fb399496-3` |
| A14 | `forty_v1/checkpoints/ruan-v54-oregon/plain-A-val19661/A14/best.pt` | 23,716,991 | 2026-12-13T17:15:12Z | `b48c38efd81e5d83111e614df6f9fb4b-3` |
| A15 | `forty_v1/checkpoints/ruan-v54-oregon/plain-A-val19661/A15/best.pt` | 23,716,991 | 2026-12-13T17:51:30Z | `d1ec3a996d95977077b31f6ecec7936b-3` |
| DualSup13 | `forty_v1/checkpoints/ruan-v54-oregon/DualSup13/best.pt` | 23,716,991 | 2026-12-14T03:40:26Z | `efd00ddd6f0fb5c85eaae2e57bae8a32-3` |
| DualSup14 | `forty_v1/checkpoints/ruan-v54-oregon/DualSup14/best.pt` | 23,716,991 | 2026-12-12T14:22:34Z | `1dbe1024d2d0d61f78c457c9fcb3597c-3` |
| DualSup15 | `forty_v1/checkpoints/ruan-v54-oregon/DualSup15/best.pt` | 23,716,991 | 2026-12-13T15:02:22Z | `3d6df1dce00e3d91c649714a07d831ee-3` |
| CACstar13 | `forty_v1/checkpoints/ruan-v54-oregon/scan-v2-source/CACstar13/best.pt` | 23,734,675 | 2026-12-14T03:40:42Z | `7867f41ccf76be902574239285dadda5-3` |
| CACstar14 | `forty_v1/checkpoints/ruan-v54-oregon/scan-v2-source/CACstar14/best.pt` | 23,734,675 | 2026-12-14T03:40:46Z | `caef722ed55b9dac9b6fa2d294cac09e-3` |
| CACstar15 | `forty_v1/checkpoints/ruan-v54-oregon/scan-v2-source/CACstar15/best.pt` | 23,734,995 | 2026-12-14T03:40:49Z | `f6f0c1769a10c2da57cf1c21e398ca9b-3` |

- `scan-v2-source/` 下只有上述 3 个 `CACstar*/best.pt`；命名虽为 `best.pt`（非原训练目录的 `epoch_5.pt`），字节数与 CACstar13/14 handoff 记录一致，但**必须待完整 SHA-256 回读确认后才可视为最终 epoch_5 权重**。
- `DualSup13/` 下只有 `best.pt`；`DualSup14/`、`DualSup15/` 另有 `epoch_25.pt` 与大量 `resume/*.pt`，均非目标 final 文件。
- 规范对象共 6 枚（A13–15 + DualSup13–15）位于索引 csv 已记录路径，3 枚 CACstar 位于 `scan-v2-source/`（现有 `ForTy权重与备份索引.csv` 未登记此 3 枚的 S3 路径；CACstar15 亦无本地 bytes 记录）。

#### 2.2.2 新增 relay 包：`external-forest/ruan-p1-1229/v3/relay_oregon_v1/`

该前缀下发现一组命名规整的 9 枚权重，全部 `LastModified` 为 `2026-12-29T13:11Z`，字节数与 2.2.1 的 9 枚完全一致，可作为单一来源候选；因本阶段只列清单未下载，**SHA-256 未验证**。

| S3 key（相对 `s3://paper1-forty-20261125-7a4c/`） | bytes | LastModified UTC | ETag |
|---|---:|---|---|
| `external-forest/ruan-p1-1229/v3/relay_oregon_v1/A13.pt` | 23,716,991 | 2026-12-29T13:11:43Z | `ab0b89b0b95dbb4e3d8d7a2061d66249` |
| `external-forest/ruan-p1-1229/v3/relay_oregon_v1/A14.pt` | 23,716,991 | 2026-12-29T13:11:45Z | `241beaa984016ee5dfdd3541bd294ad1` |
| `external-forest/ruan-p1-1229/v3/relay_oregon_v1/A15.pt` | 23,716,991 | 2026-12-29T13:11:46Z | `1eb20d913bb48730dbf1eacbac21a314` |
| `external-forest/ruan-p1-1229/v3/relay_oregon_v1/DualSup13.pt` | 23,716,991 | 2026-12-29T13:11:47Z | `21dc13a2c3507e5664759b2bfd684b2c` |
| `external-forest/ruan-p1-1229/v3/relay_oregon_v1/DualSup14.pt` | 23,716,991 | 2026-12-29T13:11:47Z | `51b155505d4a15247861e2a6094f8d53` |
| `external-forest/ruan-p1-1229/v3/relay_oregon_v1/DualSup15.pt` | 23,716,991 | 2026-12-29T13:11:48Z | `482eec7cd5a9de50d8e952f76a565f6a` |
| `external-forest/ruan-p1-1229/v3/relay_oregon_v1/CACstar13.pt` | 23,734,675 | 2026-12-29T13:11:49Z | `5844c46bbf1f064e1a27487ad1481f2e` |
| `external-forest/ruan-p1-1229/v3/relay_oregon_v1/CACstar14.pt` | 23,734,675 | 2026-12-29T13:11:50Z | `4e324fea09ec14cf99132d7c4c5b1899` |
| `external-forest/ruan-p1-1229/v3/relay_oregon_v1/CACstar15.pt` | 23,734,995 | 2026-12-29T13:11:51Z | `245c90e7d6ed841f5ae19a267f143e13` |
| `external-forest/ruan-p1-1229/v3/relay_oregon_v1/frozen.json` | 1,431 | 2026-12-29T13:11:52Z | `8ed5bc7c9b2e0dd5e0e09a366217cc98` |
| `external-forest/ruan-p1-1229/v3/relay_oregon_v1/b0_parity.bin` | 3,538,944 | 2026-12-29T13:11:53Z | `99daecbf75fb931a27fb072400ffa6e7` |

- 按任务书“只列清单，不下载”，**未读取 `frozen.json` 内容**；从命名推测其可能包含冻结 manifest/哈希，A-2 使用该 relay 前应先读取并核对其中 SHA-256 字段。
- 规范对象与 relay 对象的 ETag 形态不同（规范对象为 multipart `-3`，relay 为 32 位 hex），不能据此推断内容相同；只能用完整 SHA-256 判定。若两者 SHA-256 一致，可任选更靠近 `us-west-2` 的规范对象或 relay 对象下载；若不一致，以完整 SHA-256 匹配 expected_weights.csv 的对象为准并隔离另一份。

#### 2.2.3 E05 搜索与缺口

| 预期 seed | 期望 SHA-256 前缀 | 本地日志回执 | 本地 `.pt` | S3 命中 |
|---|---|---|---|---|
| E05_seed13 | `5b46a54c3cd7` | `ft_summary.json` + `eval/eval_summary.json` 一致 | 0 | 0 |
| E05_seed14 | `b33a7894c61d` | 同上 | 0 | 0 |
| E05_seed15 | `0aa48f40d9f4` | 同上 | 0 | 0 |

- 已扫描的 S3 范围：`forty_v1/` 下全部 8 个二级前缀（`pilot-20261125a/`、`spot-gaohui-20261212/`、`spot-gaohui-20261213/`、`spot-test/`、`v72-preflight-20261130/`、`v72-staging-20261130/`、`v72-step2-data-20261130/`、`checkpoints/ruan-v54-oregon/`）；`pastis/`；`external-forest/` 下全部 9 个子前缀（含 `ruan-p1-1229/v3/`）。扫描按层面分割、仅对目标前缀过滤名称，未全桶无过滤 recursive。
- 结果：`E05` / `epoch_5.pt` / `dualsup_matched` / `matched_160k` 均未命中目标文件；`ruan-v54-oregon` 的 77 个 `.pt` 中无 E05；`relay_oregon_v1` 仅 9 枚核心权重。
- 本地 `ext_v31_all/E05/seed13–15` 目录的 `SHA256SUMS_e05_seed*.txt` 只覆盖 eval 文件与 `ft_summary.json`/日志，不包含 `.pt` 权重。
- **缺口结论**：E05 3 枚权重当前不可得；需向高辉原训练机（`/home/ubuntu/paper1-v72/ext_v31_all/E05/seed13/epoch_5.pt`、`/opt/dlami/nvme/ext_v31_all/E05/seed14|15/epoch_5.pt`）追回并上传，或确认是否有其他未在桶内以 E05 命名的归档；在 3 枚完整 SHA-256 全部通过前，DualSup-Matched (E05) 组不进入主比较，也不得以普通 DualSup 或 CACstar 第一阶段代填。

### 2.3 `external-forest/ruan-p1-1229/v3/` 清单摘要（只列不下载）

- 快照：`2026-12-29T15:25:32Z`；**1559 objects / 42,779,104,226 B（约 42.78 GB / 39.84 GiB）**。
- 最新对象 LastModified：`2026-12-29T15:24:08Z`，表明快照时仍可能有新写入；下述统计为时间点快照，后续使用前应重新列举或确认已封口。
- 完整文件清单（key、bytes、LastModified UTC）见配套 CSV：`docs/final/phase3_va_s3_v3_listing.csv`。

| v3 下子目录 | 对象数 | 总字节 | 主要内容 |
|---|---:|---:|---|
| `(root)` | 103 | 5,881,111 | US/FR 对齐与覆盖 CSV、pilot npz、relay input jsonl、验证报告 MD/tex/PDF、分析脚本 |
| `external-forest/` | 1 | 735 | 单个脚本 |
| `mechanism/` | 594 | 13,817,143,542 | 机制实验 tar 分片、CSV、npz、脚本与 summary |
| `noft1/` | 30 | 385,622,294 | `alpha/`、`bands/` 各 13 个 tar 共 26 个；`code/` 4 个脚本 |
| `relay_oregon_v1/` | 831 | 28,570,456,544 | 820 个 `v*.zst` 数据分片 + 9 枚 `.pt` + `frozen.json` + `b0_parity.bin` |
| **合计** | **1559** | **42,779,104,226** | — |

#### 2.3.1 根目录关键数据/文档产物（P0-7/P0-9 US CI 对接优先关注）

| 文件（位于 `v3/` 根） | bytes | 说明 |
|---|---:|---|
| `US_rerun.csv` | 15,758 | US CI 重跑结果 |
| `us_coverage.csv` | 9,009 | US 覆盖 |
| `us_ocm.csv` | 1,100,372 | US OCM 明细 |
| `fr_coverage.csv` | 18,664 | FR 覆盖 |
| `fr_joint.csv` | 14,215 | FR 联合统计 |
| `fr_ocm.csv` | 2,052,585 | FR OCM 明细 |
| `b0_pilot480.csv` | 14,014 | B0 pilot480 结果 |
| `b0_pilot480_totals.npz` | 2,048,838 | B0 pilot480 汇总 arrays |
| `b3_classes_annual.csv` | 14,450 | B3 年度分类 |
| `b0_forest_annual.csv` | 2,807 | B0 年度森林 |
| `pilot_forest.csv` | 1,327 | pilot 森林 |
| `agreement.csv` | 726 | 一致性统计 |
| `relay_inputs_v1.jsonl` | 181,726 | relay 输入清单 |
| `H1_full_mask.pdf` | 34,159 | H1 全掩膜图 |
| `P1_H1_H2_brief.pdf` | 150,399 | H1/H2 简报图 |

- 根目录还包括验证报告 `B0_validation_CN.md` / `B0_validation_draft.tex`、`B3_validation_CN.md` / `B3_validation_draft.tex`、`H1_H2_validation_CN.md` / `H1_H2_validation_draft.tex`、`INVALID_shuffle_strata_v1.md`、`window_balance_CN.md`、`window_location_CN.md`、`gctl_CN.md` 及大量 `.py` / `.sh` 脚本；完整文件及字节见配套 CSV。
- 目录/扩展统计：根目录 43 `.py`、15 `.sh`、11 `.csv`、9 `.md`、8 `.log`、6 `.tex`、4 `.txt`、3 `.json`、2 `.pdf`、1 `.jsonl`、1 `.npz`。

#### 2.3.2 `mechanism/`（594 objects，13.82 GB）

| 子目录 | 对象数 | 字节数 |
|---|---:|---:|
| `b0/` | 41 | 3,918,848,000 |
| `b2/` | 41 | 1,982,894,080 |
| `b2zero/` | 41 | 1,742,028,800 |
| `b3/` | 41 | 1,219,092,480 |
| `b3zero/` | 41 | 912,353,280 |
| `gctl/` | 41 | 159,232,000 |
| `global/` | 41 | 785,459,200 |
| `gradient/` | 41 | 79,042,560 |
| `paired/` | 41 | 468,295,680 |
| `pairedzero/` | 41 | 453,775,360 |
| `ring/` | 41 | 280,033,280 |
| `stress/` | 41 | 1,738,649,600 |
| `summary/` | 98 | 77,274,707 |
| `protocol/` | 3 | 13,458 |
| `qc/` | 1 | 151,057 |

- 扩展统计：492 个 `.tar`（13,739,704,320 B）、72 `.csv`、21 `.npz`、4 `.py`、2 `.json`、2 `.md`、1 `.tex`。

#### 2.3.3 `noft1/`（30 objects，385.62 MB）

| 子目录 | 对象数 | 总字节 | 内容 |
|---|---:|---:|---|
| `alpha/` | 13 | 187,893,760 | `alpha_00000.tar` … `alpha_05760.tar`（步长 480） |
| `bands/` | 13 | 197,713,920 | `bands_00000.tar` … `bands_05760.tar`（步长 480） |
| `code/` | 4 | 14,614 | `alpha/frozen.py`（6,411 B）、`alpha/run.sh`（896 B）、`bands/frozen.py`（6,411 B）、`bands/run.sh`（896 B） |

#### 2.3.4 `relay_oregon_v1/`（831 objects，28.57 GB）

| 类别 | 数量 | 总字节 | 备注 |
|---|---:|---:|---|
| `v*.zst` 分片 | 820 | 28,353,409,878 | `v00000.zst` 到 `v19656.zst`；单分片 7,358,416–37,471,867 B；最新 LastModified `2026-12-29T15:01:52Z` |
| `.pt` 权重 | 9 | 213,506,291 | 见 2.2.2；A13–A15、DualSup13–15、CACstar13–15 |
| `b0_parity.bin` | 1 | 3,538,944 | parity/校验相关二进制 |
| `frozen.json` | 1 | 1,431 | 冻结清单（未下载，内容未读） |

---

## 3. 明确缺口与后续动作清单

| 优先级 | 缺口/风险 | 现状证据 | 建议动作 |
|---|---|---|---|
| P0 | **E05 3 枚权重缺失** | S3 全部前缀定向扫描 0 命中；本地 E05 目录 0 个 `.pt`；仅日志给出 SHA 前缀/全量 | 向高辉追回原机 `epoch_5.pt` 3 枚并上传/传输；A-2 按完整 SHA-256 验证；未齐前 E05 组不进入主比较，不重训、不代填 |
| P0 | **9 枚核心 S3 权重尚未校验 SHA-256** | 本阶段只做 `list/head`，未下载；`scan-v2-source` 命名与原训练名不同；relay 与规范对象仅大小一致 | A-2 下载后逐个重算完整 SHA-256 与 2.1 表比对；使用 `frozen.json`（若含哈希）做第二源核对；不一致则隔离 |
| P1 | 弗吉尼亚无 AWS 凭证/无 IAM Role | `sts`/`s3 ls` 报 `NoCredentials`；IMDS iam 404；`~/.aws` 无 credentials/config | 若在弗吉尼亚执行 A-2，需附加实例角色/临时凭证，或由具备权限的本地端生成预签名 URL；本阶段未写入任何凭证 |
| P1 | 弗吉尼亚环境为空 | 仅系统 Python 3.12.3 + numpy 2.5.5；无 torch/rasterio/pyproj/omnicloudmask/conda/venv；无 ForTy 数据/权重 | 后续按 A-2 规范创建独立 venv（建议置于 `/opt/dlami/nvme`）并安装锁定版本；首尔 Spot 已有可用 venv 可作版本参照 |
| P1 | v3 目录在探针时仍活动写入 | 快照 15:25:32Z，最新对象时间 15:24:08Z；relay `v*.zst` 15:01:52Z | 消费 P0-7/P0-9 产物前确认阮侧上传封口；重新列举核对对象数/总字节是否变化 |
| P2 | 跨区延迟 | 弗吉尼亚（us-east-1）到 sentinel-cogs / A-1.5 资产主机（us-west-2）HEAD 约 0.22–0.25 s；bucket 位于 us-west-2 | 批量 COG/权重读取评估部署区域或缓存；不要把跨区延迟误判为网络故障 |

---

## 4. 证据与边界说明

- 首尔 Spot、旧 A-1 / A-1.5 产物目录均未触碰；本任务未终止、重启或修改任何云实例。
- 本任务在工作区新增的只读探针脚本：`docs/final/p012_pilot_00109/va_probe_readonly.sh`（本地文件，经 SSH stdin 执行于弗吉尼亚，使用后未在远端保留）；完整 v3 清单：`docs/final/phase3_va_s3_v3_listing.csv`。
- 所有 S3 时间戳均已换算为 UTC ISO-8601；`aws s3 ls` 的本地时区显示差异不影响本报告表格中的 `LastModified`（取自 `head-object` / `list-objects-v2`）。
- 未在报告中输出任何私钥、Secret Access Key、Session Token、凭证文件内容。
