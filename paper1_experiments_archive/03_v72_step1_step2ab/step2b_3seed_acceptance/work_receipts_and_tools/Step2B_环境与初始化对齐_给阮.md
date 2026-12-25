# Step 2B 环境与初始化对齐（给阮业诚）

* 日期：2026-12-02（北京时间）
* 代码：`c508076f0e53a92509f61d97f389fc967883895a`
* 云引擎 SHA-256：`19b34161d244cd5c29e669d09a9b7f1e434d1cd7355f6edcad882312cccb81da`
* 高辉侧运行环境（与 Step 2A 相同）：Ubuntu 24.04.5 LTS / Python 3.12.3 / torch 2.13.0+cu126 / CUDA 12.6 / numpy 2.5.4 / NVIDIA A10G / g5.xlarge / us-east-1
* 官方 test：`official\_test\_accessed = false`，继续封存

## 1\. 两颗新种子的初始化指纹（同环境重算，已验证方法：`20261113` 与首轮记录逐位吻合）

|训练种子|`initial\_trunk\_sha256`|`initial\_head\_sha256`|
|-|-|-|
|20261113（首轮，参照）|`b2aa27ceb328991fd4962ad203179b560090764c62967dc9fa15c3854d17a870`|`581ed48230893910810d1c6a5df29325b19089927a9a77eb4a0e9e721f012e21`|
|**20261114**|`b24adc26a06d9e3867313b9863a77bdfef3aae4e285332564be61b7583e58134`|`368f3fce41f26f53cd574ae8fc626e6634a13f02c2c4a7c6ca5123d839834967`|
|**20261115**|`d9bf2d0614313859dd417078f9a3f3beb7691bb6a210b4ec0e908b5e2de5eaa2`|`665688d2db2664eb1e5c13f72bfcc477d255eacf35b4c4dc679e09f0f8c86214`|

* 计算方式与 `check\_step2a\_parity.py` 一致：`seed\_everything(seed, deterministic=True)` 后 `initialization\_hashes(build\_forest\_unet(16))`。
* DualSup 与 CAC 的配对还要求 `training\_provenance` 中 `training\_config`、四份清单/归一化/云引擎哈希、`initial\_trunk\_sha256`、`initial\_head\_sha256` 完全一致（`eval\_v72.py --paired-bootstrap` 会强校验）。

### 1.1 算力安排（请阮确认）

* **情况 A：阮有独立 GPU 机器。** 请先在阮侧重算上表 `20261114/20261115` 的初始化哈希，与表一致后再训 G、DualSup；不一致则先查环境（torch/CUDA/numpy/commit），不要与高辉侧 CAC 配对。
* **情况 B：阮没有独立机器。** 请等**高辉侧 A、CAC 两颗种子全部跑完**（预计 **2026-12-02 10:40 UTC / 北京 18:40**）后，由**阮侧自行登录同一台锁定实例**（`ubuntu@184.73.81.241`，g5.xlarge / A10G / us-east-1 / 实例 `i-073151d1565d3964e`），在阮侧执行 G、DualSup 的训练与评测；同一实例同一时间只运行一组训练/评测，开始前先用 `nvidia-smi` 确认无计算进程。这样环境与初始化天然一致，可直接做同种子 `CAC − DualSup` 配对。
* 情况 B 下请勿在等待期间停机/重启实例：`/opt/dlami/nvme` 上的 44 GB 训练数据是实例存储，停机即丢；高辉侧完成后实例保持运行，交阮侧接管。
* 命令模板、输入清单与 `data-root` 见第 3 节；阮侧只需把 `--group` 换成 `G` 或 `DualSup`，`--output` 指向 `/home/ubuntu/paper1-v72/step2b\_seed{20261114|20261115}/train/{G|DualSup}`，评测输出同理。A+R 使用高辉侧对应种子的 `train/A/best.pt` 与 `eval/A/S0\_predictions/`。

## 2\. 冻结输入（与 Step 2A 相同）

|文件|SHA-256|
|-|-|
|`train\_20k.csv`|`f854b2e2c65461cec2f043d57249310fae7cd681a6c70a12dd592a4e90af9229`|
|`val\_2000.csv`（监控）|`17119879c9bbc2975885c1f46a20334c1c6f90e6be0b7d284d350a39e212c2d8`|
|`validation\_manifest.csv`（选模/评测）|`9e9f41aa8b3777654bf44f20ea3abecd3e509706541ea4ed33e8caef7ed24ac3`|
|`norm\_stats.json`|`bbe9370b99efc208be45b0b609eacc99093e1a6d633f2d8caeeb7e158023d6a0`|

## 3\. 高辉侧执行内容与路径（种子 20261114 / 20261115）

* 每组命令模板（与首轮同源，仅换 seed 与输出目录）：
`train\_v72.py --group {A|CAC} --seed {20261114|20261115} --epochs 25 --batch-size 32 --eval-batch-size 32 --precision float32 --workers 4 --lr 0.001 --lr-min 0.00001 --kl-warmup-mode epoch --device cuda:0 --storage tar\_npz --data-root /opt/dlami/nvme/paper1-v72-step2a/data\_npz --train-manifest inputs/train\_20k.csv --monitor-val-manifest inputs/val\_2000.csv --select-val-manifest inputs/validation\_manifest.csv --norm-stats inputs/norm\_stats.json --skip-sha256-check`
* 训练输出：`/home/ubuntu/paper1-v72/step2b\_seed{20261114|20261115}/train/{A|CAC}/`（`best.pt`、末三轮权重、`run\_summary.json`）
* 常规评测：`.../eval/{A|CAC}/eval\_summary.json`（`S0–S3`，`cloud\_haze\_v2`，19,661 瓦片）
* A 的 S0 预测缓存：`.../eval/A/S0\_predictions/`（供阮跑对应种子 A+R）
* 第二生成器：`.../eval/SCG/{A|CAC}/scg\_interface\_check.json`（零微调）
* 启动状态文件：`.../logs/phase2b\_status.json`；总驱动日志 `/home/ubuntu/paper1-v72/step2b\_ops/driver\_all.log`

## 4\. 交付回传

每组回传：`run\_summary.json`、`best.pt` 绝对路径与 SHA-256、逐种子 `S0–S3` 与 `F\_cloud`、SCG 结果；待阮方 G/DualSup 权重就绪后，再按同种子跑 `CAC − DualSup` 配对 Bootstrap 与三种子汇总。

