# Phase 5D 正式执行回执（E01 Cloud Dual-BN 3-seed 160K 训练 + test_20148 全量流式评测）

- 生成时间（UTC）：`2027-01-01T19:51:30Z`
- 本地目录：`D:\zzzzz\Chong\第二周\项目工作区\p1_v17_revision\experiments\phase5d_e01_dualbn\`
- 远端节点（三台 On-Demand A10G，**未 stop / 未 terminate，等待 Muse 核验后处理**）：
  - oregon-1 `i-035f2e175a56f2cb4`（`34.216.142.28`，us-west-2，`ken-oregon-key.pem`）→ E01 seed13
  - oregon-2 `i-0752e96095b15c3ef`（`54.191.90.17`，us-west-2，`ken-oregon-key.pem`）→ E01 seed14
  - va-g5 `i-0ca0077db5dc46ad5`（`98.93.228.132`，us-east-1，`forest-key.pem`）→ E01 seed15
- 状态：**三颗 25 轮训练全部完成，`best.pt / epoch_23.pt / epoch_24.pt / epoch_25.pt / last.pt / run_summary.json / training_summary.md` 全部回传本地并逐文件核对大小与 SHA-256 一致；seed13 val_19661 clean_bn 复现 0 差；三机 test_20148 全套流式评测（clean_bn 主 + cloud_bn 副）完成并回传；PASTIS 单日诊断完成；未停止任何 AWS 实例、未推送 GitHub。**

## 1. 训练最终产物与选模（全部本地与远端 SHA/大小一致）

- 协议：`train_standard_method.py --method dualbns --scale 160k --seed <seed> --resume`，`ForestUNetDualBN`（参数量 1,972,488；18 对 DualBN），25 epochs，batch 32，Adam 1e-3→1e-5 warmup1ep+cosine wd0，grad_clip 10，严格 FP32（TF32 off，cudnn.benchmark off）；末三轮 epoch 23/24/25 在全量 val_19661 纯晴空 S0 上用 `clean_bn` 统一选模（同分取较早轮）。
- 训练起止（UTC）：三机均约 `2026-12-31 07:05` 启动；seed14 完成于 `2027-01-01 17:29:23`（123,836.6 s ≈ 34.40 h）；seed15 完成于 `18:18:10`（126,758.2 s ≈ 35.21 h）；seed13 完成于 `18:22:21`（127,022.7 s ≈ 35.28 h）。均完成 125,150 steps，退出码 0。

| 种子 | 末三轮 val S0 (%)：ep23 / ep24 / ep25 | 选中 epoch | best.pt SHA-256 |
|---|---|---:|---|
| 20261113（seed13） | 69.8712 / 70.2936 / 70.3117 | **25** | `41b02976c01c707b2b361854349a01745a01ffe0eceda71b2eb2328790710e3f` |
| 20261114（seed14） | 70.3095 / 70.2451 / 70.3558 | **25** | `7bc0b53ec46fcf65ed780da4be868b555142dcc25ea36a30367fd7178fb4971a` |
| 20261115（seed15） | 70.7521 / 70.6193 / 70.6171 | **23** | `de3e8b326d2c985cc97e3e405ee7d10c414c4ade1ecb92357d522500451e4ee8` |

最终文件大小与 SHA-256（本地与远端逐一比对完全一致；全部列于根 `SHA256SUMS.txt`）：

| seed | 文件 | 字节 | SHA-256 |
|---:|---|---:|---|
| 13 | best.pt | 23,817,953 | `41b02976c01c707b2b361854349a01745a01ffe0eceda71b2eb2328790710e3f` |
| 13 | epoch_23.pt | 23,845,289 | `5cef89d2afb9de585a6df96f00bde31847eff73e94f8808702836d4a0991ff7d` |
| 13 | epoch_24.pt | 23,845,929 | `5265f6d18c3880d9b54d4c97d91ab908217368975296089130221f6ebd8379b9` |
| 13 | epoch_25.pt | 23,846,569 | `e9dddba09898d13f02ef0a307aa58691fb6dd888d4a01ecb4b174f31a93373c1` |
| 13 | last.pt | 23,822,561 | `e9fd87577ae2f3a0b3e6b067a92b6973815d29e53f57902b6b4da2ef8c48fb8d` |
| 13 | run_summary.json | 19,687 | `a9442a4d739a56c8e13f35e088b5e09dc8d96ab63cdf0d172b5de526cc4a4f35` |
| 13 | training_summary.md | 717 | `e39a01884f70072fa95a457234d6fd37db5a77a1c7a8eeb1786b95bb47d6162a` |
| 14 | best.pt | 23,817,953 | `7bc0b53ec46fcf65ed780da4be868b555142dcc25ea36a30367fd7178fb4971a` |
| 14 | epoch_23.pt | 23,845,289 | `05008f6b632b8f053b96a612ba71d14864954d966b09856fae2579d07e442b0a` |
| 14 | epoch_24.pt | 23,845,929 | `391064ad494ecce507aa6bc1af1ac7ebc27140b4030fe116b3e4a170e91b787f` |
| 14 | epoch_25.pt | 23,846,569 | `1f960200101aada17cf00f6dacd298cc6bb55871574625f595975ddaefeafe41` |
| 14 | last.pt | 23,822,561 | `51de36a07776273d1cef501c66239733d2964fe0f3b01ac6b758229263b73215` |
| 14 | run_summary.json | 19,692 | `1c5fbe89b74feca6975c69c5d7019ae5f593527b19657070fe7ad1670dfadfd2` |
| 14 | training_summary.md | 716 | `8c97be0d8c247acc887df06f5c82b593f4dfcf33df99fe8e073b2aa609d55cb7` |
| 15 | best.pt | 23,816,673 | `de3e8b326d2c985cc97e3e405ee7d10c414c4ade1ecb92357d522500451e4ee8` |
| 15 | epoch_23.pt | 23,845,289 | `d6073195178bf2646065df320e3889424c1e4ddb6120fee2fe9d890e69462ae3` |
| 15 | epoch_24.pt | 23,845,929 | `83ec76783ce62427579b928cca0f27136580fdd8ae8698ad826e6d930e120834` |
| 15 | epoch_25.pt | 23,846,569 | `b6225f1f642df854a0926d72d9ae115cd83c7d2fed52110adc3abeb9253b505e` |
| 15 | last.pt | 23,822,561 | `b143d69895b0825cb4a33cda15fd9918a7fb36b11f13c2ce32212c8c5089bfc8` |
| 15 | run_summary.json | 19,697 | `5c94ff32456116762fe0d22be20c5d3087c20e2f16e5b8e1f6819a6fa75dd2ed` |
| 15 | training_summary.md | 717 | `083a0afa06c8005525585aae1422837cdfe1bfcffa478d1e9a23ac3a27506d8a` |

- 说明：训练脚本内 `run_summary.json` 明确 `split=validation`、`official_test_accessed=false`、`test_20148_accessed=false`、`pastis_test_accessed=false`；评测阶段才读取正式 `test_20148`。
- 依赖补充（不改变 `/home/ubuntu`，全部安装到 NVMe `/opt/dlami/nvme/phase5d_e01/pylibs`）：oregon-2 既有 venv 缺 `matplotlib` 与 `kornia/kornia_rs`，已用该 venv pip `--target` 安装 matplotlib 3.11.2、kornia、kornia_rs（与原有 protobuf 7.37.1 同目录），未改动任何系统包或 `/home/ubuntu` 文件；oregon-1 / va-g5 直接可用。

## 2. seed13 val_19661 clean_bn 复现性对账

- 命令：`phase5d_eval.py --mode val --checkpoint E01/seed13/best.pt --expected-sha 41b02976... --expected-seed 20261113 --batch-size 8`；全量 19,661 样本（valid_pixels 277,262,477），严格 FP32，双分支一次评测，耗时 2,398 s；输出本地 `E01/seed13/val19661_repro_check/`（clean_bn 根目录 + `cloud_bn/` 子目录，共 14 文件全部与远端 SHA 一致）。

| 指标 | 历史参考（ext_v31_all，`p01_val19661_160k_controls.csv`） | 本次 clean_bn 复现 | 差值（pp） |
|---|---:|---:|---:|
| S0 forest macro-F1 | 70.31174568110508% | 70.31174568110508% | **0.000000000** |
| F_cloud | 68.97122957281492% | 68.97122957281492% | **0.000000000** |
| SCG | 65.10040773180383% | 65.10040773180383% | **0.000000000** |
| M > 0.9 bin | 68.38839206416964% | 68.38839206416964% | **0.000000000** |

- **结论：4 项参考指标全部精确 0 差（pass=true）**；详见 `E01/seed13/val19661_repro_check/repro_comparison.json`。同次 `cloud_bn` val 结果：S0 70.2854%、F_cloud 69.6180%、SCG 65.8084%（仅记录，不作选模依据）。

## 3. test_20148 全量流式评测（clean_bn 主口径 + cloud_bn 补充）

- 协议：严格按 Phase 5B Wave 1 同一 `test_20148_manifest.csv`（SHA `d2424f23b4b79a92b355d451f55c5675ef190d1b97ac4281dd357ff39aa5ac44`），N=20,148、valid_pixels=281,982,992；严格 FP32；同 3 云种子 `20261201–20261203`；每组 8 个分片流式下载（每批 <0.4 GB，逐片大小/SHA 校验后评估完毕即删），1024/1024 分片全部校验；同一 manifest 顺序；单次前向固定 BN 分支覆盖所有场景（clean_bn 固定 clean 分支为主口径；cloud_bn 固定 cloud 分支为附表敏感性，不在场景间切换）。
- 三机并行评测耗时：seed13 2,354 s（39.2 min）；seed14 2,310 s（38.5 min）；seed15 2,448 s（40.8 min）；三机均 `rc=0`、`shards_streamed=1024`、`shard_sha256_verified=True`、`temp_shards_deleted_after_each_group=True`，远端临时预签 URL 列表每机用后删除（`PRESIGNED=ABSENT` 已确认），本地 URL 列表也已删除。
- 输出：每颗种子 `test20148_eval/` 根（clean_bn）与 `cloud_bn/` 子目录各 7 个文件（`eval_summary.json`、`eval_summary.md`、`metrics.csv`、`scene_summary.csv`、`block_confusions.csv`、`scg_block_summary.csv`、`cloud_mask_binned_metrics.json`），共 42 个文件全部回传本地并逐一与远端 SHA-256 核对一致。

### 3.1 主表：S0 / S1–S3 / F_cloud / SCG（3 seeds mean ± SD，%，ddof=1）

**clean_bn（主口径）**

| 指标 | mean ± SD (%) | 逐 seed：s13 / s14 / s15 (%) |
|---|---:|---|
| S0 | 70.8394 ± 0.0982 | 70.7310 / 70.8646 / 70.9226 |
| S1 | 70.0561 ± 0.0192 | 70.0460 / 70.0439 / 70.0783 |
| S2 | 69.0612 ± 0.1272 | 69.1965 / 69.0431 / 68.9440 |
| S3 | 69.1539 ± 0.1238 | 69.2003 / 69.2477 / 69.0136 |
| F_cloud | 69.4237 ± 0.0703 | 69.4809 / 69.4449 / 69.3453 |
| SCG | 65.7940 ± 0.4983 | 65.8750 / 65.2601 / 66.2468 |

**cloud_bn（附表敏感性，固定 cloud 分支覆盖全部场景）**

| 指标 | mean ± SD (%) | 逐 seed：s13 / s14 / s15 (%) |
|---|---:|---|
| S0 | 70.7931 ± 0.1509 | 70.6483 / 70.9495 / 70.7815 |
| S1 | 70.5104 ± 0.1352 | 70.3675 / 70.6364 / 70.5274 |
| S2 | 70.0526 ± 0.1468 | 69.8915 / 70.1787 / 70.0875 |
| S3 | 70.0228 ± 0.2046 | 69.8282 / 70.2361 / 70.0041 |
| F_cloud | 70.1953 ± 0.1609 | 70.0291 / 70.3504 / 70.2064 |
| SCG | 66.4914 ± 0.4631 | 66.4428 / 66.0545 / 66.9768 |

- cloud_bn − clean_bn 均值差（pp）：S0 −0.0463；F_cloud **+0.7715**；SCG **+0.6974**；S1 +0.4543 / S2 +0.9914 / S3 +0.8689。即固定 clean 分支在晴空 S0 略高，固定 cloud 分支在云场景与 SCG 更高；主口径仍严格采用预注册的 clean_bn，cloud_bn 列作附表敏感性，不做场景间切分支。

### 3.2 云厚四分箱（M 为 3 云种子 max soft mask，forest macro-F1 %）

| 云厚箱 | clean_bn mean ± SD | cloud_bn mean ± SD | cloud_bn − clean_bn (pp) |
|---|---:|---:|---:|
| M <= 0.1 | 70.2119 ± 0.1112 | 70.5789 ± 0.1861 | +0.3670 |
| 0.1 < M <= 0.5 | 69.4377 ± 0.0730 | 70.2162 ± 0.1026 | +0.7785 |
| 0.5 < M <= 0.9 | 69.0566 ± 0.1099 | 70.0124 ± 0.1277 | +0.9558 |
| M > 0.9 | 68.7416 ± 0.1797 | 69.8624 ± 0.1696 | +1.1208 |

- clean_bn 分箱逐 seed（M<=0.1 / 0.1–0.5 / 0.5–0.9 / >0.9）：s13 70.1055 / 69.5169 / 69.1808 / 68.9389；s14 70.3273 / 69.4230 / 69.0172 / 68.6982；s15 70.2028 / 69.3732 / 68.9719 / 68.5876。
- cloud_bn 分箱逐 seed：s13 70.3981 / 70.1061 / 69.8740 / 69.6815；s14 70.7699 / 70.3091 / 70.1256 / 70.0178；s15 70.5687 / 70.2333 / 70.0377 / 69.8878。
- 补充指标（完整见 `summary/phase5d_test20148_summary.csv/.json`，共 32 行 = 2 分支 × 16 指标）：clean_bn planted F1 S0 57.5456 ± 0.3672 / F_cloud 55.4918 ± 0.1350 / SCG 51.1122 ± 0.8700；clean_bn mIoU S0 65.1856 ± 0.1472 / F_cloud 63.9328 ± 0.0472 / SCG 61.4132 ± 0.3620；cloud_bn planted F1 F_cloud 56.4716 ± 0.4544 / SCG 51.9835 ± 0.5748；cloud_bn mIoU F_cloud 64.4798 ± 0.0935 / SCG 62.1795 ± 0.1951。

## 4. PASTIS 5 折官方 test 单日诊断（oregon-1，顺带完成）

- oregon-1 盘上 PASTIS 5 折 A 权重齐全（`pastis-fold1-supplement/A/best.pt` 与 `pastis-clean-a-eval/fold2..5/A/best.pt`，既有五折 A_test.json/`PASTIS_A_fivefold.zip` 在盘）；官方 Fold1 `DualSup`（best SHA `971656360bef51968fe34f28b5dcc2417d680c9681c11476c3cfc435d859c707`，epoch 99）与 `CACstar`（best SHA `f98947b218d82a167f529583897ed63af6d03ed330ca35163e0154bb9a8edb4c`，epoch 87）及 stage0/proxy 缓存齐备，故执行了官方 test 单日诊断（Fold1 测试 496 patches；`test_manifest_sha256=8541a8fa68df7dcf175a5e0f64583de2d6c58281c378859adec76fcbd32d704d`；source ETag `98806ab5e0d32cd40d3635d9cac5e7c9-3429`；proxy SHA `14bb9ec91a9d0e51d515575a7b32dc93ece89fa43fc31f42835dccaa4fb42a51`）。
- 运行位置：新目录 `/opt/dlami/nvme/phase5d_e01/pastis_single/`（仅复制小脚本与 5 MB proxy CSV，未写 `/home/ubuntu`；读取 `/home/ubuntu/pastis/stage0` 既有缓存与既有 `/home/ubuntu/.aws` 只读凭据，未上传任何凭证）；`eval_a.py single --fold 1` 于 `19:44:19–19:49:38 UTC` 完成，`rc=0`；结果回传本地 `pastis_single_day/single_day_result.json`（203,983 B，SHA-256 `8a6552d39848e8727f83fcc1e8e866d4760c72649fa1f2143b0cb7f68479d2a7`）。

| 官方 Fold1 组 | 指标 | composite（四季） | single_clear（单日晴空） | single_cloud（单日云） | composite→single 降幅 (pp) | single→cloud 降幅 (pp) | cloud retention |
|---|---|---:|---:|---:|---:|---:|---:|
| CACstar | mIoU | 47.2189% | 35.0533% | 20.6450% | 12.1656 | 14.4083 | 0.58896 |
| CACstar | macro-F1 | 59.6828% | 47.2997% | 30.6867% | 12.3831 | 16.6129 | 0.64877 |
| DualSup | mIoU | 46.2777% | 33.2149% | 21.4167% | 13.0628 | 11.7982 | 0.64479 |
| DualSup | macro-F1 | 58.8003% | 45.2841% | 32.0559% | 13.5163 | 13.2281 | 0.70789 |

- 说明：该诊断仅用于呈现 PASTIS 单日 proxy 云局限（composite 四季输入 vs 单日输入），不改变 ForTy 主结果；完整逐 patch `selected_frames` 与 confusion 保存在 `pastis_single_day/single_day_result.json`。

## 5. 交付文件与合规

- `E01/seed{13,14,15}/`：`best.pt`、`epoch_23.pt`、`epoch_24.pt`、`epoch_25.pt`、`last.pt`、`run_summary.json`、`training_summary.md`、`train.log`、`sync.log`；`test20148_eval/`（clean_bn 根 + `cloud_bn/`）。
- `E01/seed13/val19661_repro_check/`（clean_bn 根 + `cloud_bn/`）+ `repro_comparison.json`；`E01/seed13/val_s13_remote.log`；`E01/seed{14,15}/eval_s{14,15}_test_stream_remote.log`；`E01/seed13/eval_s13_test_stream_remote.log`。
- `summary/phase5d_test20148_summary.csv` / `.json`（2 分支 × 16 指标 × n=3；含 training_selection 与 val19661_seed13_repro）。
- `pastis_single_day/single_day_result.json` + `pastis_single_day_remote.log`。
- `work/scripts/`（冻结训练/评测/汇总脚本：`train_standard_method.py`、`dualbcn_model.py`、`novel_losses.py`、`phase5b_common.py`、`phase5d_eval.py`、`phase5d_summary.py`、`run_eval_phase5d.sh`、`gen_test_urls_phase5d.py`、`run_train.sh`、`stage_download.sh`、`sync_e01.sh`）。
- 根 `SHA256SUMS.txt`：对本地 107 个交付文件逐一 SHA-256 校验，**107/107 OK，bad=0**。
- 合规：未 stop / terminate / reboot 任何 AWS 实例（三台 A10G 仍 running，仅完成训练与评测进程，等待 Muse 核验后再处理）；未推送 GitHub；未上传 AWS 凭证到远端；预签 URL 列表三机与本地均已删除；未删除 `/home/ubuntu` 下任何文件，未触碰 GPU #1（已终止）或其他实例；`/opt/dlami/nvme` 使用约 198–199G / 229G（剩余 19G），未动 176 GiB `train/` 数据。

### 已知边界

- 训练实际耗时约 34.4–35.3 h/种子，较 brief 26–30 h 偏慢，原因与 `LAUNCH_RECEIPT.md` 一致：冻结 DataLoader/云生成 CPU 限速（每步 ~1.0 s），未修改任何协议参数。
- seed15 按预注册末三轮 val_19661 纯晴空 S0 最高规则选中 epoch 23；seed13/14 选中 epoch 25；best.pt 为对应 epoch 权重加选模 provenance，并非额外训练轮。
- cloud_bn 为附表敏感性分支（固定 cloud BN 覆盖全部场景，不按场景切换），不是主口径；clean_bn 为预注册主口径。
