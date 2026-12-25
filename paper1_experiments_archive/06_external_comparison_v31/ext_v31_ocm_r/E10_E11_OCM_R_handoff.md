# E10 / E11 全量交接单：OCM-R + A（E10）· OCM-R + CAC*（E11）

- **生成时间（UTC）**：2026-12-16T10:36:24Z
- **执行机器**：NVIDIA A10G，工作目录 `/home/ubuntu/paper1-v72/ext_v31_ocm_r`
- **范围**：E10 = `OCM-R + A`（A13/A14/A15）；E11 = `OCM-R + CAC*`（CAC*13/14/15）；全量 `val_19661`（19,661 样本）
- **合规**：`split=validation`、`official_test_accessed=false`；`test_20148` 全程未触碰；冻结源码/权重未改动（SHA 见下）
- **口径**：OmniCloudMask 1.8.1 / model v4.0；输入物理反射率 [0,1]、通道 [2,1,6]（B4/B3/B8）、obs==False 填 -1.0、no_data_value=-1.0、严格 fp32（TF32 关）；主掩膜 class∈{1,2}；恢复 100% 复用 `eval_ar_v72.restore_cloudy_ref`；**S0 也走完整 OCM 掩膜 + 恢复流程**

## 一、A 系主对比表（forest macro F1）

### A 系：纯 A / Oracle-R + A / OCM-R + A / OCM(thick)-R + A

| 方法 | 种子 | 模型 | S0 | S1 | S2 | S3 | **F_cloud** | SCG | planted F1 (F_cloud) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| 纯 A | 13 | A13 | 70.032% | 53.352% | 35.525% | 47.922% | 45.600% | 37.772% | 28.094% |
| 纯 A | 14 | A14 | 70.110% | 56.263% | 41.970% | 49.322% | 49.185% | 45.123% | 28.434% |
| 纯 A | 15 | A15 | 70.162% | 50.903% | 31.498% | 44.913% | 42.438% | 36.437% | 24.795% |
| **纯 A Mean ± SD** | — | — | 70.101 ± 0.066 | 53.506 ± 2.683 | 36.331 ± 5.282 | 47.386 ± 2.253 | 45.741 ± 3.376 | 39.777 ± 4.677 | 27.108 ± 2.010 |
| Oracle-R + A | 13 | A13 | 70.032% | 66.743% | 61.799% | 63.805% | 64.116% | 37.772% | 49.311% |
| Oracle-R + A | 14 | A14 | 70.110% | 66.416% | 61.093% | 63.318% | 63.609% | 45.123% | 48.886% |
| Oracle-R + A | 15 | A15 | 70.162% | 66.044% | 59.744% | 62.205% | 62.664% | 36.437% | 47.751% |
| **Oracle-R + A Mean ± SD** | — | — | 70.101 ± 0.066 | 66.401 ± 0.350 | 60.878 ± 1.044 | 63.109 ± 0.820 | 63.463 ± 0.737 | 39.777 ± 4.677 | 48.649 ± 0.806 |
| **OCM-R + A（E10）** | 13 | A13 | 69.411% | 57.079% | 43.309% | 52.673% | 51.021% | 58.844% | 34.191% |
| **OCM-R + A（E10）** | 14 | A14 | 69.516% | 58.978% | 47.149% | 53.010% | 53.046% | 59.780% | 34.311% |
| **OCM-R + A（E10）** | 15 | A15 | 69.652% | 55.583% | 40.449% | 50.460% | 48.831% | 57.958% | 32.363% |
| **OCM-R + A（E10） Mean ± SD** | — | — | 69.527 ± 0.121 | 57.214 ± 1.701 | 43.636 ± 3.362 | 52.048 ± 1.385 | 50.966 ± 2.108 | 58.861 ± 0.912 | 33.622 ± 1.092 |
| OCM(thick)-R + A（敏感性） | 13 | A13 | 69.981% | 57.495% | 43.617% | 53.127% | 51.413% | 59.319% | 34.815% |
| OCM(thick)-R + A（敏感性） | 14 | A14 | 70.072% | 59.506% | 47.696% | 53.696% | 53.633% | 60.247% | 34.875% |
| OCM(thick)-R + A（敏感性） | 15 | A15 | 70.132% | 55.970% | 40.726% | 50.849% | 49.182% | 58.425% | 32.796% |
| **OCM(thick)-R + A（敏感性） Mean ± SD** | — | — | 70.062 ± 0.076 | 57.657 ± 1.773 | 44.013 ± 3.502 | 52.557 ± 1.507 | 51.409 ± 2.225 | 59.330 ± 0.911 | 34.162 ± 1.183 |

## 二、CAC* 系主对比表（forest macro F1）

### CAC* 系：纯 CAC* / OCM-R + CAC* / OCM(thick)-R + CAC*

| 方法 | 种子 | 模型 | S0 | S1 | S2 | S3 | **F_cloud** | SCG | planted F1 (F_cloud) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| 纯 CAC* | 13 | CACstar13 | 70.522% | 69.874% | 68.942% | 68.983% | 69.266% | 65.226% | 54.775% |
| 纯 CAC* | 14 | CACstar14 | 69.895% | 69.482% | 68.964% | 68.961% | 69.136% | 65.065% | 53.872% |
| 纯 CAC* | 15 | CACstar15 | 70.081% | 69.594% | 68.860% | 68.719% | 69.058% | 64.187% | 53.537% |
| **纯 CAC* Mean ± SD** | — | — | 70.166 ± 0.322 | 69.650 ± 0.202 | 68.922 ± 0.055 | 68.888 ± 0.146 | 69.153 ± 0.105 | 64.826 ± 0.559 | 54.061 ± 0.641 |
| **OCM-R + CAC*（E11）** | 13 | CACstar13 | 70.035% | 68.968% | 67.319% | 67.316% | 67.868% | 65.789% | 52.531% |
| **OCM-R + CAC*（E11）** | 14 | CACstar14 | 69.311% | 68.175% | 66.487% | 66.537% | 67.066% | 64.569% | 49.908% |
| **OCM-R + CAC*（E11）** | 15 | CACstar15 | 69.634% | 68.687% | 67.143% | 66.968% | 67.600% | 65.196% | 51.430% |
| **OCM-R + CAC*（E11） Mean ± SD** | — | — | 69.660 ± 0.363 | 68.610 ± 0.402 | 66.983 ± 0.439 | 66.940 ± 0.390 | 67.511 ± 0.408 | 65.185 ± 0.610 | 51.290 ± 1.317 |
| OCM(thick)-R + CAC*（敏感性） | 13 | CACstar13 | 70.483% | 69.392% | 67.657% | 67.674% | 68.241% | 66.230% | 52.981% |
| OCM(thick)-R + CAC*（敏感性） | 14 | CACstar14 | 69.854% | 68.621% | 66.879% | 66.954% | 67.485% | 65.121% | 50.568% |
| OCM(thick)-R + CAC*（敏感性） | 15 | CACstar15 | 70.057% | 69.050% | 67.536% | 67.374% | 67.986% | 65.644% | 51.977% |
| **OCM(thick)-R + CAC*（敏感性） Mean ± SD** | — | — | 70.131 ± 0.321 | 69.021 ± 0.386 | 67.357 ± 0.418 | 67.334 ± 0.361 | 67.904 ± 0.385 | 65.665 ± 0.555 | 51.842 ± 1.212 |

### 关键读数（自动计算）

- `OCM_R_A` − `Pure_A` F_cloud：+5.225 pp（50.966% ± 2.108 vs 45.741% ± 3.376）
- `OCM_R_A` − `Pure_A` SCG：+19.083 pp（58.861% ± 0.912 vs 39.777% ± 4.677）
- `OCM_R_A` − `Oracle_R_A` F_cloud：-12.497 pp（50.966% ± 2.108 vs 63.463% ± 0.737）
- `OCM_R_A` − `Oracle_R_A` SCG：+19.083 pp（58.861% ± 0.912 vs 39.777% ± 4.677）
- `OCM_R_CACstar` − `Pure_CACstar` F_cloud：-1.642 pp（67.511% ± 0.408 vs 69.153% ± 0.105）
- `OCM_R_CACstar` − `Pure_CACstar` SCG：+0.359 pp（65.185% ± 0.610 vs 64.826% ± 0.559）
- `OCM_R_A` S0：69.527% vs 对应纯模型 70.101%（差 -0.575 pp，含 OCM 晴空误检与恢复影响）
- `OCM_R_CACstar` S0：69.660% vs 对应纯模型 70.166%（差 -0.506 pp，含 OCM 晴空误检与恢复影响）

## 三、OCM 检测质量汇总表（全量 val_19661，主掩膜 class∈{1,2}）

- **S0 FPR_S0 = 4.063%（GREEN）**；class3 占比 0.190%；thick-only FPR_S0 = 0.664%

| 场景 | Recall | Precision | IoU | 厚云核 Recall | 羽化带 Recall | 晴区 FPR | class3 占比 |
|---|---:|---:|---:|---:|---:|---:|---:|
| S1 | 20.69% | 31.18% | 14.20% | 11.09% | 37.27% | 3.72% | 0.60% |
| S2 | 20.77% | 45.04% | 16.57% | 11.16% | 37.22% | 3.24% | 1.01% |
| S3 | 20.85% | 45.04% | 16.62% | 11.23% | 37.43% | 3.25% | 1.02% |
| S1–S3 合并 | 20.78% | 41.38% | 16.06% | 11.17% | 37.31% | 3.42% | 0.88% |
| SCG（3种子合并） | 60.71% | 47.21% | 36.16% | — | — | — | 2.67% |

| SCG 云种子 | Recall | Precision | IoU |
|---|---:|---:|---:|
| 20261201 | 61.16% | 47.16% | 36.29% |
| 20261202 | 60.60% | 47.18% | 36.10% |
| 20261203 | 60.37% | 47.29% | 36.09% |

| SCG mask 阈值 | 真值占比 | Recall | Precision | IoU |
|---:|---:|---:|---:|---:|
| ≥0.05 | 21.14% | 59.82% | 78.65% | 51.46% |
| ≥0.10 | 18.96% | 61.91% | 72.98% | 50.36% |
| ≥0.20 | 15.57% | 62.34% | 60.34% | 44.22% |
| ≥0.30 | 12.51% | 60.71% | 47.21% | 36.16% |
| ≥0.40 | 9.44% | 57.30% | 33.65% | 26.91% |
| ≥0.50 | 6.05% | 50.95% | 19.16% | 16.18% |

## 四、Block C 端到端效率与显存基准（A10G，float32，预热 20 次 + 100 瓦片）

| 管线 | Params (M) | 前向次数/瓦片 | batch=1 P50 (ms) | P95 (ms) | batch=32 吞吐 (tiles/s) | 峰值显存 allocated (MB) | reserved (MB) |
|---|---:|---:|---:|---:|---:|---:|---:|
| pure_A | 1.970 | 1 | 1.88 | 1.92 | 2567.7 | 475 | 542 |
| pure_CACstar | 1.970 | 1 | 1.87 | 1.92 | 2568.3 | 475 | 542 |
| oracle_R_A | 1.970 | 1 | 19.80 | 20.18 | 50.4 | 554 | 638 |
| ocm_R_A | 16.371 | 5 | 48.17 | 48.66 | 36.9 | 554 | 662 |
| oracle_R_CACstar | 1.970 | 1 | 19.54 | 19.77 | 52.1 | 555 | 636 |
| ocm_R_CACstar | 16.371 | 5 | 48.07 | 48.57 | 36.9 | 554 | 662 |

- Params：A/CAC* 各 1.970 M（ForestUNet base_channels=16，40→8）；OCM 两模型合计 14.401 M
- OCM-R 管线前向次数按 4 季 OCM 检测 + 1 次分割 = 5 次计（1 次 predict_from_batch 处理 4 季帧，内部为 2 个 OCM 模型集成）；纯 A / 纯 CAC* = 1 次；Oracle-R + A 的恢复为 numpy 计算，无额外神经网络前向。

## 五、OCM 缓存与复现（零泄漏去重）

- `OCM_CACHE_COMPLETE.json`：unique_frames_total = **432280**（S0 78644 + modified 353636），reused_frames = 590092 / logical slots 1022372（节省 57.7%），cache 0.22 GB，耗时 35.9 分钟（4 进程并行）
- 逐位等价抽检：随机 100 个复用帧重跑 OCM，`np.array_equal` 全部通过 = **True**（差异帧 0）
- 帧数口径说明：名义独特帧 432,542，实际内容哈希去重后 432280（差 -262，影响 49 个样本 / 244 个 tag 实例，分 tag 差额 {'S1': 43, 'S2': 77, 'S3': 77, 'SCG': 47}）。原因：content-hash dedup also caught modified seasons whose OCM input is bit-identical to S0 same-season: the affected season has zero observed pixels (obs_mask all False -> both inputs are all -1.0 sentinel), so the modified frame is legitimately reused from the S0 cache (and has no O==1 pixels for detection stats).
- `OCM_CACHE_COMPLETE.json` SHA-256：`dfd9885e3da860f762c25c4e8b42ad2edff4bbaeb1690fac7f5b45ab701af8c4`
- 权重 SHA-256 已逐一核验，6 个权重全部匹配任务书；完整清单见 handoff JSON `weights_sha256`。

## 六、产物与 SHA-256

- 产物文件总数：88（脚本、q01d、缓存元数据、`eval/<model>/` 与 `eval/<model>/thick_only/`、`latency_benchmark.json` 等）；**完整 SHA-256 清单见 `E10_E11_OCM_R_handoff.json` 的 `artifact_sha256` 字段与 `SHA256SUMS.txt`**。

| 产物相对路径 | SHA-256 |
|---|---|
| `eval/A13/block_confusions.csv` | `398c84cc4fa0d5286913b89995b9728cc38f306fa62d757b21c7a3a817e5b905` |
| `eval/A13/cloud_mask_binned_metrics.json` | `11cde14b741dbbabd87ed900adde1be9a766d7e78fff88248017c8002cf07492` |
| `eval/A13/eval_summary.json` | `ce909a629e34fed9ec4ac48f466b189de21096d6ad45134f2cb85d8819f078a0` |
| `eval/A13/metrics.csv` | `33f4c25e0c043f9ed25f8597e06bda205d19d90c432d1c3e8516f13090c097ae` |
| `eval/A13/scene_summary.csv` | `4e1cc1a9baea17c8fe76a841ab925212b6a84568b94170137fffb53bef40157b` |
| `eval/A13/scg_block_summary.csv` | `29fab5cd35c3c936d310437cd2cc8057645b6be17bfb950c9d921aa5786e5f1d` |
| `eval/A13/thick_only/block_confusions.csv` | `98dd63dcc51824cddf985b1cb346c8cd31c29325cec8ae1c879f091dd59fce8d` |
| `eval/A13/thick_only/eval_summary.json` | `5670e8b3073f5ac025306d5e91e8493db1f4651af60c87cdc734d027588baac0` |
| `eval/A13/thick_only/metrics.csv` | `cd8620ab8540405d0e381a5503eacb7b126acb4797aa8fbe45c37c03ba6b021b` |
| `eval/A13/thick_only/scene_summary.csv` | `7621e81070ab56e2ca39fc2ff47b191a8d306b1f9eb3e8745229cdcff2090e5c` |
| `eval/A14/block_confusions.csv` | `fc4fad54bfb8ad32250f8f7f4729dfe849f91a29e5d6ce8489161529e84f3a1f` |
| `eval/A14/cloud_mask_binned_metrics.json` | `9429a386719d942818c02c8c0ceed9342ef9520cea437e0751f278d38db1d338` |
| `eval/A14/eval_summary.json` | `631850b38af617627429e2d83cb25a82248a5155e3e87fd12587eaf2413f3e3a` |
| `eval/A14/metrics.csv` | `0d0da47bbb7d17899f44f73a284a80e0f5d2a9ed9f84e7e205a305400ac91e4d` |
| `eval/A14/scene_summary.csv` | `78d27d26bb8635df9fca6bc391953dc5ae86a15de898db89c4842e7bbe527c9f` |
| `eval/A14/scg_block_summary.csv` | `99b8e99984a4b24a3c2ff5e93e770edcc01c00d7c7b4d446ffbaf736031d1c05` |
| `eval/A14/thick_only/block_confusions.csv` | `8b4d3cd83f897653ec05bfa007dafcd71487a6cc7bb33d93bf9f06bad7dbd685` |
| `eval/A14/thick_only/eval_summary.json` | `2c576bd1162466d7388d00ef640508cd4a1800c6672e42e15033c6e4a3fff8b1` |
| `eval/A14/thick_only/metrics.csv` | `eb5af936f1bc264110f85f56acda933c7db3133fa99d3b54d42263cff54e2d85` |
| `eval/A14/thick_only/scene_summary.csv` | `3761c6ffeece8116aa62f63703483e3e9cf276f1ec0260767aa20e0fdfd07a69` |
| `eval/A15/block_confusions.csv` | `e802a857ebcc3950e4bcf8e01ece54487f0272f7ff71b808d84c9900ce9f79ed` |
| `eval/A15/cloud_mask_binned_metrics.json` | `cba9087fe2fb82b9c1a9641aa8f7fc554aa40908619cc599a9b863e74aab63b8` |
| `eval/A15/eval_summary.json` | `2288114493705506c3e447dcb7c990c4fe1e2f62a42a5e7a07888a68a8e4760e` |
| `eval/A15/metrics.csv` | `e8110d7967c7083ad465edf8ff9bb382197c766a9ac206b6294fe2456f095ae8` |
| `eval/A15/scene_summary.csv` | `fd5ec0eaec2616c8daf6f07cfb242d2f9bbfa37ba938683414afa6a0b1640559` |
| `eval/A15/scg_block_summary.csv` | `3b4e19fb99a480567cc33eb4f32719ad621fe99592de442d85ffd44fa4fb1600` |
| `eval/A15/thick_only/block_confusions.csv` | `e3df0166dbf0631aba7d2040c710571dfe85662e2ef315838b7c69c9fde03190` |
| `eval/A15/thick_only/eval_summary.json` | `663066f62c39ef06cd94b2dd29f1e92072439bf743474b208bc5ee3ac1fd9bd7` |
| `eval/A15/thick_only/metrics.csv` | `ebd2b305862abcce6a7beb2760e051d8311ea746d26a686ca408edca911261c2` |
| `eval/A15/thick_only/scene_summary.csv` | `8c9e88bdc6e7eb62077ac4310074de0681841929908a6121526942991a088745` |
| `eval/CACstar13/block_confusions.csv` | `96f4ae41f1871003da10cac8e6bbccdf98a433bb68f35abe8e402f7c7862f0d7` |
| `eval/CACstar13/cloud_mask_binned_metrics.json` | `76ec08f569a57034801d7101f2f9efc92c8c9e72c91f0d76d2eea200fdc83271` |
| `eval/CACstar13/eval_summary.json` | `ce3494656bfdb748dcc8df257ca28f9c2abe710239764b48a0c3c4378256b8fc` |
| `eval/CACstar13/metrics.csv` | `bf4ca8fc0a2f129c84e605cb5c963898f3152885680119d6ad06ee7260a0f614` |
| `eval/CACstar13/scene_summary.csv` | `2e4d71116aea0aa6a3a623d53a2edd52b416748f4ccd53ca3edf0307ea5b4cb0` |
| `eval/CACstar13/scg_block_summary.csv` | `3c6063a85eb28ab632bd4f50af2335f6c2b431fa91085530be9dba58e63bd7b9` |
| `eval/CACstar13/thick_only/block_confusions.csv` | `f08d4f65ae1748f8e33bedd84bfc9cbd1db1c041c5fc73d0c2a8430641cf3d5b` |
| `eval/CACstar13/thick_only/eval_summary.json` | `263359d99d385f2f0c4506bcc98b5ed86ca3c573a13fe3bc8fb4cdf7d0d22252` |
| `eval/CACstar13/thick_only/metrics.csv` | `ae9bb37e87259a73fa25df064a19d9d107ca42681a96d6e3276e9c5315a93afb` |
| `eval/CACstar13/thick_only/scene_summary.csv` | `8c99dca91398a7063739ddae73acf08c72cd5ae17c011cd8cbd7024c366708f0` |
| `eval/CACstar14/block_confusions.csv` | `877510e95ddebc1cd200fa2b00f3ba9dfa56eafca663a89971f4d5f1aa417645` |
| `eval/CACstar14/cloud_mask_binned_metrics.json` | `74ad7dcd1a9cc2ee8e4652560bff035828474e587ba4aa0fe6dbc45188e55ed7` |
| `eval/CACstar14/eval_summary.json` | `83e30f51107c55de1400f1ac777a08c3f34dfa9cdda504a012e089c634525f01` |
| `eval/CACstar14/metrics.csv` | `7125d54d655f3d1fe38927f61619d88efbf8029607bd142a3c7dd451098e1350` |
| `eval/CACstar14/scene_summary.csv` | `7a88cd9f86e8064f8d542d77a31de6dcea801fe848076e63e3d33c0322c87a27` |
| `eval/CACstar14/scg_block_summary.csv` | `a45b1a790df0c4df688af871cfc27b3e2735c77a5ce19a2c176f55ac4352d958` |
| `eval/CACstar14/thick_only/block_confusions.csv` | `eeabb9558fc89bd9dba2248e5bf45256f8341bb8fac82cd31adc6f6a75bc186a` |
| `eval/CACstar14/thick_only/eval_summary.json` | `687c33e1c8a60d4671c01ba235807d1ee81b0888abf8727535e03a771d06f78b` |
| `eval/CACstar14/thick_only/metrics.csv` | `81aff97aad8a04b8ab24c27d697330a6b62ce28b1eb97018333ead65f2127a08` |
| `eval/CACstar14/thick_only/scene_summary.csv` | `99a97b8dadf38efbfaa05d391480dc2b427ee5a6dba1a38ac16c709d4c92bbc6` |
| `eval/CACstar15/block_confusions.csv` | `959feec5b39690701f8ec41ae3ee7f5269c36b6a0436537eacc4437ab0337aff` |
| `eval/CACstar15/cloud_mask_binned_metrics.json` | `71035b284762746d2eb564cd78948309a68c05743188b2e64676689a930da18f` |
| `eval/CACstar15/eval_summary.json` | `88796dbcd2d86997d99ae050150f1750c2f7252c3cb4a7613a8eb3d57372fa58` |
| `eval/CACstar15/metrics.csv` | `5ca11a11d42c3fe9827160c2f9726e3063773b03ddd5e7e80a229f98550b5b06` |
| `eval/CACstar15/scene_summary.csv` | `8262af9affc3fae406ea041f052fbcf6ddf5ac09895df7d60cd614a809b7aec6` |
| `eval/CACstar15/scg_block_summary.csv` | `c908e41be172fa17a509303a240000dc9f941178b64d7d66a122e8b4da34118a` |
| `eval/CACstar15/thick_only/block_confusions.csv` | `742119383d072bb662377f1fb46cca2f7aaeb9b6dc56e344b920c2cec19a5b94` |
| `eval/CACstar15/thick_only/eval_summary.json` | `f84699f95059c506c8794e2182e9a656de45d2e37b1ac1a9c7dc44f1ced6d077` |
| `eval/CACstar15/thick_only/metrics.csv` | `0bfebf4f77558ab09765655214cc086236fdc330f99141c02dcc4f75e1a2e987` |
| `eval/CACstar15/thick_only/scene_summary.csv` | `46af5a2063f99acca32f771f2f76bbe688a3c952f4e0dccc3e52606e98d1a3c2` |
| `eval_meta/eval_run_meta.json` | `eb9a463ba1129a7543d2ff129b2677dffff0e536e1f345a03182f2979f9c62dd` |
| `latency_benchmark.json` | `a21980ba12b331541090717caf0a019cc6f8c2faea0eacb5db3a85b67d3bce86` |
| `ocm_cache/OCM_CACHE_COMPLETE.json` | `dfd9885e3da860f762c25c4e8b42ad2edff4bbaeb1690fac7f5b45ab701af8c4` |
| `ocm_cache/meta/shards.sha256` | `92327fbdc73bb31c20b65a74adb8a669ce7f2e51239aab5bf2ae57efe064f908` |
| `ocm_cache/meta/worker_0.json` | `3ac6030ef5c5a28b9653111c83207eac926f3efce04b2547026bec530ec118d3` |
| `ocm_cache/meta/worker_1.json` | `d6218974c30472960a6f0c79bde1573e28293e9e1f0515d904eedf56e055dc38` |
| `ocm_cache/meta/worker_2.json` | `92dfdb22bc73f00aa4d9828908c355fd07ca36b75b09cc5cf79cd6077104bb04` |
| `ocm_cache/meta/worker_3.json` | `d1aa5d8a927af12e7d4c2a8fc33bfaf6343bfbddc813984459a4877098ae193b` |
| `ocm_cache/ocm_detection_quality.json` | `1feb37fc1283d1eae6d3ece2b32aa75deaae05348efa3dda77e28d73323ebe3e` |
| `ocm_cache/ocm_detection_quality.md` | `78dbfb3800aa94a713917c7ffc0f95b24d0c96001c42ae58ffdeef97d008d379` |
| `ocm_cache/recheck_100_reused_frames.json` | `c5c096ab58d00be2f4c6333e8042d6b0685eb6b029cbb020367b66b4b70eae0c` |
| `ocm_r_summary.csv` | `62736cf57a5a3ec137fee20a9a3fca0a1a6837649ce4df78a1dff54e6726b214` |
| `q01d/audit_100_per_sample.csv` | `d6973a645a3bb04e52e503f6ad8c4c742c198afecce8c2342a2ffffdecb3f7b8` |
| `q01d/audit_100_samples.csv` | `7f43e30943a49a08e35a6250e903ee5095674daed37a219b55d3e9fe88fcddcd` |
| `q01d/omnicloudmask_source_dump.txt` | `b2a407cfef2c2558b90a48f61b23e6d0d657b915404b753f11491b00f59aeb21` |
| `q01d/prep_summary.json` | `b9016a443e0761282cfa270e371a81b88099e95ef76c6bb669ce73c10d68492b` |
| `q01d/q01d_extra_scenarios.json` | `6f946c915e328ec5f5cf9b9be9a82fb8e54b10be1cbdd5460f06babaca842810` |
| `q01d/q01d_extra_scenarios.md` | `16edb4128c51013e06cb7dc2abc7383cab9a42cb1a7da5c1bb9f27e0909073ad` |
| `q01d/q01d_report.json` | `59a782ca6e50542984b65880f4030186750a0c77bbfb380f0d70c46f78e91241` |
| `q01d/q01d_summary.md` | `8b05338735fa8b5fac34d80ad0714c100112326b066973e3e12f1be20a637482` |
| `scripts/bench_ocm_r_latency.py` | `fcd296a8cd27e680490ed1edf4221bb6b9f33297e1ae639f97b9ac5a641086e4` |
| `scripts/eval_ocm_r_v31.py` | `fed9b133e5019678926a7c1a1b2b97fda9dc5266de58ea03ca8382d77cf6fed1` |
| `scripts/make_ocm_r_handoff.py` | `e06ca3ef2da7c80e27214a651b67c7d46014c14f9276cdb7aeec8333da6465ed` |
| `scripts/ocm_v31_common.py` | `4aa6ba94b72971b550705078cf27cafeca3df36b4eb0f0f506989be1e9a9d70b` |
| `scripts/prep_train_subset.py` | `e680579a055000e7f263fdbb970e87e7df5b70c61999b19100d5cef61d341b2f` |
| `scripts/q01d_extra_scenarios.py` | `2de85ee166d889c9d8ff25136d5eb0339a43145582c3bd25a22e2a5cfd05c209` |
| `scripts/q01d_ocm_audit.py` | `da782b51c3d58c387e836f1e4dd88099c8d52e8f1c3c11a5acd10e854a091209` |
| `scripts/run_ocm_cache.py` | `d2c4206b8cff7f035bf9a6a1e61554295417d5947b97c8109cc3a6b576a81f94` |

- 交接单：`E10_E11_OCM_R_handoff.md`、`E10_E11_OCM_R_handoff.json`、`ocm_r_summary.csv`
- 运行期检查：eval 样本数 = 19661（=19,661）；每个模型 `block_confusions.csv` 各 13×1,663 = 21,619 行；`scg_block_summary.csv` 各 3×1,663 = 4,989 行；thick-only 全 6 模型同样全量输出。
- 缓存大文件（`ocm_cache/samples/*.npz`，1024 分片）与大权重未回传本地；分片 SHA-256 清单在 `ocm_cache/meta/shards.sha256`。

