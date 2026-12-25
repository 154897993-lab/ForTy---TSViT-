# Q01e 报告：Block C 统一效率、云掩膜分箱与空间块配对 Bootstrap 95% CI

- 生成日期（UTC）：2026-12-19T09:38:52Z；主机：ip-172-31-29-120
- 合规：`split=validation`、`official_test_accessed=false`、`test_20148_accessed=false`、`pastis_test_accessed=false`
- 硬件：NVIDIA A10G（24GB），PyTorch 2.13.0+cu126
- 口径：全量 `val_19661` 标准 F；云掩膜分箱 `S1+S2+S3 × 3 cloud seeds` pooled，真值云掩膜 `M_pix=max over 4 seasons`，仅 `V==1` 像素；bootstrap 2,000 次空间块重采样（1,663 块，seed 20261219）。

## 一、Block C 端到端效率与显存（A10G）

测量协议：预热 20 次 + `torch.cuda.synchronize()` 计时 100 个瓦片；batch=1 P50/P95 ms；batch=32 吞吐（3 次预热 + 10 次重复）；峰值显存取 batch=32 阶段 `reset_peak_memory_stats()` 后的 allocated/reserved。ForestUNet 系严格 float32（TF32 关），TSViT patch=8 按规范 BF16 autocast；FLOPs 用 `torch.utils.flop_counter.FlopCounterMode`（batch=1 单次前向）。

| 管线 / 方法 | Params (M) | FLOPs (G) | 前向次数/瓦片 | batch=1 P50 (ms) | P95 (ms) | batch=32 吞吐 (tiles/s) | 峰值显存 alloc (MB) | reserved (MB) | 来源/说明 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| forestunet (A/DualSup/DualSup-Matched/Cloud-JSD/MT-sup ref) | 1.9695 | 1.9294 | 1 | 1.85 | 1.90 | 2566.1 | 401.6 | 464.0 | Q01e measured on A10G |
| ForestUNetDualBN (Cloud Dual-BN E01/E02, clean_bn main) | 1.9725 | 1.9294 | 1 | 1.90 | 1.95 | 2566.2 | 434.5 | 532.0 | Q01e measured on A10G |
| TSViTSeasonDense (TSViT-A/DualSup/CAC-LN, patch=8 BF16) | 1.1821 | 6.7193 | 1 | 5.90 | 5.98 | 814.7 | 876.6 | 1320.0 | Q01e measured on A10G |
| pure_A (E10/E11 benchmark) | 1.9695 | 1.9294 | 1 | 1.88 | 1.92 | 2567.7 | 474.8 | 542.0 | E10/E11 latency_benchmark.json (reused) |
| pure_CACstar (E10/E11 benchmark) | 1.9695 | 1.9294 | 1 | 1.87 | 1.92 | 2568.3 | 474.8 | 542.0 | E10/E11 latency_benchmark.json (reused) |
| oracle_R_A (E10/E11 benchmark) | 1.9695 | 1.9294 | 1 | 19.80 | 20.18 | 50.4 | 553.9 | 638.0 | E10/E11 latency_benchmark.json (reused) |
| ocm_R_A (E10) | 16.3707 | — | 5 | 48.17 | 48.66 | 36.9 | 553.9 | 662.0 | E10/E11 latency_benchmark.json (reused) |
| oracle_R_CACstar (E10/E11 benchmark) | 1.9695 | 1.9294 | 1 | 19.54 | 19.77 | 52.1 | 554.8 | 636.0 | E10/E11 latency_benchmark.json (reused) |
| ocm_R_CACstar (E11) | 16.3707 | — | 5 | 48.07 | 48.57 | 36.9 | 553.9 | 662.0 | E10/E11 latency_benchmark.json (reused) |
| TENT-Episodic-PostUpdate (E13, bs=32) | 1.9695 | 3.8588 | 2 | — | — | 644.3 | 948.0 | 1356.0 | Q01b q01b_report.json (same A10G, reused)；bs=32 单步 P50=49.68 ms / P95=49.79 ms，batch=1 N/A |
| U-TILISE-10B + A (E12) | — | — | — | — | — | — | — | — | **BLOCKED_MISSING_ASSETS**：E12 not run: A_20k seed13 best.pt missing (checked S3/local/historical); U-TILISE-10B adaptation/training not executed. No efficiency numbers fabricated. |

说明：
- **Cloud-JSD (E03)** 与 **MT-sup (E04)** 推理与 ForestUNet 完全相同（单次前向、共享 BN），E03/E04 权重位于已关机的 B/C 机 NVMe，未在 A 机重复保存；因此其效率采用同一 ForestUNet 参考行（A13 权重）测量；DualSup / DualSup-Matched (E05/E06) 同。
- **TSViT-A / TSViT-DualSup / TSViT-CAC-LN (E07–E09)** 共享同一 `TSViTSeasonDense patch=8` 推理图，表中以 E07 epoch_23 权重在 BF16 autocast 下测量；E07 checkpoint SHA `2d6e7fe4…`。
- **TENT-Episodic-PostUpdate (E13)** 复用 Q01b 同机实测（A13，bs=32，2 次前向 + 1 次反向；batch=1 对 episodic batch-stat BN 不适用）；FLOPs 为 2×单次前向，未计 backward。
- **E10/E11** 行直接复用 `ext_v31_ocm_r/latency_benchmark.json`（同 A10G，预热 20 + 100 瓦片）；OCM 行为 4 次 OCM 检测 + 1 次分割 = 5 次前向调用（神经前向 9 次）。
- **U-TILISE-10B + A (E12)**：`BLOCKED_MISSING_ASSETS`，`A_20k seed13 best.pt` 缺失且 E12 未执行；不编造效率数值。

## 二、Block A/B/C 验证表汇总（全量 val_19661，Headline forest macro F1，%）

| Block | 方法 | 预算 | n seeds | S0 | S1 | S2 | S3 | F_cloud | SCG | Planted F1 (F_cloud) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A1 | A (pure, legacy) | 160k | 3 | 70.101 ± 0.066 | 53.506 ± 2.683 | 36.331 ± 5.282 | 47.386 ± 2.253 | 45.741 ± 3.376 | — | 27.108 ± 2.010 |
| A1 | CAC* (pure, legacy) | 160k | 3 | 70.166 ± 0.322 | 69.650 ± 0.202 | 68.922 ± 0.055 | 68.888 ± 0.146 | 69.153 ± 0.105 | — | 54.061 ± 0.641 |
| A1 | Cloud Dual-BN | 160k | 1 | 70.312 | 69.551 | 68.719 | 68.644 | 68.971 | 65.100 | 54.052 |
| A1 | Cloud Dual-BN | 20k | 3 | 62.602 ± 0.448 | 60.976 ± 0.196 | 58.987 ± 0.247 | 59.392 ± 0.045 | 59.785 ± 0.029 | 55.698 ± 1.789 | 38.043 ± 1.390 |
| A1 | Cloud-JSD | 20k | 3 | 61.496 ± 0.509 | 60.863 ± 0.435 | 60.083 ± 0.331 | 59.940 ± 0.200 | 60.295 ± 0.306 | 57.704 ± 1.007 | 38.311 ± 0.742 |
| A1 | DualSup-Matched | 160k | 3 | 70.160 ± 0.555 | 69.750 ± 0.599 | 69.285 ± 0.655 | 69.228 ± 0.679 | 69.421 ± 0.644 | 65.129 ± 1.529 | 54.451 ± 1.457 |
| A1 | G (legacy) | 160k | 2 | 70.041 ± 0.067 | 60.493 ± 0.421 | 48.125 ± 0.519 | 52.141 ± 0.466 | 53.586 ± 0.469 | — | 35.771 ± 2.416 |
| A1 | MT-sup | 20k | 3 | 61.125 ± 1.371 | 59.991 ± 1.163 | 58.594 ± 0.917 | 59.037 ± 0.944 | 59.207 ± 1.005 | 55.080 ± 2.639 | 39.306 ± 3.241 |
| A2 | TSViT-A | 20k | 1 | 65.093 | 55.994 | 47.902 | 52.844 | 52.247 | 50.898 | 31.325 |
| A2 | TSViT-CAC-LN | 20k | 3 | 65.960 ± 0.287 | 65.518 ± 0.355 | 64.981 ± 0.322 | 65.221 ± 0.299 | 65.240 ± 0.322 | 64.296 ± 0.435 | 51.360 ± 0.179 |
| A2 | TSViT-DualSup | 20k | 3 | 65.458 ± 0.352 | 65.111 ± 0.357 | 64.463 ± 0.295 | 64.617 ± 0.384 | 64.730 ± 0.344 | 63.901 ± 0.287 | 50.240 ± 0.365 |
| B1 | OCM-R + A (E10) | 160k | 3 | 69.527 ± 0.121 | 57.214 ± 1.701 | 43.636 ± 3.362 | 52.048 ± 1.385 | 50.966 ± 2.108 | 58.861 ± 0.912 | 33.622 ± 1.092 |
| B1 | OCM-R + CAC* (E11) | 160k | 3 | 69.660 ± 0.363 | 68.610 ± 0.402 | 66.983 ± 0.439 | 66.940 ± 0.390 | 67.511 ± 0.408 | 65.185 ± 0.610 | 51.290 ± 1.317 |
| B1 | Oracle-R + A (legacy) | 160k | 3 | 70.101 ± 0.066 | 66.401 ± 0.350 | 60.878 ± 1.044 | 63.109 ± 0.820 | 63.463 ± 0.737 | — | 48.649 ± 0.806 |
| B2 | BN-only + A | 160k | 3 | 68.035 ± 0.246 | 53.729 ± 1.817 | 43.306 ± 2.546 | 44.897 ± 1.089 | 47.311 ± 1.793 | 45.415 ± 3.006 | 31.822 ± 1.927 |
| B2 | TENT-PostUpdate + A | 160k | 3 | 68.037 ± 0.246 | 53.729 ± 1.816 | 43.309 ± 2.544 | 44.897 ± 1.088 | 47.312 ± 1.792 | 45.418 ± 3.006 | 31.813 ± 1.924 |

- 注：legacy `A`/`G`/`CAC*`/`Oracle-R+A` 旧评测无 SCG 汇总，SCG 列留空；`G` 仅有 seed14/15。
- **E14 PASTIS TENT-Norm（5 折 val，mIoU / macro F1 %，独立表）**：
  - clean：BN-only 0-step mIoU 49.511±1.079，macro F1 62.239±1.160；TENT-Norm post mIoU 49.512±1.078，macro F1 62.240±1.159。
  - cloud：BN-only 0-step mIoU 7.448±0.582，macro F1 12.900±0.812；TENT-Norm post mIoU 7.450±0.582，macro F1 12.902±0.811。
- **缺失/阻塞**：`E06 DualSup-Matched 20k`（缺 DualSup-20k 权重）与 `E12 U-TILISE-10B + A`（缺 A_20k seed13 权重，未执行）未进入本表。

## 三、云掩膜四分箱指标（S1+S2+S3 × 3 seeds pooled，V==1）

### Forest macro F1 (%)

| Block | 方法 | 预算 | n seeds | M ≤ 0.1 | 0.1 < M ≤ 0.5 | 0.5 < M ≤ 0.9 | M > 0.9 |
|---|---|---|---:|---:|---:|---:|---:|
| A1 | Cloud Dual-BN | 160k | 1 | 69.607 | 68.998 | 68.752 | 68.388 |
| A1 | Cloud Dual-BN | 20k | 3 | 61.351 ± 0.387 | 59.878 ± 0.065 | 59.196 ± 0.241 | 58.343 ± 0.344 |
| A1 | Cloud-JSD | 20k | 3 | 60.888 ± 0.272 | 60.623 ± 0.389 | 60.247 ± 0.339 | 59.587 ± 0.327 |
| A1 | DualSup-Matched | 160k | 3 | 69.797 ± 0.562 | 69.535 ± 0.584 | 69.363 ± 0.645 | 69.015 ± 0.754 |
| A1 | MT-sup | 20k | 3 | 60.436 ± 1.124 | 59.674 ± 0.880 | 59.011 ± 0.921 | 57.841 ± 0.973 |
| A2 | TSViT-A | 20k | 1 | 59.384 | 52.504 | 48.088 | 45.529 |
| A2 | TSViT-CAC-LN | 20k | 3 | 65.724 ± 0.319 | 65.192 ± 0.364 | 65.057 ± 0.339 | 64.827 ± 0.305 |
| A2 | TSViT-DualSup | 20k | 3 | 65.293 ± 0.323 | 64.684 ± 0.379 | 64.529 ± 0.380 | 64.241 ± 0.344 |
| B1 | OCM-R + A (E10) | 160k | 3 | 65.071 ± 0.474 | 58.729 ± 0.678 | 48.748 ± 2.958 | 27.039 ± 7.720 |
| B1 | OCM-R + CAC* (E11) | 160k | 3 | 68.629 ± 0.473 | 67.709 ± 0.495 | 67.055 ± 0.475 | 66.452 ± 0.281 |
| B2 | BN-only + A | 160k | 3 | 58.418 ± 0.599 | 54.775 ± 1.133 | 42.195 ± 2.988 | 27.863 ± 4.899 |
| B2 | TENT-PostUpdate + A | 160k | 3 | 58.423 ± 0.599 | 54.775 ± 1.133 | 42.191 ± 2.987 | 27.863 ± 4.897 |

### Planted F1 (%)

| Block | 方法 | 预算 | n seeds | M ≤ 0.1 | 0.1 < M ≤ 0.5 | 0.5 < M ≤ 0.9 | M > 0.9 |
|---|---|---|---:|---:|---:|---:|---:|
| A1 | Cloud Dual-BN | 160k | 1 | 54.732 | 54.227 | 53.960 | 53.333 |
| A1 | Cloud Dual-BN | 20k | 3 | 39.954 ± 1.235 | 38.575 ± 1.114 | 37.756 ± 1.634 | 36.006 ± 2.155 |
| A1 | Cloud-JSD | 20k | 3 | 38.828 ± 1.019 | 38.895 ± 1.058 | 38.544 ± 0.688 | 37.498 ± 0.739 |
| A1 | DualSup-Matched | 160k | 3 | 54.966 ± 1.297 | 54.626 ± 1.329 | 54.426 ± 1.432 | 53.869 ± 1.683 |
| A1 | MT-sup | 20k | 3 | 40.968 ± 3.270 | 40.183 ± 2.734 | 39.220 ± 3.066 | 37.303 ± 3.512 |
| A2 | TSViT-A | 20k | 1 | 38.846 | 30.450 | 26.679 | 24.936 |
| A2 | TSViT-CAC-LN | 20k | 3 | 51.913 ± 0.198 | 51.279 ± 0.235 | 51.154 ± 0.186 | 50.898 ± 0.182 |
| A2 | TSViT-DualSup | 20k | 3 | 50.859 ± 0.388 | 50.193 ± 0.428 | 50.070 ± 0.413 | 49.684 ± 0.306 |
| B1 | OCM-R + A (E10) | 160k | 3 | 46.116 ± 1.509 | 39.605 ± 1.026 | 32.431 ± 1.540 | 15.402 ± 4.111 |
| B1 | OCM-R + CAC* (E11) | 160k | 3 | 52.491 ± 1.190 | 51.744 ± 1.275 | 51.062 ± 1.470 | 49.998 ± 1.487 |
| B2 | BN-only + A | 160k | 3 | 43.215 ± 1.404 | 36.896 ± 1.336 | 26.770 ± 2.498 | 14.903 ± 2.772 |
| B2 | TENT-PostUpdate + A | 160k | 3 | 43.213 ± 1.403 | 36.888 ± 1.339 | 26.752 ± 2.495 | 14.888 ± 2.766 |

- 完整 4 指标（forest_macro_f1 / miou / planted_f1 / planted_iou）× 4 箱 × 每 seed 见 `q01e_binned_summary.csv` 与 `q01e_binned_by_seed.csv`。

## 四、空间块配对 Bootstrap 95% CI（2,000 次重采样，1,663 空间块）

协议：对每对方法按同一组空间块（1,663 个 1° 块）有放回重采样 2,000 次（同一重采样同时用于两方法与配对种子），对每个重采样由混淆矩阵求和重算指标；`F_cloud` 为 9 个云场景指标均值，`SCG` 为 3 个 SCG 种子均值；输出 observed effect（pp）与 percentile 95% CI。

### forest_macro_f1（pp）：S0 / F_cloud / SCG

| 对比 | Block | Scene | 效应 (pp) | 95% CI 下界 | 95% CI 上界 | n seed pairs |
|---|---|---|---:|---:|---:|---:|
| TSViT-CAC-LN - TSViT-DualSup (paired seeds 13/14/15) | A2 | S0 | +0.5021 | +0.1367 | +0.8636 | 3 |
| TSViT-CAC-LN - TSViT-DualSup (paired seeds 13/14/15) | A2 | F_cloud | +0.5100 | +0.1791 | +0.8577 | 3 |
| TSViT-CAC-LN - TSViT-DualSup (paired seeds 13/14/15) | A2 | SCG | +0.3950 | +0.1128 | +0.6936 | 3 |
| Cloud Dual-BN 160k - DualSup-Matched 160k (seed13) | A1 | S0 | -0.2432 | -0.5536 | +0.0497 | 1 |
| Cloud Dual-BN 160k - DualSup-Matched 160k (seed13) | A1 | F_cloud | -0.8701 | -1.2965 | -0.4920 | 1 |
| Cloud Dual-BN 160k - DualSup-Matched 160k (seed13) | A1 | SCG | -0.7720 | -1.6257 | -0.0777 | 1 |
| Cloud Dual-BN - Cloud-JSD (20k paired seeds) | A1 | S0 | +1.1063 | +0.8012 | +1.4211 | 3 |
| Cloud Dual-BN - Cloud-JSD (20k paired seeds) | A1 | F_cloud | -0.5101 | -0.8362 | -0.1685 | 3 |
| Cloud Dual-BN - Cloud-JSD (20k paired seeds) | A1 | SCG | -2.0058 | -2.3862 | -1.6362 | 3 |
| Cloud Dual-BN - MT-sup (20k paired seeds) | A1 | S0 | +1.4770 | +0.8543 | +2.0878 | 3 |
| Cloud Dual-BN - MT-sup (20k paired seeds) | A1 | F_cloud | +0.5778 | -0.0159 | +1.1462 | 3 |
| Cloud Dual-BN - MT-sup (20k paired seeds) | A1 | SCG | +0.6181 | -0.0281 | +1.2680 | 3 |
| Cloud-JSD - MT-sup (20k paired seeds) | A1 | S0 | +0.3706 | -0.2332 | +0.9518 | 3 |
| Cloud-JSD - MT-sup (20k paired seeds) | A1 | F_cloud | +1.0879 | +0.5522 | +1.6099 | 3 |
| Cloud-JSD - MT-sup (20k paired seeds) | A1 | SCG | +2.6239 | +2.0004 | +3.2489 | 3 |
| TENT-PostUpdate - BN-only (A13-15 paired) | B2 | S0 | +0.0024 | +0.0008 | +0.0039 | 3 |
| TENT-PostUpdate - BN-only (A13-15 paired) | B2 | F_cloud | +0.0012 | -0.0002 | +0.0027 | 3 |
| TENT-PostUpdate - BN-only (A13-15 paired) | B2 | SCG | +0.0030 | +0.0016 | +0.0046 | 3 |
| OCM-R+A - Oracle-R+A (A13-15 paired) | B1 | S0 | -0.5747 | -0.7517 | -0.4090 | 3 |
| OCM-R+A - Oracle-R+A (A13-15 paired) | B1 | F_cloud | -12.4972 | -13.2125 | -11.7099 | 3 |
| OCM-R+CAC* (E11) - OCM-R+A (E10) (paired) | B1 | S0 | +0.1333 | -0.1423 | +0.3916 | 3 |
| OCM-R+CAC* (E11) - OCM-R+A (E10) (paired) | B1 | F_cloud | +16.5454 | +15.7694 | +17.3137 | 3 |
| OCM-R+CAC* (E11) - OCM-R+A (E10) (paired) | B1 | SCG | +6.3238 | +5.7986 | +6.8148 | 3 |
| OCM-R+A - pure A (paired) | B1 | S0 | -0.5748 | -0.7517 | -0.4091 | 3 |
| OCM-R+A - pure A (paired) | B1 | F_cloud | +5.2250 | +4.8986 | +5.5407 | 3 |
| Cloud Dual-BN 160k - pure A (seed13) | A1 | S0 | +0.2799 | -0.2531 | +0.8010 | 1 |
| Cloud Dual-BN 160k - pure A (seed13) | A1 | F_cloud | +23.3716 | +22.3772 | +24.3407 | 1 |
| TSViT-DualSup - TSViT-A (seed13) | A2 | S0 | +0.1890 | -0.8367 | +1.0043 | 1 |
| TSViT-DualSup - TSViT-A (seed13) | A2 | F_cloud | +12.5092 | +11.2552 | +13.8180 | 1 |
| TSViT-DualSup - TSViT-A (seed13) | A2 | SCG | +13.0573 | +11.7320 | +14.4238 | 1 |
| TSViT-CAC-LN - TSViT-A (seed13) | A2 | S0 | +0.5535 | -0.3337 | +1.3337 | 1 |
| TSViT-CAC-LN - TSViT-A (seed13) | A2 | F_cloud | +12.6900 | +11.5388 | +13.9624 | 1 |
| TSViT-CAC-LN - TSViT-A (seed13) | A2 | SCG | +13.0654 | +11.8378 | +14.3869 | 1 |

### planted_f1（pp）：S0 / F_cloud / SCG

| 对比 | Block | Scene | 效应 (pp) | 95% CI 下界 | 95% CI 上界 | n seed pairs |
|---|---|---|---:|---:|---:|---:|
| TSViT-CAC-LN - TSViT-DualSup (paired seeds 13/14/15) | A2 | S0 | +1.0330 | +0.3874 | +1.6805 | 3 |
| TSViT-CAC-LN - TSViT-DualSup (paired seeds 13/14/15) | A2 | F_cloud | +1.1209 | +0.4956 | +1.7654 | 3 |
| TSViT-CAC-LN - TSViT-DualSup (paired seeds 13/14/15) | A2 | SCG | +0.7468 | +0.2387 | +1.2887 | 3 |
| Cloud Dual-BN 160k - DualSup-Matched 160k (seed13) | A1 | S0 | -0.8690 | -1.4061 | -0.3293 | 1 |
| Cloud Dual-BN 160k - DualSup-Matched 160k (seed13) | A1 | F_cloud | -1.5320 | -2.3102 | -0.8362 | 1 |
| Cloud Dual-BN 160k - DualSup-Matched 160k (seed13) | A1 | SCG | -0.9210 | -2.8373 | +0.5596 | 1 |
| Cloud Dual-BN - Cloud-JSD (20k paired seeds) | A1 | S0 | +2.3748 | +1.7056 | +3.1013 | 3 |
| Cloud Dual-BN - Cloud-JSD (20k paired seeds) | A1 | F_cloud | -0.2685 | -0.9636 | +0.4169 | 3 |
| Cloud Dual-BN - Cloud-JSD (20k paired seeds) | A1 | SCG | -4.1486 | -4.9612 | -3.3781 | 3 |
| Cloud Dual-BN - MT-sup (20k paired seeds) | A1 | S0 | -0.1085 | -1.1725 | +0.9150 | 3 |
| Cloud Dual-BN - MT-sup (20k paired seeds) | A1 | F_cloud | -1.2632 | -2.2114 | -0.2792 | 3 |
| Cloud Dual-BN - MT-sup (20k paired seeds) | A1 | SCG | -3.4749 | -4.3531 | -2.5872 | 3 |
| Cloud-JSD - MT-sup (20k paired seeds) | A1 | S0 | -2.4833 | -3.5092 | -1.5487 | 3 |
| Cloud-JSD - MT-sup (20k paired seeds) | A1 | F_cloud | -0.9947 | -1.8714 | -0.1960 | 3 |
| Cloud-JSD - MT-sup (20k paired seeds) | A1 | SCG | +0.6737 | -0.3152 | +1.6294 | 3 |
| TENT-PostUpdate - BN-only (A13-15 paired) | B2 | S0 | -0.0036 | -0.0072 | +0.0001 | 3 |
| TENT-PostUpdate - BN-only (A13-15 paired) | B2 | F_cloud | -0.0085 | -0.0103 | -0.0066 | 3 |
| TENT-PostUpdate - BN-only (A13-15 paired) | B2 | SCG | -0.0053 | -0.0073 | -0.0032 | 3 |
| OCM-R+A - Oracle-R+A (A13-15 paired) | B1 | S0 | -0.7525 | -1.1073 | -0.4164 | 3 |
| OCM-R+A - Oracle-R+A (A13-15 paired) | B1 | F_cloud | -15.0278 | -16.2859 | -13.8227 | 3 |
| OCM-R+CAC* (E11) - OCM-R+A (E10) (paired) | B1 | S0 | -0.1385 | -0.7314 | +0.4076 | 3 |
| OCM-R+CAC* (E11) - OCM-R+A (E10) (paired) | B1 | F_cloud | +17.6681 | +16.5588 | +18.7395 | 3 |
| OCM-R+CAC* (E11) - OCM-R+A (E10) (paired) | B1 | SCG | +6.9112 | +5.9952 | +7.8260 | 3 |
| OCM-R+A - pure A (paired) | B1 | S0 | -0.7527 | -1.1076 | -0.4167 | 3 |
| OCM-R+A - pure A (paired) | B1 | F_cloud | +6.5138 | +5.7505 | +7.2708 | 3 |
| Cloud Dual-BN 160k - pure A (seed13) | A1 | S0 | +0.1934 | -0.8292 | +1.2638 | 1 |
| Cloud Dual-BN 160k - pure A (seed13) | A1 | F_cloud | +25.9579 | +24.2642 | +27.6378 | 1 |
| TSViT-DualSup - TSViT-A (seed13) | A2 | S0 | -0.7835 | -2.8250 | +0.7696 | 1 |
| TSViT-DualSup - TSViT-A (seed13) | A2 | F_cloud | +18.7398 | +16.8086 | +20.4799 | 1 |
| TSViT-DualSup - TSViT-A (seed13) | A2 | SCG | +19.6782 | +17.6009 | +21.5926 | 1 |
| TSViT-CAC-LN - TSViT-A (seed13) | A2 | S0 | +0.4013 | -1.3634 | +1.8579 | 1 |
| TSViT-CAC-LN - TSViT-A (seed13) | A2 | F_cloud | +19.8376 | +17.8157 | +21.7783 | 1 |
| TSViT-CAC-LN - TSViT-A (seed13) | A2 | SCG | +20.1764 | +18.0997 | +22.0852 | 1 |

- 全部场景（S1/S2/S3 亦已计算）与全部 138 行见 `q01e_bootstrap_ci.csv` / `.json`。
- `E11 OCM-R+CAC* − pure CAC*` 与 `E05 DualSup-Matched − pure CAC*` 因旧版 CAC* 评测目录仅含 `eval_summary.json`/`scene_summary.csv`、无 `block_confusions.csv`，无法做空间块配对 bootstrap，已跳过（未编造 CI）。

## 五、产物清单与合规

- `q01e_efficiency_benchmark.json` / `q01e_block_c_efficiency.csv`：Block C 效率/FLOPs/显存基准（A 机实测 + E10/E11/Q01b 复用）
- `q01e_block_abc_validation_by_seed.csv` / `q01e_block_abc_summary.csv`：Block A/B/C 验证表（逐 seed 与 mean±SD）
- `q01e_binned_by_seed.csv` / `q01e_binned_summary.csv`：离线真值云掩膜四分箱指标
- `q01e_bootstrap_ci.csv` / `q01e_bootstrap_ci.json`：空间块配对 bootstrap 95% CI（2,000 次）
- `q01e_report.md` / `q01e_report.json`：本报告与机器可读汇总
- 额外补齐：`E07 TSViT-A` 全量 F 评测（`E07/eval/`，选模 epoch 23；原仅有 S0 门禁），使 Block A2 的 TSViT-A 具备完整 S1–S3/SCG、分箱与 block 混淆矩阵。
- 合规：所有输入均为 `validation`（val_19661）且 `official_test_accessed=false`；未访问 `test_20148` 或 PASTIS test；未改任何冻结源码/历史权重。

