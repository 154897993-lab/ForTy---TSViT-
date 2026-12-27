# v7.2 联调数据接口

S3 根目录为 `s3://paper1-forty-20261125-7a4c/forty_v1/v72-staging-20261130/`。样本在训练和验证分片 TAR 中，每个 TAR 成员是一条样本的 NPZ。

| 附件 | 用途 |
|---|---|
| `train_3k_DRAFT.csv` | 3,000 条官方训练集候选，用于 200 步联调 |
| `val_2000_DRAFT.csv` | 2,000 条官方验证集候选，可用于对接验证入口 |
| `norm_stats.json` | S3 `manifests/norm_stats_train160k_staging.json` 的原始字节，仅本地交接文件名调整 |
| `staging_acceptance.json` | 全量训练和验证的 S3 暂存验收及索引产物哈希 |
| `v72_cpu_data_acceptance_20261130.json` | 清单行数、官方切分、哈希及真实样本的独立 CPU 核验 |

## 清单与 NPZ

- `sample_id` 是样本 ID，`split` 为 `train` 或 `validation`。用 `archive_key` 找桶里的 TAR，再用 `archive_member` 找 TAR 内 NPZ。CSV 的 `byte_offset` 是原 TFRecord 的位置。
- NPZ 中 `s2` 为 float32 `[4, 128, 128, 10]`，已缩放和裁剪到 `[0,1]`，读取后无需再次除以 10000。`observation_mask`（O）同形。`valid_pixel_mask`（V）与 `labels` 为 `[128,128]`。标签保留 ForTy 原始编码，0 为 UNK，1–8 为有效类别。
- `norm_stats.json` 的 `mean / std / count` 为 `[4,10]`，只用官方训练集的 O=1 观测聚合。按季节和波段做 Z-score 后，将 O=0 的元素设为 0。损失和指标用 V 排除无效像元。
- 两份候选清单和这份全训练池归一化统计可先对接 CPU。开跑记录中请明确本次实际使用的清单、统计文件和哈希。ForTy 官方 test 继续封存。
