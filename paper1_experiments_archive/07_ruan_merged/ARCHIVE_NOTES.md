# 07_ruan_merged 归档与无损压缩说明

本目录归档自阮业诚第四批交付 `P1_Ruan_Merged/`（原始 38,714 个文件 / 726.42 MB），保留全部核心迁移结果、实验文档、代码、日志、图表及汇总表。

## 目录与存储策略

- **`07_ruan_transfer/`**：**字节级原样保留**（506 个文件，30.13 MB），未对内部任何文件二次压缩，可直接运行 `python 07_ruan_transfer/scripts/check_data.py` 与 `recheck_fr.py` 完成全量校验。
- **`02_迁移与探索/indexed/`**：原始 35,585 个小文件（259.31 MB）已无损打包为确定性 gzip tar 包（`mtime=0`，compresslevel=9）：
  - 完整 `indexed.tar.gz`（45.60 MB，SHA-256: `ceaf4e5c2a94942a2db72743d32430cee287b8c706c4889014065474ed9034b7`）因超过 45 MB 按 40 MB 拆分为：
    - `02_迁移与探索/indexed.tar.gz.part00`（40.00 MB，SHA-256: `cfece45f1b6c77b4d25beb3838920b18508767a3d3e87cd491c894e15964ce18`）
    - `02_迁移与探索/indexed.tar.gz.part01`（5.60 MB，SHA-256: `75d496519f8226c1fa1e13f83b1056b27fee95fff30166049caaf7288a1b41ad`）
  - 还原命令（Linux/macOS）：`cat 02_迁移与探索/indexed.tar.gz.part* | tar -xzf - -C 02_迁移与探索/`
  - 还原命令（PowerShell）：`cmd /c copy /b 02_迁移与探索\indexed.tar.gz.part* 02_迁移与探索\indexed.tar.gz; tar -xzf 02_迁移与探索\indexed.tar.gz -C 02_迁移与探索\`
- **其余 ≥ 1 MB 文本/表格/日志/JSON 文件**（不含 `07_ruan_transfer/` 与 `02_迁移与探索/indexed/`）：共 58 份已无损 gzip 压缩为 `.gz`（228.06 MB → 45.42 MB），例如根级 `SHA256SUMS.txt.gz`、`01_索引/文件来源.csv.gz`、`eu_meta.jsonl.gz`、`block_confusions.csv.gz` 等。
- **其余 < 1 MB 文件**：共 2,560 个，原样复制。

## 已排除的超大原始清单与封存测试清单（共 5 份）

遵循 [`../README.md`](../README.md) 策略，排除以下原始全量/20k 清单与封存测试清单（原始字节与 SHA-256 留痕）：

| 原始路径 | 大小 (MB) | SHA-256 |
|---|---:|---|
| `03_历史实验/indexed/d2424f23b4b79a92_test_20148_manifest.csv` | 4.73 | `d2424f23b4b79a92b355d451f55c5675ef190d1b97ac4281dd357ff39aa5ac44` |
| `03_历史实验/indexed/f854b2e2c65461ce_train_20k.csv` | 5.33 | `f854b2e2c65461cec2f043d57249310fae7cd681a6c70a12dd592a4e90af9229` |
| `03_历史实验/ruan_work_20261124/AWS数据准备/Step1收尾_20261130/_source/train_manifest.csv` | 42.68 | `aa0adf990bd9f1fed917202e781b996ac98451fa9da7d9463dc51f5abe79270e` |
| `03_历史实验/ruan_work_20261124/AWS数据准备/Step1收尾_20261130/_source/validation_manifest.csv` | 5.48 | `9e9f41aa8b3777654bf44f20ea3abecd3e509706541ea4ed33e8caef7ed24ac3` |
| `03_历史实验/ruan_work_20261124/AWS数据准备/v72_train_metadata_部分_勿用于正式抽样.csv` | 6.10 | `faa52b5f45802a1f24534912acb8317f7d501a0b832fa402a5bd2ce4b9ef8db0` |

## 本次 `.gz` 压缩文件清单（前 10 大）

| 压缩路径 | 原始 MB | 压缩 MB | 原始 SHA-256 |
|---|---:|---:|---|
| `02_迁移与探索/外部森林迁移调研/ign_pairs/eu_meta.jsonl.gz` | 17.96 | 2.03 | `ddfe2e5bc7142bb62bfaab7089092652e6b952f29b5a1b98858cfe2ae38802a9` |
| `01_索引/文件来源.csv.gz` | 15.43 | 2.97 | `1f8887e9a0f9f58d6fc05fb1a0d504aa3dcee78c86b68e27195b677bf76ffe5a` |
| `02_迁移与探索/外部森林迁移调研/ign_pairs/eu.json.gz` | 5.88 | 0.51 | `b1ef5c290f51cc1fb67e155346e8c3848dfdf0a016725af6daf1b030fa98ef10` |
| `03_历史实验/indexed/c59542723f4d80b4_block_confusions.csv.gz` | 5.33 | 1.02 | `c59542723f4d80b482684184923c36a4845895ada6b2881ad8f824d7e0bc89f3` |
| `03_历史实验/indexed/a26b333177d7ac37_block_confusions.csv.gz` | 5.33 | 1.02 | `a26b333177d7ac3720168ecfdb7982140f93f90b31ecb48ebdd2418f3e4bef1f` |
| `03_历史实验/indexed/3c6491e49e356500_block_confusions.csv.gz` | 5.33 | 1.03 | `3c6491e49e3565000a720a2eb3952a93d61b7e9894ebc49614c3274d3d93eb9f` |
| `03_历史实验/indexed/5319d7f139bb0e2b_block_confusions.csv.gz` | 5.33 | 1.02 | `5319d7f139bb0e2b6aa703233a6b4e8f315547cbc184104a01ae7de73609812f` |
| `03_历史实验/indexed/7c30de251e04b42f_block_confusions.csv.gz` | 5.33 | 1.04 | `7c30de251e04b42f8b191cd971d888f00a82fd20372e10b15c8f25010630b4b6` |
| `03_历史实验/indexed/907244c448a25c40_block_confusions.csv.gz` | 5.32 | 1.02 | `907244c448a25c408377e306ec57a3ffc2f88aebeb0ce0127489eac63eb31461` |
| `03_历史实验/indexed/77f8b3c0a198fa29_block_confusions.csv.gz` | 5.32 | 1.03 | `77f8b3c0a198fa293ee42975bff390df144987c308c5c39b0ed15705c12e91fe` |

> 完整 58 份 `.gz` 与 5 份排除项原始/压缩 SHA-256 对照见同目录 [`ARCHIVE_TRANSFORM_MANIFEST.csv`](ARCHIVE_TRANSFORM_MANIFEST.csv)。

## 注记

- `00_请先读.md` 为原包自带说明，其中提到的“请勿直接公开”指原包内含内部路径/云对象定位与历史脚本；本目录沿用 `paper1_experiments_archive/` 的脱敏与排除原则，已确认无密钥/凭证/模型权重/影像缓存。
- `04_论文数据与补证/P1_JAG_LaTeX_v16/data/table02_official_test.csv` 为原包中 266 字节的论文汇总表（`00_请先读.md` 标注“既有终测表仅归档，未打开封存测试集”）。
