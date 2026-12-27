# P1 训练源码与优化器核查

| 论文待核项 | 核查结果 | 证据 |
|---|---|---|
| PASTIS A 组 Fold 1 优化器 | **AdamW，已确认** | 训练入口与配套脚本的 SHA-256 均匹配 S3 原始回执。入口第 131 行显式创建 AdamW。 |
| PASTIS 三组、五折 | **15/15 份训练记录均为 AdamW** | 每份回执均对上训练代码、配套代码、归档记录中的最佳权重哈希、选中轮次与训练轮次。 |
| ForTy CAC 第一阶段 | **三个种子的配置和权重来源已确认，实际运行源码仍待补** | 三份训练摘要、S3 第一阶段评估记录和第二阶段初始化记录中的权重哈希逐一种子相同。尚缺原训练目录的两个源码文件或其独立哈希。 |

本次只读核查 S3 和项目归档，未训练、未重新评测、未打开 ForTy 封存测试集。下面是论文方法部分的依据，不涉及更改实验分数。S3 桶为 `paper1-forty-20261125-7a4c`。

## 1　PASTIS 可直接定稿

建议英文表述

> We trained all three methods on PASTIS using AdamW with a learning rate of 10⁻⁴ and a batch size of two in each of the five folds.

**A 组第 1 折的直接证据**位于 `pastis/fold1-supplement-20261215/A/`。该前缀保存了 `receipt.json`、`history.json`、`best.pt` 和 `last.pt`。回执中没有优化器名称。使用项目的 Fold 1 原始模板，把 A 组启动脚本中的纯晴空改动应用到该模板，并按回执恢复阶段名。所得两份源码与回执逐字节哈希匹配。包内文件名用于归档。

| 核查项 | 结果 |
|---|---|
| `train_a.py` 第 131 行 | `opt = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)` |
| 训练入口 SHA-256 | `8f178e571a2cf0622e13f3f9862b912562ccb144e2afce6ab463956fe4f01666` |
| `train_fold1_smoke.py` SHA-256 | `ff46d5fbfbbc0fdcc4b112bf5ce04067f214fa0a445f9aacbfe0b7e58c7a67e6` |
| `best.pt` 实测 SHA-256 | `c7983707c1395d8f937a293af0d27b9f3cd13e954925bb9218ac4cfdbb318b8b` |
| 训练历史 | 第 75 轮晴空验证集作物 mIoU 最高，第 95 轮结束。学习率 0.0001，批大小 2。 |

服务器端对 A 组 Fold 1 的最佳和最后检查点分别计算了文件哈希，静态读取了优化器元数据。两者均包含相同的训练入口和配套脚本哈希，并记录 `decoupled_weight_decay=True`、`weight_decay=0.01`。优化器类以训练入口为准。其余 14 份核对的是回执与归档表中的权重哈希，没有重新下载所有权重。TENT 在评估阶段使用的优化器与此处的训练设置分开记录。

## 2　ForTy CAC 第一阶段还缺什么

| 训练种子 | 已完成轮次 | 选中轮次 | 训练摘要、评估、后续初始化共同指向的第一阶段权重 SHA-256 前 12 位 |
|---|---:|---:|---|
| 20261113 | 25 | 25 | `040dd4cd13d9` |
| 20261114 | 25 | 25 | `23e44988151e` |
| 20261115 | 25 | 24 | `53b9165c1dda` |

三份训练摘要均记录了 `clean_bn=True`、云视图交叉熵权重 0.2、KL 权重 1.0 和按轮预热 2 轮。S3 启动脚本支持前三项设置。S3 二阶段权重仅在远端读取用于解析元数据的文件头，表中的 SHA-256 对应其中的 `init_ckpt_sha256`。它指向第一阶段最佳权重，不能用来认证 Python 源码。

- 在 `forty_v1/spot-gaohui-20261212/bootstrap/scripts/` 中，`run_pipeline_gaohui.sh` 第 19、344、355 行与 `run_rcac15_v53.sh` 第 4、15、16、26 行指向实际训练路径和参数。该批次的 `spot_s3_backup_loop.sh` 第 6–7 行只同步 `eval`、`scg`、`logs`、`handoff` 四个目录，未包含 `repo`。启动脚本显示源码目录通过机器间 rsync 复制。
- 核查了高辉两批 Spot 归档和检查点前缀的当前对象及可见历史版本，并在项目的 PASTIS 与外部迁移归档中补查脚本。范围见 `CAC/search_scope.json`。未找到可认证的 CAC 第一阶段原件。弗吉尼亚实例上 `ext_v31_ocm_r/repo` 里的副本缺少对应的权重参数，不能替代运行版。
- `CAC/reconstruction_only/` 仅供比对。两份代码来自 [基础提交 55aa0d5](https://github.com/154897993-lab/ForTy---TSViT-/tree/55aa0d506c5998301b301d57e55cf22d6e38e6c5) 和 [Step 2C-1 补丁](https://github.com/154897993-lab/ForTy---TSViT-/blob/9172ff9e1966374de3d2a41422946e4ac72a2fce/paper1_experiments_archive/04_v73_step2c/step2c_v73_2c1/scripts/patch_2c1_repo.py)。未确认这两份还原代码与历史运行文件完全一致，尤其应留意 seed 15 使用的 v53 分支。

**给高辉的核对请求**

> 高辉，PASTIS A 组 Fold 1 已经核实是 AdamW，三组五折都核完了。现在只差 CAC 第一阶段当时实际运行的 `v72_losses.py` 和 `train_v72.py`。能帮我从原训练机或当时备份的 `/home/ubuntu/paper1-v72/step3_160k_gaohui/repo/` 找一下吗？如果 seed 15 的 v53 版本和 13、14 不一样，麻烦分开标一下。如果只有当时记录的两个文件 SHA-256，也可以先发我核对。无需重训。

## 3　包内复核

- `PASTIS/Fold1_A/` 提供与 S3 哈希匹配的两份源码、原训练回执内容、S3 对象摘要和相对 Fold 1 模板的修改对照。`PASTIS/other_templates/` 收录其余 14 份回执对应的源码，共用文件按折存放。
- `PASTIS/source_audit.csv` 可逐折查阅 S3 地址、源码位置、AdamW 行号和哈希。`PASTIS/PASTIS_receipts.csv` 为更新后的独立副本，论文工程保持原样。
- `CAC/stage1_link.csv` 提供三方哈希对照，`CAC/evidence.json` 和 `CAC/s3_script_excerpts.json` 给出来源与相关字段。
- 解压后运行 `python verify_evidence.py` 即可离线核对包内摘要和源码。该脚本不连接 AWS，也不执行训练文件。包内没有数据集、权重或登录凭据。
