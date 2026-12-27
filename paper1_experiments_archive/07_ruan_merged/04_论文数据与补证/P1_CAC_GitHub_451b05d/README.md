# ForTy CAC 第一阶段 · GitHub 代码核验

**两份脚本的接口问题已解决。** 2026-12-26 18:11:07（北京时间），项目 main 分支的 [提交 451b05d](https://github.com/154897993-lab/ForTy---TSViT-/commit/451b05de3e59435cff9961a09dc56d61bf24e8dc) 更新了 `v72_losses.py`。本包的 `github/` 文件夹取自该提交。旧版原件及既往核验记录另行保留。

## 核验结果

1. [训练入口第 765–776 行](https://github.com/154897993-lab/ForTy---TSViT-/blob/451b05de3e59435cff9961a09dc56d61bf24e8dc/train_v72.py#L765-L776) 保持不变，可直接配套使用新版损失接口。[损失函数第 219–233 行](https://github.com/154897993-lab/ForTy---TSViT-/blob/451b05de3e59435cff9961a09dc56d61bf24e8dc/v72_losses.py#L219-L233) 已接收 `cloud_ce_weight` 和 `kl_weight`。[第 312 行](https://github.com/154897993-lab/ForTy---TSViT-/blob/451b05de3e59435cff9961a09dc56d61bf24e8dc/v72_losses.py#L312) 把这两个参数用于 CAC 的总损失。新文件与此前按项目 Step 2C-1 补丁还原的副本逐字节一致。
2. 三份历史训练摘要都记录云视图交叉熵权重 0.2、KL 权重 1、按轮预热 2 轮。因此 CAC 第一阶段按晴空交叉熵加 0.2 倍有云交叉熵，再加方向 KL 项计算。晴空分布在 KL 项中停止梯度。KL 实际系数第 1 轮为 0.5，第 2 轮起为 1。与 v14 方法部分的公式一致。
3. 使用本次提交的源码，在 CPU 上提取训练入口的实际损失调用，用合成张量独立复核损失及梯度。三个种子编号各测 CAC 第 1、2、25 轮的系数、关 KL、DualSup 等权对照，共 15/15 通过。最大损失绝对误差 4.77e-07，最大梯度绝对误差 2.79e-09。未训练、未重新评测、未读取封存测试样本。

## 证据边界

本次提交只修改了损失文件，未新增历史逐步训练日志。可以确认当前代码与记录的参数及论文公式相符。历史权重哈希不能代替源文件哈希，因此无法单凭此提交确认三个种子训练时加载的文件与当前文件逐字节一致。

| GitHub 原文件 | SHA-256 |
|---|---|
| train_v72.py | `2f05c194e726eb4effd1f255b8f35718e5c1c561cd727d216a72933014045b99` |
| v72_losses.py | `930327c8465296118ddd2e9b7dfafb2e4c6921f1ef71045eb8beaff1422b24f0` |

## 文件说明

`github/` 含本次提交的两个目标文件和两份核验依赖。解压后用安装了 PyTorch 和 NumPy 的 Python 执行 `python -B check_cpu.py` 即可复核损失与梯度。本包不含完整训练工程、数据或权重。`evidence/` 提供提交差异、配置摘要、此前核验的 S3 权重对照及本次 CPU 检查结果。
