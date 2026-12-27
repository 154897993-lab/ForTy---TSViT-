# P1 v7.2 · Step 2B 同机接力

当前只准备脚本。等高辉确认 A、CAC 的两颗种子均完成训练和评测后，再接管 `us-east-1` 的 `i-073151d1565d3964e`。接力前保留实例运行，避免丢失缓存数据和当前 Python 环境。

## 交接后执行

用 Windows PowerShell 把脚本上传到高辉已经存在的运行目录。使用本机已有私钥。

```powershell
scp -i "$env:USERPROFILE/.ssh/paper1-v72-east-forest-key.pem" "D:/codex工作区/森林/ruan_work_20261124/AWS数据准备/Step2B_阮侧接力_20261202/step2b_ruan.py" ubuntu@184.73.81.241:/home/ubuntu/paper1-v72/step2b_ops/step2b_ruan.py
ssh -i "$env:USERPROFILE/.ssh/paper1-v72-east-forest-key.pem" ubuntu@184.73.81.241
```

在远程终端先检查。预检核对高辉两颗种子的完成记录、GPU 空闲、锁定环境、四份定版输入和云引擎哈希、两颗种子的 trunk/head 哈希，以及同种子的 A 权重和全验证集 S0 缓存。

```bash
cd /home/ubuntu/paper1-v72/step2b_ops
/opt/dlami/nvme/paper1-v72-step1/chong-paper1/bin/python -u step2b_ruan.py --check
```

预检通过且已确认接管后，在 `tmux` 中启动。这样退出 SSH 时可以保留终端会话。

```bash
tmux new -s step2b-ruan
cd /home/ubuntu/paper1-v72/step2b_ops
set -o pipefail
/opt/dlami/nvme/paper1-v72-step1/chong-paper1/bin/python -u step2b_ruan.py --run 2>&1 | tee -a step2b_ruan_console.log
```

默认依次跑 `20261114`、`20261115`。只接指定种子时加 `--seed 20261114` 或 `--seed 20261115`。不加 `--run` 时无训练启动。中断后再次执行相同命令，已完成且复核通过的阶段会跳过；有效的未完成训练从 `last.pt` 续跑。若第 25 轮检查点存在而完成回执缺失，保留现场确认选模状态。失败的临时评测目录保留以便排查。

## 产物

每个种子复用高辉的脚本参数，训练 G、DualSup 各 25 轮。按 `val_2000` 监控，第 23–25 轮用全量 `val_19661` 的 S0 晴空指标选模。

在 `/home/ubuntu/paper1-v72/step2b_seed20261114/` 或对应的 `20261115` 目录中查看：

| 路径 | 内容 |
| --- | --- |
| `logs/ruan/phase2b_ruan_status.json` | 本方进度，和高辉的进度文件分开 |
| `train/G/`、`train/DualSup/` | 训练摘要、最优权重、续跑权重、末三轮候选 |
| `eval/G/`、`eval/DualSup/`、`eval/A_plus_R/` | `val_19661` 的 S0–S3。分类别 Precision（UA）、Recall（PA）、F1、支持量、总混淆矩阵和空间块混淆矩阵 |
| `eval/SCG/G/`、`eval/SCG/DualSup/` | 第二生成器的零微调验证结果 |
| `eval/paired_CAC_vs_DualSup/` | 对应种子的 CAC–DualSup 空间块配对 Bootstrap |

A+R 使用对应种子 A 的 `best.pt` 和 `eval/A/S0_predictions`，逐样本验证晴空预测缓存，并比较 A 与 A+R 的 S0 混淆矩阵。脚本只使用定版训练与验证数据。官方 test 继续封存。三种子放行汇总和 Step 2C 代码由双方按组长确认的规则另行处理。
