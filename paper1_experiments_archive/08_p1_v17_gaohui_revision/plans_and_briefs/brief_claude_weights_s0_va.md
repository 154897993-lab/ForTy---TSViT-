# 并行推进：9 枚核心权重校验 + 首尔 S0 双路径对齐 + 弗吉尼亚环境就绪（给 Claude）

GPT（`w3:p6`）目前正在本地 `docs/final/p012_pilot_00109/src/` 下直接编写并自检 Stage A-1.6 脚本（`a16_*.py`、`run_a16.sh` 等）。为实现零冲突并行，请你**绝对不要修改或创建 `docs/final/p012_pilot_00109/src/` 下的 `a16_*` / `proxy.py` 等文件**，也**绝对不要触碰 `runs/a1_*` 与 `runs/a15_*` 冻结目录**，并按 GPT 盲测门控红线**严禁执行任何真实云替换推理**。

请你并行完成以下 3 项完全无冲突、高价值的任务，并把汇总回执写入：
`D:\zzzzz\Chong\第二周\docs\final\p012_pilot_00109\A2_S0_PARITY_RECEIPT.md`

---

## 任务 1：本地拉取并完整 SHA-256 核验全部 9 枚核心 160K 权重

1. 使用本地 AWS CLI（`C:\Users\lenovo\AppData\Local\Programs\Amazon\AWSCLIV2\aws.exe`），先拉取 `s3://paper1-forty-20261125-7a4c/external-forest/ruan-p1-1229/v3/relay_oregon_v1/frozen.json` 及 9 枚权重（`A13..15.pt`、`DualSup13..15.pt`、`CACstar13..15.pt`，共约 213.5 MB）到本地 `D:\zzzzz\Chong\第二周\docs\final\p012_pilot_00109\weights\`。
2. 逐一重算本地完整 SHA-256，并与 `inputs/expected_weights.csv` 及 `frozen.json` 双源严格比对：
   - 必须 **9/9 完整 SHA-256 100% 命中**；若 relay 中任一枚不匹配，立即回退到 `forty_v1/checkpoints/ruan-v54-oregon/`（`plain-A-val19661/A13..15/best.pt`、`DualSup13..15/best.pt`、`scan-v2-source/CACstar13..15/best.pt`）拉取并核验，隔离不匹配文件。
   - E05 3 枚缺口继续保持 `MISSING_UPSTREAM`，不得用其他权重代填。
3. 导出 `D:\zzzzz\Chong\第二周\docs\final\p012_pilot_00109\weights\weights_verified.json`（含 model、seed、s3_uri、bytes、sha256、match_expected、param_count、state_dict_l2_norm）。

## 任务 2：上传权重至首尔 Spot + 仅执行 37 点 S0 双路径推理一致性核验（禁止跑真实云替换！）

1. 将本地已校验的 9 枚 `.pt` 通过 SCP 传至首尔 Spot（`ubuntu@3.35.135.220`，`ken-spot-key.pem`）的 `/opt/dlami/nvme/p012_00109/weights/`，远端重算 SHA-256 确认 9/9 一致（严禁向远端写入任何 AWS 密钥）。
2. 在首尔 Spot 上（使用独立的脚本如 `/opt/dlami/nvme/p012_00109/s0_parity_check.py`，**不要改动本地 `src/` 里的 `a16_*`**），基于已冻结的 `00109` 37 点 S0 解码数据与原项目冻结推理代码（`eval_v72.py` / `eval_ar_v72.py` / `forest_unet.py` / `v72_data.py`），对全部 9 枚权重（`Clear-Only A13–15`、`DualSup13–15`、`CACstar13–15`）及 `Oracle-Median (A+R，复用 A13–15)` 执行 **S0 双路径一致性核验**：
   - 路径 A：直接调用原归档推理入口（`eval_v72.py` / `eval_ar_v72.py` 同口径）；
   - 路径 B：P0-12 推理封装（`forty_adapter.py` + 批推理）；
   - 核验项：输入张量逐位一致（`max_abs_diff == 0`）、`logits` 在 `atol=1e-5, rtol=1e-5` 内一致、`argmax` 逐像素完全一致（`0` 差异）、9×9 混淆矩阵与 3 类森林 Macro-F1 完全一致（以及检查 37 点 S0 成绩合理性，**严禁接触或推理任何真实云替换窗口**）。
3. 将 S0 一致性汇总表 `s0_parity_summary.json` / `s0_parity_per_model.csv` 拉回本地 `D:\zzzzz\Chong\第二周\docs\final\p012_pilot_00109\s0_parity\` 并写入回执。

## 任务 3：初始化弗吉尼亚 `g6.xlarge` Spot 环境（为 Stage B 双机并行热身）

1. 在弗吉尼亚 `ubuntu@54.236.11.198`（`forest-key.pem`）的 `/opt/dlami/nvme/p012_venv` 创建独立 venv，按 `src/requirements-project.lock.txt` 锁定安装与首尔一致的 Python 依赖（PyTorch CUDA、rasterio、pyproj、shapely、omnicloudmask==1.8.1 等），验证 L4 GPU `torch.cuda.is_available() == True` 与 OCM 1.8.1 模型加载正常。
2. 由于弗吉尼亚也是 Spot 实例，在弗吉尼亚部署 `spot_watch.py` 到 tmux 会话（`spotwatch_va`）守护中断通知。
3. 将 9 枚已验证权重同步至弗吉尼亚 `/opt/dlami/nvme/p012_00109/weights/` 并远端复核 9/9 SHA-256。
4. 清理上次探针遗留的本地临时脚本 `docs/final/p012_pilot_00109/va_probe_readonly.sh`（避免临时文件残留）。

## 红线与完成回调

- 严禁触碰 `docs/final/p012_pilot_00109/src/a16_*`、`runs/a1_*`、`runs/a15_*`；严禁泄露任何私钥或 AWS 密钥；严禁终止任一 Spot 实例；严禁对真实云替换样本做任何推理。
- 完成后写入 `D:\zzzzz\Chong\第二周\docs\final\p012_pilot_00109\A2_S0_PARITY_RECEIPT.md`，并直接通知主控：
  `herdr agent prompt w3:p1 "9枚权重SHA-256核验、首尔S0双路径核验及弗吉尼亚环境就绪完成。回执 D:\zzzzz\Chong\第二周\docs\final\p012_pilot_00109\A2_S0_PARITY_RECEIPT.md。摘要：..."`
