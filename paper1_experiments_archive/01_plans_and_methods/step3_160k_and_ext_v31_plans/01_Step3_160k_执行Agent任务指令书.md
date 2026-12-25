# Step 3（ForTy 160k）高辉侧单机 A 执行 Agent 任务指令书（v5.3 · 默认随机口径收官）

> **致执行 Agent**：口径已最终定稿——**全项目训练一直是默认逐样本随机加云（`cov ~ U(0.20, 0.65)`、`alpha ∈ {0.35, 0.60, 0.85}`）**，`(0.40, 0.60)` 只是评测网格。
> **v8.1 宽随机不跑**（`--rand-cloud-v81` 保持关闭，代码无需回滚，留作备胎）；`20k` 不用再核；PASTIS 暂停。
> 请**严格单机单卡串行**按以下 **步骤 1 → 5（步骤 6 条件触发）** 推进，**任意时刻 GPU 上只跑一个任务**！

---

## 0. 铁律与红线（违反任一条立即停止）

1. **单机单卡严格串行**：只动 GPU-A（`ubuntu@184.73.81.241`，密钥 `$env:USERPROFILE\.ssh\forest-key.pem`）与专属目录 `W=/home/ubuntu/paper1-v72/step3_160k_gaohui`，**绝不在同一张 GPU 上同时跑两个训练或推理进程**。
2. **磁盘与内存**：`/opt/dlami/nvme` 仅剩 ~13 GB，**只读不写**！所有新训练/评测/日志全部写根盘 `$W`（剩 ~46 GB）；15 GB RAM / 0 Swap，保持 `pin_memory=False`、`workers=4`。
3. **死锁项**：
   - `cloud_haze_v2.py` SHA-256 必须等于 `19b34161d244cd5c29e669d09a9b7f1e434d1cd7355f6edcad882312cccb81da`（不改源码）；
   - 训练清单锁 `train_parent.csv`（160,191 行，SHA `aa0adf990bd9f1fed917202e781b996ac98451fa9da7d9463dc51f5abe79270e`）；
   - **`--rand-cloud-v81` 保持关闭**（不要传该参数）；
   - **`test_20148` 严禁触碰**（全部输出必须 `split=validation, official_test_accessed=false`）；
   - **不挑 epoch、不改配方、旧权重只复制不移动不删除**；
   - 日志/报告/表注中**严禁写“训练固定 40% / fixed training”**；
   - 结束后**保持 AWS 实例运行，不要关机或重启**。

常用路径变量：
```bash
PY=/opt/dlami/nvme/paper1-v72-step1/chong-paper1/bin/python
W=/home/ubuntu/paper1-v72/step3_160k_gaohui
IN=/home/ubuntu/paper1-v72/step2a_seed20261113/inputs
DATA=/opt/dlami/nvme/p1-v73-160k-baselines/data_npz
```

---

## 步骤 1（最优先）：`CAC*14` 全量 `S0–S3 + SCG` 评测

1. 确认 `nvidia-smi` 无其他 GPU 任务。
2. 在本机对 `$W/train/CACstar14_ft/epoch_5.pt` 跑全量 `val_19661` 评测：
   - **`S0–S3`（固定 `(0.40, 0.60)`，3 云种子）**：调用 `$W/scripts/eval_single_fast_2c1.py`（或等价验证评测脚本，确保 `data_root=$DATA`、`validation_manifest.csv`、`split=validation`），输出到 `$W/eval/CACstar14_ep5/`；
   - **`SCG`（3 云种子，校验 4,989 块行）**：调用 `$W/scripts/eval_scg_single_2c2.py`，输出到 `$W/scg/CACstar14_ep5/`。
3. **立即同步结果到本地 `D:\zzzzz\Chong\第二周\项目工作区\step3_160k_gaohui\` 并向用户汇报**（`S0 / S1 / S2 / S3 / F_cloud / SCG` 与 `ΔS0 vs A14 [70.110]`），供组长与阮业诚 `DualSup13` 对照定主线。

---

## 步骤 2（含间隙小事）：从头复跑 `CAC*15`（25 轮 + 5 轮）

> **间隙顺手小事（不占 GPU，可在步骤 2 跑卡期间顺手完成）**：
> 打开 `$W/archive_fixed_v73/INDEX.md`，在文件**顶部**补一行勘误：
> `> 【口径勘误】本归档目录下模型实际训练口径为默认逐样本随机加云（cov ~ U(0.20, 0.65) + alpha ∈ {0.35, 0.60, 0.85} 三档），并非单一浓度 0.4/0.6；(0.40, 0.60) 仅为验证评测网格。`

### 2.1 `CAC*15` 阶段一（25 轮，新建干净目录，绝不续昨天的 `last.pt`！）
- 新建干净输出目录：`$W/train/CACstar15_v53_stage1`（严禁复用昨天已终止的目录或 `last.pt`）；
- **`--rand-cloud-v81` 关闭**（不传）；**必须同时带双验证集参数**：
  ```bash
  PYTHONUNBUFFERED=1 $PY $W/repo/train_v72.py \
    --group CAC --seed 20261115 --output $W/train/CACstar15_v53_stage1 \
    --device cuda:0 --precision float32 --base-channels 16 \
    --train-manifest $IN/train_parent.csv \
    --monitor-val-manifest $IN/val_2000.csv \
    --select-val-manifest $IN/validation_manifest.csv \
    --norm-stats $IN/norm_stats.json \
    --data-root $DATA --storage tar_npz --scale-mode reflectance --skip-sha256-check \
    --epochs 25 --batch-size 32 --eval-batch-size 32 --workers 4 \
    --lr 0.001 --lr-min 1e-5 --lr-warmup-epochs 1.0 --weight-decay 0.0 --grad-clip-norm 10.0 \
    --kl-warmup-epochs 2.0 --kl-warmup-mode epoch \
    --clean-bn --cloud-ce-weight 0.2 --kl-weight 1.0 --log-every 200
  ```
- **80k 趋势汇报（`record-only`）**：跑到 80k 步（第 16 轮）时把 `S0` 趋势报一次给用户，**报完继续跑，不停训、不等回复**！
- **完整保留**：阶段一结束必须完整保留 `epoch_25.pt` 与 `best.pt`。

### 2.2 `CAC*15` 阶段二（5 轮 Clean-Anchored 微调，固定出 `epoch_5.pt`）
- **锚点硬核验（最易出错！）**：启动前必须核验 `$W/train/A15/best.pt` 的 SHA-256 开头为 **`aa2c6d74`** 且为 **epoch 23**（严禁误用 `epoch_25.pt` 或 `last.pt`！）。
- 新建干净输出目录 `$W/train/CACstar15_v53_ft`，`--rand-cloud-v81` 关闭，配方一字不改：
  ```bash
  PYTHONUNBUFFERED=1 $PY $W/scripts/train_anchored_160k.py \
    --init-ckpt $W/train/CACstar15_v53_stage1/best.pt \
    --anchor-ckpt $W/train/A15/best.pt \
    --output $W/train/CACstar15_v53_ft \
    --seed 20261115 --epochs 5 --lr 5e-5 --lr-min 1e-5 \
    --alpha 0.1 --lam 1.0 --gamma 0.5 --mu 0.0 \
    --batch-size 32 --workers 4 --device cuda:0 --log-every 200
  ```
- 固定锁定输出 **`$W/train/CACstar15_v53_ft/epoch_5.pt`**（严禁挑轮）。

---

## 步骤 3：`CAC*15` 全量评测 + `A+R_160k` 推理 + `CAC*` 三种子汇总表

1. **`CAC*15` 全量评测**：本机对 `$W/train/CACstar15_v53_ft/epoch_5.pt` 跑完 `S0–S3 + SCG`（输出至 `$W/eval/CACstar15_ep5/` 与 `$W/scg/CACstar15_ep5/`）。
2. **出具正式交接单**：生成 `CACstar15_handoff.json`（含 `stage1 epoch_25.pt` / `stage1 best.pt` / `stage2 epoch_5.pt` 三个 SHA-256、选中 epoch、`global_step`、墙钟、峰值显存、三份清单 SHA、`norm_stats`、引擎 SHA `19b34161d244`、采样区间 `cov U(0.20,0.65) + alpha {0.35,0.60,0.85}` 及粒度 `per_sample`、`split=validation, official_test_accessed=false`）。
3. **`A+R_160k` 全量 `S0–S3` 推理**：本机基于 `A13/best.pt`、`A14/best.pt`、`A15/best.pt` 在 `val_19661` 上执行真值云掩膜（`M ≥ 0.5`）时序中位数恢复推理，产出 `A+R_160k` 三种子 `S0–S3` 与 `F_cloud` 基准（输出至 `$W/eval/AR_160k/`）。
4. **交 `CAC*` 三种子汇总表**：汇总 `CAC*13 / CAC*14 / CAC*15` 的 `S0`、`S1–S3`、`F_cloud`、`SCG`、3 种子 Mean ± SD，以及逐条对照判据（`S0 ≥ 同种子 A − 0.1`、均值 `≥ 70.001`、`F_cloud ≥ 58.5` 且 `≥ A+R_160k + 1.5`、`SCG ≥ 52.0`），同步回本地并汇报用户/组长！

---

## 步骤 4：`G14` 与 `G15` 训练 + 本机全量评测（严格顺序 `G14 → G15`）

对 `SEED=20261114`（`G14`）与 `SEED=20261115`（`G15`）依次单卡串行执行：
1. **训练（40% 矩形擦除，25 轮，`--rand-cloud-v81` 关闭，双验证集齐全）**：
   ```bash
   PYTHONUNBUFFERED=1 $PY $W/repo/train_v72.py \
     --group G --seed $SEED --output $W/train/G${TAG} \
     --device cuda:0 --precision float32 --base-channels 16 \
     --train-manifest $IN/train_parent.csv \
     --monitor-val-manifest $IN/val_2000.csv \
     --select-val-manifest $IN/validation_manifest.csv \
     --norm-stats $IN/norm_stats.json \
     --data-root $DATA --storage tar_npz --scale-mode reflectance --skip-sha256-check \
     --epochs 25 --batch-size 32 --eval-batch-size 32 --workers 4 \
     --lr 0.001 --lr-min 1e-5 --lr-warmup-epochs 1.0 --weight-decay 0.0 --grad-clip-norm 10.0 \
     --kl-warmup-epochs 2.0 --kl-warmup-mode epoch --log-every 200
   ```
   *(40k/80k 仅 `record-only` 记录轨迹，不停跑。)*
2. **本机全量评测**：训完立即对 `$W/train/G${TAG}/best.pt` 跑完 `S0–S3 + SCG`（输出至 `$W/eval/G${TAG}/` 与 `$W/scg/G${TAG}/`）。
3. **交接**：出具符合规范的 `G${TAG}_handoff.json`，同步权重与评测汇总并汇报。

---

## 步骤 5（条件触发）：分担一半未见浓度扫描

- **触发条件**：仅当阮业诚核查确认 `G13` 需重跑时才执行；若 `G13` 完整，扫描全归阮业诚，本步骤直接跳过。
- **执行规范**：
  - 使用阮业诚生成并锁定 SHA-256 的同一份去重扫描清单（仅作用于 `val_19661`，去重后 `45` 次/模型：27 次曲线 + 18 次非轴热图，另可含 3 种子 `val_rand`）；
  - 本机单 GPU 进程顺序跑完 `A / CAC*` 对应模型（采用单 GPU 进程 + `torch.inference_mode()` + AMP，严禁同卡多进程）；
  - 汇总 `CAC*` 终表同步本地并汇报，**严禁自行触碰 `test_20148`**。
