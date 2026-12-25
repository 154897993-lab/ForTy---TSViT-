# Step 2C-3 执行 Agent 任务指令书（冻结 A + 门控残差适配器）

> **致执行 Agent**：请严格按本指令书逐条执行，不要自行发明架构、不要改动已冻结文件、不要跳步。所有路径、命令、模型骨架、损失公式、门禁单测与验收标准均已写死。

---

## 0. 铁律与红线（违反任一条立即视为任务失败）

1. **严禁触碰官方测试集 `test_20148`**：所有评测必须仅使用验证集 `validation_manifest.csv`（19,661 行，SHA-256 `9e9f41aa8b3777654bf44f20ea3abecd3e509706541ea4ed33e8caef7ed24ac3`），所有输出 JSON 必须包含 `"split": "validation"` 与 `"official_test_accessed": false`。
2. **云引擎哈希死锁**：`cloud_haze_v2.py` 的 `source_sha256()` 必须严格等于 `19b34161d244cd5c29e669d09a9b7f1e434d1cd7355f6edcad882312cccb81da`，严禁修改或替换。
3. **目录隔离**：新建工作目录 `/home/ubuntu/paper1-v72/step2c_v73_2c3/`（从 `/home/ubuntu/paper1-v72/step2c_v73_2c1/repo` 拷贝代码作为 `repo/`），**严禁修改或删除** `c508076` 原仓库、`step2a_seed20261113`、`step2b_seed20261114`、`step2b_seed20261115`、`step2c_v73_2c0`、`step2c_v73_2c1`、`step2c_v73_2c2`。
4. **严禁启动 `CAC*` / `DualSup` 的 160k 训练**（保持封存）；任务结束后**保持两台 AWS 实例运行，不要关机或重启**。
5. **PowerShell SSH 防坑**：本机为 Windows PowerShell 5.1，执行远程脚本请**先在本地写成 `.sh` / `.py` 文件再 `scp` 上传**，上传 `.sh` 后务必执行 `sed -i 's/\r$//' *.sh && chmod +x *.sh`，严禁在 PowerShell 里拼接带嵌套双引号的复杂 `ssh` 一行命令；长任务务必用 `nohup ... > log 2>&1 < /dev/null &` 启动，防止 SSH 断开杀死训练。

---

## 1. 服务器资源与环境清单

- **本地 SSH 密钥**：`C:\Users\lenovo\.ssh\forest-key.pem`（`$env:USERPROFILE\.ssh\forest-key.pem`）
- **两台 AWS GPU 服务器（均已就绪，数据、环境、双机互信密钥均已配好）**：
  1. **按需 A10G（主力、不断电）**：`ubuntu@184.73.81.241`（NVIDIA A10G 23GB, 4 vCPU, 15GB RAM）
  2. **Spot L4（低价、可能被回收）**：`ubuntu@44.222.246.86`（NVIDIA L4 23GB, 4 vCPU, 15GB RAM）
     - **Spot 防丢铁律**：Spot 机跑训练时必须开后台循环每 3 分钟用 `~/.ssh/id_ed25519_sync` 将 `train/` 同步回 `ubuntu@184.73.81.241`，且训练脚本每轮保存 `last.pt` 并支持中断恢复。
- **两台服务器完全一致的路径**：
  - Python 解释器：`/opt/dlami/nvme/paper1-v72-step1/chong-paper1/bin/python`
  - 数据根目录：`/opt/dlami/nvme/paper1-v72-step2a/data_npz`（`--storage tar_npz --scale-mode reflectance --skip-sha256-check`）
  - 冻结输入清单：`/home/ubuntu/paper1-v72/step2a_seed20261113/inputs/`（含 `train_20k.csv`, `val_2000.csv`, `validation_manifest.csv`, `norm_stats.json`）
  - 冻结 A 权重（三颗种子均在 A10G 上，seed 13/15 已在 Spot L4 上）：
    - `seed 20261113`：`/home/ubuntu/paper1-v72/step2a_seed20261113/train/A/best.pt`（原 2B `S0 = 64.01%`）
    - `seed 20261114`：`/home/ubuntu/paper1-v72/step2b_seed20261114/train/A/best.pt`（原 2B `S0 = 63.53%`）
    - `seed 20261115`：`/home/ubuntu/paper1-v72/step2b_seed20261115/train/A/best.pt`（原 2B `S0 = 62.45%`）
    - *(注：2B 原 A 三种子均值 `S0 = 63.331%`, `F_cloud = 39.602%`)*
  - 复用提速评测参考脚本（在按需机上）：`/home/ubuntu/paper1-v72/step2c_v73_2c1/scripts/eval_single_fast_2c1.py` 与 `eval_scg_single_2c2.py`（4-worker 并行云生成 + GPU 向量化指标，单模型 `S0+S1-S3` 仅 ~22 分钟，SCG 仅 ~7 分钟；**严禁改用单线程 CPU 云生成**）。
- **内存防 OOM 红线**：实例只有 **15 GB RAM、0 Swap**！所有 `DataLoader` 必须设 **`pin_memory=False`、`workers=4`、`prefetch_factor=1`（评测）或 `2`（训练）**，评测 `batch_size=8`，训练 `batch_size=32`。

---

## 2. Step 2C-3 模型架构设计（严格照此实现，零歧义）

原 `ForestUNet`（`in_channels=40, num_classes=8, base_channels=16, use_edge=False`）各层通道与尺寸：
- `enc1`: `[B, 16, 128, 128]` → `enc2`: `[B, 32, 64, 64]` → `enc3`: `[B, 64, 32, 32]` → `enc4`: `[B, 128, 16, 16]`
- `bottleneck` (`z`): `[B, 256, 8, 8]`
- `up4` (`d4`): `[B, 128, 16, 16]` → `up3` (`quarter`): `[B, 64, 32, 32]` → `up2` (`half`): `[B, 32, 64, 64]` → `up1` (`full`): `[B, 16, 128, 128]` → `head`: `[B, 8, 128, 128]`

请新建模块 `gated_adapter_unet.py`，实现 `FrozenAWithGatedAdapter(nn.Module)`：

### 2.1 冻结 A 的绝对铁律（最容易踩坑的地方！）
- 加载 `A/best.pt` 后，对 `self.backbone_a` 全部参数设置 `p.requires_grad = False`。
- **必须重写 `train(self, mode: bool = True)`**：
  ```python
  def train(self, mode: bool = True):
      super().train(mode)
      self.backbone_a.eval()  # 永远锁死 eval()，绝不允许 A 的 18 层 BN 更新 running_mean/var！
      return self
  ```
- 校验 40 通道输入：若 `x.shape[1] != 40` 必须 `raise ValueError(...)`（保证 SCG 接口的 `rejects_44_channel_input` 检查通过）。

### 2.2 Image-Level Gate（`ImageCloudGate`）
- 目标：输入图像 `x [B, 40, 128, 128]`，输出标量门控 logit `gate_logit [B, 1, 1, 1]` 与概率 `g = torch.sigmoid(gate_logit) ∈ (0, 1)`；干净图 `g → 0`、云图 `g → 1`。
- 推荐轻量强判别结构（利用 40 通道全局统计 + 轻量下采样卷积，参数极少、区分干净/云图极准）：
  ```python
  class ImageCloudGate(nn.Module):
      def __init__(self, in_channels: int = 40, hidden: int = 64):
          super().__init__()
          self.conv = nn.Sequential(
              nn.Conv2d(in_channels, 32, 3, stride=2, padding=1),
              nn.GroupNorm(8, 32), nn.ReLU(inplace=True),
              nn.Conv2d(32, 64, 3, stride=2, padding=1),
              nn.GroupNorm(8, 64), nn.ReLU(inplace=True),
              nn.Conv2d(64, 64, 3, stride=2, padding=1),
              nn.GroupNorm(8, 64), nn.ReLU(inplace=True),
          )
          # 拼接: 原始 x 的 global mean (40) + global std (40) + conv 特征 global mean (64) + global max (64) = 208
          self.mlp = nn.Sequential(
              nn.Linear(in_channels * 2 + 128, hidden),
              nn.ReLU(inplace=True),
              nn.Linear(hidden, 1),
          )

      def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
          x_mean = x.mean(dim=(2, 3))
          x_std = x.std(dim=(2, 3), unbiased=False)
          feat = self.conv(x)
          f_mean = feat.mean(dim=(2, 3))
          f_max = feat.amax(dim=(2, 3))
          h = torch.cat([x_mean, x_std, f_mean, f_max], dim=1)
          gate_logit = self.mlp(h)[:, :, None, None]  # [B, 1, 1, 1]
          g = torch.sigmoid(gate_logit)
          return gate_logit, g
  ```
  *(注意：全部用 `GroupNorm` 而不是 `BatchNorm`，彻底杜绝干净/云双视图 BN 污染！)*

### 2.3 轻量残差适配器（两个模式：单尺度 `bottleneck` 与多尺度 `multiscale`）
- 残差块 `ZeroInitResAdapter(ch, mid_ch)`：
  ```python
  class ZeroInitResAdapter(nn.Module):
      def __init__(self, channels: int, mid_channels: int):
          super().__init__()
          self.net = nn.Sequential(
              nn.Conv2d(channels, mid_channels, 1, bias=False),
              nn.GroupNorm(min(8, mid_channels), mid_channels),
              nn.ReLU(inplace=True),
              nn.Conv2d(mid_channels, mid_channels, 3, padding=1, bias=False),
              nn.GroupNorm(min(8, mid_channels), mid_channels),
              nn.ReLU(inplace=True),
              nn.Conv2d(mid_channels, channels, 1, bias=True),
          )
          # 铁律：末层严格零初始化！
          nn.init.zeros_(self.net[-1].weight)
          nn.init.zeros_(self.net[-1].bias)

      def forward(self, h: torch.Tensor) -> torch.Tensor:
          return self.net(h)
  ```
- **前向数学等价性**：
  1. 先对冻结的 `self.backbone_a` 前向提取 `e1, e2, e3, e4, z`；
  2. 计算 `gate_logit, g = self.gate(x)`；
     - 推理期支持可选硬阈值 `gate_threshold`（默认 `0.0` 即不截断；若需要防晴空掉点，当 `g < gate_threshold` 时硬置 `g = 0.0`）；
  3. **模式 1（`mode="bottleneck"`，单尺度）**：
     - 仅在 `z` 加残差：`z_mod = z + g * self.adapter_z(z)`，然后经冻结 `up4 → up3 → up2 → up1 → head` 输出 `logits`；
     - 也可加一层输出头残差 `logits = logits + g * self.adapter_head(full)`（末层零初始化）。
  4. **模式 2（`mode="multiscale"`，多尺度，推荐并行一起跑！）**：
     - 在 `z (256→128)`、`d4 (128→64)`、`quarter (64→32)`、`half (32→16)`、`full (16→16)` 每一级解码特征都加 `ZeroInitResAdapter`，且每一级残差都乘以同一个 image-level gate `g`：
       - `z_mod = z + g * adapter_z(z)`
       - `d4 = up4(z_mod, e4); d4 = d4 + g * adapter_d4(d4)`
       - `q = up3(d4, e3); q = q + g * adapter_q(q)`
       - `h = up2(q, e2); h = h + g * adapter_h(h)`
       - `f = up1(h, e1); f = f + g * adapter_f(f)`
       - `logits = head(f)`
     - **数学保证**：当 `g == 0` 或初始零权重时，每一级残差都严格等于 `0`，最终输出 `logits` 与冻结 `A(x)` **逐位 100% 一致（`max_abs_diff == 0.0`）**！

---

## 3. 精确损失函数与训练配置

对每个训练 batch（`ForTyV72Dataset(..., mode="dual", augment_geom=True)`，与 Step 2A/2B 完全一致）：
1. **冻结教师输出（无梯度）**：
   ```python
   with torch.no_grad():
       logits_a_clean = model.backbone_a(x_clean).float()
   ```
2. **干净图前向**：
   ```python
   gate_logit_clean, g_clean = model.gate(x_clean)
   loss_clean = args.beta * g_clean.mean()   # 干净图 g -> 0（可同时记录 g_clean 均值与 max）
   ```
   *(注：干净图不需要把 `x_clean` 再过一遍全网，因为只要 `g_clean → 0`，`A(x_clean) + g_clean * Adapter(x_clean) → A(x_clean)`！节省近一半训练时间！)*
3. **云图前向**：
   ```python
   logits_cloud, gate_logit_cloud, g_cloud = model(x_cloud, return_gate=True)
   ce_cloud, _ = masked_ce_loss(logits_cloud, target, valid_mask)
   kl_cloud = masked_kl(logits_a_clean, logits_cloud, valid_mask)  # 严格在 V==1 上算 KL(sg(p_A(clean)) || p_cloud)
   bce_cloud = F.binary_cross_entropy_with_logits(gate_logit_cloud, torch.ones_like(gate_logit_cloud))
   loss_cloud = ce_cloud + args.lam * kl_cloud + bce_cloud
   ```
4. **总损失**：
   ```python
   total = loss_clean + loss_cloud
   ```
5. **超参数**：
   - `beta = 1.0`、`lam = 1.0`
   - 优化器：`Adam([p for p in model.parameters() if p.requires_grad], lr=1e-4, weight_decay=0.0)`
   - 调度器：余弦退火 `1e-4 → 1e-5`（无 warmup 或 0.5 轮 warmup）
   - 轮数：**12 轮**（组长要求 10–15 轮），`batch_size = 32`，`precision = float32`，`grad_clip_norm = 10.0`
   - 每轮保存 `last.pt`（含 `epoch`, `adapter_state_dict`, `optimizer`, `scheduler`），第 10 / 12 轮保存 `epoch_10.pt` / `epoch_12.pt`（最终固定取末轮 `epoch_12.pt`，严禁看 `F_cloud` 挑模）。

---

## 4. 分步执行流程（双卡并行，效率最大化）

### 第一步：建目录 + 1 分钟门禁单测（必须先通过再训练！）
1. 在按需 A10G 上创建 `/home/ubuntu/paper1-v72/step2c_v73_2c3/{repo,scripts,train,eval,scg,logs}`，拷贝 `/home/ubuntu/paper1-v72/step2c_v73_2c1/repo` 到 `repo/`。
2. 编写 `gated_adapter_unet.py` 与门禁单测 `verify_frozen_a_gate.py`，运行并断言全部通过：
   - `cloud_haze_v2.source_sha256() == "19b34161d244cd5c29e669d09a9b7f1e434d1cd7355f6edcad882312cccb81da"`；
   - 初始状态下（末层零初始化），`model(x)` 与 `A(x)` 逐位一致（`max_abs_diff == 0.0`）；
   - 强制 `g = 0`（如 `gate_threshold = 1.01`）时，即使适配器权重随机化，`model(x)` 与 `A(x)` 仍逐位一致（`max_abs_diff == 0.0`）；
   - 跑 3 步假训练（`total.backward(); optimizer.step()`）后：
     - `backbone_a` 全部参数及 18 层 BN `running_mean/var/num_batches_tracked` 变化严格为 `0.0`；
     - `gate` 与 `adapter` 参数梯度有限且非零（确实更新了）；
   - 44 通道输入抛出 `ValueError`。
   - 落盘 `verify_frozen_a_gate.json`（`passed: true`）。

### 第二步：双卡并行跑 `seed 20261113`（20k，12 轮）
- **按需 A10G（`184.73.81.241`）**：跑 **M1（`mode="bottleneck"`，单尺度）**，`seed 20261113`，12 轮（约 1.3 小时）→ 训完对 `epoch_12.pt` 跑 4-worker 并行 `S0 + S1–S3` 评测（约 22 分钟，不跑 SCG），同时打印 `g_clean` 的均值/95分位/最大值 与 `g_cloud` 的均值/5分位/最小值！
- **Spot L4（`44.222.246.86`）**：同步脚本后**同时并行跑 M2（`mode="multiscale"`，多尺度）**，`seed 20261113`，12 轮（约 1.2 小时，开每 3 分钟 `rsync` 备份到按需机）→ 训完对 `epoch_12.pt` 跑 4-worker 并行 `S0 + S1–S3` 评测（约 20 分钟）→ 同步结果回按需机！
  - *(双卡并行原因：组长明确“单尺度云下不够就加多尺度”，两张卡同时跑 1.6 小时直接拿到单尺度与多尺度对比，省掉一半等待时间！)*

### 第三步：按 `seed 20261113` 判据验收与快速纠偏
- **过线判据（`seed 20261113`）**：
  - `S0 ≥ 63.91%`（不低于同种子原 A `64.01%` 超过 `0.1 pp`）
  - `F_cloud ≥ 58.5%`
- **若 `F_cloud ≥ 58.5%` 但 `S0` 掉了超过 `0.1 pp`**：
  - 优先零训练验证推理期门控硬置零：`gate_threshold ∈ {0.1, 0.2, 0.3, 0.5}`（`if g < tau: g = 0`），只需 1 遍 20 分钟即可验证是否直接拉回 `S0 == 64.01%` 且保住 `F_cloud ≥ 58.5%`；
  - 若硬置零后仍不理想，再把 `beta` 调大到 `3.0` 或 `5.0` 重训。
- **若 `M1` 与 `M2` 均 `F_cloud < 58.5%`**：
  - 停止扩种子，如实汇报 `S0 / S1–S3 / F_cloud / planted F1 / g_clean / g_cloud` 分布，等组长决策。

### 第四步：过线后扩展至三颗种子（`20261114 / 20261115`）+ SCG
- 锁死胜出架构（`M1` 或 `M2`）与固定 `epoch_12`（及若启用则锁死固定的 `gate_threshold`）：
  - **按需 A10G**：先给 `seed 20261113` 补跑 SCG（4,989 块，~7 分钟），再跑 `seed 20261114`（12 轮训练 + `eval_v72` + `SCG`，~1.8 小时）；
  - **Spot L4**：同步 `step2b_seed20261115/train/A/best.pt`（已有），并行跑 `seed 20261115`（12 轮训练 + `eval_v72` + `SCG`，~1.7 小时，每 3 分钟备份回按需机）。
- 汇总三颗种子 `Mean ± SD`（核对 `S0 ≥ 63.23%` [原 A 均值 `63.331% - 0.1`]、`F_cloud ≥ 58.5%`、`F_cloud SD ≤ 0.50 pp`、`SCG ≥ 52.0%`），同步轻量结果（报告、CSV/JSON，不含 `.pt` 大权重）回本地 `D:\zzzzz\Chong\第二周\项目工作区\step2c_v73_2c3\` 并汇报。

---

## 5. 汇报必须包含的字段（每组缺一不可）

向用户/组长汇报时，每组必须明确列出：
1. 架构模式（`bottleneck` / `multiscale`）、超参（`beta`, `lam`, `lr`, `epochs`, `gate_threshold`）、固定轮次（`epoch_12`）；
2. `S0`, `S1`, `S2`, `S3`, `F_cloud`, `S0 natural / planted / tree_crops`, `F_cloud planted`（以及 3 种子阶段补 `SCG` 与 4,989 块校验）；
3. 门控分布统计：`g_clean`（mean / p95 / max）与 `g_cloud`（mean / p05 / min）；
4. 合规回执：`split=validation`, `official_test_accessed=false`, `cloud_haze_v2_sha256=19b34161d244...`, 冻结 A 参数 `max_abs_diff == 0.0`。
5. *(可选并行)* 若空卡充足且用户同意，可在另一张卡提前启动 **A / G 的 160k 基线**，但**严禁启动 `CAC*` / `DualSup` 的 160k**。
