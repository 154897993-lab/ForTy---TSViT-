# Step 2C-3 双轨并行执行 Agent 任务指令书（轨道 1：M2 强化版 + 轨道 2：M2 Gate 路由 A / 2C-2 CAC*）

> **致执行 Agent**：请严格按本指令书逐条执行，不要自行改超参、不要跳门禁、不要动冻结目录。双卡并行：Spot L4 先跑 **轨道 2（零训练，~35 分钟出全部结果）**，按需 A10G 同步跑 **轨道 1（M2 强化版 24 轮，~3.2 小时出结果）**。

---

## 0. 铁律与红线（逐条死守）

1. **官方测试集 `test_20148` 严禁触碰**：全部评测仅使用 `validation_manifest.csv`（19,661 行，SHA-256 `9e9f41aa8b3777654bf44f20ea3abecd3e509706541ea4ed33e8caef7ed24ac3`），所有输出 JSON 必须带 `"split": "validation"` 与 `"official_test_accessed": false`。
2. **云引擎哈希死锁**：`cloud_haze_v2.source_sha256()` 必须严格等于 `19b34161d244cd5c29e669d09a9b7f1e434d1cd7355f6edcad882312cccb81da`。
3. **封存与隔离**：**严禁启动 `CAC*` / `DualSup` 的 160k 训练**；**严禁修改或删除**已完成的 M1/M2 目录（`train/M1_*`, `train/M2_*`, `eval/M1_*`, `eval/M2_*`）及任何 Step 2A/2B/2C-0/2C-1/2C-2 目录。所有新产物放在 `/home/ubuntu/paper1-v72/step2c_v73_2c3/` 下新建子目录。
4. **运行与防 OOM 纪律**：
   - 两台服务器：`ubuntu@184.73.81.241`（按需 A10G）、`ubuntu@44.222.246.86`（Spot L4），密钥 `$env:USERPROFILE\.ssh\forest-key.pem`；
   - 15 GB RAM / 0 Swap，所有 `DataLoader` 必须设 `pin_memory=False`、`workers=4`、`prefetch_factor=1`（评测）或 `2`（训练），评测 `batch_size=8`，训练 `batch_size=32`；
   - PowerShell 写本地 `.sh` → `scp` → `sed -i 's/\r$//' *.sh && chmod +x *.sh` → `nohup ... > log 2>&1 < /dev/null &` 启动；任务结束后**保持两台实例运行，不要关机**。

---

## 1. 轨道 2（Spot L4 优先启动，零训练，~35 分钟出结果）：M2 Gate + 单专家硬路由（干净→A，云→2C-2 CAC*）

### 1.1 三个冻结输入权重（全部 `seed 20261113`，核验 SHA-256 后只读加载）
1. **M2 Gate 权重**：
   - 按需 A10G 路径：`/home/ubuntu/paper1-v72/step2c_v73_2c3/spot_backup/train/M2_multiscale_seed20261113/epoch_12.pt`（或 Spot L4 本地 `/home/ubuntu/paper1-v72/step2c_v73_2c3/train/M2_multiscale_seed20261113/epoch_12.pt`）
   - 只加载其中的 `gate` 子模块（`ImageCloudGate`）并置为 `eval()`、冻结参数。
2. **干净专家 `A`**：
   - `/home/ubuntu/paper1-v72/step2a_seed20261113/train/A/best.pt`（原实测 `S0 = 64.090%`, `F_cloud = 36.274%`）
3. **云下专家 `2C-2 CAC*`**：
   - 按需 A10G 路径：`/home/ubuntu/paper1-v72/step2c_v73_2c1/train/Step2_FT_fromA02_a01_g05_mu0_5ep_seed20261113/epoch_5.pt`（原实测 `S0 = 63.353%`, `F_cloud = 61.243%`；先用 `scp -i ~/.ssh/id_ed25519_sync` 同步一份 23 MB 到 Spot L4 同一路径即可）。

### 1.2 单专家硬路由前向实现（严禁双专家同时跑全批！）
编写脚本 `eval_track2_routed_2c3.py`，复用 `eval_gated_fast_2c3.py` 的 4-worker 并行 `CloudScenesDataset` 和 GPU `FastMetricsGPU`，核心推理逻辑严格按**单专家前向**：
```python
@torch.inference_mode()
def routed_forward(gate, expert_a, expert_cac, x: torch.Tensor, tau: float = 0.5):
    if x.ndim != 4 or x.shape[1] != 40:
        raise ValueError(f"Expected [B,40,H,W], got {tuple(x.shape)}")
    _, g = gate(x)                       # [B, 1, 1, 1]
    is_cloud = (g.reshape(-1) >= tau)    # [B] bool
    logits = torch.empty((x.shape[0], 8, x.shape[2], x.shape[3]), device=x.device, dtype=torch.float32)
    idx_clean = torch.nonzero(~is_cloud, as_tuple=False).reshape(-1)
    idx_cloud = torch.nonzero(is_cloud, as_tuple=False).reshape(-1)
    if idx_clean.numel() > 0:
        logits[idx_clean] = expert_a(x[idx_clean]).float()
    if idx_cloud.numel() > 0:
        logits[idx_cloud] = expert_cac(x[idx_cloud]).float()
    return logits, g.reshape(-1), is_cloud
```

### 1.3 轨道 2 必须输出的评测项（在 `val_19661` 上运行）
1. **主评测（固定 `tau = 0.5`）**：输出至 `eval/Track2_M2Gate_A_CACstar_tau05_seed20261113/`：
   - 标准 `eval_v72` 全套：`eval_summary.json`、`scene_summary.csv`、`metrics.csv`、`block_confusions.csv`；
   - **路由诊断 `routing_stats.json`**，必须精确记录：
     - 干净图（S0，共 19,661 张）被误路由到 `CAC*` 的数量与比例：`clean_misrouted_count`, `clean_misrouted_rate_pct`（**验收红线：`< 0.5%`**）；
     - 云图（S1/S2/S3 × 3 种子，共 `19661 × 9 = 176,949` 张）被误路由到 `A` 的漏检数与比例：`cloud_misrouted_count`, `cloud_misrouted_rate_pct`（同时分 S1 / S2 / S3 分别统计）；
     - 顺手基于同一遍记录的 `g` 向量，零成本额外计算 `tau ∈ {0.3, 0.5, 0.7, 0.9}` 下的干净误路由率与云漏检率对照表（仅作诊断记录，**主结果锁定 `tau = 0.5`**，不看 `F_cloud` 挑阈值！）。
2. **顺手加跑 SCG 跨引擎门控泛化检验（~7 分钟）**：
   - 用同一个 `routed_forward(..., tau=0.5)` 复用 `eval_scg_gated_2c3.py` 跑一次 `val_19661` 的 `SCG`（3 个云种子，4,989 块行），输出至 `scg/Track2_M2Gate_A_CACstar_tau05_seed20261113/`；
   - 同时记录 **SCG 云图被 M2 gate 路由到 `CAC*` 的比例（`scg_routed_to_cloud_pct`）**——这是检验 M2 gate 是否过拟合 `cloud_haze_v2` 的核心跨引擎证据！
3. **轨道 2 验收门槛（`seed 20261113`）**：
   - `clean_misrouted_rate_pct < 0.5%`
   - `S0 ≈ 64.09%`（不低于纯 A 超过 `0.1 pp`）
   - `F_cloud ≥ 61.0%`
   - 完成后立刻将 `eval/Track2_*` 与 `scg/Track2_*` 同步回按需 A10G 与本地 `D:\zzzzz\Chong\第二周\项目工作区\step2c_v73_2c3\`。

---

## 2. 轨道 1（按需 A10G 同步启动，~3.2 小时）：M2 强化版（`M2_plus`，`seed 20261113`，24 轮）

### 2.1 精确架构升级（严格按组长指令，在 `gated_adapter_unet.py` 新增 `mode="multiscale_plus"`）
保持 **A 完全冻结**（`requires_grad=False` + `train()` 锁死 `self.backbone_a.eval()`）与 `ImageCloudGate` 不变，将五级解码器适配器（保留 `full-res`）全部升级为 **双残差块 + 更大 `mid_channels`（`64 → 128` 档位）**：
```python
class DoubleZeroInitResAdapter(nn.Module):
    """每尺度两层零初始化残差块（组长要求：每尺度加一层残差），共用同一 image-level gate g。"""
    def __init__(self, channels: int, mid_channels: int):
        super().__init__()
        self.block1 = ZeroInitResAdapter(channels, mid_channels)
        self.block2 = ZeroInitResAdapter(channels, mid_channels)

    def forward(self, h: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
        h = h + g * self.block1(h)
        h = h + g * self.block2(h)
        return h
```
五级通道配置（每级均使用 `DoubleZeroInitResAdapter`，且全部末层零初始化）：
- `adapter_z`（`256ch`）：`mid_channels = 256`
- `adapter_d4`（`128ch`）：`mid_channels = 128`
- `adapter_q`（`64ch`）：`mid_channels = 128`（原 32/64 升级至 128）
- `adapter_h`（`32ch`）：`mid_channels = 64`
- `adapter_f`（`16ch`，保留 `full-res`）：`mid_channels = 64`

前向顺序：
```python
z_mod = self.adapter_z(z, g)
d4 = self.adapter_d4(self.backbone_a.up4(z_mod, e4), g)
q  = self.adapter_q(self.backbone_a.up3(d4, e3), g)
h  = self.adapter_h(self.backbone_a.up2(q, e2), g)
f  = self.adapter_f(self.backbone_a.up1(h, e1), g)
logits = self.backbone_a.head(f)
```
*(数学保证：初始状态及 `g == 0` 时，每一级 `block1/block2` 输出严格 `0.0`，`logits == A(x)` 逐位一致！)*

### 2.2 开跑前 1 分钟门禁单测（必须先过再训！）
扩展 `verify_frozen_a_gate.py` 加入 `mode="multiscale_plus"` 测试，断言：
1. 初始 `max_abs_diff == 0.0`；
2. 随机化适配器权重 + `gate_threshold = 1.01`（强制 `g=0`）时 `max_abs_diff == 0.0`；
3. 3 步假训练后 `backbone_a` 参数与 18 层 BN buffer 变化全部为 `0.0`，适配器与门控梯度有限且非零；
4. 44 通道输入抛 `ValueError`。
落盘 `verify_frozen_a_gate_m2plus.json`。

### 2.3 轨道 1 训练与评测超参（严格按组长指令）
- **只跑 `seed 20261113` 的 20k**（`train_20k.csv`），`epochs = 24`；
- **损失**：与 M2 完全一致，`beta = 1.0`、`lam = 1.0`；
  - 干净图：`beta * g_clean.mean()`
  - 云图：`CE_cloud + lam * KL(sg(p_A(clean)) || p_cloud) + BCE_with_logits(g_cloud, 1)`
- **优化器与调度**：`Adam`（仅传 `requires_grad=True` 参数），`lr = 1e-4 → 1e-5`（cosine，无 warmup），`batch_size = 32`，`float32`，`grad_clip_norm = 10.0`；
- **保存与评测**：每轮保存 `last.pt`，第 24 轮保存 `epoch_24.pt`；**固定取末轮 `epoch_24.pt`**（不看 `F_cloud` 挑模）跑 4-worker 并行 `S0 + S1–S3` 评测（暂不跑 SCG），输出至 `eval/M2_plus_seed20261113_ep24/`。

### 2.4 轨道 1 过线闸门（严格执行！）
- **过线条件**：`S0 ≥ 63.99%`（不低于纯 A 实测 `64.090%` 超过 `0.1 pp`）且 `F_cloud ≥ 58.5%`；
- **若未过线**：**立即停止，不扩 `seed 20261114 / 20261115`**，汇总轨道 1 + 轨道 2 完整对比报告并同步本地汇报；
- **若过线**：汇报 `seed 20261113` 结果，再补 `seed 20261114 / 20261115`（A10G + Spot L4 双卡并行，含 SCG）。

---

## 3. 最终交付与汇报要求

1. **先报轨道 2**（~35 分钟跑完即可先出简报，不必等轨道 1 3.2 小时跑完），随后轨道 1 跑完后出**双轨总验收报告** `02_Step2C3_双轨验收报告.md` 并同步轻量结果回本地 `D:\zzzzz\Chong\第二周\项目工作区\step2c_v73_2c3\`（不含 `.pt` 大权重）。
2. 报告必须列出：
   - **轨道 2**：`tau=0.5` 的 `S0 / S1 / S2 / S3 / F_cloud / S0 planted / F_cloud planted`、**干净图误路由率（精确件数与 %）**、云图漏检率（总计与分 S1/S2/S3）、**SCG 分数（4,989 块）与 SCG 云图路由至 `CAC*` 的比例**、`tau ∈ {0.3, 0.5, 0.7, 0.9}` 误路由诊断表；
   - **轨道 1 (`M2_plus`)**：参数量、`epoch_24` 的 `S0 / S1 / S2 / S3 / F_cloud / S0 planted / F_cloud planted`、与原 M2（`64.100 / 54.427`）的差值、门控分布 `g_clean / g_cloud`；
   - 合规回执：`split=validation`、`official_test_accessed=false`、`cloud_haze_v2_sha256=19b34161d244...`、两台 GPU 空闲状态确认。
