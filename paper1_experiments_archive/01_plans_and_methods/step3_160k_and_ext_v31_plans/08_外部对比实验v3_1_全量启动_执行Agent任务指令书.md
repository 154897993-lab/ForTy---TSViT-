# 外部对比实验（v3.1）全量启动 · 执行 Agent 任务指令书（4 机 · 短任务优先版）

> **致执行 Agent**：首发试水 `Q01d + E10/E11`（`OCM-R + A / CAC*`）已全部完成并验收通过。现正式启动剩余全部 **P0 核心外部对比实验（总计 `205.5 净 GPU·h`，4 台 A10G 均衡分配 `50.0–53.5 h/机`，按 `1.4×` 折损约 `3.0–3.1 天` 完工）**。
>
> **本指令书两大最高执行原则**：
> 1. **优先完成耗时少的任务（Shortest-Job-First）**：每台机均严格按 **短任务 → 中任务 → 长任务** 排程，确保前 ~14–20 小时就能出齐全部 `Q01` 门禁、`PASTIS TENT`、`DualSup-Matched (20k & 160k)`、`TENT-PostUpdate (160k)` 与 `TSViT-A` 门禁！
> 2. **遇到任何疑问、歧义或门禁异常，必须立刻停止当前任务并向用户报告——严禁自行猜测、严禁擅自修改公式/超参/轮数/掩膜口径、严禁跳过检查继续跑！**

---

## 0. 铁律、红线与【遇疑即停汇报协议】

### 0.1 绝对红线（违反任一条立即停机）
1. **严禁触碰测试集**：`test_20148` 与 `PASTIS` 各折 `test` 永久封存禁止访问！全部 ForTy 新增评测仅用 `validation_manifest.csv`（`val_19661`，SHA `9e9f41aa…`），PASTIS 仅用各折 `val`；全部输出 JSON 必须写入 `"split": "validation", "official_test_accessed": false`。
2. **严禁修改冻结源码与历史权重**：`cloud_haze_v2.py` 必须始终匹配 SHA-256 `19b34161d244cd5c29e669d09a9b7f1e434d1cd7355f6edcad882312cccb81da`；所有新脚本一律建在独立目录 `OUT=/home/ubuntu/paper1-v72/ext_v31_all/`（或各机根盘剩余空间充足的目录），不动任何历史目录。
3. **单机单卡严格串行 + 防 OOM 内存铁律**（AWS A10G 24GB VRAM / 4 vCPU / 15GB RAM / 0 Swap）：
   - 任意时刻每台 GPU 只跑 **1 个** 训练或评测任务；
   - **全项目强制锁死：`pin_memory=False`**（`True` 会触发主机 RAM OOM！）；
   - 起步 DataLoader 参数：`num_workers=2, prefetch_factor=1, persistent_workers=False`（实测主机 RAM 稳定 `< 10 GB` 才允许提至 `num_workers=4, prefetch_factor=2`）；常规评测 `eval_batch_size=8`（**唯一例外**：`TENT` 必须用 `batch_size=32` 见 §3.3）；
   - 严禁往剩余空间 `< 15 GB` 的分区（如旧机 `/opt/dlami/nvme`）写大文件；所有训练/评测保持严格 `float32` 且与历史一致（`TSViT` 可按规范开 `BF16`）；
   - PowerShell 下统一写本地脚本 → `scp` → `sed -i 's/\r$//'` → `nohup ... > log 2>&1 < /dev/null &` 启动，**结束后保持 AWS 实例运行，不要关机或重启**。
4. **选模防泄漏铁律**：绝不允许依据 `val_19661` 云下分数调任何超参或挑 epoch！所有方法严格执行 §3 中写死的固定轮数 / 选模规则；失败或崩溃的配置必须保留日志如实汇报，不得隐藏。

### 0.2 【强制】遇疑问/异常立即停机并报告清单（出现以下任一情况，立刻停手并汇报！）
1. **依赖文件/权重缺失或 SHA-256 不一致**（尤其是 `DualSup13/14/15 best.pt`、`A_20k seed13 best.pt`、`OCM_CACHE_COMPLETE.json`）；
2. **仓库接口/参数/路径存在任何歧义**（例如不确定该调用哪个脚本、某个模型文件找不到、某开源库版本不兼容、某超参在文档里未写明）；
3. **任一新方法代码适配超过 `4 自然小时` 仍未打通 200-step 闭环**；
4. **`Q01a` 测速**：`TSViT` 双视图 `patch=4` 吞吐 `< 15.5 samples/s`（汇报测速数据，确认统一切 `patch=8` 后再开）；若 `patch=8` 仍 `< 11 samples/s`（单跑 > 14h）立刻停手报批；
5. **`E07 TSViT-A` 红灯**：25 轮 `val_19661` 晴空三类森林 Macro F1 `S0 < 55.0%` 或出现 NaN/不收敛 → **严禁启动任何 `E08/E09`**，立刻汇报；
6. **`Q01c` `MT-sup` 单元测试失败**（相同概率 `L_cm != 0`、不同 one-hot `L_cm != 2`、断梯度、NaN）或前 50 步 $r_L / r_G$ 极端异常（如 `< 1e-4` 或 `> 10`）；
7. **`E12 U-TILISE-10B` 门禁触发**：① 200-step 实测完整训练吞吐 `< 11.11 samples/s`（30 轮超 15h）；② 训完后云区重建 `MAE` 未优于直接含云输入（红灯）→ 立刻停手汇报；
8. **`Q01b` `PASTIS U-TAE` 归一化层核查**：若发现 `U-TAE` 主体为 `GroupNorm` 而非 `BatchNorm2d` → 立刻停下汇报层清单，等确认是否改走 `TENT-GN adaptation`；
9. **显存/内存告警**：运行期间主机 RAM 持续 `> 12.5 GB` 或出现 OOM / NaN loss；
10. **无 `TSVIT_GATE_RELEASED` 全局放行文件**：GPU-2/3/4 严禁擅自启动任何 `E08/E09`。

> **停机报告固定格式（每次停下提问必须包含这 5 项）**：
> `【停机请示 | 机器/任务ID】` → ① 当前步骤与现象 → ② 精确报错日志/关键数值 → ③ 你排查到的可能原因 → ④ 2 个备选处理方案（标明各自耗时影响）→ ⑤ **已暂停该任务等待确认（其他无依赖机器/任务状态说明）**。

---

## 1. H0 开机前预同步与 SHA-256 硬核验（全 4 台机开机第一步）

正式跑任何 GPU 任务前，先在 4 台机核对本地数据与依赖权重（缺项从 `s3://paper1-forty-20261125-7a4c/` 拉取并校验 SHA-256，**核对不通过立刻停机汇报！**）：

- **4 台机共同核验**：
  - `cloud_haze_v2.py`：`19b34161d244cd5c29e669d09a9b7f1e434d1cd7355f6edcad882312cccb81da`
  - `train_parent.csv`（160k, 160,191 行）：`aa0adf990bd9f1fed917202e781b996ac98451fa9da7d9463dc51f5abe79270e`
  - `train_20k.csv`（20,000 行）：`f854b2e2…`
  - `validation_manifest.csv`（19,661 行）：`9e9f41aa8b3777654bf44f20ea3abecd3e509706541ea4ed33e8caef7ed24ac3`
  - `norm_stats.json`：`bbe9370b99efc208be45b0b609eacc99093e1a6d633f2d8caeeb7e158023d6a0`
- **分机专属权重核验**：
  - **GPU-1**：`DualSup13/best.pt`（160k）+ `DualSup_20k` 三种子 `best.pt`（20261113/14/15）；
  - **GPU-2**：`DualSup14/best.pt`（160k）；
  - **GPU-3**：`DualSup15/best.pt`（160k）+ PASTIS Stage 0 缓存（2,433 个 `.npz`）与已训完的 PASTIS `U-TAE` 五折权重；
  - **GPU-4（优先选已存有 `E10/E11` 缓存的那台机！）**：
    - `OCM_CACHE_COMPLETE.json`（SHA `dfd9885e3da860f762c25c4e8b42ad2edff4bbaeb1690fac7f5b45ab701af8c4`）与本机 1,024 分片缓存；
    - `A13/best.pt`（`85b61bb9…`）、`A14/best.pt`（`ab4985d9…`）、`A15/best.pt`（`aa2c6d74…`）；
    - **`A_20k seed13 best.pt`**（记录其精确 SHA-256，供 `E12 U-TILISE-10B` 下游评测）。

---

## 2. 四台服务器最终排期总表（短任务优先 · 总计 `205.5 净 GPU·h`）

> 每台机均按 **最短耗时优先** 排序：预计开机 **前 14–20 自然小时内** 即可交付全部 Q01 门禁 + `E14` + `E06` + `E07` + `E05` 全 3 种子 + `E13` 全 3 种子！

| 顺序 / 净小时 | **GPU-1**（`53.5 h`） | **GPU-2**（`51.0 h`） | **GPU-3**（`50.0 h`） | **GPU-4（OCM 缓存机）**（`51.0 h`） |
| :---: | :--- | :--- | :--- | :--- |
| **第 1 批（极短 · 0–8h）** | `0–2h` **`Q01a`** Dual-BN & TSViT 测速 (`2h`)<br>`2–6.5h` **`E06`** DualSup-M-20k×3 (`4.5h`) | `0–2h` **`Q01b`** JSD & TENT 测速 + PASTIS BN/GN 核查 (`2h`)<br>`2–8h` **★ `E07`** TSViT-A 20k s13 前置门禁 (`6h`) | `0–2h` **`Q01c`** MT-sup 50 步自检 (`2h`)<br>`2–6h` **`E14`** PASTIS TENT 5 折 (`4h`) | `0–5h` **`E13a`** TENT-PostUpdate + A13 (`5h`)<br>`5–9.5h` **`E13b`** TENT-PostUpdate + A14 (`4.5h`) |
| **第 2 批（短 · 6–14h）** | `6.5–12.5h` **`E05a`** DualSup-M 160k s13 (`6h`) | `8–14h` **`E05b`** DualSup-M 160k s14 (`6h`) *(同步汇报 `E07` 供签发 `TSVIT_GATE_RELEASED`!)* | `6–12h` **`E05c`** DualSup-M 160k s15 (`6h`) | `9.5–14h` **`E13c`** TENT-PostUpdate + A15 (`4.5h`) |
| **第 3 批（中 · 12–31h）** | `12.5–27.5h` **`E02`** Cloud Dual-BN 20k×3 (`15h`) | `14–29h` **`E03`** Cloud-JSD 20k×3 (`15h`) | `12–30h` **`E04`** MT-sup 20k×3 (`18h`) | `14–31h` **`E12`** U-TILISE-10B + A20k s13 (`17h`, 先过吞吐与重建门禁) |
| **第 4 批（长 · 27–53.5h）** | `27.5–53.5h` **`E01`** Cloud Dual-BN 160k s13 (`26h`) | `29–39h` **`E08a`** TSViT-DualSup s13 (`10h`, 需屏障)<br>`39–49h` **`E09a`** TSViT-CAC-LN s13 (`10h`, 需屏障)<br>`49–51h` **`Q01e`** Block C 效率/分箱/CI 汇总 (`2h`) | `30–40h` **`E08b`** TSViT-DualSup s14 (`10h`, 需屏障)<br>`40–50h` **`E09b`** TSViT-CAC-LN s14 (`10h`, 需屏障) | `31–41h` **`E08c`** TSViT-DualSup s15 (`10h`, 需屏障)<br>`41–51h` **`E09c`** TSViT-CAC-LN s15 (`10h`, 需屏障) |

---

## 3. 逐项冻结实现规范（严格照办，有疑问立即停机！）

> **全方法统一评测口径（简称 `F`）**：全量 `val_19661` 的 `S0`、`S1–S3`（`coverage=0.40, alpha_op=0.60`, `EVAL_CLOUD_SEEDS=[20261201,20261202,20261203]`）、`F_cloud`、`SCG`（`SCG_COMMIT=d0787cb`）、逐类 F1（重点 `planted`）、离线真值掩膜四分箱（`M≤0.1 / 0.1–0.5 / 0.5–0.9 / >0.9`）与 `block_confusions.csv`（21,619 行）+ `scg_block_summary.csv`（4,989 行）。
> **全方法默认训练云口径**：冻结 `cloud_haze_v2.py` 默认逐样本随机云（`cov~U(0.20,0.65), alpha∈{0.35,0.60,0.85}`，`--rand-cloud-v81` 关闭）。

### 3.1 `E05` & `E06`：`DualSup-Matched`（160k × 3s & 20k × 3s，最高优先预算公平对照）
- **实现**：基于 `train_anchored_160k.py` 复制新建 `train_dualsup_matched.py`，严格对齐 `CAC*` 阶段二日程：
  - 加载已有 `DualSup` 的 `best.pt`；
  - 新初始化 `Adam(lr=5e-5 -> 1e-5, step-wise cosine, weight_decay=0.0)`，续训 **5 轮**（同 epoch 26–30 数据顺序与云流，**注意把脚本里默认验证 `batch_size=32` 改为 `8`**）；
  - 损失严格保持 `DualSup` 原生：`CE_V(p_clean, y) + CE_V(p_cloud, y)`（**无 KL、无锚点、保持 DualSup 原生共享 BN 路径**）；
  - **固定选模**：取 **`epoch_5.pt`**，跑全量 `F` 评测。

### 3.2 `E01` & `E02`：`Cloud Dual-BN`（AdvProp-inspired，20k × 3s + 160k × 1s `seed13`）
- **实现**：在 `ForestUNet` 架构上复制新建 `ForestUNetDualBN`：卷积、编解码、分类头全共享，仅将所有 `nn.BatchNorm2d` 拆分为两套**完全独立**的 `clean_bn` 与 `cloud_bn`（running stats 与仿射参数 $\gamma, \beta$ 全隔离）；
- **训练**：25 轮（`lr=1e-3 -> 1e-5`, warmup 1ep + cosine, `bs=32`），晴空前向走 `clean_bn`、含云前向走 `cloud_bn`，损失为等权双视图硬标签 `CE_V(p_clean, y) + CE_V(p_cloud, y)`（**无 KL、无 CE 降权**）；
- **选模与推理红线**：
  - 末三轮（ep23–25）在 `val_19661` 纯晴空 `S0` 上**统一走 `clean_bn`** 选最高者（同分取较早轮）；
  - **主评测红线**：全场景（`S0 / S1–S3 / SCG`）**统一固定走 `clean_bn`**；另补充跑一套全场景**统一固定走 `cloud_bn`** 供附表对比；**严禁按真值场景切换 BN！**

### 3.3 `E03`：`Cloud-JSD`（AugMix-inspired，20k × 3s）
- **实现**：同 `ForestUNet` 骨干，25 轮（`lr=1e-3 -> 1e-5`, `bs=32`），晴空与物理含云双视图；
- **损失**：双视图硬标签 CE + **标准对称 Jensen-Shannon 散度**（两视图均保留梯度、无 `detach`；`p_mix = 0.5*(p_clean + p_cloud)`，`JSD = 0.5*(KL(p_clean || p_mix) + KL(p_cloud || p_mix))`，严格有界于 `[0, ln 2]`；手写实现：`log_p_mix = torch.clamp(p_mix, min=1e-7).log()`，`jsd = 0.5 * ((p_clean * (log_p_clean - log_p_mix)).sum(-1) + (p_cloud * (log_p_cloud - log_p_mix)).sum(-1))` 在有效像元 `V==1` 上求均值；沿用 `v72` 线性 2 轮预热 `η(e)=min(1, e/2)`，权重 `λ=1.0`）；
- **选模**：末三轮（ep23–25）最高 `val_19661` 晴空 `S0`，跑全量 `F` 评测。

### 3.4 `E04`：`MT-sup`（MaskTwins-inspired supervised complementary masking，20k × 3s）
- **冻结 10 行精确实现**（同 `ForestUNet` 骨干，25 轮，`lr=1e-3 -> 1e-5`, `bs=32`，3 次前向）：
  - `xh` 为冻结 `cloud_haze_v2` 生成的含云图（Z-score 后）；
  - 生成 `16×16` 网格的 `Bernoulli(0.5)` 掩码并最近邻上采样为 `128×128`（即 `8×8` 像素块），跨 4 季与 10 波段共享，构造严格互补两视图 `x1 = D * xh`、`x2 = (1 - D) * xh`（Z-score 后被遮挡位填 `0.0`）；
  - 三次前向 `zc, z1, z2 = f(xc), f(x1), f(x2)`，`p1, p2 = softmax(z1), softmax(z2)`；
  - 损失严格写死为：
    $$\mathcal{L}_{ce} = \text{CE}_V(z^{(c)}, y) + 0.5\cdot\left[\text{CE}_V(z^{(1)}, y) + \text{CE}_V(z^{(2)}, y)\right]$$
    $$\mathcal{L}_{cm} = \frac{1}{|V|}\sum_{i\in V}\sum_{c=1}^{8}(p_{ic}^{(1)} - p_{ic}^{(2)})^2,\quad \mathcal{L} = \mathcal{L}_{ce} + \mathbf{1.0}\cdot \mathcal{L}_{cm}$$
  - **关键约束**：`L_cm` 类别维 **`sum`**、有效像素维 **`mean`**，双互补分支均保留梯度（不 `detach`），`V` 不因块遮挡删减监督像素；推理时单次原始输入、无随机掩码；
- **`Q01c` 必过自检**（跑完汇报再进 25 轮）：① 相同概率 `L_cm == 0`、不同 one-hot `L_cm == 2`、有效像素翻倍不变；② 前 50 步记录最后共享层的 $r_L = L_{cm}/(L_{ce}+\epsilon)$ 与梯度范数比 $r_G$；③ 实测单种子预计 ≤ `6h`。
- **选模**：末三轮最高 `val_19661` 晴空 `S0`，跑全量 `F` 评测。

### 3.5 `E13` & `E14`：`TENT-Episodic-PostUpdate`（ForTy 160k × 3s + PASTIS 5 折 val）
- **绝对防坑：严禁返回更新前的 logits！必须采用两遍前向（`TENT-Episodic-PostUpdate`）**：
  - 固定超参：**`batch_size = 32`**、`steps = 1`、`Adam(lr=1e-4, betas=(0.9, 0.999))`、`episodic = True`；
  - 每个 batch 严格执行：
    1. 重置模型权重与优化器状态回源 checkpoint；
    2. 仅将 `nn.BatchNorm2d` 置为使用当前 batch 统计（`track_running_stats=False` 或临时用批统计，**严禁改写源 running stats**），仅打开 BN affine 参数（`weight, bias`）的 `requires_grad=True`，其余层及 Dropout 冻结关闭；
    3. 第 1 遍前向得 `logits_pre`（**顺手记录为免费的 `BN-only` 0-step 对照预测！**）→ 仅在推理可见有效观测区域计算香农熵（**严禁读标签或 Oracle 云掩膜！**）→ `loss.backward()` → `optimizer.step()`；
    4. **第 2 遍前向**：在 `torch.no_grad()` 下保持同批 BN 统计规则再次前向得 `logits_post` 并计分！
  - `S0 / S1 / S2 / S3 / SCG` 各场景独立初始化、固定样本顺序；
- **`Q01b` 必核**：① 实测 `ForestUNet` 开启梯度 + Adam 状态、**`bs=32`** 的峰值显存与单种子预计耗时；② 打印 `PASTIS U-TAE` 全部归一化层类型与可训练参数量（**若 `U-TAE` 主体为 `GroupNorm` 而非 `BN2d`，立刻停机汇报确认是否改称 `TENT-GN adaptation`！**）。

### 3.6 `E07` / `E08` / `E09`：`TSViT` 跨骨干验证（`20k`：A ×1 + DualSup ×3 + CAC-LN ×3）
- **输入与架构冻结配置**：输入 `[B, 4, 10, 128, 128]`（固定四季位置编码，不虚构日期），输出 8 类；`dim=128, temporal_depth=4, spatial_depth=4, heads=4, dim_head=32, mlp_dim=256, dropout=0.1, emb_dropout=0.1`；**必须逐像素解包预测输出（如 `patch=8` 每 token 预测 `8×8×8`），严禁低分辨率插值毁掉森林边界**！
- **训练预算完全一致**：三组全部固定 **25 轮、`eff_bs=32`（micro `bs=4` 或 `8` + 梯度累积，每步必须是 32 个独立原始样本，精确 `15,625` 次更新步）、无阶段二**；`AdamW(lr=5e-4 -> 5e-6, wd=0.01, warmup=3ep, cosine, grad_clip=1.0, BF16)`；
- **`Q01a` `patch_size` 门禁**：200-step 实测双视图 `patch=4` 吞吐，达 **`≥ 15.5 samples/s`**（单次 ≤ 10h）则全 7 组统一锁 `patch=4`，否则统一锁 `patch=8`（**严禁按精度在 4/8 间挑模，选定后立刻汇报**）；
- **★ `E07 (TSViT-A seed13)` 前置收敛门禁 & 跨机屏障**：
  - GPU-2 在 `2–8h` 跑完 `E07` 后立刻汇报 `ep21–25` 逐轮 `S0`（三类森林 Macro F1）与线性斜率 `s`：
    - 🟢 `S0 ≥ 60.0%` 且 `|s| ≤ 0.20 pp/轮` → 写 `TSVIT_GATE_RELEASED` 放行 `E08/E09`；
    - 🟡 `55.0% ≤ S0 < 60.0%` → 汇报 train loss/LR 曲线，确认无 bug 后放行；
    - 🔴 **`S0 < 55.0%` 或数值异常 → 立刻停机汇报，严禁启动任何 `E08/E09`！**
- **`E09 (TSViT-CAC-LN)` 损失**：直接继承一阶段 `CE_V(p_c, y) + 0.2·CE_V(p_h, y) + 1.0·KL_V(sg(p_c) || p_h)`（无 Clean-BN、无阶段二）；末三轮最高 `val_19661` 晴空 `S0` 选模。

### 3.7 `E12`：`U-TILISE-10B + A_20k (seed13)`（深度多时相光学去云两阶段，GPU-4）
- **输入与训练协议**：在 GPU-4 克隆/锁定官方 `prs-eth/U-TILISE` 源码并适配为 **`T=4, C=10, H=W=128` 整图输入输出**（不裁剪时间与空间维）；在 `train_20k` + 冻结 `cloud_haze_v2` 配对上从头训练 **30 轮**（锁定 `seed=20261113`），目标为加云前的有效原始反射率 `[0, 1]`；
- **损失与选模**：在加云前原始有效观测区域 $O_{\text{pre}}=1$ 上算像素级 **L1 重建损失**（分别记录全图与云区 $V_{\text{cloud}} = \{O_{\text{pre}}=1\}\cap\{M\ge 0.5\}$ 的 L1，**切勿把云区标成 $O=0$！**）；仅按验证集云区重建 MAE 最低选最佳去云权重（**严禁看下游分割分数挑去云模型**）；
- **两道硬门禁**：
  1. **开训前吞吐门禁**：200-step 完整训练链路实测吞吐必须 **`≥ 11.11 samples/s`**（30 轮 ≤ 15h），不足立刻停机汇报！
  2. **接入 `A_20k` 前云区重建门禁**：计算有效云区 `[0,1]` 反射率（`data_range=1.0`）的 `MAE / PSNR / SSIM`（先算整图局部 SSIM map 再对云区中心取均值），对比含云原图 ($D$) 与 `Oracle-R` ($R$)：绿灯需 `MAE_U ≤ 0.80 MAE_D`、`PSNR_U − PSNR_D ≥ 1.0 dB`、`MAE_U ≤ 1.10 MAE_R`；**若 `MAE_U ≥ MAE_D`（红灯）立刻停机汇报！**
- **同掩膜公平评测**（严格仅入 `20k` 表，接冻结 `A_20k seed13`）：
  - 主测试：**`OCM-U`**（复用本机 GPU-4 的 `OCM_CACHE_COMPLETE.json` 预测掩膜回填云区）vs `OCM-R (A_20k)`；
  - 补充测试：**`Oracle-U`**（真值掩膜回填云区）vs `Oracle-R (A_20k)`；均跑全量 `F+`（含端到端时延）。

### 3.8 `Q01e`：Block C 统一效率、掩膜分箱与统计汇总
- 同 A10G 严格 `float32`（`TSViT` 另注 `BF16`），预热 20 次 + `torch.cuda.synchronize()` 计时 100 瓦片，补齐所有新增方法（`Cloud Dual-BN`、`Cloud-JSD`、`MT-sup`、`TSViT`、`TENT-PostUpdate`、`U-TILISE-10B + A`）的 `Params / FLOPs / batch=1 P50 & P95 ms / batch=32 吞吐 / 峰值显存 / 前向次数`，并与 `E10/E11` 汇总成完整 Block A/B/C 验证表及空间块配对 Bootstrap 95% CI（`2,000` 次）。

---

## 4. 每完成一个任务的标准交付与回传
每完成 1 个任务（尤其是第一批极短任务 `Q01a/b/c`、`E14`、`E06`、`E07`、`E05`、`E13`），**立刻同步轻量结果（`.md/.json/.csv` + SHA-256，不含大权重）到本地 `D:\zzzzz\Chong\第二周\项目工作区\step3_160k_gaohui\ext_v31_all\<任务ID>\` 并汇报**，汇报必须包含：
1. 任务 ID、机器、墙钟耗时、选定 epoch / 门禁灯号；
2. 核心指标：`S0 / S1 / S2 / S3 / F_cloud / SCG / planted F1`（及对应配对差值）；
3. 权重/结果 SHA-256、合规确认（`split=validation, official_test_accessed=false`）及下一步即将启动的任务。
