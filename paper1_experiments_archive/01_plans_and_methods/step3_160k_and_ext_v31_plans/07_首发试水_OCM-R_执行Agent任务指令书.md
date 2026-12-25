# 外部对比实验首发试水任务指令书：`Q01d + E10/E11`（`OmniCloudMask + R → A / CAC*`）

> **致执行 Agent**：本任务是《外部对比实验方案 v3.1》的**第一个试水项目**，采用**两段式闸门**执行：
> - **Phase 1（Q01d 专项验收，约 20–30 分钟）**：安装核验 `omnicloudmask` → 跑完 **4 项防坑单测 + 100 图抽检** → **立刻停止并汇报结果给用户/组长，严禁未经放行擅自启动 Phase 2！**
> - **Phase 2（收到放行后再执行，约 6–10 小时）**：生成 `val_19661`（含 `S0–S3` 与 `SCG`）零泄漏去重 OCM 掩膜缓存 → 跑完 **`E10`（`OCM-R + A` 三种子）** 与 **`E11`（`OCM-R + CAC*` 三种子）** + **端到端时延实测** → 汇总交接。

---

## 0. 铁律与红线（违反任一条立即停止并报错）

1. **严禁触碰 `test_20148`**！全部验证与评测严格仅使用 `validation_manifest.csv`（`val_19661`）与 `train_20k.csv`（仅 Phase 1 抽取 100 张审计图，不训练），所有输出必须写入 `"split": "validation", "official_test_accessed": false`。
2. **严禁修改现有冻结文件**：
   - 不得修改 `cloud_haze_v2.py`（必须硬断言 SHA-256 == `19b34161d244cd5c29e669d09a9b7f1e434d1cd7355f6edcad882312cccb81da`）；
   - 不得修改原 `eval_ar_v72.py`、`eval_scg_v72.py` 及历史权重目录；所有新脚本一律新建在 `$OUT/scripts/` 下（如 `q01d_ocm_audit.py`、`run_ocm_cache.py`、`eval_ocm_r_v31.py`）。
3. **防 OOM 与防满盘硬规**：
   - 15 GB RAM / 0 Swap：**全程锁死 `pin_memory=False`、`num_workers=2`、`prefetch_factor=1`、`eval_batch_size=8`**；
   - **严禁将 `val_19661` 的全部掩膜常驻内存**，必须按分片压缩落盘（`np.savez_compressed` 保存 `uint8` 类别图，全量仅 ~0.5–1.5 GB）；
   - **先跑 `df -h` 检查磁盘**，严禁往剩余空间 < 15 GB 的分区（如旧机 `/opt/dlami/nvme`）写缓存或结果。
4. **波段索引与物理定标死锁（极易出错，逐字核对！）**：
   - ForTy 10 波段顺序为：`0:B2(Blue), 1:B3(Green), 2:B4(Red), 3:B5, 4:B6, 5:B7, 6:B8(NIR), 7:B8A, 8:B11, 9:B12`。
   - `OmniCloudMask` 官方要求 **3 波段 `[Red, Green, NIR]` = `[B04, B03, B08]`**，对应 ForTy 0-based 索引为 **`[2, 1, 6]`**（**绝不是 `[0, 1, 2]`，也绝不是 `B8A` 索引 `7`！**）。
   - 必须从原始 `.npz` 读取**物理反射率 `[0, 1]`**（在加云后、Z-score 标准化之前！**严禁喂分割网络的 Z-score 张量给 OCM！**）。
5. **结束后保持 AWS 实例运行，不要关机或重启**；PowerShell 下统一写本地脚本 → `scp` → `sed -i 's/\r$//'` → `nohup ... > log 2>&1 < /dev/null &`。

---

## 1. Step 0：环境、数据与权重哈希核验（约 5 分钟）

1. **确认服务器工作目录与磁盘**：
   - 在当前可用的 A10G 服务器上定位 ForTy 代码库（含 `cloud_haze_v2.py`、`eval_ar_v72.py`、`eval_scg_v72.py`）、`validation_manifest.csv`、`train_20k.csv`、`norm_stats.json` 与 `val_19661` 数据目录；
   - 新建独立工作目录 `OUT=/home/ubuntu/paper1-v72/ext_v31_ocm_r`（若在其他机器则放在空间充足的根盘目录，记录绝对路径）。
2. **核验全部 9 个冻结文件 SHA-256（缺任何一个先从 S3 `s3://paper1-forty-20261125-7a4c/` 拉取并校验！）**：
   - `cloud_haze_v2.py`：`19b34161d244cd5c29e669d09a9b7f1e434d1cd7355f6edcad882312cccb81da`
   - `validation_manifest.csv`：`9e9f41aa8b3777654bf44f20ea3abecd3e509706541ea4ed33e8caef7ed24ac3`
   - `norm_stats.json`：`bbe9370b99efc208be45b0b609eacc99093e1a6d633f2d8caeeb7e158023d6a0`
   - `A13/best.pt`：`85b61bb95665ae3a33ca4a67eb93a98fffc55611cbed0e9ac8061b642a100098`
   - `A14/best.pt`：`ab4985d937aa743f9309ef115526c1e0c42298a60a65babbdab1c04eec7a61f2`
   - `A15/best.pt`：`aa2c6d74cbfce9045035f0067aed244a20e20275c40e069dcd6654bad323c54d`
   - `CAC*13` (`epoch_5.pt`)：`178b0f9de2708bd98949b9c8153018b4b2278cdcdbdb969220e4c8adeb0d2e85`
   - `CAC*14` (`epoch_5.pt`)：`a9d51b2538601b5b73b4153eebf1d9a39ec491d5f783d1dab3d7e5db4fda4678`
   - `CAC*15` (`epoch_5.pt`)：`cfd4e280d9a08eb750480785df4c4463b6419f1d7b9c2598aa3dc22d9bf360e7`
3. **安装并核查 `omnicloudmask`**：
   - 在项目 Python 环境中安装 `omnicloudmask`（如未安装则 `pip install omnicloudmask`，**记录精确版本号与首次下载的权重文件名/版本**）；
   - **必读源码核查**：用 Python `inspect.getsource` 打印已安装版本中 `predict_from_array`、`predict_from_batch` 与内部归一化/NoData 过滤函数，明确核实：
     1. 函数签名与支持的参数（`patch_size`, `patch_overlap`, `batch_size`, `no_data_value`, `inference_device`, `inference_dtype` 等）；
     2. `no_data_value` 默认值是什么？是按“全 3 波段为 0”还是“任一波段为 0”过滤？是否支持传入负值哨兵（如 `-1.0`）或禁用 NoData 自动判断？

---

## 2. Phase 1（Q01d 专项技术验收，~20–30 分钟 —— 跑完立刻停止汇报！）

编写并运行 `$OUT/scripts/q01d_ocm_audit.py`，严格输出 `$OUT/q01d/q01d_report.json` 与 `$OUT/q01d/q01d_summary.md`：

### 2.1 四项等价与防坑单测（全部写入 `unit_tests` 字段）
- **单测 A（尺度等价性）**：从 `train_20k.csv` 抽取 20 帧含云物理反射率 `[0, 1]`（shape `(20, 3, 128, 128)`，通道 `[B4, B3, B8]`），分别以原始 `[0, 1]` 与 `× 10000.0` 送入 OCM，计算 4 类预测的逐像素一致率与 `class in {1, 2}` 二值掩膜一致率。
- **单测 B（`no_data_value=0` 专项防坑）**：
  - 构造含“真实合法 `0.0` 反射率像素”与“原始 `obs_mask == False` 缺失像素”的测试图；
  - 实测默认 `no_data_value=0` 是否会误把有效 `0.0` 像素标为 NoData/跳过预测；
  - 若支持将缺失位（`obs_mask == False`）设为负哨兵（如 `no_data_value=-1.0`，同时把 `~obs` 填 `-1.0`）或支持关闭 NoData 过滤，实测验证**有效 `0.0` 像元不被误过滤、且缺失位不污染归一化统计**，锁定最终唯一预处理方案并写入报告。
- **单测 C（Batch 独立性 —— 决定缓存去重是否合法）**：取 32 帧，分别以 `batch_size=1`（逐帧推理）、`batch_size=16`、`batch_size=32`（打乱顺序）运行 `predict_from_batch`，断言每帧预测结果与单帧推理**逐像素完全相等（`np.array_equal == True`）**，记录差异像素数（必须为 `0` 才允许开启 Phase 2 缓存去重！）。
- **单测 D（`128×128` 视野检查与实测吞吐）**：
  - 检查 `128×128` 整片推理是否存在 NaN、固定宽度黑边/边界框伪影；
  - 预热 5 个 batch 后，连续推理 `1,000` 帧 `(3, 128, 128)` 记录 A10G 实际吞吐量（`frames/s`）与峰值显存，自动推算 Phase 2 `432,542` 帧所需小时数。

### 2.2 100 图配对抽检（全部写入 `audit_100` 字段）
- 从 `train_20k.csv` 按固定随机种子（`seed=20261216`）分层抽取 **100 个独立样本 ID**（覆盖不同森林主类，**不碰 `val_19661` 与 `test_20148`**）；
- 对每个样本生成配对的 **`S0`、`S1`、`S2`、`S3`**（用 `cloud_haze_v2.apply_eval_scene`，`seed=20261201, target_coverage=0.40, alpha_op=0.60`），**全部 4 个季节均过 OCM**（固定主掩膜 `M_hat = class in {1, 2}`）；
- 在原始有效观测区域 `O == 1` 上统计并报告：
  1. **`S0` 预测云覆盖率（`FPR_S0`）**：绿灯 `≤ 5%` / 黄灯 `5–10%` / 红灯 `> 10%`；
  2. **`S1 / S2 / S3` 逐场景指标**（真值云区 `M ≥ 0.5`）：**Recall**（绿灯 `≥ 75%` / 黄灯 `55–75%` / 红灯 `< 55%`）、Precision、IoU；
  3. **精细分档诊断**：厚云核（`M ≥ 0.95`）Recall、半透明羽化带（`0.05 < M < 0.95`）Recall、云外晴区（`M ≤ 0.05`）FPR、**`class 3`（云影）像素占比**、以及“仅 `class 1`（厚云）”时的 `FPR_S0` 与 `S1–S3 Recall`。

### ⛔ Phase 1 硬停机闸门
- Phase 1 完成后**立即停止**，将 `$OUT/q01d/q01d_summary.md` 与 `q01d_report.json` 同步到本地 `D:\zzzzz\Chong\第二周\项目工作区\step3_160k_gaohui\ext_v31_ocm_r\q01d\` 并汇报给用户！
- **严禁根据抽检结果擅自改类别集合或调阈值**；等待用户/组长确认 Phase 1 结论并下达放行指令后，再执行 Phase 2。

---

## 3. Phase 2（收到放行指令后执行：`E10 OCM-R + A` + `E11 OCM-R + CAC*` 全量评测）

### 3.1 Step 2.1：生成 `val_19661` 零泄漏去重 OCM 掩膜缓存
编写并运行 `$OUT/scripts/run_ocm_cache.py`（输出至 `$OUT/ocm_cache/`）：
- **场景与种子全覆盖**：`S0`（无云种子）、`S1 / S2 / S3` × `EVAL_CLOUD_SEEDS = (20261201, 20261202, 20261203)`、`SCG` × `EVAL_CLOUD_SEEDS`（与 `eval_scg_v72.py` 锁定完全相同的 `SCG_COMMIT = d0787cbdc1b39a7976f89aa085f1430f3207eda6` 和 `SCG_OPTIONS`）。
- **零泄漏去重提速规则**（仅当 Phase 1 单测 C 逐像素一致通过时启用）：
  - 先对 `S0` 全部 `19,661 × 4 = 78,644` 晴空帧跑 OCM 并按样本分块压缩落盘（保存原始 `uint8` 4 类预测 `0/1/2/3`，以便同时支持主配置 `class in {1, 2}` 与敏感性分析 `class == 1`）；
  - 对 `S1 / S2 / S3 / SCG` 的每个样本与季节，计算输入 3 波段物理张量与 `obs_mask` 的内容哈希：若与 `S0` 同季完全一致（未加云的晴空季），**直接引用 `S0` 的真实 OCM 预测缓存**（完整保留全部 `S0` 误检！）；仅对真正被加云修改的季运行 OCM（全量总计 `432,542` 独特帧，减少 `57.6%` 计算量）。
- **逐位等价抽检与原子落盘**：
  - 缓存写完后，随机抽取 **100 个复用帧**重新跑一次 OCM，硬断言与复用缓存 **`np.array_equal == True`**；
  - 全部通过后原子写入 `$OUT/ocm_cache/OCM_CACHE_COMPLETE.json`（含 `omnicloudmask` 版本、预处理口径、总帧数、抽检通过结果与墙钟耗时）。
- 同时输出全量 `val_19661` 上的 **OCM 检测质量汇总表**（`S0` FPR、`S1/S2/S3` Precision / Recall / IoU、厚云核/羽化带 Recall、`class 3` 占比）。

### 3.2 Step 2.2：`E10`（`OCM-R + A` 三种子）与 `E11`（`OCM-R + CAC*` 三种子）全量评测
编写并运行 `$OUT/scripts/eval_ocm_r_v31.py`，依次评测全部 6 个权重（`A13/14/15` 与 `CAC*13/14/15`）：
- **永久固定主掩膜口径**：`cloud_binary_mask = (ocm_class == 1) | (ocm_class == 2)`（`class 3` 不入主掩膜）；
- **100% 复用 `restore_cloudy_ref`**：直接 `from eval_ar_v72 import restore_cloudy_ref`，对每个场景（**包括 `S0` 晴空！严禁直接抄纯 `A` 的 `70.101%`！**）使用 OCM 预测掩膜做同瓦片其余无云有效季中位数恢复，再用 `norm.standardize_with_obs_mask` 标准化后送入模型；
- **完整输出项**（每个模型独立目录 `$OUT/eval/{A13,A14,A15,CACstar13,CACstar14,CACstar15}/`）：
  1. `S0 / S1 / S2 / S3 / F_cloud / SCG` 三类森林 Macro F1 及逐类 F1（`natural / planted / tree_crops`）；
  2. 离线按真值云掩膜分箱的 IoU / F1（`M ≤ 0.1`、`0.1 < M ≤ 0.5`、`0.5 < M ≤ 0.9`、`M > 0.9`）；
  3. 逐 1° 空间块混淆矩阵 `block_confusions.csv`（校验 4,989 块行，供后续配对 Bootstrap 95% CI）；
  4. **零额外检测成本敏感性分析**：直接读取缓存中的 `ocm_class == 1`（仅厚云），在 `A13` 与 `CAC*13`（或全 3 种子若时间充裕）上补报一行 `OCM(thick-only)-R` 对照。

### 3.3 Step 2.3：Block C 端到端效率与显存基准实测
编写并运行 `$OUT/scripts/bench_ocm_r_latency.py`（在同张 A10G、固定 `float32`、预热 20 次 + `torch.cuda.synchronize()` 计时 100 个瓦片）：
- 对比 4 条完整推理管线：① 纯 `A` 单次前向；② 纯 `CAC*` 单次前向；③ `Oracle-R + A`（仅恢复+分割）；④ **`OCM-R + A` 端到端**（4 季 OCM 检测 + `restore_cloudy_ref` + Z-score + `A` 前向）；
- 记录：`Params (M)`、`batch=1` 单瓦片 `P50 / P95` 延迟（ms）、`batch=32` 吞吐量（tiles/s）、GPU 峰值显存（MB）、推理前向次数（4 次 OCM + 1 次分割 = 5 次）。

### 3.4 Step 2.4：汇总交接单并回传本地
- 生成 `$OUT/E10_E11_OCM_R_handoff.md`、`E10_E11_OCM_R_handoff.json` 与 `ocm_r_summary.csv`（含 3 种子 Mean ± SD、与已有 `纯 A` / `Oracle-R + A` / `纯 CAC*` 的同表配对对比、OCM 检测质量表、端到端时延表与全部文件 SHA-256）；
- 将轻量结果包（不含几 GB 的掩膜缓存与大权重）同步回本地 `D:\zzzzz\Chong\第二周\项目工作区\step3_160k_gaohui\ext_v31_ocm_r\` 并向用户汇报！
