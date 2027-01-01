# Phase 5B 任务指令：全量纯推理迁移至正式 ForTy `test_20148`（Table 4 推理项 + Fig. 4 云压测曲线 + Fig. 5b）

## 1. 目标与背景
组长要求“能用测试集的都用测试集”。本阶段（Track 1：零重训纯推理）利用 **已验齐备的 13 枚 160K 权重** 与 **S3 上已预打包的正式 `test_20148` 1,024 个 `.tar` 分片 + `runtime.tar.gz`**，在运行中的 **弗吉尼亚 L4 Spot（`54.236.11.198`，`forest-key.pem`）** 上将原论文 Table 4 全部纯推理项、全模型云厚四分箱（含 `M>0.9`）以及 Fig. 4 全部云压测曲线彻底迁至正式 **`test_20148`（20,148 patches）**。

## 2. 资产与严格防泄漏/一致性红线
- **运行服务器**：弗吉尼亚 `g6.xlarge` Spot（`i-0ad275353414100d2`，IP `54.236.11.198`，私钥 `C:\Users\lenovo\.ssh\forest-key.pem`，venv `/opt/dlami/nvme/p012_venv`；保持 `spotwatch_va` 运行，严禁终止 Spot）。
- **严禁触碰其他任何 EC2 实例**（包括 `98.93.228.132`、`3.36.56.195` 及已关机实例）。
- **严禁将 AWS 凭证上传至远端服务器**：拉取 S3 `test_20148` 1,024 个 `.tar` 分片时，请在**本地**用 `aws s3 presign --expires-in 14400` 批量生成临时 HTTPS URL 列表文件上传到弗吉尼亚并发下载（下载完删除 URL 列表文件），并用 `shard_checksums.json` 校验全部分片完整性！
- **本地已备好的 runtime 与权重**：
  - 官方冻结 runtime：`D:\zzzzz\Chong\第二周\项目工作区\p1_v17_revision\experiments\phase5b_test20148_full\runtime.tar.gz`（含 `official_eval.py`、`test_20148_manifest.csv`、`norm_stats.json`、`shard_checksums.json`、`work/repo/` 冻结 `v72` 代码及 `vendor/` `satellite_cloud_generator-0.4`）。
  - 弗吉尼亚已有 9 枚已验核心权重：`/opt/dlami/nvme/p012_00109/weights/`（`A13..15`、`DualSup13..15`、`CACstar13..15`）。
  - 本次需补充上传至弗吉尼亚并校验 SHA-256 的 4 枚本地已抢救权重：
    - `G13`: `experiments\phase5_recovered_weights\i-073151d1565d3964e\home\ubuntu\paper1-v72\step3_160k_gaohui\g-scan-v2-20261214\weights\G13\best.pt`（SHA `8883df593dca09d7a83a3b2d9c07f8c62d156b6e69936ef55351c7bc8932a21c`）
    - `G14`: `experiments\phase5_recovered_weights\i-073151d1565d3964e\home\ubuntu\paper1-v72\step3_160k_gaohui\train\G14\best.pt`（SHA `1a50c5aea857c5a762ea0322a79211bf431c243f378c8f096d1b0d92392a92ee`）
    - `G15`: `experiments\phase5_recovered_weights\i-073151d1565d3964e\home\ubuntu\paper1-v72\step3_160k_gaohui\train\G15\best.pt`（SHA `0ee4405aa7231d5252a1f6923e10f7766eddf2ab40edea17202dc0b964fc7480`）
    - `E05_s13`: `experiments\phase5_recovered_weights\i-0ca0077db5dc46ad5\E05\seed13\epoch_5.pt`（SHA `5b46a54c3cd78308936bef3dc3b63c9949e195f69c5405c1efe3c349a06be098`）
  - 原 `ext_v31_all` / `ext_v31_ocm_r` 参考脚本：`ForTy---TSViT-\paper1_experiments_archive\06_external_comparison_v31\ext_v31_all\scripts\` 与 `ext_v31_ocm_r\scripts\`（请严格复用其中的 `eval_e13_tent.py`、`eval_ocm_r_v31.py`、`run_ocm_cache.py`、`ocm_v31_common.py`、`eval_forty_standard.py` 逻辑，仅将 split/data_root 指向官方 `test_20148_manifest.csv` 与 staged `shards/`）。
- **硬数值与协议一致性门禁**：
  - 严格 FP32：`torch.backends.cudnn.allow_tf32 = False`、`torch.backends.cuda.matmul.allow_tf32 = False`、`torch.backends.cudnn.benchmark = False`。
  - 核验 `cloud_haze_v2.py` SHA-256 = `19b34161d244cd5c29e669d09a9b7f1e434d1cd7355f6edcad882312cccb81da`；`norm_stats.json` SHA-256 = `bbe9370b99efc208be45b0b609eacc99093e1a6d633f2d8caeeb7e158023d6a0`。
  - **Pre-flight 对账门禁**：正式开跑前，先跑 `A13` S0（及 S1 种子 `20261201`）在 staged `test_20148` 上，核对有效像元精确等于 `281,982,992` 且 `S0 forest_macro_f1` 与 Phase 1 Table 2 / B0-1 差值 `<0.001 pp`；通过后再启动全部 Wave！

## 3. 执行波次与任务明细（弗吉尼亚远端目录 `/opt/dlami/nvme/phase5b_test20148/`）

请全程在 `tmux` 内运行，**每完成一个子任务/模型立即增量回传本地** `D:\zzzzz\Chong\第二周\项目工作区\p1_v17_revision\experiments\phase5b_test20148_full\results\`（防 Spot 回收丢数据！），并监控 NVMe 空间（预计分片 ~22 GB + OCM 缓存 <15 GB，总占用远低于 229 GB）。

### Wave 1：Table 4 推理项 + 全模型云厚四分箱（含 `M>0.9`）on `test_20148`
全部采用冻结评测口径：`S0`、`S1/S2/S3`（`cov=0.40, alpha=0.60` × 3 云种子 `20261201, 20261202, 20261203`）、`SCG`（`SatelliteCloudGenerator` × 3 云种子 `20261201..20261203`），以及 4 档云厚分箱（`M <= 0.1`, `0.1 < M <= 0.5`, `0.5 < M <= 0.9`, `M > 0.9`，pooled over `S1+S2+S3 × 3 seeds` on `V==1`）：
1. **核心 5 组模型云厚四分箱补齐（+ S1–S3 对账复验）**：
   - `Clear-Only` (`A13, A14, A15`)
   - `Oracle-Median` (`A13, A14, A15` + `eval_ar_v72.restore_cloudy_ref` 真值掩膜修复) — 填补此前缺失的 `M>0.9`！
   - `Random-Erase` (`G13, G14, G15`)
   - `DualSup` (`DualSup13, DualSup14, DualSup15`) — 填补此前缺失的 `M>0.9`！
   - `CAC` (`CACstar13, CACstar14, CACstar15`)
   - （注：以上 5 组在单次遍历每个云场景数据时可同时喂给全部 12 枚模型/Oracle 前向，避免重复生成 12 次云掩膜，可提速 **5–8 倍**！）
2. **`DualSup-Matched (E05)` `seed13` 全套评测**（`S0` + `S1–S3 × 3` + `SCG × 3` + 4 档云厚分箱 + `block_confusions.csv` + `scg_block_summary.csv`）：
   - 使用抢救的 `E05/seed13/epoch_5.pt`（SHA `5b46a54c…`）；脚本模块化保留接口，便于 Track 2 补训完 `s14/s15` 后直接复用补跑。
3. **`E13`：`BN-Recal` (`BN-only`) & `TENT-1step` (`TENT-Episodic-PostUpdate`) on `test_20148`**：
   - 严格遵循原 `eval_e13_tent.py` 协议（`bs=32`, `steps=1`, `Adam lr=1e-4`, episodic per-batch reset, pass-1 记录 `BN-only`, pass-2 记录 `TENT-post`, 全 `S0` / `S1–S3 × 3` / `SCG × 3` / 4 档云厚分箱 / `block_confusions`），跑齐 `A13, A14, A15` 3 颗种子！

### Wave 2：`E10`（`OCM-Median + Clear-Only`）& `E11`（`OCM-Median + CAC`）on `test_20148`
- 严格遵循原 `ext_v31_ocm_r`（`run_ocm_cache.py` + `eval_ocm_r_v31.py` + `ocm_v31_common.py`）的 **同一口径**（OCM 1.8.1，相同波段映射与 `sentinel_neg1` 规则，主口径 class `{1, 2}` 修复，附 `thick_only` class `{1}` 敏感性）：
  - 对 `test_20148` 生成 `S0`、`S1–S3 × 3`、`SCG × 3` 的 OCM 云掩膜（可按分片流式/落盘 NVMe 缓存后立即评测并释放大缓存）；
  - 跑齐 `A13, A14, A15`（`E10`）与 `CACstar13, CACstar14, CACstar15`（`E11`）的全部 `S0 / S1–S3 / SCG / 4 档云厚分箱 / block_confusions`！
  - 注：若流式逐片做 OCM 推理并同时评估 6 枚权重（`A13–15` + `CACstar13–15`），既节省磁盘又避免重复读盘，请核实与 `eval_ocm_r_v31.py` 逐像元等价后选用最高效实现！

### Wave 3：Fig. 4a / 4b / 4c 全套云压测曲线迁移至 `test_20148`
严格对照原论文 Fig. 4a/4b/4c 的实验网格（全部在 `test_20148` 20,148 patches 上跑，严格 FP32，同场景多模型共享云生成大幅提速）：
- **Fig. 4a（Coverage Sweep）**：场景 `S3`（2-Season Overlap），`opacity = 0.60`，`coverage ∈ {0.20, 0.40, 0.60, 0.80}` × 3 云种子（`20261201..20261203`） × 3 训练种子，模型：`Clear-Only`、`Oracle-Median`、`Random-Erase`、`DualSup`、`CAC`（其中 `0.40` 直接与 Wave 1 交叉核验一致性）。
- **Fig. 4b（Opacity Sweep）**：`coverage = 0.40`，`opacity ∈ {0.25, 0.45, 0.60, 0.75, 0.90}` × 3 场景（`S1, S2, S3`）× 3 云种子 × 3 训练种子（求 `F_cloud`），模型：`Clear-Only`、`Oracle-Median`、`Random-Erase`、`DualSup`、`CAC`（其中 `0.60` 直接与 Wave 1 交叉核验一致性）。
- **Fig. 4c（CAC Coverage × Opacity Grid）**：场景 `S3`，单固定云实现（`seed = 20261201`），`coverage ∈ {0.20, 0.40, 0.60, 0.80}` × `opacity ∈ {0.25, 0.45, 0.60, 0.75, 0.90}`（20 格）× 3 训练种子 `CACstar13..15`。

## 4. 产出与交付要求
1. 本地结果根目录：`D:\zzzzz\Chong\第二周\项目工作区\p1_v17_revision\experiments\phase5b_test20148_full\`
2. 输出标准化汇总 CSV/JSON：
   - `summary/table4_test20148_summary.csv` & `.json`（所有模型 `S0, S1, S2, S3, F_cloud, SCG, M<=0.1, 0.1<M<=0.5, 0.5<M<=0.9, M>0.9` 的 3 种子 Mean ± SD 与逐种子明细）
   - `summary/fig4a_coverage_sweep_test20148.csv`
   - `summary/fig4b_opacity_sweep_test20148.csv`
   - `summary/fig4c_cac_grid_test20148.csv`
   - `summary/fig4d_binned_test20148.csv`
   - `summary/parity_check_vs_table2.json`（核验 5 组核心模型在 Wave 1 复跑的 `S0–S3` 与 Phase 1 Table 2 最大差 `<0.01 pp`）
   - `SHA256SUMS.txt` 与完整回执 `PHASE5B_RECEIPT.md`
3. **关键要求**：
   - 保持 `test_20148` 1,024 分片留在弗吉尼亚 NVMe `/opt/dlami/nvme/phase5b_test20148/shards/`（先不删，方便后续 Track 2 补训完 `E05 s14/s15` 直接评估！），但删除临时 presigned URL 文件。
   - **不要终止弗吉尼亚 Spot**，保持 `spotwatch_va` 运行。
   - **每个 Wave 完成后可在结果目录落盘；全部 Wave 1–3 完成并校验通过后，写 `PHASE5B_RECEIPT.md` 并立即用 `herdr agent prompt w3:p1 "<简明摘要与回执路径>"` 通知我！**
   - 若先完成 Wave 1（或中途预估耗时超过 4 小时），也可先同步汇报一次实测耗时与进度，但不要停机等待。
