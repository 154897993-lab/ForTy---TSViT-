# PASTIS Fold 1 执行前口径确认说明（高辉侧）

- **日期（UTC）**：2026-12-14
- **依据**：`给组员的正式放行与分工回复（v5.4 含 PASTIS）.md`、`PASTIS_G0确认与Fold1交接.md`、`03_PASTIS五折联调与环境数据准备设计方案.md`
- **状态**：Stage 0/G0 已确认，数据已就绪；**尚未启动任何 PASTIS GPU 任务**，等组长书面确认下述口径后立即开跑。

---

## 一、已完成与已核实

1. **G0 已完成**：Stage 0 的 2,433 份 44 通道双视图缓存、五折清单、每折 train-only 归一化均已核验；`stage0_verification.json` 显示 `cache_hashes_verified=2433`、`all_44_channel_inputs=true`、`sealed_fold_test_manifests=5`、`pastis_test_evaluated=false`。
2. **数据已落到两台 Oregon 机器**：`18.237.94.123` 和 `34.219.34.96` 各同步 6.6 GB 缓存（2,433 个 `.npz`）+ 元数据；抽检 `10000.npz` 的 SHA-256 与 `cache_sha256.csv` 一致。两台均为 A10G 23 GB，当前 GPU 空闲。
3. **代码现状**：仓库里**没有** U-TAE/PASTIS 训练代码；按 v5.4，`pastis_dataset.py`、`pastis_train.py`、`configs/pastis.yaml`、`run_pastis_fold1.sh` 属于高辉侧待收尾项。官方 U-TAE 仓库可访问，HEAD 为 `987874e27a98bb399277f2d55eb010744d26f881`，可锁定该 commit。
4. **接口核对**：现有 ForTy 权重是 `ForestUNet(in_channels=40, num_classes=8)`；PASTIS 缓存是 **44 通道**（4 季 ×（10 波段 + NDVI））、**19 类**（原始 0 和 19 并入忽略桶，作物 1–18 参与评测）。因此**现有 ForTy 权重不能直接前向 PASTIS**，必须按 U-TAE 从头训练，或另行定义迁移协议。

---

## 二、需要组长确认的四个问题

### Q1：五组的定义与损失映射

v5.4 和 `PASTIS_G0确认与Fold1交接.md` 冻结的是 **Fold 1 两组：DualSup + CAC***（U-TAE 骨干）。最新口头指示是 **A、DualSup、CAC、CAC*、G 五组都上**。PASTIS 设计文档只冻结了 DualSup/CAC* 的接口，A/CAC/G 没有 PASTIS 版本的定义。

我按 ForTy 定义平移的建议如下，请组长逐行确认或修改：

| 组 | 建议的 PASTIS 训练方式 | 关键超参 |
| :--- | :--- | :--- |
| A | clean 视图单视图 CE | 与 ForTy A 相同 |
| DualSup | `CE(clean) + CE(cloud)`，无 KL | 与 ForTy DualSup 相同 |
| CAC | `CE(clean) + α·CE(cloud) + λ·KL(sg(p_clean)‖p_cloud)` | α、λ 取 ForTy CAC 默认（请确认具体值） |
| CAC* | CAC 损失 + ForTy 2C-2 锁死配方：Clean-BN、α=0.2、λ=1.0，25 轮 + 5 轮 clean-anchored 微调 | 固定取 `epoch_5.pt` |
| G | clean 视图 + 等预算矩形擦除（对齐 ForTy G 的 `apply_g_rect_erase_zscore`），不使用 PASTIS cloud 视图 | 擦除预算按 cloud 视图云量匹配 |

> 关键待定：**CAC 与 CAC* 是否都要跑**；若都跑，CAC 的 α/λ 是多少、是否也带 Clean-BN；G 的擦除预算按什么口径匹配。

### Q2：种子、轮数与早停

- **种子**：PASTIS 设计文档固定 `seed=20261113`。但现有 ForTy 按 13/14/15 三种子组织；如果 PASTIS 五组也要三种子，则是 15 个权重 × 5 折，远超原预算。请确认：
  - 方案甲：每组只跑 `seed 20261113`（Fold 1 五组共 5 次）；
  - 方案乙：A/DualSup/CAC/CAC* 各 3 种子、G 组 3 种子（Fold 1 共 15 次）。
- **轮数/早停**：设计文档写“先按 fold 1 的 val 曲线锁定总轮数与早停耐心”。是否授权默认 **100 epochs 上限、val mIoU 早停 patience 20、唯一选模指标 mIoU**？锁定后套用到其余折，不按 test 调参。

### Q3：“把已有权重拉去跑 PASTIS”具体指什么

这是最关键的歧义，两种理解的计算量和代码完全不同：

1. **U-TAE 从头训练**（v5.4/设计文档口径）：A/DualSup/CAC/CAC*/G 按上表在 PASTIS 上各自训练；ForTy 的 A13–A15、DualSup、CAC* 权重**不参与**。此时“等最后一个 G 训完再补 PASTIS”没有技术依赖，只需按机器排期。
2. **已有 ForTy 权重迁移到 PASTIS**：把每个已训权重（A13–15、DualSup13–15、CAC13–15、CAC*13–15、G13–14，G15 训完补上）作为初始化，在 PASTIS 上微调或做线性探针。这需要另行冻结：40→44 通道适配方式（是否丢 NDVI）、8→19 类新头、冻结范围、微调轮数、用哪折、选模指标。

请组长明确选 1 还是 2；若选 2，请给出上述迁移协议。**在确认前我不会自行发明配方开跑。**

### Q4：折次分工与预算

- 若 Fold 1 五组都过 G3，是否仍按 v5.4：高辉跑 folds 2–3、阮业诚跑 folds 4–5？
- 粗略预算（单次 Fold 全量按 4–6 GPU·h）：
  - Fold 1 五组：20–30 GPU·h；
  - folds 2–5 若五组全跑：80–120 GPU·h；
  - 合计约 100–150 GPU·h，两台 A10G 串行约 2–4 天。
- 若只对 DualSup/CAC* 扩折（v5.4 原案），其余三组只报 Fold 1，则 folds 2–5 为 32–48 GPU·h。请确认采用哪种。

---

## 三、建议的默认执行方案（组长确认后立即执行）

1. **代码**：按设计文档补 `pastis_dataset.py`、`pastis_train.py`、`configs/pastis.yaml`、`pastis_eval.py`、`run_pastis_fold1.sh`；U-TAE 锁定官方 commit `987874e`，只加 wrapper，不改官方源码。
2. **G1 smoke**：Fold 1 五组各跑 200 步，检查 44×128×128 输入、19 类、ignore 0、clean/cloud 视图不同、无云掩膜输入、loss 有限、checkpoint 可重载、前 20 步可复现。
3. **G2 过拟合**：Fold 1 取 2 个 batch，五组各 50 步，确认 loss 下降、预测类别数 >1。
4. **G3 Fold 1 全量**：五组按确认的轮数跑完，val mIoU 选模，交权重 SHA、选中 epoch、val mIoU/macro F1；G3 签字后再讨论扩折。
5. **红线**：不碰 `fold*_test.csv`；不用 test 调参；不改 ForTy 的 `cloud_haze_v2.py` 和 160k 数据；PASTIS test 只在最终统一开一次。

---

## 四、当前状态

- 两台 Oregon 机器：数据已就绪，GPU 0% 占用，**未启动任何训练/评测**。
- G15（ForTy）仍在 GPU-A 续训，预计今天 UTC 下午完成；与 PASTIS 是否开跑无冲突（PASTIS 在 Oregon 两台机器上）。
- 附件与路径：
  - Stage 0 缓存：`s3://paper1-forty-20261125-7a4c/pastis/v72-stage0-proxy-20261213/cache/`
  - 本地缓存：两台机器 `/home/ubuntu/pastis/stage0/cache/`（2,433 个 `.npz`，6.6 GB）
  - 元数据：`/home/ubuntu/pastis/stage0/metadata/`
  - 官方 U-TAE：`https://github.com/VSainteuf/utae-paps`，commit `987874e27a98bb399277f2d55eb010744d26f881`

---

## 五、请组长回复的最小清单

1. Q1：五组是否都按上表？CAC 的 α/λ、CAC* 是否保留 5 轮 anchored FT、G 的擦除预算口径。
2. Q2：每组一个种子（20261113）还是三种子；是否授权 100 epochs + patience 20 + val mIoU 选模。
3. Q3：选“U-TAE 从头训练”还是“已有 ForTy 权重迁移”；若后者，请给迁移协议。
4. Q4：folds 2–5 是五组全跑，还是只跑 DualSup/CAC*；高辉/阮的折次分工是否仍按 v5.4。

以上确认后，我按 Fold 1 五组先跑 G1/G2/G3，并把每一步的日志、SHA 和指标同步回来。
