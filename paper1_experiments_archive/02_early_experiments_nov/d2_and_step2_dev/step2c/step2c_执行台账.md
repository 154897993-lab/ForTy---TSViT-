# Step 2C 代码准备台账

- 日期：2026-12-02（北京时间）
- 基线 commit：`c508076f0e53a92509f61d97f389fc967883895a`
- 独立 worktree：`/home/ubuntu/paper1-v72/step2c_dev/repo`（分支 `step2c-dev`，不影响 2B 冻结仓库）
- 状态：损失变体与单测就绪；训练驱动/分析脚本待 2B 路线结论后启动

## 需求与落实

| 需求 | 落实 |
| --- | --- |
| Mask-CE 严格复用 M-CAC 的 w / 掩膜 / 分母 / 预热 | `v72_losses.py` 中 M-CAC 与 Mask-CE 共用 `compute_pixel_weights` 分支；同一 `v`、`denom`、`eta`；单测断言 `aux_denom`、`eta`、per-class weights 完全一致，仅 KL→CE 不同 |
| P-CAC、VF-CAC 必须 `.detach()` | `compute_pixel_weights` 内对 teacher 概率与组合权重显式 `.detach()`；单测断言 `requires_grad=False`、`grad_fn=None`，且 teacher stop-gradient 误差 ≤ 1e-7 |
| 单测：V=0 梯度为零 | `test_v0_zero_gradient`：所有组（A/DualSup/CAC/U-CAC/M-CAC/P-CAC/VF-CAC/Mask-CE）在 V=0 扰动下 loss、denom、梯度均为 0 |
| 单测：detach 生效 | `test_teacher_detach`：teacher stop-gradient 误差为 0；权重不携带梯度；P/VF 权重随 teacher 值变化但不回传 |
| 单测：权重值域 [w0,1] | `test_weight_bounds`：M-CAC/Mask-CE ∈ [0.1, 1]；P-CAC ∈ [0,1]；VF-CAC 云因子 ∈ [0.1,1]、置信因子 ∈ [0,1]、乘积 ∈ [0,1]；m=0→w0、m=1→1 |

附加保障：
- `test_mask_ce_reuses_m_cac`：Mask-CE 与 M-CAC 的 w/分母/预热/每类权重逐位一致。
- `test_refactor_equivalence`：重构后的 `compute_v72_loss` 与冻结参照模块在 8 个组上逐字段一致（≤1e-9）。
- `test_weight_stats_support`：新增 `per_class_weight_sum` / `per_class_count` 与聚合 helper，供 2C 交付“每类有效权重”。
- `train_v72.py` 的 history 新增 `per_class_mean_weight`；synthetic 2 步 smoke 已确认字段写入（8 类均值约 0.45，符合 w0=0.1 + 软掩膜期望）。

## TDD 证据

- RED：`evidence/red2.json`（新增权重统计测试因缺少 `merge_per_class_weight_stats`/字段而失败；更早一次 RED 为 `ImportError: compute_pixel_weights`）。
- GREEN：`evidence/green2.json`，6/6 通过；`all_passed=true`。
- 集成 smoke：`evidence/smoke_mcac_run_summary.json`（M-CAC，synthetic，max-steps=2，CPU），history 含 `per_class_mean_weight`。
- 2B 冻结仓库未改动：主 worktree `git status` 为空；2C 改动仅在 `step2c-dev` worktree，尚未提交（用户未要求提交）。

## 待办与排期

- **最终排期（2026-12-02 用户确认）**：不新开第二台 GPU；等高辉侧与阮侧 2B 全部结束后，在同一实例串行跑 2C。预计 2026-12-03 上午开始：高辉侧 M-CAC/P-CAC/VF-CAC × 3 种子（9 次，约 40–46 h），阮侧 Mask-CE × 3 随后（`--groups Mask-CE`）。
- **2C 训练驱动已就绪**：服务器 `/home/ubuntu/paper1-v72/step2c_ops/run_2c_seed.py` + `run_2c_all.sh`；预检通过（HEAD `c508076`，代码状态哈希锁定，种子 20261114 初始化指纹匹配）。
- 2C 分析脚本（Table 2、2×2 交互量 `F(VF)-F(M)-F(P)+F(U)` 的空间块配对 95% CI）待训练数据产生后编写/汇总。
- 每类有效权重与分项 F1：训练 history 已记录，待汇总表。
- 2B 结束后启动命令：`bash /home/ubuntu/paper1-v72/step2c_ops/run_2c_all.sh`（阮侧 Mask-CE 单独用 `--groups Mask-CE`）。

## 文件指纹

见同目录 `SHA256SUMS.txt`。
