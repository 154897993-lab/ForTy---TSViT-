# P1 v7.2 Step 2A Phase 1 交接

GitHub 分支 v7.2-step1-integration 已同步至 7ae2a6f369f4094ce5919dc504323137b80fb342。使用 chong-paper1 在 CPU 完成 23 项接口验收。临时测试目录已删除，官方 test 未访问。

双验证、末三轮候选保存和离线复选已通过。平分时选择较早轮。常规 S0–S3、F_cloud、空间块配对 Bootstrap、A 的 S0 预测导出和 Fig. 3 双语导出已通过。
四组共享主干与分类头的初始哈希一致。DualSup/CAC 首批 32 条的顺序、几何、云图和软掩膜一致，最大差均为 0.0。当前指纹来自临时训练样本，正式首批仍须与阮互核。
独立 SatelliteCloudGenerator 用真实验证样本 30314、98046、119361 验证，三颗种子共九次重放逐值一致。BF1 目前使用两像素欧氏匹配与有效像元边界口径，ECE 使用 15 种等宽置信度分箱。

## 验收证据

- [全部自检汇总](Phase1_CPU_selfchecks.json) · [云引擎五项自动复验](v2_cloud_gate_report.json) · [CPU 及七组有效像元隔离](cpu_verify_batch_report.json)
- [双验证选模](dual_validation_smoke.json) · [离线选模](offline_selection_smoke.json) · [常规云况评估](regular_eval_smoke.json) · [空间块配对 Bootstrap](paired_bootstrap_smoke.json)
- [Fig. 3 四排列](perm4_smoke.json) · [SCG 接口](scg_interface_check.json) · [32 条同源指纹](step2a_parity_check.json) · [草案清单结构](staging_manifest_schema_check.json)

## A 的路径约定

将 Phase 2 根目录约定为 /home/ubuntu/paper1-v72/step2a_seed20261113。

| 交付 | 相对路径 |
| --- | --- |
| A 选中权重 | train/A/best.pt |
| A 运行回执与权重哈希 | train/A/run_summary.json |
| S0 预测 | eval/A/S0_predictions/tiles/<sample_id>.npz |
| S0 索引与来源 | eval/A/S0_predictions/index.csv 及 provenance.json |

Phase 1 到此暂停。开跑待确认阮的正式 20k 清单、统一轮数及 KL 预热口径，并收到明确放行指令。Phase 2 启动前用正式清单提交双方同源核对回执。
