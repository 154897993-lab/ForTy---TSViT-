# Q01c 报告：MT-sup 单元自检与前 50 步诊断

- 生成时间（UTC）：2026-12-17T04:50:56Z；主机：ip-172-31-22-176
- 合规：`split=validation`、`official_test_accessed=false`、`test_20148_accessed=false`
- 单元测试：same_prob L_cm=0.0（要求 0）；different one-hot L_cm=2.0（要求 2）；有效像素翻倍不变=True；无效像素隔离=True；梯度有限/非零=True/True；all_passed=True
- 50 步 real train_20k（seed 20261113, bs=32）：耗时 63.9s，估算单种子 25 轮训练 5.55 h
- 最后共享分割头 head：r_L ∈ [0.0030956, 0.0054481]（均值 0.0040896）；r_G ∈ [0.020989, 0.047876]（均值 0.03349）
- 参考区 r_L 0.01–0.30 / r_G 0.01–1.0：偏离参考区（仅记录，不据此调参）；硬异常阈值 [1e-4, 10]：未触发
- 门禁：**PASS**
