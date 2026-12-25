# Q01b Cloud-JSD 预检报告（E03 前置）

- 生成时间（UTC）：2026-12-17T13:05:01Z；主机：ip-172-31-17-24
- 合规：`split=validation`、`official_test_accessed=false`、`test_20148_accessed=false`
- 公式断言：same_dist JSD=3.436e-09（ok=True）；one-hot JSD=0.6931472 vs ln2=0.6931472（ok=True）；双分支梯度非零有限=True；无效像元隔离=True
- 50 步 real train_20k（seed 20261113, bs=32）：耗时 60.4s（26.49 samples/s），估算单种子 25 轮训练 5.24 h（仅训练，不含评测）
- 峰值显存 1872.6 / 2634.0 MB；loss first=4.3464 last=3.8236
- 门禁：**PASS**
