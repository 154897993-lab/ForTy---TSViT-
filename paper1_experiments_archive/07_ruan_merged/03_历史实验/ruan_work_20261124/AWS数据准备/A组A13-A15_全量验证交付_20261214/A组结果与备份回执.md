# A13、A14、A15 全量验证交付

在第 2 台 GPU 上使用高辉交接的 A 组权重，逐一评测 val_19661 全部 19,661 个样本。官方测试集 test_20148 继续封存。

| 模型 | S0 | S1 | S2 | S3 | F_cloud | SCG |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A13 | 70.032% | 53.352% | 35.525% | 47.922% | 45.600% | 37.772% |
| A14 | 70.110% | 56.263% | 41.970% | 49.322% | 49.185% | 45.123% |
| A15 | 70.162% | 50.903% | 31.498% | 44.913% | 42.438% | 36.437% |
| 三种子均值 | 70.101% | 53.506% | 36.331% | 47.386% | 45.741% | 39.777% |

分数为三类森林 Macro F1。F_cloud 等权平均 S1、S2、S3，主评测覆盖率 0.40，alpha 0.60。SCG 等权平均 20261201、20261202、20261203 三个云种子。
CSV 中的分数原始单位为 0–1，小数形式的 sample_sd 是三颗训练种子的样本标准差。

## 权重与回执

- A13 选用 epoch 24 的权重。
  - 权重 SHA-256 为 85b61bb95665ae3a33ca4a67eb93a98fffc55611cbed0e9ac8061b642a100098。
  - S3 权重路径为 `s3://paper1-forty-20261125-7a4c/forty_v1/checkpoints/ruan-v54-oregon/plain-A-val19661/A13/best.pt`。
  - 回执路径为 `s3://paper1-forty-20261125-7a4c/forty_v1/checkpoints/ruan-v54-oregon/plain-A-val19661/A13/full_results.json`。
- A14 选用 epoch 25 的权重。
  - 权重 SHA-256 为 ab4985d937aa743f9309ef115526c1e0c42298a60a65babbdab1c04eec7a61f2。
  - S3 权重路径为 `s3://paper1-forty-20261125-7a4c/forty_v1/checkpoints/ruan-v54-oregon/plain-A-val19661/A14/best.pt`。
  - 回执路径为 `s3://paper1-forty-20261125-7a4c/forty_v1/checkpoints/ruan-v54-oregon/plain-A-val19661/A14/full_results.json`。
- A15 选用 epoch 23 的权重。
  - 权重 SHA-256 为 aa2c6d74cbfce9045035f0067aed244a20e20275c40e069dcd6654bad323c54d。
  - S3 权重路径为 `s3://paper1-forty-20261125-7a4c/forty_v1/checkpoints/ruan-v54-oregon/plain-A-val19661/A15/best.pt`。
  - 回执路径为 `s3://paper1-forty-20261125-7a4c/forty_v1/checkpoints/ruan-v54-oregon/plain-A-val19661/A15/full_results.json`。

权重、S0–S3 汇总 JSON 和 SCG 汇总 JSON 已从 S3 下载并与服务器文件逐字节比较。原始交接、评测摘要和服务器回执随包附上。
