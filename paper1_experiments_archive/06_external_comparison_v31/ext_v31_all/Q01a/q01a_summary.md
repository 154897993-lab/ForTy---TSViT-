# Q01a 门禁报告：TSViT 吞吐（patch=4 vs patch=8）与 Cloud Dual-BN 200-step smoke

- 生成时间（UTC）：2026-12-17T01:03:38Z；主机：ip-172-31-29-120
- 合规：`split=validation`、`official_test_accessed=false`、`test_20148_accessed=false`

## TSViT 双视图 200-step 吞吐（50 步预热 + 200 步计时，含真实 DataLoader）

| patch | samples/s | sec/step | 峰值显存 alloc/reserved (MB) | host RAM peak | 结论 |
|---:|---:|---:|---:|---:|---|
| 4 | 15.339 | 2.086 | 20376.1/21754.0 | {'vmhwm_gb': 1.731292724609375} | loss 4.3254->3.4611 |
| 8 | 29.942 | 1.069 | 2397.7/2624.0 | {'vmhwm_gb': 1.7357330322265625} | loss 4.2862->3.5592 |

- **门禁结果：YELLOW_FALLBACK_PATCH8 / LOCK_PATCH8**（patch4 阈值 ≥15.5 samples/s；patch8 阈值 ≥11；若 <11 停机报批）

## Cloud Dual-BN 200-step smoke（严格 float32，TF32 关闭）

- steps=200，耗时 194.4s，吞吐 32.9 samples/s，loss 4.3386→3.3573（末20均 3.2480），finite=True
- 峰值显存 allocated 1764.1 MB / reserved 2176.0 MB；host RAM peak {'vmhwm_gb': 2.410633087158203}；DualBN pairs=18，running_mean 不同的配对=18，clean/cloud running_mean 最大差=0.854295

