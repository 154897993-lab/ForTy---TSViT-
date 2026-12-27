# PASTIS Fold 1：纯晴空 A 组 clear_single

同一批 496 个地块，每季单张最晴图，冻结权重，仅前向推理。

| 模型 | 三日合成 mIoU | 单日最晴 mIoU | 合成减单日 |
|---|---:|---:|---:|
| A | 49.18% | 32.20% | 16.98 pp |
| CACstar | 47.22% | 35.05% | 12.17 pp |
| DualSup | 46.28% | 33.21% | 13.06 pp |

同一单日输入下的模型差值（A 减对照）：
- A − CACstar：-2.86 pp
- A − DualSup：-1.02 pp

结果 S3 回读回执：
d01c0fde7cb6b402009cfba83d88f3271aea29fa0e88809b43054f23e0a24aee  s3://paper1-forty-20261125-7a4c/pastis/a-clear-single-20261215/fold1/single_day_result.json
