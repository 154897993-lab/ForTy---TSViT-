# 当前事实

- 正式范围：纯光学40通道2D ForestUNet，8输出类；G/B_mul均use_edge=false。
- 新NA规则：GT support=0逐类null；macro按有support类，forest三类缺一整体null。
- 区域：全图、GT边界（四邻接，3x3膨胀2次，排除unknown半径2）、cloud任意季并集、noncloud补集；累计9x9混淆矩阵。
- 新配对必须同样本/季节/覆盖率/强度/基础几何，仅改跨季位置，容差0.02，S3 IoU>=0.6，各达标率>=0.95，最多50次及保留fallback。
- source engine冻结git blob fe65c15f，SHA256 a6170460...；新包装可改，旧引擎不动。
- 高辉临时训练配置可100epoch预算并stop-after-epoch 1，临时产物不能作正式结果。
- 现prepared已/10000，训练loader divisor=1；均值必须排除无效光学像素，只用对应train。
- 数值门槛需对应官方split全池分布，现有3500参考不是全池；不凭空填正式数值。
- 第3项真实审计：两组500样本增强启用标记、季节和目标覆盖率逐样本完全一致；260样本增强、761个受扰季节。G最大覆盖误差0.00375，B_mul最大0.0000488，无超过0.02。G均值已用有效光学mask排除无效输入，未改高辉训练源码。
- 第5项需处理：旧data_job用symlink复用1000旧样本，而高辉ForTyDataset.resolve要求路径在root内。最终交付prepared需把这些symlink转为同文件系统hardlink（或复制）再验收，避免训练读取越根拒绝。
