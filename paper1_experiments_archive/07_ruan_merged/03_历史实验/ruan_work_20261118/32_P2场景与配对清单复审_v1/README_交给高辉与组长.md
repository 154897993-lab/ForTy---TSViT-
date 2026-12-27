# P2场景与配对清单复审交付

## 本轮已完成

基于已落地的固定原子替换版3000train+500validation（全清单SHA256=996d78bd3bca6421adba799bb4833195229b9ab3c9fbadcc358af7238adce919），仅使用500个validation标识，不读取影像或标签，独立生成P2资产。全部模型应共用同一版评价清单。

- 主四场景2000行：S0不额外加云；S1单季合成云；S2双季独立放置合成云；S3双季空间重叠合成云。
- S0/S1各有独立清单；S2/S3各500行配对清单，共用pair_id、源几何、季节、覆盖率、强度、物理随机种子，仅空间放置不同。
- 七种派生设置共7000行：strict(.7/heavy)，intensity_light/medium/heavy（覆盖率.4），coverage_.2/.4/.7（medium）。派生S2/S3继续继承同一pair_id。
- 9000行场景记录已独立重建二值/软掩膜并校验文件和数组哈希；4000对(setting,sample_id)完成配对、覆盖率、IoU、重采/回退复放。已验收固定评估器v2.1又复读9000行并逐项核对数组哈希。
- 8种设置S2/S3分别要求至少95%达标；覆盖率容差±.02；S3逐对IoU>=.60作为合格条件，最多50次重采。全部fallback保留，未删行、未换种子、未更换命名空间重新挑结果。各设置实际数值见P2_audit_summary.csv及scenes/independent_pair_audit.csv。
- S2不设IoU上限、不按IoU筛选，只报告真实分布。合成几何采用toroidal np.roll保面积；环绕边界是模拟局限，不宣称是真实云。
- 云区/非云区几何并集与补集及哈希见region_derivation_manifest.csv；这是几何像素数，不是排除unknown后的语义support。边界及语义support由正式评价器在读取GT后按已定规则计算。

## 高辉接收入口

共享服务器本目录下：scenes/eval_manifest.csv是主2000行；scenes/derived_manifest.csv是派生7000行；P2_manifest_binding_FOR_REVIEW.json给出绝对路径、stage和全部清单哈希。解析掩膜须相对于清单所在的scenes目录，解压时保留fields/masks相对结构。

代码采用已验收v2.1原件，9个源码SHA与上一轮完全一致；本次没有修改云引擎、模型或评价实现。新stage=p2_pre3000_atomic10_review_v1_20261118，seed=20261116，事前声明在plan_before_generation.json。旧candidate500资产未复用。

## 仍是复审版

本次只完成P2场景数据准备与审计，没有运行模型训练或产生模型效果指标。训练保护线非生成者复放、源码基线标记、预算和共同签署仍需关闭。frozen=false、P2_allowed=false。不要将掩膜审计通过直接理解为P2训练放行。官方test继续物理封存。

压缩包包含清单、掩膜、源场、已验收源码、独立审计、读取验收和SHA256SUMS.json；不包含原始影像或模型权重。旧生成器audit中的candidate措辞保存在upstream_scope_wording，当前scope已明确为本版P2复审资产；历史资产未改写。
