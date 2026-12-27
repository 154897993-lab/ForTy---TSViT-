# 第1项：新版固定评估器v2

独立新目录，不覆盖历史六组评估器。支持G/B_mul与六个核心组；严格8类U-Net、组名/训练变体/来源/数据与场景哈希；零GT support为null；累计全图、边界、云区、非云区的9x9混淆矩阵再算指标。

运行：python code/evaluate_v2.py --contract CONTRACT_JSON --checkpoint CHECKPOINT --out NEW_OUTPUT --device cuda

重复--checkpoint可一次接收多个组；同一group/seed重复即拒绝。每次输出metrics.json、scene_metrics.csv、per_class.csv、confusion_matrices.json、prediction_manifest.csv、predictions与provenance。JSON NA为null，CSV NA为空。

场景输入来自明确冻结的外部掩膜，正常要求S0-S3完整及S2/S3同样本、季节、覆盖率、强度、基础几何、随机种子配对。允许显式s1接口阶段仅验收S0；其空云区返回NA，不能冒充完整四场景科学验收。官方test在本版本始终禁止。

当前为代码交付，单独测试、真实临时checkpoint和最终新paired场景在后续顺序任务中完成；不可仅据源码宣称端到端通过。
