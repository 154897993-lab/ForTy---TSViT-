# 最新GitHub分支复核（2026-11-17）

新发现分支：s1-g-bmul-interface-20261117；commit：494ebd32aa07a2c527bfa1bb80ff0cb306b5c7f0。

G/B_mul已经在model.py注册，均无边缘支路；train.py记录native_group/training_variant，G另记录g_version和g_fill_stats_sha256；有G均值生成脚本、乘法适配器、单种子调度与handoff合并工具。代码现已可以直接读取，不再向高辉重复索要代码。

configs/protocol.s1_interface.example.json仍为未冻结示例，含真实路径/哈希占位，不能当作已训练的运行配置。树中没有实际权重文件。临时checkpoint及其真实运行配置若在仓库外，验收时只需接收可访问的服务器路径。

main仍为cde0183旧六组；早先main快照不代表该新分支。README仍描述六组，功能判断以该分支model.py和实际入口为依据。

本次完成新分支源码取回及Git blob字节核验；没有改动服务器训练，没有宣称正式评估器升级或G/B_mul端到端验收已完成。
