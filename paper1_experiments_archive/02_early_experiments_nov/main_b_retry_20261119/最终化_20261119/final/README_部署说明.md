# 主 B 重试最终合同部署说明

生成时间：2026-11-20T01:46:39+08:00
部署目标：`/root/autodl-tmp/paper1_forty_unet/contracts/mainB_retry_20261119_v1`

**在 read_contract/G1–G8 预检通过并发出开跑回执前，禁止训练。**
**禁止以任何 REVIEW 草案训练。本目录中的 P/W/合同均为最终化文件，绑定关系见 SHA256SUMS.txt。**

## 文件

| 文件 | SHA256 |
|---|---|
| `pre3000_protocol_mainB_retry_30pct.json` | `0df6fdce67a1d9ee561c94eb3f62a5186c211d926dc8b1d67593bd2966439a81` |
| `P2_eval_wrapper_mainB_retry.json` | `ca4ef525b4841ca146b1de76d223a6a7ef3544685fa8d36b8d8bbaa50bd809f6` |
| `joint_ack_SIGNED.json` | `efe8c449e5563ad40cff42ad749f512fca30511af1b81faaa2a629a0751dc00c` |
| `P2_eval_contract_mainB_retry_v3.json` | `eb1b964d1bdcd6f362209b3e64739b0f8c39cff15398bd7a95623b3df5fe2a6f` |
| `P2_derived_contract_mainB_retry_v3.json` | `6add2f55e600b5044df05606948b622f027eeed18d2d04892edd288321107f08` |
| `43_主B开发重试组长批复_20261119.md` | `4a4f0c068b97c484ee319a5b27e1a61999cd36737100d3ae469f27b4e6256ea0` |
| `39_主B干净场景退化诊断与重试建议_20261119.md` | `599c6c624cdf8c16285478b2feb307a67efc8f20be423b46f5f56a51a6f71516` |

## 部署

1. 确认服务器 `/root/autodl-tmp/paper1_forty_unet/contracts/mainB_retry_20261119_v1` 不存在；本脚本拒绝覆盖。
2. 从旧评估器目录复制 10 个源码到新目录 `code/`：
   `/root/autodl-tmp/paper1_forty_unet/contracts/P2_formal_eval_20261118_v2/code/`
3. 上传本目录全部文件（不含 `code/`），保留 `verification/`。
4. 在服务器执行 `sha256sum -c SHA256SUMS.txt`。
5. 运行 `preflight_mainB_retry.py`（生产模式，不加 `--rehearsal`），确认 `fail_count=0`。
6. 生成 `开跑回执.md`，写入 P/W/合同 SHA、机器、种子顺序 13→14→15、开跑时间：
   `python make_launch_receipt.py --contract-dir <contract_dir> --preflight-report <contract_dir>/preflight_report.json --launch-time <ISO>`
7. 仅执行 `run_mainB_retry.sh` 启动训练；脚本会检查回执、预检报告、P/W/合同哈希和输出根，不要手工拼接其他组/种子。

## 不允许

- 不允许改 P/W/合同字节后继续用旧哈希；
- 不允许在预检失败时训练；
- 不允许覆盖首轮 `P2_core_*` 结果；
- 不允许访问官方 test；
- 不允许追加第三轮或换种子。
