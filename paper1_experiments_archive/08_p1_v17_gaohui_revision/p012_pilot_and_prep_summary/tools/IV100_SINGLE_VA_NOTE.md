# IV100 单机弗吉尼亚入口

待 b0stac_va2 完成后，在 Windows PowerShell 执行：

~~~powershell
Set-Location 'D:\zzzzz\Chong\第二周\docs\final\p012_stageB_prep'
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\tools\run_independent_grid.ps1 -Mode start -SingleHost VA
~~~

只连接 ubuntu@54.236.11.198，使用本机 ~/.ssh/forest-key.pem。启动前核验 VA 的 00000–01023 全部 STAC 数据与元数据对，含原首尔 00512–00721 段。缺片先补缓存，不换点。单次部署、一个 tmux 会话 iv100_both、一个 IV100 中断监控、两个并发进程，共用 VA 的 p012_venv。va 与 seoul 只是原清单的逻辑组，各 50 点。每 25 秒轮询两组，逐包校验，100 点齐后本地复算并生成 iv100_8c61a4dd_single_va/verdict.json。

重连仅拉回用 -Mode pull，任务退出后续跑用 -Mode resume，已收齐离线汇总用 -Mode collect，均保留 -SingleHost VA。省略该参数仍为双机，原首尔实例已回收，双机重启前须以 -Seoul 和 -SeoulKey 指定有效替代机。

本地 -Mode selftest -SingleHost VA 与原 -Mode selftest 均通过，含 Bash 分派、100 点清单重建、当时已缓存的 76 点及 106 个 A16 控制窗。未连接 SSH，未验证远端缓存或运行云端任务。清单 SHA256 保持 8c61a4dde4edb9f5dfdd8b31b8cfeb3b0547b5cbef8c069bd728e82086248968。
