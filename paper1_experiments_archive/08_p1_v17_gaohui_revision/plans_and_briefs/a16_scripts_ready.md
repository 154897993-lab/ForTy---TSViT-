# A-1.6 脚本交接与本地验收

**本地可测部分 PASS，云端实测待执行。** 依据 brief_claude_stageA16.md 和 gpt_p012_stageA15_审核报告.md。仅新增本说明及 p012_pilot_00109/src 下六个文件。未连接 SSH、未启动回传、未安装依赖、未改动两个父 run、未运行分割模型。没有新增临时测试文件。报告中的 H4 预估不能当实测。

## 1　脚本

|文件|职责|
|---|---|
|a16_io.py|只读父包定位、原子写入、Spot 心跳/ACK 守卫、逐请求可追溯本地 Range 代理、源窗与单次重投影。独立实现代理，旧 proxy.py 不动。|
|a16_engineering.py|重放冻结候选，PB、同瓦片版本、覆盖、UTC 日和跨年分支，生成完整过境表、变更原因和 148 槽支持。106 槽复用父哈希与既有裁前汇总，42 槽重读十带，输出每带分位、越界率、源 DN 抽检。|
|a16_grid_h4.py|74 原控制日和 32 补充日。原始 DN、各自 CRS/仿射、四带原 S0、各假设目标数组及掩膜、主峰/次峰和七方向 PSR 一起留存。|
|a16_ocm_6branch.py|最新 15 个极端槽和 24 个对照槽联合测试六支路，另 12 个固定槽×3 个独立进程冷读。|
|a16_seal.py|父清单核验、离线回归、远端预检、工程汇总、SHA256SUMS、A16_RECEIPT.md 与 Windows 校验恢复。|
|run_a16.sh|远端单实例锁、专属 watchdog、首次 ACK 门禁、分阶段执行与封包。复用已有 common.py、spot_watch.py、list_ready.sh、pull_loop.ps1、verify_packet.py。|

## 2　本地验证

本地 D:\Anaconda\envs\chong-paper1\python.exe -B，Git Bash 已执行 bash -n、run_a16.sh --selftest，五份 Python 均可解析。复跑命令在 Windows PowerShell 执行。

~~~powershell
Set-Location 'D:\zzzzz\Chong\第二周\docs\final\p012_pilot_00109\src'
$env:A16_PYTHON='D:/Anaconda/envs/chong-paper1/python.exe'
& 'D:\Git\bin\bash.exe' run_a16.sh --selftest
if ($LASTEXITCODE) { throw 'A16 selftest failed' }
~~~

- 两父包原 SHA 清单 219+173 全部匹配，逐槽重算 A15 双有效域四格计数通过。6671 个候选→4192 过境，1448 组多瓦片、148 个选片 ID 对齐、42 槽变更。86180/MAM 换日、91420/JJA 和 45664/DJF 换档均有断言。
- 多 PB、同 tile 重复、部分覆盖拼接、重叠首有效、同日多过境、2019/2021 依序回退、无合格和读取错误不回退均执行离线测试。真实 00109 全部选中 2020，不能称真实跨年验证。脚本定位是冻结候选复核，不发起全量 STAC 搜索。
- 整数平移 (+2,+3)、亚像元 (−0.25,+0.5)、空域、边界容差和弱点分母测试通过。复算旧 H0、round、floor 地点半像元通过数 22、21、7。A15 真实 28420/SON 目标与 S0 复算 dx=−0.20、dy=−0.55。106 个控制日包含七个跨带地点。每弱点按日期补四个，原日优先，仅按峰可靠性补缺，不能用较小偏移替换超限日。
- OCM 固定哈希种子 A16-00109-v1，12 个季节×云档格均可取满两个对照，验证四个换源极端槽均用 A15 ID。合成六支路裁剪、掩膜、伪推理批处理和冷读汇总逻辑通过。还在内存中用模拟源窗与推理接口遍历 106 个控制日、39 个 OCM 槽，验证序列化可读。没有把模拟值落盘。
- 本地指定环境缺 requests、rasterio、pyproj、omnicloudmask。未实测 TIFF 读取、真实重投影、HTTP Range、CUDA/OCM、带宽、Spot 或实际封包传输。远端预检会检查实际 GPU、模型文件、仿射方向和首包 ACK，缺条件会停止。不得把本地 PASS 当作格网放行。

## 3　Claude 执行入口

以下仅供获准后执行，本轮没有运行这些上云命令。使用已核验指纹的**首尔原实例**，不要对弗吉尼亚空机直接运行。先确认实例身份与 IP、父数据和缓存仍在，R=/opt/dlami/nvme/p012_00109，venv 位于 R/venv，R/models/ocm 已有两枚 A15 指纹匹配的 safetensors，NVMe 可用 >40 GiB。旧 A15 回传确认完成后，按实际进程身份结束其空闲 Windows 拉取循环。不要同时启动两个 pull_loop。下面命令有冲突会停止，不自动杀进程、不终止机器、不上传任何密钥。

在 Windows PowerShell 整块执行。首次传六个文件并远端比对哈希，再启动单个隐藏的本地 pull_loop，最后启动 tmux。保留本次打印的 $id。已启动的任务不能重复运行本段。

~~~powershell
$ErrorActionPreference='Stop'
$L='D:\zzzzz\Chong\第二周\docs\final\p012_pilot_00109'
Set-Location "$L\src"
$py='D:\Anaconda\envs\chong-paper1\python.exe'
& $py -B a16_seal.py --selftest
if ($LASTEXITCODE) { throw 'offline checks failed' }
$old=@(Get-CimInstance Win32_Process | Where-Object {
    $_.Name -in @('powershell.exe','pwsh.exe') -and $_.ProcessId -ne $PID -and
    $_.CommandLine -match '(?i)pull_loop[.]ps1'
})
if ($old.Count) { throw 'Existing pull_loop detected. Verify prior ACKs and retire only the idle old loop first.' }
$hostSpec='ubuntu@3.35.135.220'
$key='C:\Users\lenovo\.ssh\ken-spot-key.pem'
$opts=@('-i',$key,'-o','BatchMode=yes','-o','StrictHostKeyChecking=yes','-o','ConnectTimeout=10')
$R='/opt/dlami/nvme/p012_00109'
$files=@('a16_io.py','a16_engineering.py','a16_grid_h4.py','a16_ocm_6branch.py','a16_seal.py','run_a16.sh')
$checks=@($files | ForEach-Object { (Get-FileHash -LiteralPath $_ -Algorithm SHA256).Hash.ToLower()+'  '+$_ })
$sha=[System.Security.Cryptography.SHA256]::Create()
$hex=[BitConverter]::ToString($sha.ComputeHash([Text.Encoding]::UTF8.GetBytes(($checks -join '|')))).Replace('-','').ToLower()
$id='a16_00109_'+[DateTime]::UtcNow.ToString('yyyyMMddTHHmmssZ')+'_'+$hex.Substring(0,12)
Write-Output $id
& ssh @opts $hostSpec "mountpoint -q /opt/dlami/nvme && test -x $R/venv/bin/python && test -f $R/src/common.py && test -d $R/models/ocm && test ! -e $R/runs/$id && flock -n $R/runs/.a16.lock true && df -h / /opt/dlami/nvme"
if ($LASTEXITCODE) { throw 'Host preflight failed' }
& scp @opts -q @files ($hostSpec+':'+$R+'/src/')
if ($LASTEXITCODE) { throw 'Upload failed' }
$got=@(& ssh @opts $hostSpec ("cd $R/src && sha256sum "+($files -join ' ')))
if ($LASTEXITCODE -or (Compare-Object $checks $got)) { throw 'SHA mismatch' }
$args16="-NoProfile -ExecutionPolicy Bypass -File $L\src\pull_loop.ps1 -RunId $id -Target $hostSpec -Key $key -SleepSeconds 25"
$pull=Start-Process -FilePath 'powershell.exe' -WindowStyle Hidden -ArgumentList $args16 -PassThru
Start-Sleep -Seconds 2
if ($pull.HasExited) { throw 'Puller failed to start' }
& ssh @opts $hostSpec "tmux new-session -d -s $id 'bash $R/src/run_a16.sh $id'"
if ($LASTEXITCODE) { throw 'Check tmux and the existing puller before retrying' }
Write-Output "Run $id / Windows pull PID $($pull.Id)"
~~~

如果主机更换，先重新核验主机指纹和父数据，更新目标。无需改写 run_id.txt，不调用会按旧 run_id 恢复的 restore_local.py。只用当前 $id 跟踪。

~~~powershell
& ssh @opts $hostSpec "tail -n 12 $R/runs/$id/logs/job.log"
Get-Content "$L\runs\$id\pull_loop.log" -Tail 5
~~~

观察远端 SEALED 和本地最后一包 acked。Windows 的 verified_index.json 由唯一拉取进程写，不能在远端伪造。随后在同一 PowerShell 执行：

~~~powershell
& $py -B "$L\src\a16_seal.py" --restore $id
if ($LASTEXITCODE) { throw 'Seal not complete or verification failed' }
Get-Content "$L\A16_RECEIPT.md" -Encoding UTF8
~~~

恢复会检查连续序列、seal、每包与成员 SHA、恢复树 SHA256SUMS，通过后才复制回执到 L。确认最后一包 ACK 与该 PID 身份后关闭本次空闲 puller。通知主控时用真实远端回执，不能将本文件当运行成功回执。

## 4　失败处理与读数规则

- 同一机器、相同输入和脚本、同一未封 run 因可恢复故障退出，先看日志。原拉取进程仍在就复用，缺失才用同一 $id 补一个。运行 bash $R/src/run_a16.sh $id --resume 跳过已成功阶段，未完成阶段重做，失败及重试照计。真实 STOP、换机、版本漂移或已封包不得原地续跑。新建 run 并核查父包。Spot 发生时优先保住已 ACK 的增量。本脚本没有跨机器自动恢复未完成阶段的能力。
- grid_h4_audit.csv 读 supplemented/H4b/all。原 37 点分母固定，双日均过和地点中位过分列。prior65 和四支共同可靠交集另列。H4b_src_crs_crop 与 H4b 均从原始像元向目标一次投影，比较源窗 24 与 20 像元余量；这是边缘稳定性检查，不是新的几何模型。七个跨带点和 77472 单列。门槛为双日分别双轴通过率 ≥95% 且两轴有符号中位绝对值 ≤0.1，仍需独立地点验证。
- OCM 按 1.8.1、FP32、固定权重；负值/−1 探针需结合预处理源码与模型输入，不可把输出类 0 直接视为无效。检查 batch_diff、center_max_delta、scl_mismatch 与各槽六张预测。主判据与 OCM 不互相选图。发现异常保留 REVIEW，不能因 SCL 一致率高就宣称更准确。
- 冷读是 36 个全新 Python 进程、相同 12 槽、轮换顺序，清除客户端进程内缓存，不清系统盘缓存也不能控制 CDN。统计仅选中光学窗，跨瓦片补读限同过境可用瓦片，保留缺口比例。每档 4 槽是平衡情景，非全球分布；总费用还需单价、真实命中与 STAC/SCL 等开销。
- 独立代理不改旧 proxy.py。HTTP 明细和 reuse 记录在 http_events.jsonl，cost.json 分账。旧 106 槽的裁前逐带原值不能从裁剪成品反推，沿用父汇总并记录哈希，42 个新裁槽重新读原始光学窗口。仅对源编码已核对的集合运行。未运行 A-2 或 B。
