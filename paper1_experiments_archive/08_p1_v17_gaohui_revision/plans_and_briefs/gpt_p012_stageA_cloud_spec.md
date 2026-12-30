# P0-12｜Stage A 云端精简执行规范 · 00109

执行人 Claude。依据同目录 phase3_cloud_probe_report.md 与 gpt_实验详细方案_2026-12-29.md §5。仅做冻结推理前的数据工程与单片验证。本文件是执行指令，以下新目录、工具和回执均待执行者创建。未连接实例，未测下载、推理或费用。

## 一、范围、入口与两步交接

**A-1 立即开始**。公开 GCS、Earth Search、本地清单和 train stats 足以开始。OCM 需要独立的公共模型文件，不依赖九枚 ForTy 权重。**A-2 在权重就绪后接续**，直接消费 A-1 冻结包，不重选日期。只有角色或密钥仍须取得并核对实际文件。禁止训练、调参、重训 FT、启动全量、下载其他 ForTy 分片或把 Pilot 数字作为正式 test 成绩。

Stage 0 的 SSH 目标 ubuntu@3.35.135.220，密钥仅由 Windows 本地引用。执行前确认仍是目标实例及已登记主机指纹，Spot 更机后先复核。探针仅实测集合描述 GET 约 0.18–0.43 s，不能外推搜索和 COG 带宽。GCS 两个 JSON 有 200 记录，用户补充 00109 可读，报告本身只列了前缀示例。以完整 GET、CRC 和 37 条清单对齐为最终证据。私有 S3 403 未证明文件不存在。

Windows 根 W = D:\zzzzz\Chong\第二周，回传根 L = W\docs\final\p012_pilot_00109。先在 L 建 src、inputs、runs，代码先留本地再上传。远端 R = /opt/dlami/nvme/p012_00109，按唯一 run_id 建 runs/<run_id>。建议 run_id 用 UTC 时间加配置哈希前 12 位，仅字母数字、下划线和短横。一次执行或恢复沿用同一 run_id，改变筛选、格网、输入版本则开新 run。所有新脚本只在 L 与 R，禁止改原仓库和 Phase 1 成果。

### 1.1 本地准备清单

以下相对 W。仓库 P = ForTy---TSViT-，B = P/paper1_experiments_archive/05_step3_160k_gaohui，C = P/paper1_experiments_archive/06_external_comparison_v31。只复制必要文件到 L，制作相对路径、字节数、完整 SHA256 清单，上传后先复核。禁止整库上传。

- 阮/第四批交付/P1_Ruan_Merged/03_历史实验/indexed/d2424f23b4b79a92_test_20148_manifest.csv。原文件 SHA256 必须为 d2424f23b4b79a92b355d451f55c5675ef190d1b97ac4281dd357ff39aa5ac44。本地按 split=test、source_shard=forty_v1/1.0.0/forty_v1-test.tfrecord-00109-of-01024、archive_key=shards/00109.tar 三条件取交集，三个条件中的两个分片筛法须给出相同集合。按整数 index_in_shard 排序，保留全部列与坐标原字符串，导出 inputs/manifest37.csv，另存母表哈希及子表哈希。
- B/ruan_step1_data_acceptance/norm_stats.json，SHA256 bbe9370b99efc208be45b0b609eacc99093e1a6d633f2d8caeeb7e158023d6a0。核 train、ddof=0、mean/std/count 为 4×10，std 正且有限。B 同目录“首分片量纲抽核.json”仅作 train/val 量纲参照。
- P/record_io.py、forty_adapter.py、forest_unet.py、cloud_haze_v2.py、v72_data.py、v72_eval_common.py、v72_metrics.py、eval_ar_v72.py、eval_v72.py、train_v72.py、requirements-project.lock.txt。按实际 import 闭包补本地模块，先 smoke import。只复用函数，不启动训练或 validation CLI。cloud_haze_v2.py 本地 SHA256 19b34161d244cd5c29e669d09a9b7f1e434d1cd7355f6edcad882312cccb81da。
- C/ext_v31_ocm_r/scripts/q01d_ocm_audit.py 的 ocm_predict 和 run_ocm_cache.py 作接口依据；抽出最小调用，不能直接跑旧任务。按 §六先在本地生成 expected_weights.csv，避免依赖远端列桶。
- 拟编写 driver.py，子命令 ingest、search、classify、crop、ocm、sanity、seal、verify-weights、infer、gate。每步读取相同 run 配置，支持按 patch/season/year 断点恢复、无模型执行 A-1、只读复核和非零失败退出。先按单点单季验证再在同一清单继续余下槽位。工具脚本与版本清单随每次回传保留。

## 二、先开救援链，再装环境

### 2.1 远端初始化

下列为待执行 Bash。先核 hostname、UTC、nvidia-smi、挂载点和 df。不能在 NVMe 未挂载时创建同名根盘目录。若挂载根不可写，仅在已有授权下由管理员创建专属子目录并交 ubuntu，不能改整盘权限、格式化或重新挂载。

~~~bash
set -euo pipefail
umask 077
mountpoint -q /opt/dlami/nvme
export R=/opt/dlami/nvme/p012_00109
mkdir -p "$R"/{src,inputs,runs,tmp,cache,models}
cd "$R"
export TMPDIR="$R/tmp" XDG_CACHE_HOME="$R/cache" PIP_CACHE_DIR="$R/cache/pip"
export HF_HOME="$R/cache/hf" TORCH_HOME="$R/cache/torch" CUDA_CACHE_PATH="$R/cache/cuda"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export GDAL_DISABLE_READDIR_ON_OPEN=EMPTY_DIR GDAL_CACHEMAX=256 PROJ_NETWORK=OFF
: "${RUN_ID:?set RUN_ID first}"
export RUN="$R/runs/$RUN_ID"
mkdir -p "$RUN"/{state,outbox,ack,work,logs}
df -h / /opt/dlami/nvme
~~~

将上述变量保存到 R/env.sh，启动每个 tmux 进程时先传 RUN_ID 再 source。根盘拟保留 ≥15 GiB，NVMe ≥40 GiB，内存余量 ≥3 GiB。先 2 个 I/O worker、1 个 GPU worker，峰值不超过 4 个并发 HTTP 流。每分钟检查资源，越界停止发新任务并封包。禁止把 venv、缓存或临时数据放在 /home、/tmp 或根盘默认缓存。

### 2.2 Spot 监控脚本

保存下段为 R/src/spot_watch.py，系统 Python 即可运行。在 tmux 独立会话用 /usr/bin/python3 -u "$R/src/spot_watch.py" 启动，先确认心跳再启动工作进程。参考 [AWS Spot 中断通知](https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/spot-instance-termination-notices.html)。通常约两分钟预告，休眠可能立即发生，通知也可能缺失。IMDSv2 每 5 秒检查，禁代理，不记录 token，不访问凭证路径。

~~~python
import os, time, json, pathlib, urllib.request, urllib.error
S = pathlib.Path(os.environ["RUN"]) / "state"
base = "http://169.254.169.254/latest/"
client = urllib.request.build_opener(urllib.request.ProxyHandler({}))
def call(path, method, headers):
    req = urllib.request.Request(base + path, method=method, headers=headers)
    with client.open(req, timeout=1.5) as resp:
        return resp.read().decode()
def put(name, data):
    p = S / (name + ".tmp")
    with p.open("w") as f:
        json.dump(dict(utc_epoch=time.time(), **data), f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(p, S / name)
token, refresh, errors = "", 0, 0
while True:
    start = time.monotonic()
    try:
        if not token or start >= refresh:
            token = call("api/token", "PUT",
                         {"X-aws-ec2-metadata-token-ttl-seconds":"21600"})
            refresh = start + 21000
        try:
            raw = call("meta-data/spot/instance-action", "GET",
                       {"X-aws-ec2-metadata-token":token})
        except urllib.error.HTTPError as e:
            if e.code != 404:
                raise
        else:
            put("STOP.json", {"reason":"spot", "notice":raw[:512]})
            break
        errors = 0
        put("heartbeat.json", {"imds":"ok"})
    except Exception as e:
        token = ""
        errors += 1
        put("heartbeat.json", {"imds":"error","type":type(e).__name__,"n":errors})
        if errors >= 3:
            put("STOP.json", {"reason":"imds_unverified"})
            break
    time.sleep(max(0, 5 - (time.monotonic()-start)))
~~~

主控每次派工前及长任务间每 2 秒检查 STOP.json 和心跳（>20 秒失联也停）。信号 SIGTERM/SIGINT 同样触发 drain。收到通知立刻停派新请求，取消排队项，10 秒内先封小包（通知、游标、最新日志、清单），30 秒内封已完成的数组与矩阵。未完成写入留 .part，绝不登记成功。监听进程独立于 GPU 进程，不能只在整片结束后看标志。上线前在隔离测试 run 注入模拟 STOP 文件验证停止、回拉、恢复，不操作真实实例中断接口。恢复须重新核主机与状态，保留旧事件。

### 2.3 Windows 主动拉回，按内容确认

每个子步结束及长循环每个完成槽位或最多 30 秒封一次增量，零进展也发小心跳。只封已关闭文件，含 manifest.json（run_id、step、seq、配置/脚本/输入哈希、成员 SHA256、记录数、已完成键、下一游标）。每包建议 ≤32 MiB，大文件切块并记总哈希。用 tar.gz，先写 outbox/<seq>.part，fsync，原子改为 <seq>.tar.gz，最后原子发布 <seq>.ready，内容仅为压缩包 64 位小写 SHA256。序号唯一、不复用，报警包排序优先。上传前日志脱敏，不打包私钥、环境凭证、预签名查询串、venv 或整瓦片。TFRecord 原件可由 GCS 按版本重取，至少回传版本和哈希；37 份解码 S0、选中影像和掩膜必须回传。

Windows 常驻 PowerShell 循环如下，先设 $env:RUN_ID，使用已登记 SSH 主机键。远端以 ack/<seq> 内容匹配包哈希才算送达，未确认的包始终保留。Windows 另按包内清单核成员，校验通过后生成本地 verified 索引，作为重启和最终放行依据。断线时记录失败并重试，不能把空列表当成功。

~~~powershell
$id = $env:RUN_ID
if ($id -notmatch '^[A-Za-z0-9_-]+$') { throw 'Invalid run id' }
$local = Join-Path 'D:\zzzzz\Chong\第二周\docs\final\p012_pilot_00109\runs' $id
New-Item -ItemType Directory -Force -Path $local | Out-Null
$remote = "/opt/dlami/nvme/p012_00109/runs/$id"
$target = 'ubuntu@3.35.135.220'
$opts = @('-i','C:\Users\lenovo\.ssh\ken-spot-key.pem','-o','BatchMode=yes','-o','StrictHostKeyChecking=yes','-o','ConnectTimeout=5','-o','ServerAliveInterval=5','-o','ServerAliveCountMax=2')
while ($true) {
  $list = 'cd ' + $remote + '/outbox && for f in *.ready; do test -f "$f" || continue; n=$(basename "$f" .ready); test -f "../ack/$n" && cmp -s "$f" "../ack/$n" && continue; printf "%s %s\n" "$n" "$(cat "$f")"; done'
  $items = & ssh @opts $target $list
  if ($LASTEXITCODE) { Write-Warning 'SSH unavailable'; Start-Sleep 3; continue }
  foreach ($line in $items) {
    if ($line -cnotmatch '^([A-Za-z0-9_-]+) ([a-f0-9]{64})$') { continue }
    $seq=$Matches[1]; $hash=$Matches[2]
    $dst=Join-Path $local "$seq.tar.gz"
    if (!(Test-Path -LiteralPath $dst)) {
      & scp @opts -q "${target}:$remote/outbox/$seq.tar.gz" "$dst.part"
      if ($LASTEXITCODE) { Write-Warning "Retry $seq"; continue }
      if ((Get-FileHash -LiteralPath "$dst.part" -Algorithm SHA256).Hash -ne $hash) { Write-Warning "Hash $seq"; continue }
      Move-Item -LiteralPath "$dst.part" -Destination $dst -ErrorAction Stop
    }
    if ((Get-FileHash -LiteralPath $dst -Algorithm SHA256).Hash -ne $hash) { throw "Conflict $seq" }
    & ssh @opts $target "cd $remote && cp outbox/$seq.ready ack/$seq.tmp && mv ack/$seq.tmp ack/$seq"
    if ($LASTEXITCODE) { Write-Warning "ACK retry $seq" }
  }
  Start-Sleep 5
}
~~~

先试发一包，实测 Windows 能拉取并回 ACK 后才做长任务。PowerShell 旧版若转义远端引号失败，把 $list 的 Bash 段单独保存为服务端脚本调用。连续 60 秒有积压无 ACK 暂停发新任务，等待回传。后续仅在获授权的可写 S3 前缀镜像同一套包并验证 SHA，不把 ETag 当 SHA。新机重建 venv 后从本地 verified 包恢复，核依赖哈希，跳过已核成功键，重跑 pending，禁止从不完整 tar 续算。

### 2.4 精简依赖

先启动监控与回传。系统 Python 3.12.3 未见现成环境，不代表 venv 模块必然缺失。用 [pip 的 --python 方式](https://pip.pypa.io/en/stable/topics/python-option/) 避开 Ubuntu 缺 ensurepip 的情况。下列版本是拟选环境，不代表已在实例安装成功。

~~~bash
cd "$R"
/usr/bin/python3 -m venv --without-pip "$R/venv"
/usr/local/bin/pip --python "$R/venv/bin/python" install pip
source "$R/venv/bin/activate"
python -m pip install --only-binary=:all: numpy protobuf google-crc32c requests rasterio pyproj shapely
python -m pip freeze > "$RUN/work/geo.freeze"
~~~

若 venv 模块缺失，改用系统 pip install --target "$R/bootstrap" virtualenv，再以 PYTHONPATH="$R/bootstrap" /usr/bin/python3 -m virtualenv "$R/venv" 建环境，不改系统 Python。先执行 GCS、STAC 和栅格预检。requests 直接 POST，无需 pystac-client、TensorFlow、gcloud、conda、pandas、geopandas 或 S3 SDK。google-crc32c 为可选加速，缺失走 record_io.py 纯 Python。

GPU 部分优先评估 P/requirements-project.lock.txt 的 torch 2.13.0+cu126 能否在可信源取得且与 OCM 的依赖相容，不能假设该轮子一定可得。精简备选为 [PyTorch 官方配对](https://pytorch.org/get-started/previous-versions/) 与 [OCM 1.8.1](https://pypi.org/project/omnicloudmask/1.8.1/)；先 dry-run，锁住 torch/torchvision 再解析 OCM。可采用下列备选命令。

~~~bash
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu126
python -m pip freeze | grep -E '^(torch|torchvision)==' > "$RUN/work/gpu.constraints"
python -m pip install --dry-run -c "$RUN/work/gpu.constraints" omnicloudmask==1.8.1
python -m pip install -c "$RUN/work/gpu.constraints" omnicloudmask==1.8.1
python -m pip check
python -m pip freeze > "$RUN/work/runtime.freeze"
~~~

如冲突，按 wheel 元数据选择有官方匹配的 CUDA 轮子组合；必要时拆 geo/OCM 与 ForTy 两个 venv，保持数组格式不变。不用 --no-deps 强装，不重装驱动。记录 Python、GDAL、PROJ、torch.version.cuda、GPU、OCM 版本及模型哈希，实测 CUDA 小张量、rasterio 窗口和 OCM 一帧。GPU 安装失败仍继续 CPU 数据工程。环境、代码和失败日志即刻封包。

## 三、A-1a　官方原片和空间证据

~~~bash
cd "$R/inputs"
base=https://storage.googleapis.com/forest_typology/forty_v1/1.0.0
for f in dataset_info.json features.json forty_v1-test.tfrecord-00109-of-01024; do
  curl -fSL --retry 4 --connect-timeout 10 --max-time 600 -D "$f.headers" -o "$f.part" -w '%{http_code} %{size_download} %{time_total}\n' "$base/$f"
  mv "$f.part" "$f"
  sha256sum "$f"
done
~~~

只对未完成对象执行，已存在先验哈希。记 Content-Length、generation、x-goog-hash、ETag、实际字节及耗时；有 CRC32C 则按大端四字节 Base64 对账。拒绝 XML 错误页、分片截断和不明压缩。核 dataset_info 的 split、分片数、版本及可用 shardLengths，features 的实际 dtype、形状、encoding 与 Example 内容。保留 schema.json。目录地址 404 不作为失败依据。

**解码实现**。复用 record_io.example_type()、masked_crc，禁止仅用 read_example 的三个返回字段，它遗漏 s2_mask 和坐标。未压缩文件从头流式读至 EOF，每帧先记 tell()，读 8 字节小端长度 + 4 字节 masked CRC32C，限 0<长度≤64 MiB，再读 payload 和 4 字节 masked CRC32C，逐项核长度和校验，ParseFromString 后访问 features.feature。先列每键 WhichOneof("kind")、长度、dtype，再按实证提取 id、lat、lon、s2、s2_mask、segmentation_labels。标量唯一，s2 float32 [4,128,128,10]，标签 [128,128]，mask 以官方实际编码为准。bytes_list 若为序列化张量须按声明解码，禁止猜成裸 uint8、禁止丢失 mask 后把 finite 当全部有效。未知编码隔离并报错。

**硬对账**。37 帧、不多不少，index 0…36、offset、id 与清单一一匹配。首条 28420/0，末条 20417/196430685。经纬度按实际 wire 精度比较，必要时双方转相同 float32 后逐位比，保留原值与差，不自行四舍五入。地理键 floor(lat):floor(lon) 共 37 个。S0 的 O=广播后的 s2_mask 布尔值与 finite 相交，V=(标签非 0) 且 O 在季和波段维至少一个真。标签仅 0–8。逐片 bincount(label[V]) 核 valid_class_1…8，合计依次 134500、56858、25530、191230、32152、33705、0、31458，总数 505433。该片冰类真值为零可以成立。原 npz_bytes 合计 44,032,303，属于历史 NPZ，不等于 TFRecord 文件长度；重打包 NPZ 也不能直接比较序列化 SHA。若取到原 tar，按原成员 SHA 再做数组对照。

对 S0 输出各季各带有效分位数，核历史 DN 单次 /10000、clip[0,1] 及缺测置零口径；若实际编码已为反射率则禁二次缩放，量纲不明停标准化。每点保存 s0/<id>.npz，含原 DN 或原值、rho float32、O bool、label、V、坐标，禁 pickle。每数组记录 dtype、shape、C 序字节哈希。输出 decode37.csv、support.csv、geo_evidence.json，马上回传。

**格网独立门禁**。搜索两份元数据、全部 Example 键及可核的[官方说明](https://github.com/google-deepmind/forest_typology/blob/main/forty_v1/README.md)和生产代码中 CRS/EPSG、投影、坐标锚点、transform、pixel center、方向、合成时间窗、tile、split/block 等字段；逐项记证据路径、版本、值或 MISSING。官方 100 km 设计说明不等于逐点块 ID。保留原 degree_id，另设 official_block_id，缺失留空。不得拿 Sentinel 资产的 affine 当 ForTy 的 affine。

- VERIFIED 需可追溯的逐片 affine，或官方锚点、投影、方向、像元大小和取整规则足以重建。若证实为北向中心米制网格，128×128、10 m、中心 (x,y)，左上边界为 (x−640,y+640)，首像元中心内移 5 m。按原仿射优先，记录六参数顺序、轴序、足迹。
- 缺证据时仍以当地合适 UTM、always_xy=True、中心假设生成 PROVISIONAL_SEARCH_ONLY 的 1.28 km 估计窗，跑完候选、SCL、裁剪、OCM 与工程诊断，单独存放。无可靠坐标则该槽 blocked。不得把假设格网产物当正式配准或出配对分数。证据补齐后从足迹检索起重算受影响槽位，旧结果不覆盖。
## 四、A-1b　148 槽检索、分档和选片

先写 slots.csv 全笛卡尔积 37×4。每点每季最多一张，不能按三档各选一张。冻结配置在任何 ForTy 模型前向之前。先用第 0 条做端到端网络 smoke，必须依次验 POST、翻页、资产 href、HTTP Range 206 和实际小窗读取。仅集合 200 不足。先看一次 0–1023 字节流式 Range 响应，服务端若忽略 Range 则立即关闭，禁止无意整瓦片下载。无凭证时使用集合实际公开 HTTPS 资产，任何不明 403 单列，不能当无云。单点无候选则按索引顺序找首个命中做 smoke，不换队列。

1. POST https://earth-search.aws.element84.com/v1/search，collections=["sentinel-2-c1-l2a"]，intersects 为加密边界转 WGS84 GeoJSON Polygon，经度在前，跨日期线拆分去重。datetime 用 UTC 年区间，limit 拟 100。每 patch 每年一次搜齐所需季，按 next 的 href、method、body、merge 规则翻至结束，防循环及截页。保存脱敏请求、响应、时间和 item 哈希。禁用整景云量阈值。
2. 先全 2020。按采集年 DJF=1、2、12 月，MAM=3–5，JJA=6–8，SON=9–11；与原合成时间窗冲突则先记录和解决。只有上年优先级已完整排空的槽才查 2019，再 2021；批量响应中的其他季不进入早已锁定的槽。无查询记 not_searched。网络、读窗或元数据错误记 pending/error，429、5xx、超时按 Retry-After 或指数退避加抖动最多重试 5 次，失败不跨年。区分确无影像、无局部云、有效率不足、无可用十带与未完成。
3. 同平台、采集时刻和轨道的重复产品先选完整覆盖、再新处理基线、再 item ID。跨瓦片限同次过境和同处理基线，按固定 tile ID 顺序取首个有效像元，不跨日期补洞。日内先按有效率降序，再按距锚点、UTC、ID 打破并列，保留备选直到质量核完。保存原 items、去重过境、独立日、各档日数，按日统计不能把同日瓦片当独立日期。
4. SCL 最近邻投至目标 10 m 格网。固定 D_s=源覆盖内 SCL 有效且非 0/1；11 为雪冰单报，2/7 不算严格晴。要求 |D_s|/16384≥0.95。q=|D_s∩{3,8,9,10}|/|D_s|，另报 8/9/10 纯云及 3 影。整数交叉乘比较 [5%,20%)、[20%,50%)、[50%,100%]，<5% 只作低云诊断。分母不看标签、不依赖 OCM。每个查询年必须做完该槽全部 SCL 预筛，记录候选分布。
5. 三档同优先级。按距 01-15、04-15、07-15、10-15 对应锚点绝对天数升序、有效率降序、UTC、ID 升序。12 月距次年 1 月 15 日计算，采集年不变。依序实读十带，要求 D_s 与十带有效交集 ≥窗口 95%，首个合格日锁定。明确损坏或缺资产经核实才判产品不合格，读取异常未解决不能跳过高优先候选。未读十带记 unchecked。禁止依据 OCM、一致性或分数改选。
6. 时间差统一写 year_delta=year−2020、is_cross_year、date、signed_anchor_gap_days、abs_anchor_gap_days、gap_to_2020_anchor_days（12 月对应 2021-01-15，其他月对应 2020 季锚点）、gap_basis。S0 合成无真实日期时 gap_to_S0_days=NA。若全部 2020 命中，不人为增加跨年结果；在独立测试分支用模拟候选核 2019 优先、2021 兜底、pending 不回退、阈值恰好 5/20/50%，不计真实样本。

### 4.1 十带与配准

按真实 Item 的 assets、波段元数据、proj、raster、PB 与源文件头建映射，保留 item ID、tile、轨道、太阳角、版本、源 CRS/transform、scale/offset/nodata、ETag。不能仅按文件名或资产排列推断。读取 COG 投影包络小窗并加插值边界，先掩无效像元，源格到目标格只重投影一次。原生 10 m B2/B3/B4/B8 同格直接读；20 m B5/B6/B7/B8A/B11/B12 用 nodata 感知双线性，所有离散掩膜最近邻。核源足迹与目标四角、格网行列方向、半像元和跨区问题。

[Sentinel-2 L2A 产品说明](https://sentiwiki.copernicus.eu/web/s2-products)。原始 BOA DN 按 (DN+BOA_ADD_OFFSET_band)/BOA_QUANTIFICATION_VALUE，旧无偏移产品需有元数据证明。PB 04.00 及后续重处理重点核查，即使采集年早于 2022。供应商已应用偏移或按物理 scale/offset 存储时仅作一次对应转换，交叉核 earthsearch:boa_offset_applied；不可按年份统一减 1000。原生无效值先屏蔽，已校正资产按实际 nodata 定义。缺失或冲突不能猜。保存裁剪前分位数、负值率、>1 比例；模型输入 clip 至 [0,1]。

输出 [128,128,10] float32，严格 B2,B3,B4,B5,B6,B7,B8,B8A,B11,B12，O_target 同形布尔，缺测填零。以低云同季稳定地物边缘与 S0 比相位相关，保存 dx,dy、峰质量、可判定数，筛查镜像/转置。可靠匹配中位偏移 >0.5 像元、系统方向错误或无可靠证据须复查。禁止用标签或预测优化位移。相关峰不能替代格网来源证明。

### 4.2 OCM 与非云 sanity

按 q01d_ocm_audit.py，OmniCloudMask 1.8.1、model v4.0，核实际签名、模型来源、两枚文件与 SHA256。归档文件名为 PM_model_OCM_7.97_R_G_NIR_3_smp_regnety_004.pycls_in1k_PT_state.safetensors 和 PM_model_OCM_7.97_R_G_NIR_3_smp_edgenext_small.usi_in1k_PT_state.safetensors。只见文件名时，把本次实际哈希冻结并注明历史字节一致性未证实。不得自动换新版本。Hugging Face 不通则用经核本地模型副本；仍缺时保留 SCL 成果、OCM_PENDING，A-1 不得报完整通过。

每个选中日期取三带 [2,1,6] 即 B4/B3/B8，物理反射率、非 Z 值，按带缺测 −1。关闭 matmul 与 cuDNN TF32。传 contiguous float32 [N,3,128,128]，按下列接口先试一帧，再 batch 16，显存不足降批并核同帧标签。禁止为凑输入尺寸缩放影像。

~~~python
out = omnicloudmask.predict_from_batch(
    frames, batch_size=16, inference_device="cuda",
    inference_dtype=torch.float32, no_data_value=-1.0,
    apply_no_data_mask=True, destination_model_dir=str(model_dir),
    model_download_source="hugging_face")
~~~

断言 [N,1,128,128]、有效区类别 0 晴/1 厚/2 薄/3 影。独立保存预测有效域，不把无数据 0 算晴。报 OCM 1/2 和 1/2/3 份额，在双有效域重算 SCL、OCM 云影比例、差、IoU、2×2 与换档；空并集 NA。保留原选片分档。

对 2020、2019、2021 均在 SCL 4/5/6 且 OCM=0、同位置原季与目标十带均有效的交集上比较。仅用 Z 前同尺度值，目标减 S0。逐带 n、bias、MAE、RMSE、绝对差 p95、Pearson r；十带 SAM（弧度，余弦夹紧，零范数 NA），NDVI=(B8−B4)/(B8+B4) 有符号与绝对差，分母绝对值≤1e−6 排除。常量相关 NA，零晴像元记缺，<256 标 low_support，均不删样。逐片再按年×季×档报中位、IQR、p90、可比率；同期同档 2020 少于 30 片不定异常阈值。无跨年命中标 N=0。记录雪、太阳角、物候、合成与单景、地物变化和位移等混杂。临时网格只报工程诊断。

## 五、A-1 交付契约及成本

下列文件均为拟产出。各表带 run_id、配置哈希与版本，时间 UTC。每步封包并回传，Windows 独立复核成员、数量、唯一键、哈希。严禁等全部跑完才拉。

|子步|最小交付|
|---|---|
|初始化与解码|src、环境锁、原始 JSON、GCS 元数据与 SHA、manifest37、decode37、support、geo_evidence、37 份 S0|
|检索与分档|压缩响应快照、candidate.jsonl.gz，含 patch_id、season、search_year、item_id、date、资产标识、D_s/云/影/雪计数、q、bin、rank、ten_band_checked、reject_reason、重试和字节|
|锁定与配准|selection.csv 恰 148 行，键 patch_id=sample_id 与 season；逐年查询状态和各级候选数、最终原因、年份间隔、格网状态、item_ids、PB、有效率与数组哈希。每命中 targets/<id>/<season>.npz 存 rho、O_target、SCL、D_s、OCM、OCM_valid、affine、CRS，OCM 完成前后分版本|
|质量与计费|sanity.csv、mask_agreement.csv、coverage.csv、cost.json、failure.jsonl、每步状态与重试游标|
|交接|A1_RECEIPT.md、a1_manifest.json、SHA256SUMS、Windows verified 索引。先封选择表，再封带 OCM 的只读交接包，A-2 引用整包哈希|

每次请求记录服务、状态、Range、payload 字节、耗时、重试、缓存命中。GCS/STAC 用实际流读取计数，COG 优先用本地回环范围代理计响应体或受控 HTTP 追踪，剔除认证信息；只有网卡计数时另报背景与 SSH 混流，不能把解压数组大小当流量。统计 DNS/首字节、p50/p95、墙钟、CPU、GPU 同步耗时与峰值显存、NVMe 峰值、回传和 ACK 延迟。分安装、冷缓存、暖缓存，失败请求也计费。只用已取得的 Spot 每小时费率和相关流量/请求计价，缺费率填 NA 并给资源量。账单估算按实例实际持有时间，等待权重的空转单列。

148=H20+H19+H21+no_eligible+pending/blocked（各槽只取一种终态）。同时报唯一 patch、槽、日期和各档候选数。全量仅做估算，Q20=80592，Q19=Q20×2020 确认未命中率，Q21=Q19×2019 条件未命中率。零分母不外推，给最多三轮的上界。检索按每点年批次去重，SCL 按实际候选，十带按实际读取次数，OCM 按 H，总耗时按各步吞吐、串行上界与实测并发分别估。仅入选季 float32 最多 148×128×128×10×4=92.5 MiB，SCL+OCM 两层 uint8 最多 4.625 MiB，未含 O、缓存和网络放大。单片不代表全球，报告高流量情景与剩余磁盘水位。A-1 完成即回传 WAIT_WEIGHTS 状态，避免无期限占用 GPU，不自行终止实例。

## 六、A-2　只读接续、冻结前向与计数

1. 先从 Windows 核验的 A-1 包恢复，重算配置、selection、S0、目标、norm 和代码哈希。原包只读，新增结果在独立 a2 目录。使用授权只读角色按已给定的对象键下载，或由 Windows 直接传权重。不得收集、打印或回传 AWS 凭证。无需等列桶权限。只有部分权重时仅做工程 smoke，并列出缺少的 model/seed。
2. **可信期望值在拿到模型前固定**。W/docs/final/phase1_offline_recalc/tables/p01_test20148_160k_by_seed.csv 按 internal_id=A、DualSup、CAC 和 train_seed=20261113/14/15 取 checkpoint_sha256，与 P/paper1_experiments_archive/07_ruan_merged/07_ruan_transfer/data/weight_sha256.csv 的 model、sha256 交叉核，CAC 对应 CACstar13–15。B/ruan_forty_and_pastis_handoff/ForTy权重与备份索引.csv 的 s3_best_pt 仅定位可用对象。A+R 复用 A，不能用 CAC stage1。可选 FT 来自 C/ext_v31_all/E05/seed13、seed14、seed15 各自 eval/eval_summary.json 的 checkpoint_sha256，依次为
   - 5b46a54c3cd78308936bef3dc3b63c9949e195f69c5405c1efe3c349a06be098
   - b33a7894c61dec81a3e5ceed2f6d398c868260579c657d181aae9843f57466f5
   - 0aa48f40d9f469a51bb4d30e6afda870db4aa28bdb67b7d4936f4fbee05250c6

   按完整字节哈希核 9 或 12 枚，optional FT 不齐时全组不进入主比较。输出 weight_audit.csv，列 family、seed、source、bytes、expected、actual、match、group、模型版本、norm 与 cloud 哈希。错配隔离并停该组，不能从实际文件反填期望值。通过后才用 v72_eval_common.load_checkpoint（weights_only=True、CPU、严格 state_dict、版本、配置、provenance 校验），再转 GPU。E05 的 group 可能为 DualSup，另凭指纹与 ft_summary 协议识别。不得绕过安全加载或手改键名。
3. **S0 双路径**。对 37 点分别从原始 TFRecord 独立解码走官方字段与项目归一化函数，以及重载 A-1 数组走 replacement=None 路径。比较 label/O/V、逐带 rho、Z、40 通道顺序。按 DJF/MAM/JJA/SON，Z=(rho−mean)/std，缺测 O=0 在标准化后填零。用 forty_adapter.flatten_s2 将 [B,4,128,128,10] 转 [B,40,128,128]，不追加 O/SCL，不重复除 10000。固定相同批次顺序和大小、禁增广、禁 AMP/TF32/BN 更新，model.eval()、torch.inference_mode()。输入 bitwise 一致，所有权重双路 logits 有限且 atol=rtol=1e−5，argmax 与整数混淆矩阵完全一致。若有原始归档 NPZ 另核成员哈希及数组。两路一致只验证实现，无法代替全量 test S0 对账。
4. **替换**。只消费 VERIFIED、已锁定且双掩膜完成的槽，每次从原 S0 深复制，仅替目标季整幅 rho 和 O。其他 30 通道逐元素不变，云影是有效观测，不能先清空。A、DualSup、CAC、可用 FT 直接前向。A+R 在 Z 前调用 eval_ar_v72.restore_cloudy_ref，构造 [4,128,128] 布尔云影，仅目标季 SCL 3/8/9/10 且 D_s，其余季为假；按同像元同带其他季有效 O 的中位数填观测到的云影，无供体保持原值并报比例。S0 使用 A，不对 S0 加目标日掩膜修复。若格网未证实，可先跑纯 S0 工程核验，不出正式替换统计。
5. **配对表**。缓存每点每权重 S0 预测。八通道 argmax 解码 raw 1–8。固定原 V，整景=V，交集=V∩D_s∩目标十带有效，主云影=交集∩SCL{3,8,9,10}，另报纯云、仅影、OCM 联合域。每槽两个 view 及全部模型使用完全相同的目标日区域，真值边际逐项相同。按 run、patch、season、date、year、bin、model、seed、view、region 存 64 格 int64 或等价稠密矩阵，行真列预测。空域保留零计数，指标 NA。先层内池化，再每种子计算天然林、人工林、树作物 P/R/F1 和三类宏 F1，再平均三种子、样本 SD。无真值的类主指标 NA，宏要求三类真值齐备；有真值无预测则 P 空、F1=0。保留其余五类 FP。输出替换−同域 S0、方法−A、CAC−DualSup。分开 2020-only、跨年补足与合并敏感性。每层列独立地点、槽位、日期、块数和像元支持，不把 148 槽当独立地点。
6. **统计管线与开销**。按原 §5.7 做 5,000 次配对重抽的工程核验，default_rng(13)，整块同步所有季、方法、视图和种子，重加矩阵再算差，2.5/97.5 百分位。优先官方 100 km ID；缺失时明确单列 EPSG:6933、原点 (0,0)、floor(x/100000),floor(y/100000) 的独立分析网格并核投影有效域，另做 patch 重抽。原 1° 键绝不可冒称官方块。少于 20 块或有效重复不足 4,750 次不出区间。Pilot 只验链路。基准前向数为 9×37+12×H，FT 加 3×(37+H)，双路径、重试和预热另计。按实测吞吐外推 Stage B，列出 GPU 小时与数据准备分项。
7. 每权重、每批完成即增量回拉 weight_audit、zero_pass、预测哈希、paired_counts、scores、timing 和失败日志。最终封 A2_RECEIPT.md、gate.json、SHA256SUMS 及 A-1 父包哈希。交接前在 Windows 从计数再算一遍至少一组 S0/替换与 CAC−DualSup，并验证无重复键。

## 七、Stage A → B 放行表

gate.json 每项写 status、observed、expected、evidence_path、sha256、reason。只有全部必需项 PASS 才给 GO_READY。缺证据记 BLOCKED，技术失败记 FAIL，两者都是 NO_GO。以下工程阈值在执行前冻结，不因性能改动。

|必需项|验收|
|---|---|
|Spot 生存与恢复|模拟中断后 Windows 有确认包，空工作目录能按哈希恢复并续跑，最终零未确认包、零破损成员|
|官方数据|37/37 记录 CRC、id、offset、坐标、mask、八类支持、norm 通过，37/37 精确格网与季序有证据；不能仅凭经纬度推定中心|
|检索与回退|148 个唯一槽位全部为 selected 或已证实 no_eligible，pending/error=0；候选日志、分档、年份优先级、空档及去重可回放|
|光谱与云掩膜|所有入选槽十带、PB、配准、SCL/OCM、sanity 记录完备，异常已查清；跨年为零可标不适用，有命中则逐槽报告晴区支持|
|覆盖与成本|至少一条完整真实替换链，至少 20 个独立 patch 命中才按此单片直接外推；不足先补工程核查，不改阈值。实测流量、吞吐、高成本情景及允许的全量预算和回传能力已核，不能把未知价格写零|
|冻结评测|九枚必需权重全部匹配，FT 可整组缺席。37 点双路径全部通过，替换仅动目标季，同域支持、A+R、矩阵和重抽复核通过|
|解释边界|未获官方块定义时只允许带明确分析网格标识的统计，官方无重叠仍列 MISSING_UPSTREAM。正式格网本身缺失则硬停。Pilot 无排名门槛，不据此调模型|

GO_READY 仅说明具备启动条件，本任务到此结束。Stage B 获准后先对 20,148 原始 S0 按每权重核 Table 2 归档及逐格混淆，未过不得发布全量替换结果。若只有 A-1 完成，明确写 A1_DATA_READY / A2_WAIT_WEIGHTS 或 A1_PROVISIONAL / NO_GO 并附缺口清单。
