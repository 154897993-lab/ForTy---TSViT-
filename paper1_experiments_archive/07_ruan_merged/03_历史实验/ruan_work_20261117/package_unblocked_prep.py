from pathlib import Path
import sys,csv,json,hashlib,zipfile,shutil
HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE.parent/'server_data_17128'))
from server_access import run,upload
BASE=Path(r'G:\第一篇论文');OUT=BASE/'29_不依赖组长的冻结准备_20261117_v1'
REMOTE='/root/autodl-tmp/paper1_forty_unet/ruan_delivery_20261117/freeze_unblocked_20261117_v1'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
with (BASE/'26_正式冻结续办核验_20261117_v1/联合审计/class_support_and_geography.csv').open(encoding='utf-8-sig',newline='') as f:rows=list(csv.DictReader(f))
by={(r['split'],int(r['class_id'])):r for r in rows}
lines=['# 论文一数据分布描述与统计附表','',
 '依据已完成的官方train 160191条、validation 19661条选定元数据审计，共179852条；本表不使用模型结果或test。',
 '本表是全池标签和位置统计，不代表全量光学影像已经下载或正式训练已完成。','',
 '| 类别 | train含类图块 | train标签像素 | validation含类图块 | validation标签像素 |',
 '|---|---:|---:|---:|---:|']
names=['unknown','natural','planted','tree_crops','other_vegetation','built','water','ice','bare']
for c,name in enumerate(names):
 a=by[('train',c)];b=by[('validation',c)]
 lines.append('|'+name+'|'+ '|'.join([a['samples_with_class'],a['pixels'],b['samples_with_class'],b['pixels']])+'|')
lines+=['','同一图块可包含多个类别，因此含类图块数不能跨类别相加作为样本总数。unknown在训练与评价语义标签中忽略；上表保留其分布供完整性核对。',
 '', '| split | 含人工林图块 | 人工林覆盖网格 | 最大单网格含人工林图块占比 |','|---|---:|---:|---:|']
for split in ['train','validation']:
 r=by[(split,2)];lines.append(f"|{split}|{r['samples_with_class']}|{r['covered_grids']}|{100*float(r['max_grid_sample_share']):.4f}%|")
lines+=['','网格为项目预先定义的1°×1°经纬度网格，按lat/lon的floor值归属；不等同官方地理split块，也不是等面积网格。TFRecord分片只标记存储来源。',
 '审计核对了记录头CRC、选定元数据、完整split计数、ID唯一性、坐标、类别像素和3500候选来源。全载荷CRC仅历史抽验，不能声称179852条完整原始影像全部经过载荷CRC。',
 '实际论文结果仍需区分500+500工程验收、3000+500预实验和全量实验，不能将本表作为全量训练已完成的证据。']
(OUT/'数据描述与分布附表_可复用.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
note='''# 不依赖组长确认的冻结准备：本次完成

1. 服务器重读并核验现有3000训练NPZ，按valid_mask布尔真值计算有效光学像素的逐样本10波段和、计数；unknown语义标签不参与过滤。仅训练影像，用时约59秒，未读取validation/test影像。
2. 新均值与旧valid-only文件最大差7.216449660063518e-16，逐波段有效计数完全一致。缓存重放通过，3000条均复用，重放不再读影像。新缓存只对应原候选3000，并非替换后的最终G均值。
3. 提供g_valid_incremental.py：最终清单经允许并完成真实数据验收后，可复用未变样本缓存，仅补读新增或哈希变化的训练NPZ，重新绑定manifest/index/ID哈希。调用前必须已有最终物理数据和正确index；缓存重算不替代物理文件审计。
4. 已找到两套历史D源码目录，14个指定文件均与历史pilot记录匹配；当前S1的16个指定源文件也匹配预期版本。P2纯矩阵展开为22个唯一作业，未运行训练。
5. D补对照配置已准备：复制历史D@batch8配置，仅把training.cpu_threads从8改成4；原500+500、种子20261113、100轮。配置保留原历史pilot的frozen字段只用于该工程配置，不能当作P2共同冻结。D补跑尚未启动，避免与高辉的补对照重复。
6. 当前服务器PyTorch2.8.0+cu128与旧D记录一致；当前GPU为RTX4090。旧D记录没有完整GPU/CUDA运行时信息，不能声称历史环境完全相同，仍需高辉补跑时记录和评估。
7. 已生成官方train/validation数据描述和分布附表，供论文撰写复用，不访问test。

## 高辉可接着做的D补对照

历史源码：/root/autodl-tmp/paper1_forty_unet/code/gaohui_unet_pilot

准备配置：/root/autodl-tmp/paper1_forty_unet/ruan_delivery_20261117/freeze_unblocked_20261117_v1/D_b8_t4_pilot_config_PREPARED_ONLY.json

请高辉使用独立输出目录补D@batch8、threads4、seed20261113、100epochs，并沿用原pilot评估资产/口径，按S0/S2/S3与原D@batch32/threads4比较。权重、日志、配置、环境信息一并交阮复核。不要覆盖旧D运行；不占P2的22次。

## 仍需等待

组长：保护线数值/方法及10对反向替换例外。

高辉：D补对照与batch建议；双方：S0/零差解释、最终数据/场景/G哈希及共同签署。

未修改现有正式清单，未下载新增10条影像，未启动P2或test。组长决定后才应用替换、完成最终物理数据和G均值，再生成最终P2场景并共同冻结。
'''
(OUT/'先看这里_本次已完成与衔接.md').write_text(note,encoding='utf-8')
shutil.copy2(HERE/'package_unblocked_prep.py',OUT/'数据附表生成与打包代码.py')
checks={p.relative_to(OUT).as_posix():sha(p) for p in OUT.rglob('*') if p.is_file() and p.name!='SHA256SUMS.json'}
(OUT/'SHA256SUMS.json').write_text(json.dumps(checks,ensure_ascii=False,indent=2),encoding='utf-8')
archive=OUT.with_suffix('.zip')
with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
 for p in OUT.rglob('*'):
  if p.is_file():z.write(p,p.relative_to(OUT).as_posix())
with zipfile.ZipFile(archive) as z:
 assert z.testzip() is None
 for name,digest in checks.items():assert hashlib.sha256(z.read(name)).hexdigest()==digest
dest=REMOTE+'/'+archive.name;digest=sha(archive);upload(archive,dest+'.incoming')
code='''from pathlib import Path
import json,hashlib,zipfile
p=Path(DEST);q=Path(str(p)+'.incoming')
assert hashlib.sha256(q.read_bytes()).hexdigest()==DIGEST
with zipfile.ZipFile(q) as z:
 assert z.testzip() is None
 for name,digest in json.loads(z.read('SHA256SUMS.json')).items():assert hashlib.sha256(z.read(name)).hexdigest()==digest
q.replace(p)
print(json.dumps(dict(server_file=str(p),sha256=DIGEST,verified=True)))
'''.replace('DEST',repr(dest)).replace('DIGEST',repr(digest))
receipt=json.loads(run('/root/miniconda3/bin/python -',code.encode()).stdout)
(BASE/(OUT.name+'_服务器回执.json')).write_text(json.dumps(receipt,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(dict(local_archive=str(archive),server_receipt=receipt,files=len(checks)+1),ensure_ascii=False))
