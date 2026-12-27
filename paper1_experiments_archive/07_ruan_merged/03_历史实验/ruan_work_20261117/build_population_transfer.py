"""Build a portable, read-only-source population-statistics handoff with resume data."""
from pathlib import Path
import json,hashlib,shutil,time,zipfile,csv

HERE=Path(__file__).resolve().parent
LIVE=HERE/'local_freeze_staging_20261117'
DEST=Path(r'G:\第一篇论文\21_全池统计转交包_20261117_v1')
if not DEST.parent.exists():DEST=HERE/'21_全池统计转交包_20261117_v1'
if DEST.exists():raise RuntimeError('Preserve existing version; choose a new version')
DEST.mkdir(parents=True)
for name in ['local_population_scan.py','population_aggregate.py','local_population_verify_pilot.py']:
    shutil.copy2(HERE/name,DEST/name)
(DEST/'training_494ebd3').mkdir()
shutil.copy2(HERE/'training_494ebd3/record_io.py',DEST/'training_494ebd3/record_io.py')
seed=DEST/'seed_data';seed.mkdir()
for name in ['dataset_info.json','pilot_independent_verification.json','pilot_complete.json']:
    shutil.copy2(LIVE/name,seed/name)
shutil.copytree(LIVE/'candidate_reference',seed/'candidate_reference')
shutil.copytree(LIVE/'pilot',seed/'pilot')
completed=partial=rows=0
for split in ['train','validation']:
    target=seed/'full'/split;target.mkdir(parents=True)
    for p in (LIVE/'full'/split).glob('*'):
        if p.name.endswith('_progress.json') or p.suffix not in ('.json','.partial'):continue
        if p.suffix=='.partial' and p.with_name(p.name.replace('_checkpoint.partial','.json')).exists():continue
        # Atomic JSON replacement in the live job means each open reads a consistent snapshot.
        try:data=p.read_bytes();value=json.loads(data)
        except (OSError,ValueError):continue
        (target/p.name).write_bytes(data)
        if p.suffix=='.json':completed+=1
        else:partial+=1
        rows+=len(value['rows'])

(DEST/'requirements.txt').write_text('numpy>=1.24\nrequests>=2.31\nprotobuf>=4.25\ngoogle-crc32c>=1.5\n',encoding='utf-8')
(DEST/'run_population.py').write_text('''from pathlib import Path
import os,sys,json,hashlib,shutil,subprocess,zipfile
here=Path(__file__).resolve().parent
checks=json.loads((here/'SHA256SUMS.json').read_text(encoding='utf-8'))
for name,expected in checks.items():
    path=here/name
    if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest()!=expected:
        raise RuntimeError('Package integrity mismatch: '+name)
if '--check-only' in sys.argv:
    print('PACKAGE_INTEGRITY_PASS',len(checks));raise SystemExit(0)
data=here/'run_data';data.mkdir(exist_ok=True)
for src in (here/'seed_data').rglob('*'):
    if src.is_file():
        dest=data/src.relative_to(here/'seed_data');dest.parent.mkdir(parents=True,exist_ok=True)
        if not dest.exists():shutil.copy2(src,dest)
env={**os.environ,'RUAN_POPULATION_ROOT':str(data),'RUAN_POPULATION_WORKERS':os.environ.get('RUAN_POPULATION_WORKERS','24'),'OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1'}
subprocess.run([sys.executable,'-B',str(here/'local_population_scan.py')],env=env,check=True)
done=json.loads((data/'population_audit/completion.json').read_text(encoding='utf-8'))
assert done['samples']==179852 and done['shards']==2048 and done['candidate_rows_verified']==3500
assert done['official_test_accessed'] is False and done['P2_allowed'] is False
out=here/'return_population_statistics.zip'
with zipfile.ZipFile(out,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
    for root in [data/'population_audit',data/'full']:
        for p in root.rglob('*.json') if root.name=='full' else root.rglob('*'):
            if p.is_file() and not p.name.endswith('_progress.json'):z.write(p,str(p.relative_to(data)))
    for name in ['dataset_info.json','full_scan_complete.json','full_execution_source.json']:
        z.write(data/name,name)
    z.writestr('RETURN_SCOPE.json',json.dumps({'status':'STATISTICS_ONLY_NOT_FORMAL_FREEZE','official_test_accessed':False,'P2_allowed':False}))
print('STATISTICS_COMPLETE_RETURN_THIS_FILE',out)
''',encoding='utf-8')
(DEST/'README_交接说明.md').write_text('''# 官方train/validation全池统计交接

目的：补齐正式冻结前的官方全池类别支持度和地理分布依据。训练160191条、验证19661条，共179852条、2048个存储分片。仅统计，不训练模型，不启动P2。官方test保持物理封存。

## 对方如何运行

1. 解压到空间充足的普通文件夹；安装Python 3.10或更新版本。
2. 在该文件夹终端执行 `python -m pip install -r requirements.txt`。
3. 先执行 `python run_population.py --check-only`，应输出PACKAGE_INTEGRITY_PASS。
4. 执行 `python run_population.py`。默认24路网络读取；关闭休眠并保持网络稳定。
5. 中断后仍执行同一命令。已有完整分片和每5条保存的断点会复用；不要删除run_data。
6. 完成后发送 `return_population_statistics.zip` 给阮业诚；有异常时同时发run_data/scan_failures.json和scan_retry_history.json，不将失败写成通过。

## 范围与验收

- 读取官方公开GCS的id、lat、lon、segmentation_labels字段；保留来源generation、分片、记录索引、byte_offset及标签字段SHA256。
- 数值标签：0 unknown；1 natural；2 planted；3 tree_crops；4 other_vegetation；5 built；6 water；7 ice；8 bare。
- 每条128×128，共16384像素；逐类统计含类样本数、像素数、覆盖网格与最大单网格含类样本占比。
- 地理网格按1度经纬度floor，+90/+180归最后一格。不是官方100km划分块，不作等面积推断。
- 必须2048个来源分片完整、179852个ID不重复、3500条候选的来源/经纬度/标签计数精确吻合，才输出完成回执。
- 这只是全池统计交付；保护线、等数替换、最终3000+500清单、P2配对场景与共同协议由阮业诚后续完成，不由此包自动宣布正式冻结。
- 不下载、解析或评估test样本，不读取test标签分布或生成test掩膜。dataset_info含官方split大小公开元数据，不包含test实物。

## 资源与耗时

不需要GPU。普通4核/8GB内存机器即可尝试；建议预留10GB磁盘，字段网络流量约4GB量级。真正影响耗时的是小范围请求的延迟、稳定性与并发成功率，不能单凭宽带标称速度估算。已有进度已打包，双方可独立继续；不要直接互相覆盖运行中的目录。

完整载荷CRC仅在train/validation首记录做独立抽验；全池仅校验记录头CRC和选定字段，不能将本报告写成全部原始影像载荷通过CRC。后续交回的zip仍需阮侧验收。
''',encoding='utf-8')
receipt={'version':'population-transfer-v1-20261117','created_unix':time.time(),'completed_shards':completed,
         'partial_shards':partial,'saved_rows_including_partial':rows,'total_expected':179852,
         'official_test_accessed':False,'formal_freeze_complete':False,'training_started':False}
(DEST/'交接范围与进度.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2),encoding='utf-8')
checks={str(p.relative_to(DEST)).replace('\\','/'):hashlib.sha256(p.read_bytes()).hexdigest()
        for p in DEST.rglob('*') if p.is_file()}
(DEST/'SHA256SUMS.json').write_text(json.dumps(checks,ensure_ascii=False,indent=2),encoding='utf-8')
archive=DEST.with_suffix('.zip')
with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
    for p in DEST.rglob('*'):
        if p.is_file():z.write(p,str(Path(DEST.name)/p.relative_to(DEST)))
with zipfile.ZipFile(archive) as z:
    if z.testzip() is not None:raise RuntimeError('ZIP CRC failure')
print(json.dumps({'folder':str(DEST),'zip':str(archive),'bytes':archive.stat().st_size,
    'sha256':hashlib.sha256(archive.read_bytes()).hexdigest(),**receipt},ensure_ascii=False))
