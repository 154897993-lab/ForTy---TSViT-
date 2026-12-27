"""Checkpoint-preserving relocation of this task only; leaves D backup intact."""
from pathlib import Path
import os,json,hashlib,shutil,subprocess,time,psutil

HERE=Path(__file__).resolve().parent
SRC=HERE/'local_freeze_staging_20261117'
GROOT=Path(r'G:\第一篇论文').resolve(strict=True)
DEST=GROOT/'19_本地正式冻结_20261117'/'续接运行_v2'
if not DEST.resolve().is_relative_to(GROOT):raise ValueError('Destination escapes authorized project')
if DEST.exists():raise RuntimeError('Preserve existing run folder')
bench=json.loads((SRC/'concurrency_benchmark.json').read_text())
assert len(bench)==2 and all(v['all_metadata_exact'] for v in bench)
gain=bench[0]['seconds']/bench[1]['seconds']
workers=48 if gain>=1.2 else 24
child=json.loads((SRC/'child_process.json').read_text())
parent=json.loads((SRC/'workflow_status.json').read_text())
for pid,name in [(parent['pid'],'recover_local_freeze.py'),(child['pid'],'local_population_scan.py')]:
    try:
        proc=psutil.Process(pid)
        if not any(str(arg).endswith(name) for arg in proc.cmdline()):raise RuntimeError('PID identity changed')
        proc.terminate();proc.wait(timeout=15)
    except psutil.NoSuchProcess:pass

DEST.mkdir(parents=True)
data=DEST/'run_data';code=DEST/'code';code.mkdir()
shutil.copytree(SRC,data)
checked=0;copied_bytes=0
for path in SRC.rglob('*'):
    if path.is_file():
        target=data/path.relative_to(SRC)
        if hashlib.sha256(path.read_bytes()).digest()!=hashlib.sha256(target.read_bytes()).digest():raise ValueError('Migration hash mismatch')
        checked+=1;copied_bytes+=path.stat().st_size
for name in ['local_population_scan.py','recover_local_freeze.py','population_aggregate.py','local_population_verify_pilot.py']:
    shutil.copy2(HERE/name,code/name)
(code/'training_494ebd3').mkdir()
shutil.copy2(HERE/'training_494ebd3/record_io.py',code/'training_494ebd3/record_io.py')
source_hashes={str(p.relative_to(code)):hashlib.sha256(p.read_bytes()).hexdigest() for p in code.rglob('*.py')}
complete=[p for p in (data/'full').glob('*/*.json') if not p.name.endswith('_progress.json')]
saved_rows=sum(len(json.loads(p.read_text())['rows']) for p in complete)
saved_rows+=sum(len(json.loads(p.read_text())['rows']) for p in (data/'full').glob('*/*_checkpoint.partial'))
receipt={'status':'MIGRATION_CONTENT_HASH_PASS','from':str(SRC),'to':str(data),'checked_files':checked,
 'copied_bytes':copied_bytes,'completed_shards_preserved':len(complete),'saved_rows_including_partial':saved_rows,
 'source_hashes':source_hashes,'workers':workers,'benchmark_speed_ratio_48_vs24':gain,
 'official_test_accessed':False,'formal_freeze_complete':False,'D_backup_retained':True,'created_unix':time.time()}
(DEST/'迁移核验.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2),encoding='utf-8')
(SRC/'MIGRATED_TO_G.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2),encoding='utf-8')
env={**os.environ,'RUAN_POPULATION_ROOT':str(data),'RUAN_POPULATION_WORKERS':str(workers),
     'OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1'}
with (DEST/'launcher.log').open('a',encoding='utf-8') as stdout,(DEST/'launcher_error.log').open('a',encoding='utf-8') as stderr:
    proc=subprocess.Popen([r'D:\anaconda\python.exe','-I','-B','-X','utf8',str(code/'recover_local_freeze.py')],
         cwd=str(DEST),env=env,stdout=stdout,stderr=stderr,creationflags=subprocess.CREATE_NO_WINDOW)
(DEST/'launcher_pid.json').write_text(json.dumps({'pid':proc.pid,'started_unix':time.time()}),encoding='utf-8')
print(json.dumps({**receipt,'new_runner_pid':proc.pid},ensure_ascii=False))
