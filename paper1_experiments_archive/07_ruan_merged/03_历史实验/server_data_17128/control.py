import argparse, csv, datetime, hashlib, json, os, pathlib, shlex, shutil, subprocess, sys, tarfile, time
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parent))
from server_access import ROOT, HOST, PORT, SSH, options, run, upload, download
REMOTE='/root/autodl-tmp/paper1_forty_unet/data_preparation/ruan_p2_candidate_20261116'
G=pathlib.Path(r'G:\第一篇论文\14_P2数据准备与审计_20261116')
SOURCE=pathlib.Path(r'G:\第一篇论文\02_任务1_小样本冻结\小样本冻结_v0.1')
PACK=pathlib.Path(r'G:\第一篇论文\13_500训练500验证_20261115\交给高辉_500训练500验证_v1.0')
PLAN=pathlib.Path(r'C:\Users\86187\xwechat_files\wxid_vnvk5uuagjwi22_644b\msg\file\2026-11\11.16AI Earth-X 森林 第一篇论文实验方案_最终版_20261116(2).md')

def remote_python(code):
    r=run('/root/miniconda3/bin/python -',code.encode())
    return r.stdout.decode('utf-8','replace')

def save_state(v):
    G.mkdir(parents=True,exist_ok=True)
    (G/'服务器连接与目录.json').write_text(json.dumps(v,ensure_ascii=False,indent=2),encoding='utf-8')

def deploy():
    G.mkdir(parents=True,exist_ok=True)
    for d in ['00_方案与来源','01_处理代码','02_候选数据','03_检查与分布统计','04_运行日志']:(G/d).mkdir(exist_ok=True)
    for f in ROOT.glob('*.py'):shutil.copy2(f,G/'01_处理代码'/f.name)
    plan_target=G/'00_方案与来源'/PLAN.name
    if not plan_target.exists():shutil.copy2(PLAN,plan_target)
    elif plan_target.read_bytes()!=PLAN.read_bytes():raise RuntimeError('Archived plan differs; keep both versions instead of overwriting')
    for f in [PACK/'frozen_split_manifest_3500.csv',SOURCE/'sample_stats_small_v0.1.csv']:
        shutil.copy2(f,G/'00_方案与来源'/f.name)
    print(remote_python("from pathlib import Path\np=Path("+repr(REMOTE)+")\nfor d in ['00_inputs','code','01_source_records','02_candidate_data/prepared/train','02_candidate_data/prepared/validation','03_audit','04_logs']:(p/d).mkdir(parents=True,exist_ok=True)\nprint(p)"))
    upload(ROOT/'data_job.py',REMOTE+'/code/data_job.py')
    upload(PACK/'frozen_split_manifest_3500.csv',REMOTE+'/00_inputs/frozen_split_manifest_3500.csv')
    upload(SOURCE/'sample_stats_small_v0.1.csv',REMOTE+'/00_inputs/sample_stats_small_v0.1.csv')
    print(remote_python("from pathlib import Path\nimport shutil,hashlib,json\ns=Path('/root/autodl-tmp/paper1_forty_unet/code/gaohui_unet_pilot/record_io.py')\nd=Path("+repr(REMOTE+'/code/record_io.py')+")\nif d.exists() and d.read_bytes()!=s.read_bytes():raise RuntimeError('Decoder source changed')\nshutil.copy2(s,d)\nprint(json.dumps({'record_io_sha256':hashlib.sha256(d.read_bytes()).hexdigest()}))"))
    save_state({'ssh_alias':'paper1-data-17128','host':'connect.weste.seetacloud.com','port':17128,
                'project':'/root/autodl-tmp/paper1_forty_unet','data_processing':REMOTE,
                'local_archive':str(G),'password_saved':False,'scope':'candidate preparation; no formal training/test'})

def status():
    code="""import json,pathlib,os
p=pathlib.Path(REMOTE)
o={}
candidate=p/'02_candidate_data/prepared'
o['candidate_files_present']={s:len(list((candidate/s).glob('*.npz'))) for s in ['train','validation']}
o['verified_download_receipts']=sum(1 for f in (p/'01_source_records/receipts/train').glob('*.json') if json.loads(f.read_text()).get('crc32c_verified'))
for name in ['progress.json','failure.json','completion.json','initial_inventory.json']:
 f=p/'03_audit'/name
 if f.exists():o[name]=json.loads(f.read_text())
pidfile=p/'04_logs/job.pid'
if pidfile.exists():
 pid=int(pidfile.read_text());o['pid']=pid;o['process_alive']=pathlib.Path('/proc/'+str(pid)).exists()
o['log_tail']=(p/'04_logs/data_job.log').read_text(errors='replace').splitlines()[-4:] if (p/'04_logs/data_job.log').exists() else []
print(json.dumps(o,ensure_ascii=False,indent=2))
""".replace('REMOTE',repr(REMOTE))
    text=remote_python(code);print(text)
    (ROOT/'latest_status.json').write_text(text,encoding='utf-8')
    try:
        target=G/'04_运行日志'/'latest_status.json'
        target.parent.mkdir(parents=True,exist_ok=True)
        target.write_text(text,encoding='utf-8')
    except OSError as exc:
        print(json.dumps({'local_sync':'unavailable','server_job_affected':False,'local_snapshot':str(ROOT/'latest_status.json'),'error_type':type(exc).__name__},ensure_ascii=False))

def start():
    code="""import pathlib,subprocess,os,json
p=pathlib.Path(REMOTE);pidfile=p/'04_logs/job.pid'
if pidfile.exists():
 pid=int(pidfile.read_text())
 if pathlib.Path('/proc/'+str(pid)).exists():
  print(json.dumps({'already_running':pid}));raise SystemExit(0)
if (p/'03_audit/completion.json').exists():
 print(json.dumps({'already_complete':True}));raise SystemExit(0)
env=os.environ.copy();env.update({'OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1'})
with (p/'04_logs/data_job.log').open('ab',buffering=0) as log:
 proc=subprocess.Popen(['/root/miniconda3/bin/python','-u',str(p/'code/data_job.py'),'--workers','192'],cwd=p,stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True,env=env)
pidfile.write_text(str(proc.pid));print(json.dumps({'started_pid':proc.pid,'log':str(p/'04_logs/data_job.log')}))
""".replace('REMOTE',repr(REMOTE))
    print(remote_python(code))

def reports():
    archive='/tmp/paper1_data_preparation_reports_17128.tar'
    code="""import pathlib,tarfile
p=pathlib.Path(REMOTE)
with tarfile.open(ARCHIVE,'w') as t:
 for d in ['03_audit','04_logs','code','00_inputs']:
  t.add(p/d,arcname=d)
 for name in ['README_候选数据状态.md','02_candidate_data/candidate_manifest_3500.csv','02_candidate_data/prepared/index.csv']:
  if (p/name).exists():t.add(p/name,arcname=name)
print(pathlib.Path(ARCHIVE).stat().st_size)
""".replace('REMOTE',repr(REMOTE)).replace('ARCHIVE',repr(archive))
    print(remote_python(code))
    local=ROOT/'reports_17128.tar';download(archive,local)
    extracted=ROOT/'report_snapshot';extracted.mkdir(exist_ok=True)
    with tarfile.open(local) as t:t.extractall(extracted,filter='data')
    for s,d in [('03_audit','03_检查与分布统计'),('04_logs','04_运行日志'),('code','01_处理代码'),('00_inputs','00_方案与来源')]:
        shutil.copytree(extracted/s,G/d,dirs_exist_ok=True)
    for f in [extracted/'README_候选数据状态.md',extracted/'02_candidate_data/candidate_manifest_3500.csv']:
        if f.exists():shutil.copy2(f,G/(f.name if f.suffix=='.md' else '02_候选数据/'+f.name))
    if (extracted/'02_candidate_data/prepared/index.csv').exists():
        (G/'02_候选数据/prepared').mkdir(exist_ok=True)
        shutil.copy2(extracted/'02_candidate_data/prepared/index.csv',G/'02_候选数据/prepared/index.csv')
    print('Reports mirrored to '+str(G))

def mirror():
    # Reuse matching existing G-drive files; only transfer remaining prepared NPZs.
    reports()
    idx=G/'02_候选数据/prepared/index.csv'
    with idx.open(encoding='utf-8-sig',newline='') as f:records=list(csv.DictReader(f))
    dest=G/'02_候选数据/prepared';needed=[];verified=0
    def digest(p):
        h=hashlib.sha256()
        with p.open('rb') as f:
            for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
        return h.hexdigest()
    for r in records:
        target=dest/r['npz_path'];target.parent.mkdir(parents=True,exist_ok=True)
        if target.exists():
            if digest(target)!=r['sha256']:raise RuntimeError('Existing local target hash mismatch '+str(target))
            verified+=1;continue
        old=PACK/'prepared'/r['npz_path']
        if old.exists() and digest(old)==r['sha256']:
            try:os.link(old,target)
            except OSError:shutil.copy2(old,target)
            verified+=1
        else:needed.append(r)
    if needed:
        payload=json.dumps([r['npz_path'] for r in needed]).encode()
        remote_tar='/tmp/paper1_selected_prepared_17128.tar'
        code="import json,pathlib,tarfile\np=pathlib.Path("+repr(REMOTE+'/02_candidate_data/prepared')+")\npaths="+repr([r['npz_path'] for r in needed])+"\nwith tarfile.open("+repr(remote_tar)+",'w',dereference=True) as t:\n for name in paths:t.add(p/name,arcname=name,recursive=False)\nprint(len(paths))"
        print(remote_python(code))
        archive=G/'04_运行日志'/'prepared_transfer_17128.tar'
        download(remote_tar,archive)
        with tarfile.open(archive) as t:t.extractall(dest,filter='data')
        for r in needed:
            if digest(dest/r['npz_path'])!=r['sha256']:raise RuntimeError('Transferred hash mismatch '+r['npz_path'])
            verified+=1
        # Only remove this workflow's temporary archive after all extracted files verify.
        archive.unlink()
        remote_python('from pathlib import Path\nPath('+repr(remote_tar)+').unlink()')
    state={'verified_samples':verified,'train':sum(r['split']=='train' for r in records),
           'validation':sum(r['split']=='validation' for r in records),'all_npz_sha256_verified':verified==3500,
           'formal_p2_frozen':False,'time':datetime.datetime.now().isoformat(),
           'data_directory':str(dest),'official_test_accessed':False}
    (G/'G盘数据同步验收.json').write_text(json.dumps(state,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(state,ensure_ascii=False))

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['deploy','smoke','start','status','reports','mirror']);a=parser.parse_args()
    if a.action=='deploy':deploy()
    elif a.action=='smoke':print(run('/root/miniconda3/bin/python '+shlex.quote(REMOTE+'/code/data_job.py')+' --limit 3 --workers 2').stdout.decode())
    elif a.action=='start':start()
    elif a.action=='status':status()
    elif a.action=='reports':reports()
    elif a.action=='mirror':mirror()
