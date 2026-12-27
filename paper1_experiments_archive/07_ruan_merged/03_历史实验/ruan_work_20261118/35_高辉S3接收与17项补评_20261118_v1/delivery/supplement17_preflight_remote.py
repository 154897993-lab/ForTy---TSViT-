from pathlib import Path
import json,csv,io,hashlib,zipfile,sys,shutil,time
import torch
R=Path('/root/autodl-tmp/paper1_forty_unet');OLD=R/'contracts/P2_formal_eval_20261118_v2'
TASK=R/'ruan_delivery_20261117/s3_supplement17_20261118_v1'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,x):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
begin=time.perf_counter();assert not (TASK/'preflight.json').exists(),'Preflight already sealed'
archive=TASK/'incoming_original.zip';assert sha(archive)=='f7507b782028f7fccc697ef999bf4a7477601c8adce164da04bc0d9618582b0a'
with zipfile.ZipFile(archive) as z:
 assert z.testzip() is None
 sums_name=next(n for n in z.namelist() if n.endswith('/SHA256SUMS.json'));sums=json.loads(z.read(sums_name));prefix=sums_name.rsplit('/',1)[0]+'/'
 for rel,h in sums.items():assert hashlib.sha256(z.read(prefix+rel)).hexdigest()==h,rel
 for name in z.namelist():
  if name.endswith('/'):continue
  p=(TASK/'incoming'/name[len(prefix):]).resolve();assert p.is_relative_to((TASK/'incoming').resolve());p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(z.read(name))
allcsv=next((TASK/'incoming').rglob('22项训练独立核验与权重路径.csv'));subcsv=next((TASK/'incoming').rglob('交阮_待补评17项配置日志权重索引.csv'))
def rows(p):
 with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
allrows=rows(allcsv);pending=rows(subcsv);assert len(allrows)==22 and len(pending)==17
sys.path.insert(0,str(OLD/'code'))
from contracts_v2 import read_contract,validate_provenance
from evaluate_v2 import load_model
main=OLD/'P2_eval_contract_FROZEN_20261118_v2.json';derived=OLD/'P2_derived_contract_FROZEN_20261118_v1.json'
assert sha(main)=='1ac97baa8e5e6884ddfbc7be05be85989cfd8f2bf00bde59a5af5dfb8f126840'
assert sha(derived)=='57d14a8660a6b2302fd59b84fd813bc93423c738721ede23740c10a5bfecc418'
c,ch,_=read_contract(main);read_contract(derived)
expected={tuple(x) for x in c['allowed_group_seed_pairs']};actual={(r['group'],int(r['seed'])) for r in allrows};todo={(r['group'],int(r['seed'])) for r in pending}
assert actual==expected and len(actual)==22 and len(todo)==17
oldplan=json.loads((OLD/'evaluation_plan.json').read_text());done={(x['group'],x['seed']) for x in oldplan['ready']}
assert not todo&done and todo|done==actual
for name in ['evaluation_job_status.json','derived_job_status.json']:
 state=json.loads((OLD/name).read_text());assert state['status']=='COMPLETED'
 assert {(x['group'],x['seed']) for x in state['result']['runs']}==done
runtime_path=Path(c['training_delivery']['runtime_path']);runtime=json.loads(runtime_path.read_text())
ready=[];verified=[];trunks={};cpu_model=None
for row in allrows:
 key=(row['group'],int(row['seed']));run=Path(row['best_path']).parent.resolve()
 assert run.is_relative_to(R/'results') and run.name==row['native_group']+'_seed'+row['seed']
 assert Path(row['runtime_protocol']).resolve()==runtime_path.resolve()
 for pathcol,hashcol in [('best_path','best_sha256'),('last_path','last_sha256'),('history','history_sha256'),('cloud_audit','cloud_audit_sha256')]:
  assert sha(row[pathcol])==row[hashcol],(key,pathcol)
 hist=json.loads(Path(row['history']).read_text());assert len(hist)==100 and [h['epoch'] for h in hist]==list(range(1,101))
 loaded=json.loads(Path(row['loaded_config']).read_text());assert {k:v for k,v in loaded.items() if k!='_directory'}==runtime
 s=torch.load(row['best_path'],map_location='cpu',weights_only=True);l=torch.load(row['last_path'],map_location='cpu',weights_only=True)
 assert validate_provenance(s,c,ch)==key==validate_provenance(l,c,ch)
 assert l['epoch']==100 and int(row['epochs'])==100
 scores=[float(h['score']) for h in hist];epoch=max(range(100),key=lambda k:scores[k])+1
 assert s['epoch']==epoch==int(row['best_epoch']) and s['best_score']==scores[epoch-1]
 for saved in [s,l]:
  assert all(torch.is_tensor(t) and bool(torch.isfinite(t).all()) for t in saved['state_dict'].values())
  from vendor.forest_unet import ForestUNet
  model=ForestUNet(**saved['model_config']);model.load_state_dict(saved['state_dict'],strict=True)
 trunks.setdefault(key[1],set()).add(s['provenance']['initial_trunk_sha256'])
 verified.append({'group':key[0],'seed':key[1],'best_sha256':row['best_sha256'],'best_epoch':epoch,'last_epoch':100,'history_and_cloud_audit_sha256_pass':True})
 if key in todo:
  snap=TASK/'checkpoint_snapshots'/(key[0]+'_seed'+str(key[1]));snap.mkdir(parents=True)
  shutil.copy2(row['best_path'],snap/'best.pt');assert sha(snap/'best.pt')==row['best_sha256']
  ready.append({'group':key[0],'seed':key[1],'snapshot':str(snap/'best.pt'),'sha256':row['best_sha256'],'best_epoch':epoch,'source':row['best_path'],'history':row['history'],'history_sha256':row['history_sha256']})
assert all(len(v)==1 for v in trunks.values())
for old in oldplan['ready']:
 row=next(r for r in allrows if (r['group'],int(r['seed']))==(old['group'],old['seed']));assert row['best_sha256']==old['sha256']
plan={'status':'READY_AFTER_LIVE_PREFLIGHT','main_contract':str(main),'main_contract_sha256':sha(main),'derived_contract':str(derived),'derived_contract_sha256':sha(derived),'ready':ready,'preserved_existing':oldplan['ready'],'old_results_root':str(R/'results/P2_formal_validation_20261118_v1'),'new_results_root':str(R/'results/P2_formal_validation_supplement17_20261118_v1'),'required_matrix':c['allowed_group_seed_pairs'],'test_allowed':False}
save(TASK/'batch_plan.json',plan)
report={'status':'PASS','all22_weights_and_logs_verified':verified,'best_and_last_strict_loads':44,'supplement17_unique':len(todo),'existing5_unchanged':True,'initial_trunk_same_within_seed':{str(k):sorted(v) for k,v in trunks.items()},'source_zip_sha256':sha(archive),'official_test_accessed':False,'seconds':time.perf_counter()-begin}
save(TASK/'preflight.json',report)
print(json.dumps({'status':'PASS','matrix':22,'strict_loads':44,'supplement':17,'preserved':5,'batch_plan':str(TASK/'batch_plan.json'),'seconds':report['seconds']},ensure_ascii=False))
