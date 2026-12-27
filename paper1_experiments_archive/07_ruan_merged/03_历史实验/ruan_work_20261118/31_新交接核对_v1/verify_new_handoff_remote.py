from pathlib import Path
import json,hashlib,copy,csv,io,torch
BASE=Path('/root/autodl-tmp/paper1_forty_unet');CASE=BASE/'review/D_b8_t4_control_20261117_v1'
OUT=BASE/'ruan_delivery_20261117/new_handoff_review_v1';OUT.mkdir(exist_ok=True)
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
checks=json.loads((CASE/'files_sha256.json').read_text())['files']
for rel,digest in checks.items():
 p=(CASE/rel).resolve();assert p.is_relative_to(CASE.resolve()) and sha(p)==digest
handoff=json.loads((CASE/'handoff_checkpoints.json').read_text())
for rel,digest in handoff['training_source_sha256'].items():assert sha(CASE/'historical_code'/rel)==digest
oldcfg=json.loads((CASE/'original_D_b8_runtime.json').read_text());newcfg=json.loads((CASE/'protocol.D_b8_t4.json').read_text())
assert oldcfg['training']['cpu_threads']==8 and newcfg['training']['cpu_threads']==4
assert oldcfg['training']['batch_size']==newcfg['training']['batch_size']==8
normalized=copy.deepcopy(newcfg);normalized['version']=oldcfg['version'];normalized['training']['cpu_threads']=8
assert normalized==oldcfg
def equal(a,b):
 if isinstance(a,torch.Tensor):return isinstance(b,torch.Tensor) and a.dtype==b.dtype and a.shape==b.shape and torch.equal(a,b)
 if isinstance(a,dict):return isinstance(b,dict) and a.keys()==b.keys() and all(equal(a[k],b[k]) for k in a)
 if isinstance(a,(tuple,list)):return type(a)==type(b) and len(a)==len(b) and all(equal(x,y) for x,y in zip(a,b))
 return a==b
results={};equiv=json.loads((CASE/'thread_equivalence.json').read_text())
for which in ['best','last']:
 old=BASE/'results/sweep500_cloud_20261115/D_b8_e100'/(which+'.pt')
 new=CASE/'D_b8_t4_e100_seed20261113'/(which+'.pt')
 assert sha(old)==equiv['pairs'][which]['original_checkpoint_sha256'] and sha(new)==equiv['pairs'][which]['control_checkpoint_sha256']
 a=torch.load(old,map_location='cpu',weights_only=True);b=torch.load(new,map_location='cpu',weights_only=True)
 assert equal(a['state_dict'],b['state_dict']) and equal(a['optimizer'],b['optimizer']) and a['epoch']==b['epoch']
 assert a['model_config']==b['model_config']
 results[which]=dict(model_state_exact=True,optimizer_exact=True,model_config_exact=True,epoch=b['epoch'],
  original_sha256=sha(old),control_sha256=sha(new))
oldhistory=json.loads((BASE/'results/sweep500_cloud_20261115/D_b8_e100/history.json').read_text())
newhistory=json.loads((CASE/'D_b8_t4_e100_seed20261113/history.json').read_text())
assert [r['epoch'] for r in newhistory]==list(range(1,101))
assert [{k:v for k,v in r.items() if k!='seconds'} for r in oldhistory]==[{k:v for k,v in r.items() if k!='seconds'} for r in newhistory]
tables=BASE/'review/task123_complete_20261116/unified_evaluation'
def read(p):
 with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
oldrow=next(r for r in read(tables/'comparison_best_last.csv') if r['run']=='D_b8_e100' and r['selection']=='best')
newrow=next(r for r in read(tables/'comparison_batch32_best.csv') if r['run']=='D_b32_e100' and r['selection']=='best')
diffs=[]
for scene in ['S0','S2','S3']:
 f=100*(float(newrow[scene+'_forest_f1'])-float(oldrow[scene+'_forest_f1']))
 m=100*(float(newrow[scene+'_miou'])-float(oldrow[scene+'_miou']))
 diffs.append(dict(scene=scene,batch32_minus_batch8_forest_f1_pp=f,batch32_minus_batch8_miou_pp=m,both_drop_gt1=f<-1 and m<-1))
result=dict(status='D_CONTROL_ARTIFACTS_STATES_AND_HISTORY_REVIEW_PASS',file_sha_checks=len(checks),source14_checks=14,
 checkpoints=results,history_100_epochs_except_seconds_exact=True,configuration_difference_only_version_and_threads=True,
 original_pilot_D_comparison=diffs,consistent_degradation=sum(r['both_drop_gt1'] for r in diffs)>=2,
 evaluation_scope='Original pilot metrics reused only after exact model/config equality; no new inference claimed',
 technical_batch_recommendation=32,cpu_threads=4,joint_protocol_signed=False,P2_allowed=False,
 official_test_accessed=False,training_launched=False,server_numpy_version=__import__('numpy').__version__)
(OUT/'D_control_ruan_review.json').write_text(json.dumps(result,indent=2))
print(json.dumps(result))
