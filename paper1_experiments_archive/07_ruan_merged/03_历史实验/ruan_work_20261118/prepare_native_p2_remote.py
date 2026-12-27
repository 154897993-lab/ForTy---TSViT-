from pathlib import Path
import json,hashlib,shutil,sys,copy,csv,difflib,datetime,os
import torch
R=Path('/root/autodl-tmp/paper1_forty_unet')
T=R/'contracts/P2_formal_eval_20261118_v2';CODE=T/'code'
W=R/'contracts/provisional_20261118/P2_eval_contract_PROVISIONAL_20261118.json'
P=R/'contracts/provisional_20261118/pre3000_protocol_PROVISIONAL_20261118.json'
ACK=R/'contracts/ruan_countersigned_20261118_v1/02_阮业诚协议冻结确认.json'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,x):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
assert sha(W)=='1e48b94ab5ed486e12f411cefee1a784b396f1cbd6a4524ec07ef264217e6118'
assert sha(P)=='a3d5ce86ad82b22a5583867105c3093c76c16b2f9df54e7c01a883555099607a'
assert not (T/'P2_eval_contract_FROZEN_20261118_v1.json').exists(),'Never overwrite existing evaluation contract'
w=json.loads(W.read_text());p=json.loads(P.read_text())
CODE.mkdir(parents=True,exist_ok=True)
parent=Path(w['evaluator_source_root'])
for rel,h in w['evaluator_sources'].items():
 src=parent/rel;assert sha(src)==h;dst=CODE/rel;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(src,dst)
native=R/'ruan_delivery_20261117/contracts_p2_native_20261118.py'
old=(CODE/'contracts_v2.py').read_text();shutil.copy2(native,CODE/'contracts_v2.py')
(T/'adapter_diff.patch').write_text(''.join(difflib.unified_diff(old.splitlines(True),(CODE/'contracts_v2.py').read_text().splitlines(True),fromfile='accepted_v2.1/contracts_v2.py',tofile='native_v2.2/contracts_v2.py')),encoding='utf-8')
source_root=R/'ruan_delivery_20261117/training_494ebd3'
sources=dict(p['training_source_hashes'])
for rel in ['ruan_vendor/vendor/cloud_haze.py','ruan_vendor/src/training_clouds.py']:sources[rel]=sha(source_root/rel)
scene_root=Path(w['eval_manifest']['path']).parent
stage=next(csv.DictReader((scene_root/'eval_manifest.csv').open()))['stage']
counts={'train':3000,'validation':500}
groups=['A','D','B_ind','B_ind_D','B_ovl','B_ovl_D','G']
runtime_configs={g:str(P) for g in groups+['B_mul']}
c={'version':'ruan-fixed-eval-v2.2-p2-lineage-20261118','frozen':True,'P2_allowed':True,
 'official_test_allowed':False,'split':'validation','stage':stage,'scope':'P2_PRE3000_ATOMIC10_FORMAL_VALIDATION_20261118',
 'authorization':{'by':'阮业诚','instruction':'P2文件仍是临时包装器，需要接成正式评估合同（帮我正式评估啊）','scope':'fixed validation evaluation of completed P2 100-epoch checkpoints; no training or official test authorization'},
 'evaluator_sources':{rel:sha(CODE/rel) for rel in w['evaluator_sources']},'parent_evaluator_sources':w['evaluator_sources'],
 'training_source_root':str(source_root),'training_sources':sources,'confirmed_training_settings':p['training'],
 'data':{'manifest':p['data']['manifest'],'manifest_sha256':p['data']['manifest_sha256'],'index':str(Path(p['data']['root'])/'index.csv'),'index_sha256':p['data']['index_sha256'],'counts':counts,'prepared_root':p['data']['root']},
 'g_fill_stats':{'path':p['g']['fill_stats'],'sha256':p['g']['fill_stats_sha256']},
 'runtime_configs':runtime_configs,'training_seeds':p['training_seeds'],
 'allowed_group_seed_pairs':[[g,seed] for seed in p['training_seeds'] for g in groups]+[['B_mul',20261113]],
 'training_delivery':{'path':str(W),'sha256':sha(W),'runtime_path':str(P),'runtime_sha256':sha(P),'confirmation_path':str(ACK),'confirmation_sha256':sha(ACK)},
 'scenes':{'manifest':w['eval_manifest']['path'],'manifest_sha256':w['eval_manifest']['sha256'],'audit':str(scene_root/'independent_audit.json'),'audit_sha256':w['independent_audit_sha256'],'scene_names':['S0','S1','S2','S3']},
 'derived_scenes':w['derived_manifest'],'rules':w['rules'],
 'checkpoint_selection':'original clean validation eight-class macro_f1, maximum over 100 epochs, first exact tie; evaluate original best.pt only',
 'stage_mapping':{'training_checkpoint_stage':p['stage'],'scene_asset_stage':stage,'explanation':'Original training stage remains in checkpoint lineage; native evaluator uses the already frozen asset namespace without renaming any asset.'},
 'completion_rule':'Partial matrix may be reported as per-seed validation results only. No three-seed gate or complete P2 success until all required cells exist.'}
contract=T/'P2_eval_contract_FROZEN_20261118_v2.json';save(contract,c)
sys.path.insert(0,str(CODE))
from contracts_v2 import read_contract,validate_provenance
loaded,ch,rows=read_contract(contract)
ready=[];pending=[]
for root in sorted(R.glob('results/P2*atomic10*')):
 if not root.is_dir():continue
 for run in sorted(root.iterdir()):
  if not run.is_dir():continue
  hist_path=run/'history.json'
  if not hist_path.exists():continue
  hist=json.loads(hist_path.read_text());last=run/'last.pt';best=run/'best.pt'
  if len(hist)!=100 or [x['epoch'] for x in hist]!=list(range(1,101)):
   pending.append({'run':str(run),'last_logged_epoch':hist[-1]['epoch'] if hist else 0});continue
  s=torch.load(best,map_location='cpu',weights_only=True);l=torch.load(last,map_location='cpu',weights_only=True)
  assert l['epoch']==100
  key=validate_provenance(s,loaded,ch);assert key==validate_provenance(l,loaded,ch)
  scores=[x['score'] for x in hist];best_epoch=max(range(100),key=lambda k:scores[k])+1
  assert s['epoch']==best_epoch and s['best_score']==scores[best_epoch-1],(run,s['epoch'],best_epoch)
  snap=T/'checkpoint_snapshots'/(key[0]+'_seed'+str(key[1]));snap.mkdir(parents=True)
  before=sha(best);shutil.copy2(best,snap/'best.pt');assert before==sha(best)==sha(snap/'best.pt')
  shutil.copy2(hist_path,snap/'history.json');shutil.copy2(run/'run.json',snap/'run.json')
  ready.append({'group':key[0],'seed':key[1],'source':str(best),'snapshot':str(snap/'best.pt'),'sha256':before,'best_epoch':s['epoch'],'completed_epochs':100,'history_sha256':sha(snap/'history.json'),'runtime_protocol_sha256':s['provenance']['runtime_protocol_sha256']})
assert ready,'No completed checkpoints'
saved=torch.load(ready[0]['snapshot'],map_location='cpu',weights_only=True)
tests=[]
for label,field,value in [('wrong_protocol','protocol_sha256','0'*64),('wrong_data','train_manifest_sha256','0'*64),('wrong_scene','expected_eval_manifest_sha256','0'*64),('wrong_scope','scope','old_pilot'),('wrong_runtime','runtime_protocol_sha256','0'*64),('wrong_seed','train_seed',20261112),('bool_seed','train_seed',True),('wrong_batch','batch',8),('wrong_variant','training_variant','multiplicative'),('wrong_model_source','model_source_sha256','0'*64)]:
 bad=copy.deepcopy(saved);bad['provenance'][field]=value
 try:validate_provenance(bad,loaded,ch)
 except (ValueError,OSError):tests.append({'case':label,'rejected':True})
 else:raise AssertionError('Bad checkpoint accepted '+label)
bad=copy.deepcopy(saved);bad['provenance'].update(group='B_mul',native_group='B_mul',training_variant='multiplicative',train_seed=20261114);bad.update(group='B_mul',seed=20261114)
try:validate_provenance(bad,loaded,ch)
except ValueError:tests.append({'case':'B_mul_forbidden_extra_seed','rejected':True})
else:raise AssertionError('Extra B_mul seed accepted')
save(T/'native_contract_acceptance.json',{'status':'PASS','contract':str(contract),'contract_sha256':ch,'completed_checkpoints_verified':len(ready),'negative_provenance_checks':tests,'metric_engine_sha256_unchanged':sha(CODE/'metrics_v2.py')==w['evaluator_sources']['metrics_v2.py'],'scene_engine_sha256_unchanged':sha(CODE/'scenes_v2.py')==w['evaluator_sources']['scenes_v2.py'],'official_test_accessed':False})
save(T/'evaluation_plan.json',{'status':'READY','contract':str(contract),'contract_sha256':ch,'ready':ready,'pending_at_snapshot':pending,'required_matrix':c['allowed_group_seed_pairs'],'runtime':{'device':'cuda','threads':1,'inference_batch':1},'test_accessed':False})
print(json.dumps({'contract':str(contract),'contract_sha256':ch,'ready':[{'group':x['group'],'seed':x['seed'],'best_epoch':x['best_epoch']} for x in ready],'pending':pending,'negative_checks':len(tests),'stage':stage},ensure_ascii=False))
