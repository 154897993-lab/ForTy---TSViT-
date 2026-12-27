from pathlib import Path
import json,csv,hashlib,sys,math,collections,gc,datetime,subprocess
import torch
torch.set_num_threads(1)
r=Path('/root/autodl-tmp/paper1_forty_unet');src=r/'ruan_delivery_20261117/training_494ebd3';er=r/'contracts/P2_formal_eval_20261118_v2'
sys.path.insert(0,str(er/'code'))
from contracts_v2 import read_contract,validate_provenance
c,ch,_=read_contract(er/'P2_eval_contract_FROZEN_20261118_v2.json')
sys.path.insert(0,str(src))
from model import build
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
read=lambda p:json.loads(Path(p).read_text())
errors=[]
def ck(ok,msg):
 if not ok:errors.append(msg)
hps=[r/'results/P2_core_merged_handoff_atomic10_20261118.json',r/'results/P2_mul_atomic10_20261118_v1/handoff_checkpoints.json']
report={'checked_at':datetime.datetime.now().astimezone().isoformat(),'host':subprocess.check_output(['hostname'],text=True).strip(),'contract_sha256':ch,'handoffs':[],'runs':[],'audit_pairing':[],'scope':'Read-only technical acceptance; no inference, retraining or test access'}
items=[]
for hp in hps:
 h=read(hp);report['handoffs'].append({'path':str(hp),'sha256':sha(hp),'count':len(h['checkpoints'])})
 for s in h.get('sources',[]):ck(sha(s['manifest'])==s['sha256'],'source handoff '+s['manifest'])
 for x in h['checkpoints']:
  x=dict(x);p=Path(x['path']);x['_best']=p if p.is_absolute() else Path(h['root'])/p;items.append(x)
expected={(g,s) for s in [20261113,20261114,20261115] for g in ['A','D','B_ind','B_ind_D','B_ovl','B_ovl_D','G']}|{('B_mul',20261113)}
keys=[(x.get('delivery_group',x['group']),x['seed']) for x in items]
ck(len(keys)==22 and len(set(keys))==22 and set(keys)==expected,'matrix identity')
trainrows=list(csv.DictReader(Path(c['data']['manifest']).open(encoding='utf-8-sig')));ids={int(x['sample_id']) for x in trainrows if x['split']=='train'}
trunks=collections.defaultdict(set);auditdigests={}
for item in items:
 start_errors=len(errors);bp=item['_best'];run=bp.parent;hist=read(run/'history.json');meta=read(run/'run.json');g=item.get('delivery_group',item['group']);seed=item['seed'];label=f'{g}/{seed}';native=meta['group']
 for n in ['protocol.json','run.json','history.json','cloud_audit.jsonl','best.pt','last.pt']:ck((run/n).is_file(),label+' missing '+n)
 ck(sha(bp)==item['sha256'],label+' best handoff hash');ck([x['epoch'] for x in hist]==list(range(1,101)),label+' history epochs')
 ck(meta['sample_counts']=={'train':3000,'validation':500},label+' counts')
 cfg=read(run/'protocol.json');rawcfg=read(c['training_delivery']['runtime_path']);ck({k:v for k,v in cfg.items() if k!='_directory'}==rawcfg,label+' runtime snapshot')
 running=-math.inf
 for row in hist:
  ep=row['epoch'];sc=row['validation_clean']['whole']['macro_f1'];ck(math.isfinite(row['loss']) and math.isfinite(sc),label+' finite')
  ck(row['selected_metric']=='macro_f1' and row['score']==sc,label+' selection metric');ck(row['updates']+row['skipped_all_ignore_batches']==94,label+' batches '+str(ep));running=max(running,sc);ck(row['best_score']==running,label+' running best')
  for region,cmkey in [('whole','confusion'),('boundary','boundary_confusion')]:
   cm=row['validation_clean'][cmkey];supports=[sum(cm[i]) for i in range(1,9)];prs=[sum(cm[i][j] for i in range(1,9)) for j in range(1,9)];f=[2*cm[i+1][i+1]/(supports[i]+prs[i]) for i in range(8) if supports[i]>0]
   ck(abs(sum(f)/len(f)-row['validation_clean'][region]['macro_f1'])<1e-12,label+' validation metric '+str(ep))
 bestep=max(range(len(hist)),key=lambda i:hist[i]['score'])+1
 net=build(native,16)
 for filename in ['best.pt','last.pt']:
  v=torch.load(run/filename,map_location='cpu',weights_only=True);identity=validate_provenance(v,c,ch);ck(identity==(g,seed),label+' checkpoint identity')
  net.load_state_dict(v['state_dict'],strict=True)
  ck(all(not t.is_floating_point() or bool(torch.isfinite(t).all()) for t in v['state_dict'].values()),label+' finite weights '+filename)
  ep=bestep if filename=='best.pt' else 100;ck(v['epoch']==ep,label+' epoch '+filename);ck(v['history']==hist[:ep],label+' checkpoint history '+filename);ck(v['best_score']==hist[ep-1]['best_score'],label+' checkpoint score')
  ck(v['provenance']==meta['provenance'],label+' run provenance')
  opt=v['optimizer'];ck(bool(opt['state']),label+' optimizer missing')
  ck(all(int(s['step'])==sum(x['updates'] for x in hist[:ep]) for s in opt['state'].values()),label+' optimizer steps')
  ck(all(bool(torch.isfinite(s[k]).all()) for s in opt['state'].values() for k in ['exp_avg','exp_avg_sq']),label+' optimizer finite')
  del v
 trunks[seed].add(meta['provenance']['initial_trunk_sha256'])
 linecount=0;epoch_batches=collections.Counter();seen=collections.defaultdict(set);orderhash=hashlib.sha256();geomhash=hashlib.sha256();auditsha=hashlib.sha256();applied=total=0
 with (run/'cloud_audit.jsonl').open('rb') as f:
  for line in f:
   auditsha.update(line);a=json.loads(line);linecount+=1;ck(a['scope']=='training',label+' audit scope')
   if g in ['A','D']:
    ck(a['kind']=='clean' and a['variant']=='none',label+' clean audit');continue
   ep=a['epoch'];epoch_batches[ep]+=1;ck(a['seed']==seed and 1<=ep<=100,label+' audit seed/epoch')
   ap=a['applied'];applied+=sum(ap);total+=len(ap)
   if g=='G':
    ck(a['kind']=='erase' and a['fill_stats_sha256']==c['g_fill_stats']['sha256'],label+' G audit')
   else:
    ck(a['variant']==('multiplicative' if g=='B_mul' else 'additive'),label+' variant');batchids=a['ids'];ck(not seen[ep].intersection(batchids),label+' duplicate audit IDs');seen[ep].update(batchids)
    orderhash.update(json.dumps([ep,batchids],separators=(',',':')).encode());geomhash.update(json.dumps({k:a[k] for k in ['epoch','ids','applied','seasons_per_sample','coverage_per_sample_season','mask_iou_per_sample']},sort_keys=True,separators=(',',':')).encode())
    if g in ['B_ovl','B_ovl_D']:ck(all(z is None or z>=.6-1e-7 for z in a['mask_iou_per_sample']),label+' overlap IoU')
   ck(all((2<=len(ss)<=4) if ap[j] else len(ss)==0 for j,ss in enumerate(a['seasons_per_sample'])),label+' seasons')
 ck(linecount==9400,label+' audit batch count')
 if g not in ['A','D']:
  ck(epoch_batches==collections.Counter({e:94 for e in range(1,101)}),label+' audit epochs');ck(total==300000,label+' audit sample count')
  if g!='G':ck(all(seen[e]==ids for e in range(1,101)),label+' audit ID completeness')
 auditdigests[(g,seed)]={'audit_sha256':auditsha.hexdigest(),'order_sha256':orderhash.hexdigest(),'geometry_sha256':geomhash.hexdigest()}
 report['runs'].append({'group':g,'native_group':native,'seed':seed,'path':str(run),'epochs':len(hist),'best_epoch':bestep,'best_clean_macro_f1':hist[bestep-1]['score'],'last_clean_macro_f1':hist[-1]['score'],'best_clean_forest_f1':hist[bestep-1]['validation_clean']['whole']['forest_macro_f1'],'best_sha256':sha(bp),'last_sha256':sha(run/'last.pt'),'history_sha256':sha(run/'history.json'),'audit_lines':linecount,'applied_fraction':applied/total if total else None,'audit':auditdigests[(g,seed)],'recovery_backups':[p.name for p in run.glob('*.attempts-*')],'errors':errors[start_errors:]})
 del net;gc.collect()
for seed in [20261113,20261114,20261115]:
 ck(len(trunks[seed])==1,'paired initialization '+str(seed))
 for lhs,rhs in [('B_ind','B_ind_D'),('B_ovl','B_ovl_D')]+([('B_ind','B_mul')] if seed==20261113 else []):
  a,b=auditdigests[lhs,seed],auditdigests[rhs,seed];sameorder=a['order_sha256']==b['order_sha256'];samegeom=a['geometry_sha256']==b['geometry_sha256'];ck(sameorder and samegeom,'paired augmentation '+str((lhs,rhs,seed)));report['audit_pairing'].append({'seed':seed,'lhs':lhs,'rhs':rhs,'same_order':sameorder,'same_geometry':samegeom,'same_full_audit':a['audit_sha256']==b['audit_sha256']})
report['initialization_pairing']={str(s):list(v) for s,v in trunks.items()}
report['evaluations']={}
for name in ['evaluation_job_status.json','derived_job_status.json']:
 v=read(er/name);report['evaluations'][name]={'status':v['status'],'covered_pairs':[(x['group'],x['seed']) for x in v.get('result',{}).get('runs',[])]}
report['errors']=errors;report['technical_status']='PASS' if not errors else 'FAIL';report['official_test_accessed']=False
print(json.dumps(report,ensure_ascii=False,indent=2))

