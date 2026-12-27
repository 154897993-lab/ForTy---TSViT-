"""Supplement the frozen 17 P2 items; preserve existing 5 results."""
from pathlib import Path
import json,sys,os,time,traceback,hashlib,gc
import numpy as np
import torch
R=Path('/root/autodl-tmp/paper1_forty_unet')
OLD=R/'contracts/P2_formal_eval_20261118_v2'
TASK=R/'ruan_delivery_20261117/s3_supplement17_20261118_v1'
sys.path.insert(0,str(OLD/'code'))
from common import sha,read_csv,write_csv,save_json,checked_file
from contracts_v2 import read_contract,load_prepared,reject_duplicate_keys
from evaluate_v2 import configure_runtime,load_model
from scenes_v2 import load_scene_rows,load_masks,apply_scene
from metrics_v2 import REGIONS,NAMES,region_masks,confusion,score_regions,summarize

def main():
 start=time.perf_counter();os.nice(10);configure_runtime('cuda',1)
 plan=json.loads((TASK/'batch_plan.json').read_text());profile=json.loads((TASK/'execution_profile.json').read_text())
 assert sha(Path(__file__))==profile['driver_sha256']
 assert sha(plan['main_contract'])==profile['main_contract_sha256'] and sha(plan['derived_contract'])==profile['derived_contract_sha256']
 assert json.loads((TASK/'preflight.json').read_text())['status']=='PASS'
 c,ch,manifest=read_contract(plan['main_contract']);dc,dh,_=read_contract(plan['derived_contract'])
 root=Path(plan['new_results_root']);assert not root.exists(),'No overwrite or duplicate run';root.mkdir(parents=True)
 def status(**kw):save_json(TASK/'progress.json',{'status':'RUNNING','seconds':time.perf_counter()-start,**kw})
 status(phase='loading_exact_frozen_inputs')
 vals=[r for r in manifest if r['split']=='validation'];ids={int(r['sample_id']) for r in vals};assert len(ids)==500
 index={(int(r['sample_id']),r['split']):r for r in read_csv(c['data']['index'])}
 samples={int(r['sample_id']):load_prepared(r,c['data']['prepared_root'],index) for r in vals}
 mainrows=load_scene_rows(c['scenes']['manifest'],ids,c['stage'])
 models={};saves={};items={}
 for item in plan['ready']:
  checked_file(item['snapshot'],item['sha256']);net,saved,key=load_model(item['snapshot'],c,ch,'cuda')
  models[key]=net;saves[key]=saved;items[key]=item
 assert len(models)==17;reject_duplicate_keys(list(models))
 # Confirm computational reordering against persisted old predictions on 32 examples.
 olda=next(x for x in plan['preserved_existing'] if x['group']=='A')
 anet,_,_=load_model(olda['snapshot'],c,ch,'cuda');oldpred=Path(plan['old_results_root'])/'main_four_scenes'/('A_seed'+str(olda['seed']))/'predictions'
 chosen=set(sorted(ids)[:8]);golden=0
 with torch.inference_mode():
  for row in mainrows:
   sid=int(row['sample_id'])
   if sid not in chosen:continue
   binary,soft=load_masks(row,c['scenes']['manifest']);x,y,_=samples[sid];affected=apply_scene(x,row,soft)
   tensor=torch.from_numpy(np.ascontiguousarray(affected.transpose(0,3,1,2).reshape(1,40,128,128))).to('cuda')
   pred=(anet(tensor).argmax(1)[0].cpu().numpy()+1).astype(np.uint8)
   with np.load(oldpred/(str(sid)+'_'+row['scene']+'.npz'),allow_pickle=False) as z:assert np.array_equal(pred,z['pred_raw'])
   masks=region_masks(y,binary);reference=score_regions(pred,y,binary)
   for region in REGIONS:assert np.array_equal(confusion(pred,y,masks[region]),reference[region])
   golden+=1
 assert golden==32;del anet;torch.cuda.empty_cache()
 save_json(TASK/'golden_equivalence.json',{'status':'PASS','examples':golden,'predictions_bitwise_equal_to_34':True,'region_confusions_exact':True,'metrics_source_unchanged':True,'official_test_accessed':False})
 phases=[]
 for phase,rows,contract_sha,scene_manifest in [('main_four_scenes',mainrows,ch,c['scenes']['manifest']),('derived_scenes',read_csv(checked_file(dc['derived_scenes']['path'],dc['derived_scenes']['sha256'])),dh,dc['derived_scenes']['path'])]:
  phase_start=time.perf_counter();setting_names=sorted({r.get('setting','main') for r in rows});rowkeys=[(r.get('setting','main'),int(r['sample_id']),r['scene']) for r in rows]
  if phase=='derived_scenes':
   assert len(rows)==7000 and len(set(rowkeys))==7000 and len(setting_names)==7
   assert set(rowkeys)=={(setting,sid,scene) for setting in setting_names for sid in ids for scene in ('S2','S3')}
   assert all(r['stage']==c['stage'] and r['split']=='validation' and r['variant']=='additive' for r in rows)
  else:assert len(rows)==2000 and setting_names==['main']
  status(phase=phase,step='verify_all_mask_arrays',scene_rows_total=len(rows),scene_rows_done=0,prediction_rows_done=0)
  assets={key:load_masks(row,scene_manifest) for key,row in zip(rowkeys,rows)}
  out=root/phase;out.mkdir()
  scene_names=['S0','S1','S2','S3'] if phase=='main_four_scenes' else ['S2','S3']
  totals={key:{setting:{scene:{region:np.zeros((9,9),np.int64) for region in REGIONS} for scene in scene_names} for setting in setting_names} for key in models}
  preds={key:[] for key in models};cache={};actual_inferences=0;degradations=0
  with torch.inference_mode():
   for n,(rowkey,row) in enumerate(zip(rowkeys,rows),1):
    setting,sid,scene=rowkey;binary,soft=assets[rowkey];x,y,_=samples[sid]
    signature=(sid,row['soft_sha256'],row['seasons'],row['coverage_target'],row['level'],row['cloud_strength'],row['haze_strength'],row['seed'])
    duplicate=signature in cache
    if not duplicate:
     affected=apply_scene(x,row,soft);degradations+=1
     tensor=torch.from_numpy(np.ascontiguousarray(affected.transpose(0,3,1,2).reshape(1,40,128,128))).to('cuda');cache[signature]={}
    masks=region_masks(y,binary)
    for key,net in models.items():
     group,seed=key
     if duplicate:pred=cache[signature][key]
     else:
      logits=net(tensor);assert tuple(logits.shape)==(1,8,128,128) and bool(torch.isfinite(logits).all())
      pred=(logits.argmax(1)[0].cpu().numpy()+1).astype(np.uint8);cache[signature][key]=pred;actual_inferences+=1
     cms={region:confusion(pred,y,masks[region]) for region in REGIONS}
     assert np.array_equal(cms['whole'],cms['cloud']+cms['noncloud'])
     for region in REGIONS:totals[key][setting][scene][region]+=cms[region]
     run=out/(group+'_seed'+str(seed));path=run/'predictions'/setting/(str(sid)+'_'+scene+'.npz');path.parent.mkdir(parents=True,exist_ok=True)
     np.savez_compressed(path,pred_raw=pred,sample_id=np.int64(sid),scene=scene,setting=setting,group=group,train_seed=np.int64(seed),mask_file_sha256=row['mask_file_sha256'],pair_id=row['pair_id'])
     preds[key].append({'setting':setting,'sample_id':sid,'scene':scene,'prediction':path.relative_to(run).as_posix(),'sha256':sha(path)})
    if n%100==0:status(phase=phase,scene_rows_done=n,scene_rows_total=len(rows),prediction_rows_done=n*17,actual_inferences=actual_inferences,degradations=degradations,completed_phases=phases)
  runs=[]
  for key,item in items.items():
   group,seed=key;checked_file(item['snapshot'],item['sha256']);run=out/(group+'_seed'+str(seed));metrics=[];classes=[];cm={};metrics_json={}
   for setting in setting_names:
    cm[setting]={};metrics_json[setting]={}
    for scene in scene_names:
     cm[setting][scene]={};metrics_json[setting][scene]={}
     for region in REGIONS:
      mat=totals[key][setting][scene][region];v=summarize(mat);cm[setting][scene][region]=mat.tolist();metrics_json[setting][scene][region]=v
      metrics.append({'group':group,'native_group':saves[key]['provenance']['native_group'],'training_variant':saves[key]['provenance']['training_variant'],'train_seed':seed,'setting':setting,'scene':scene,'region':region,'n_samples':500,**{k:v[k] for k in ['forest_macro_f1','planted_f1','macro_f1','miou','valid_classes','valid_pixels','na_reason']}})
      for j,name in enumerate(NAMES):classes.append({'group':group,'train_seed':seed,'setting':setting,'scene':scene,'region':region,'class_id':j+1,'class_name':name,'f1':v['f1'][j],'iou':v['iou'][j],'support':v['support'][j]})
   write_csv(run/'scene_metrics.csv',metrics);write_csv(run/'per_class.csv',classes);write_csv(run/'prediction_manifest.csv',preds[key])
   save_json(run/'confusion_matrices.json',cm['main'] if phase=='main_four_scenes' else cm)
   save_json(run/'metrics.json',{'group':group,'seed':seed,'units':'ratio_0_1','scenes':metrics_json['main']} if phase=='main_four_scenes' else {'group':group,'seed':seed,'settings':metrics_json})
   save_json(run/'provenance.json',{'group':group,'seed':seed,'checkpoint':item['snapshot'],'checkpoint_sha256':item['sha256'],'checkpoint_epoch':item['best_epoch'],'training_provenance':saves[key]['provenance'],'contract_sha256':contract_sha,'original_formal_contract':plan['main_contract'] if phase=='main_four_scenes' else plan['derived_contract'],'execution_profile_sha256':sha(TASK/'execution_profile.json'),'driver_sha256':sha(Path(__file__)),'scene_manifest_sha256':sha(scene_manifest),'stage':c['stage'],'evaluator_version':c['version'],'inference_batch':1,'torch':str(torch.__version__),'device':'cuda','official_test_accessed':False,'predictions':len(preds[key])})
   runs.append({'group':group,'seed':seed,'directory':str(run),'checkpoint_sha256':item['sha256'],'predictions':len(preds[key])})
  result={'status':'PASS','phase':phase,'runs':runs,'contract_sha256':contract_sha,'scene_rows':len(rows),'actual_inferences':actual_inferences,'degradations':degradations,'seconds':time.perf_counter()-phase_start,'official_test_accessed':False}
  save_json(out/'completion.json',result);phases.append({'phase':phase,'models':17,'predictions':len(rows)*17});del assets,cache,totals,preds;gc.collect()
 result={'status':'COMPLETED','model_seed_runs':17,'preserved_prior_runs':5,'predictions':153000,'phases':phases,'seconds':time.perf_counter()-start,'official_test_accessed':False}
 save_json(root/'completion.json',result);save_json(TASK/'progress.json',result);print(json.dumps(result),flush=True)

if __name__=='__main__':
 try:main()
 except BaseException:
  save_json(TASK/'progress.json',{'status':'FAILED','traceback':traceback.format_exc()});raise
