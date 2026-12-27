from pathlib import Path
import json,sys
import numpy as np
ROOT=Path('/root/autodl-tmp/paper1_forty_unet/ruan_delivery_20261117');TASK=ROOT/'task04_paired'
sys.path.insert(0,str(TASK/'code'))
from common import sha,read_csv,save_json
from scenes_v2 import load_masks,apply_scene
from metrics_v2 import boundary_band
DATA=Path('/root/autodl-tmp/paper1_forty_unet/data/forty_train500_val500_v1_0_20261115/prepared/validation')
rows=read_csv(TASK/'candidate500_scenes/eval_manifest.csv');by={(int(r['sample_id']),r['scene']):r for r in rows}
labels={};originals={};assets={}
for sid in sorted({int(r['sample_id']) for r in rows}):
 with np.load(DATA/(str(sid)+'.npz'),allow_pickle=False) as z:labels[sid]=z['labels'].copy()
for key,r in by.items():assets[key]=load_masks(r,TASK/'candidate500_scenes/eval_manifest.csv')
checks=[];unchanged=0
for group in ['G','B_mul']:
 out=TASK/'four_scene_interface'/(group+'_seed20261113')
 expected=json.loads((out/'confusion_matrices.json').read_text());cm={s:{k:np.zeros((9,9),np.int64) for k in ['whole','boundary','cloud','noncloud']} for s in ['S0','S1','S2','S3']}
 n=0
 for r in read_csv(out/'prediction_manifest.csv'):
  f=out/r['prediction']
  if sha(f)!=r['sha256']:raise ValueError('Prediction hash differs')
  sid=int(r['sample_id']);scene=r['scene']
  with np.load(f,allow_pickle=False) as z:
   pred=z['pred_raw'].copy()
   if str(z['mask_file_sha256'])!=by[(sid,scene)]['mask_file_sha256']:raise ValueError('Prediction used wrong scene mask')
  y=labels[sid];cloud=assets[(sid,scene)][0].any(0);valid=y!=0
  regions={'whole':valid,'boundary':boundary_band(y),'cloud':valid&cloud,'noncloud':valid&~cloud}
  for k,m in regions.items():cm[scene][k]+=np.bincount(9*y[m].astype(np.int64)+pred[m],minlength=81).reshape(9,9)
  if scene=='S0':
   old=ROOT/'task03_real_interface/fixed_evaluation_clean'/(group+'_seed20261113')/'predictions'/f'{sid}_S0.npz'
   with np.load(old,allow_pickle=False) as z:
    if not np.array_equal(pred,z['pred_raw']):raise ValueError('S0 changed between evaluation versions')
   unchanged+=1
  n+=1
 for s in cm:
  for k in cm[s]:
   if not np.array_equal(cm[s][k],np.asarray(expected[s][k])):raise ValueError('Regional CM differs '+s+'/'+k)
  if not np.array_equal(cm[s]['whole'],cm[s]['cloud']+cm[s]['noncloud']):raise ValueError('Region partition failed')
 checks.append({'group':group,'predictions_hashed_and_recounted':n,'all_16_regional_CMs_exact':True})
physical=[]
for sid in sorted(labels)[:8]:
 with np.load(DATA/(str(sid)+'.npz'),allow_pickle=False) as z:x=z['s2']
 ra,rb=by[(sid,'S2')],by[(sid,'S3')];ma,sa=assets[(sid,'S2')];mb,sb=assets[(sid,'S3')]
 a=apply_scene(x,ra,sa);b=apply_scene(x,rb,sb);seasons=[int(q) for q in ra['seasons'].split(';')]
 if not np.array_equal(a[seasons[0]],b[seasons[0]]):raise ValueError('First shared season changed')
 differences=(a!=b).any(-1)
 if np.any(differences&~(ma|mb)):raise ValueError('S2/S3 differ outside cloud supports; haze/parameters changed')
 for q in range(4):
  if q not in seasons and (not np.array_equal(a[q],x[q]) or not np.array_equal(b[q],x[q])):raise ValueError('Undeclared season changed')
 physical.append({'sample_id':sid,'same_first_season_and_shared_haze_verified':True,'only_cloud_spatial_support_can_differ':True})
result={'status':'PASS','prediction_checks':checks,'unchanged_S0_predictions_across_eval_versions':unchanged,
        'physical_pair_checks':physical,'official_test_accessed':False,'not_scientific_result':True}
save_json(TASK/'independent_prediction_verification.json',result);print(json.dumps(result))
