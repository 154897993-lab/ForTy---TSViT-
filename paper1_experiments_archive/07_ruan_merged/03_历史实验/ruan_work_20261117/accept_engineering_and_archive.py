from pathlib import Path
import sys,json,tarfile,hashlib
P=Path(__file__).resolve().parent;sys.path.insert(0,str(P));from dispatch import REMOTE,py,download
VERIFY='''from pathlib import Path
import json,sys,hashlib,tarfile
import numpy as np
import torch
R=Path(REMOTE);T=R/'freeze_execution_20261117';S=R/'task04_paired'
sys.path.insert(0,str(T/'code'))
from common import sha,read_csv,save_json
from metrics_v2 import boundary_band
from scenes_v2 import load_masks
done=json.loads((T/'completion.json').read_text());checks=[]
for g in ['G','B_mul']:
 h=json.loads((T/'runs'/g/'history.json').read_text())
 assert [r['epoch'] for r in h]==list(range(1,101))
 best=torch.load(T/'runs'/g/'best.pt',map_location='cpu',weights_only=True)
 last=torch.load(T/'runs'/g/'last.pt',map_location='cpu',weights_only=True)
 assert last['epoch']==100 and best['epoch']==max(h,key=lambda r:r['score'])['epoch']
 assert best['provenance']['runtime_protocol_sha256']==sha(T/'configs'/(g+'.json'))
 row=next(r for r in done['training'] if r['group']==g)
 assert sha(T/'runs'/g/'best.pt')==row['best_sha256'] and sha(T/'runs'/g/'last.pt')==row['last_sha256']
 checks.append({'group':g,'epochs':100,'best_epoch':best['epoch'],'best_SHA256':row['best_sha256'],'last_SHA256':row['last_sha256'],'runtime_config_sha256':sha(T/'configs'/(g+'.json'))})
rows=read_csv(S/'candidate500_scenes/eval_manifest.csv');by={(int(r['sample_id']),r['scene']):r for r in rows}
data=Path('/root/autodl-tmp/paper1_forty_unet/data/forty_train500_val500_v1_0_20261115/prepared/validation')
labels={}
for sid in {int(r['sample_id']) for r in rows}:
 with np.load(data/(str(sid)+'.npz'),allow_pickle=False) as z:labels[sid]=z['labels'].copy()
clouds={k:load_masks(r,S/'candidate500_scenes/eval_manifest.csv')[0].any(0) for k,r in by.items()}
for check in checks:
 out=T/'four_scene_evaluation'/(check['group']+'_seed20261113');expected=json.loads((out/'confusion_matrices.json').read_text())
 cm={s:{k:np.zeros((9,9),np.int64) for k in ['whole','boundary','cloud','noncloud']} for s in ['S0','S1','S2','S3']}
 preds=read_csv(out/'prediction_manifest.csv');assert len(preds)==2000
 seen=set()
 for r in preds:
  sid=int(r['sample_id']);scene=r['scene'];assert (sid,scene) not in seen;seen.add((sid,scene))
  f=out/r['prediction'];assert sha(f)==r['sha256']
  with np.load(f,allow_pickle=False) as z:
   pred=z['pred_raw'];assert str(z['mask_file_sha256'])==by[(sid,scene)]['mask_file_sha256']
  y=labels[sid];valid=y!=0;c=clouds[(sid,scene)]
  for k,m in {'whole':valid,'boundary':boundary_band(y),'cloud':valid&c,'noncloud':valid&~c}.items():cm[scene][k]+=np.bincount(9*y[m].astype(np.int64)+pred[m],minlength=81).reshape(9,9)
 for s in cm:
  for k in cm[s]:assert np.array_equal(cm[s][k],np.asarray(expected[s][k]))
 check['predictions_independently_recounted']=2000;check['regional_confusion_matrices_exact']=16
result={'status':'ENGINEERING100_AND_4000_PREDICTIONS_INDEPENDENT_REVIEW_PASS','checks':checks,'formal_P2_frozen':False,'official_test_accessed':False,'scope':'real500+500 single seed engineering acceptance; not P2 results'}
save_json(T/'independent_acceptance.json',result)
save_json(T/'progress.json',{'stage':'complete_independent_engineering_acceptance','formal_P2_frozen':False})
a=R/'engineering100_delivery.tar'
with tarfile.open(a,'w') as tar:
 def keep(i):
  if i.name.endswith('/last.pt') or '__pycache__' in Path(i.name).parts:return None
  return i
 tar.add(T,arcname='engineering100',filter=keep)
print(json.dumps({'archive':str(a),'bytes':a.stat().st_size,'sha256':sha(a),'acceptance':result}))
'''
if __name__=='__main__':
 r=json.loads(py(VERIFY.replace('REMOTE',repr(REMOTE))))
 dest=Path(r'G:\第一篇论文\16_正式冻结执行_20261117');dest.mkdir(exist_ok=True)
 a=dest/'100轮工程验收完整交付.tar';download(r['archive'],a)
 assert hashlib.sha256(a.read_bytes()).hexdigest()==r['sha256']
 with tarfile.open(a) as t:t.extractall(dest,members=[m for m in t.getmembers() if 'predictions' not in Path(m.name).parts],filter='data')
 (dest/'工程验收回传回执.json').write_text(json.dumps(r,ensure_ascii=False,indent=2),encoding='utf-8')
 print(json.dumps({'local':str(dest),'status':r['acceptance']['status']},ensure_ascii=False))
