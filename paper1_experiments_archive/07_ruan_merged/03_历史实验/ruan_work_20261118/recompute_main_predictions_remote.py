"""Separate post-evaluation calculation from persisted predictions and GT."""
from pathlib import Path
import sys,json,csv,hashlib,time
import numpy as np
T=Path('/root/autodl-tmp/paper1_forty_unet/contracts/P2_formal_eval_20261118_v2')
R=Path('/root/autodl-tmp/paper1_forty_unet/results/P2_formal_validation_20261118_v1/main_four_scenes')
sys.path.insert(0,str(T/'code'))
from scenes_v2 import load_masks

def csv_rows(path):
 with open(path,encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))

def expand_box(mask,radius):
 padded=np.pad(mask.astype(np.int64),radius)
 integral=np.pad(padded,((1,0),(1,0))).cumsum(0).cumsum(1)
 size=radius*2+1
 return (integral[size:,size:]-integral[:-size,size:]-integral[size:,:-size]+integral[:-size,:-size])>0

def make_boundary(y):
 edge=np.zeros(y.shape,bool)
 horizontal=(y[:,1:]!=y[:,:-1])&(y[:,1:]>0)&(y[:,:-1]>0)
 vertical=(y[1:]!=y[:-1])&(y[1:]>0)&(y[:-1]>0)
 edge[:,1:]|=horizontal;edge[:,:-1]|=horizontal;edge[1:]|=vertical;edge[:-1]|=vertical
 return expand_box(edge,2)&~expand_box(y==0,2)&(y>0)

def main():
 start=time.perf_counter();c=json.loads((T/'P2_eval_contract_FROZEN_20261118_v2.json').read_text())
 rows=csv_rows(c['data']['manifest']);val=[r for r in rows if r['split']=='validation']
 labels={};boundary={}
 for r in val:
  sid=int(r['sample_id']);p=Path(c['data']['prepared_root'])/'validation'/(str(sid)+'.npz')
  with np.load(p,allow_pickle=False) as z:labels[sid]=z['labels'].copy()
  boundary[sid]=make_boundary(labels[sid])
 masks={}
 for row in csv_rows(c['scenes']['manifest']):
  binary,_=load_masks(row,c['scenes']['manifest']);masks[int(row['sample_id']),row['scene']]=binary.any(0)
 checked=0;details=[]
 for run in sorted(R.glob('*_seed*')):
  totals={s:{r:np.zeros((9,9),np.int64) for r in ['whole','boundary','cloud','noncloud']} for s in ['S0','S1','S2','S3']}
  pm=csv_rows(run/'prediction_manifest.csv');assert len(pm)==2000
  for row in pm:
   sid=int(row['sample_id']);scene=row['scene'];p=run/row['prediction']
   assert hashlib.sha256(p.read_bytes()).hexdigest()==row['sha256']
   with np.load(p,allow_pickle=False) as z:
    pred=z['pred_raw'];assert pred.shape==(128,128) and pred.dtype==np.uint8 and pred.min()>=1 and pred.max()<=8
    assert int(z['sample_id'])==sid and str(z['scene'])==scene
   gt=labels[sid];valid=gt>0;cloud=masks[sid,scene]
   for region,selected in [('whole',valid),('boundary',valid&boundary[sid]),('cloud',valid&cloud),('noncloud',valid&~cloud)]:
    # Separate accumulation algorithm: indexed addition rather than evaluator bincount.
    np.add.at(totals[scene][region],(gt[selected],pred[selected]),1)
   checked+=1
  stored=json.loads((run/'confusion_matrices.json').read_text())
  score=json.loads((run/'metrics.json').read_text())
  for scene in totals:
   for region,mat in totals[scene].items():
    assert np.array_equal(mat,np.array(stored[scene][region])),(run.name,scene,region)
    support=mat[1:].sum(1);predicted=mat[:,1:].sum(0);tp=np.diag(mat)[1:]
    forest=None if np.any(support[:3]==0) else float(np.mean([2*float(tp[j])/(int(support[j])+int(predicted[j])) for j in range(3)]))
    observed=score['scenes'][scene][region]['forest_macro_f1'];assert observed==forest,(run.name,scene,region,observed,forest)
    details.append({'run':run.name,'scene':scene,'region':region,'confusion_exact':True,'forest_f1_exact':True})
 result={'status':'PASS','scope':'Ruan-side separate prediction-to-confusion recomputation, not an external human signoff','predictions_read_and_hashed':checked,'matrices_recomputed':len(details),'boundary_implementation':'integral-image square expansion, radius 2','accumulation':'numpy indexed addition; no metrics_v2 import','details':details,'official_test_accessed':False,'seconds':time.perf_counter()-start}
 p=T/'prediction_to_confusion_recheck.json';p.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8');print(json.dumps({k:v for k,v in result.items() if k!='details'}))

if __name__=='__main__':main()
