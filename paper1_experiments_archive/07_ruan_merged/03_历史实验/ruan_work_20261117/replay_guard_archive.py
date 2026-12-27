"""Portable separate implementation of archived PCG64 guard replay.
Run by a named non-generator reviewer for the leader's external-review gate.
"""
from pathlib import Path
import argparse,json,csv,hashlib
import numpy as np
NAMES=['natural','planted','tree_crops','other_vegetation','built','water','ice','bare']
def loadcsv(p):
 with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def score(v,grid):
 patch=(v>0).sum(axis=0);pixels=v.sum(axis=0);has=v[:,1]>0
 if has.any():
  frequency=np.bincount(grid[has]);used=frequency[frequency>0]
  return patch,pixels,len(used),float(used.max()/used.sum()),float(has.mean())
 return patch,pixels,0,None,0.0
def checks(observed,limits):
 support,pixels,ng,maxg,share=observed;out=[]
 for j,n in enumerate(NAMES):
  for kind,value,key in [('samples',int(support[j]),'samples_min'),('pixels',int(pixels[j]),'pixels_min')]:
   out.append(dict(criterion=n+'_'+key,observed=value,threshold=limits[key][n],passed=value>=limits[key][n]))
 for key,val,minimum in [('planted_grids_min',ng,True),('planted_max_grid_share',maxg,False),('planted_sample_share_max',share,False)]:
  out.append(dict(criterion=key,observed=val,threshold=limits[key],passed=val is not None and (val>=limits[key] if minimum else val<=limits[key])))
 return out
def run(inputs,out,reviewer):
 inputs=Path(inputs);out=Path(out);out.mkdir(exist_ok=False)
 original=loadcsv(inputs/'candidate_manifest_3500.csv')
 candidate=loadcsv(inputs/'atomic10_candidate_manifest_3500_FOR_REVIEW.csv')
 pilot=loadcsv(inputs/'pilot500_train500_validation_manifest.csv')
 report=dict(reviewer=reviewer,numpy_version=np.__version__,generator_code_imported=False,
  external_non_generator_identity_is_supplied_by_operator=True,official_test_accessed=False,P2_allowed=False,splits={})
 for split,size,expected_n in [('train',3000,160191),('validation',500,19661)]:
  archive=json.loads((inputs/(split+'_guard_archive.json')).read_text())
  table=inputs/('official_'+split+'_metadata.csv')
  assert hashlib.sha256(table.read_bytes()).hexdigest()==archive['official_pool_sha256']
  assert np.__version__==archive['rng']['numpy_version'],'Use archived NumPy version'
  rows=sorted(loadcsv(table),key=lambda r:int(r['sample_id']))
  assert len(rows)==expected_n and len({r['sample_id'] for r in rows})==expected_n and all(r['split']==split for r in rows)
  labels=np.asarray([[int(r['px_c'+str(i)]) for i in range(9)] for r in rows],dtype=np.int64)
  assert np.all(labels.sum(axis=1)==16384) and np.all(labels>=0)
  values=labels[:,1:];_,grids=np.unique([r['grid_id'] for r in rows],return_inverse=True)
  bitgen=np.random.PCG64();bitgen.state=archive['rng']['initial_state'];rng=np.random.Generator(bitgen)
  observations=[]
  for _ in range(2000):
   picked=rng.choice(expected_n,size,replace=False);observations.append(score(values[picked],grids[picked]))
  sample=np.asarray([r[0] for r in observations]);pixel=np.asarray([r[1] for r in observations])
  lows=np.quantile(sample,.025,axis=0,method='lower');lowp=np.quantile(pixel,.025,axis=0,method='lower')
  present=(values>0).any(axis=0).astype(int)
  rebuilt=dict(samples_min={n:max(int(present[j]),int(lows[j])) for j,n in enumerate(NAMES)},
   pixels_min={n:max(int(present[j]),int(lowp[j])) for j,n in enumerate(NAMES)},
   planted_grids_min=max(1,int(np.quantile([r[2] for r in observations],.025,method='lower'))),
   planted_max_grid_share=float(np.quantile([r[3] for r in observations if r[3] is not None],.975,method='higher')),
   planted_sample_share_max=max(1/size,float(np.quantile([r[4] for r in observations],.975,method='higher'))))
  exact=rebuilt==archive['numeric_guards'];rng_equal=bitgen.state==archive['rng']['final_state']
  assert exact and rng_equal,'Replay differs; stop, preserve state, do not change seeds'
  lookup={r['sample_id']:i for i,r in enumerate(rows)}
  result=dict(thresholds_exact=True,final_RNG_state_exact=True,values=rebuilt,candidate_checks={})
  for name,manifest in [('original',original),('atomic10_review',candidate)]:
   chosen=[r['sample_id'] for r in manifest if r['split']==split]
   assert len(chosen)==len(set(chosen))==size and set(chosen)<=set(lookup)
   idx=np.asarray([lookup[sid] for sid in chosen]);result['candidate_checks'][name]=checks(score(values[idx],grids[idx]),rebuilt)
  report['splits'][split]=result
  print(json.dumps(dict(split=split,thresholds_exact=exact,rng_exact=rng_equal)),flush=True)
 train={r['sample_id'] for r in candidate if r['split']=='train'};val={r['sample_id'] for r in candidate if r['split']=='validation'}
 assert not train&val and {r['sample_id'] for r in pilot} <= train|val
 assert [r for r in original if r['split']=='validation']==[r for r in candidate if r['split']=='validation']
 report['all_new_candidate_guards_pass']=all(c['passed'] for v in report['splits'].values() for c in v['candidate_checks']['atomic10_review'])
 report['status']='REPLAY_NUMERICALLY_PASS_REVIEWER_IDENTITY_AND_ACCEPTANCE_SEPARATE'
 (out/'replay_report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
 return report
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--inputs',required=True);p.add_argument('--out',required=True);p.add_argument('--reviewer',required=True)
 a=p.parse_args();r=run(a.inputs,a.out,a.reviewer);print(json.dumps(dict(all_guards_pass=r['all_new_candidate_guards_pass'],status=r['status'])))
