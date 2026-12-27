"""Fresh P2 validation assets plus independent reconstruction; never trains."""
from pathlib import Path
import sys,json,csv,hashlib,shutil,zipfile,time,platform,importlib.metadata,traceback
import numpy as np
BASE=Path('/root/autodl-tmp/paper1_forty_unet')
ROOT=BASE/'ruan_delivery_20261117/p2_assets_atomic10_review_20261118_v1'
DATA=BASE/'data_preparation/ruan_atomic10_review_20261117_v1'
STAGE='p2_pre3000_atomic10_review_v1_20261118'
VERSION='ruan-paired-synthetic-v2.1-20261117'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,value):
 p.parent.mkdir(parents=True,exist_ok=True);q=p.with_suffix(p.suffix+'.part')
 q.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8');q.replace(p)
def read(p):
 with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def csvwrite(p,rows):
 with p.open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def status(stage,**extra):save(ROOT/'job_status.json',dict(stage=stage,updated_unix=time.time(),P2_allowed=False,official_test_accessed=False,**extra))
def harray(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def namespace_seed(namespace,sid,*more):
 text='|'.join(map(str,[VERSION,STAGE,'validation',20261116,namespace,sid,*more]))
 return int.from_bytes(hashlib.sha256(text.encode()).digest()[:4],'little')
def independent_audit(assets,manifest_sha,source_hashes,levels):
 main=read(assets/'eval_manifest.csv');derived=read(assets/'derived_manifest.csv')
 actual=read(ROOT/'inputs/manifest_3500.csv');ids={int(r['sample_id']) for r in actual if r['split']=='validation'}
 assert len(ids)==500 and len(main)==2000 and len(derived)==7000
 settings=['main','strict','intensity_light','intensity_medium','intensity_heavy','coverage_0.2','coverage_0.4','coverage_0.7']
 assert {r['setting'] for r in derived}==set(settings)-{'main'}
 records={};files={};fields={};binaries={};regions=[]
 def checked(rel,digest):
  p=(assets/rel).resolve();assert p.is_relative_to(assets.resolve())
  if rel not in files:files[rel]=sha(p)
  assert files[rel]==digest;return p
 for i,row in enumerate(main+derived):
  sid=int(row['sample_id']);scene=row['scene'];setting=row['setting'];key=(sid,setting,scene)
  assert sid in ids and row['split']=='validation' and row['stage']==STAGE and key not in records
  assert scene in ('S0','S1','S2','S3') and row['variant']=='additive'
  seasons=[int(x) for x in row['seasons'].split(';') if x];expected=0 if scene=='S0' else 1 if scene=='S1' else 2
  assert len(seasons)==len(set(seasons))==expected and all(q in range(4) for q in seasons)
  fieldpath=checked(row['base_field_path'],row['base_field_file_sha256'])
  if row['base_field_path'] not in fields:
   with np.load(fieldpath,allow_pickle=False) as z:
    assert int(z['sample_id'])==sid and str(z['kind'])==('pair' if scene in ('S2','S3') else 'single')
    field=z['field'].copy();assert field.shape==(128,128) and field.dtype==np.float32 and np.isfinite(field).all()
   fields[row['base_field_path']]=field
  field=fields[row['base_field_path']];assert harray(field)==row['base_geometry_sha256']
  maskpath=checked(row['mask_path'],row['mask_file_sha256'])
  with np.load(maskpath,allow_pickle=False) as z:
   assert str(z['encoding'])=='field-roll-v1' and int(z['sample_id'])==sid and str(z['scene'])==scene
   cov=float(z['coverage']);shifts=z['shifts'].tolist();assert z['seasons'].tolist()==seasons
   assert shifts==json.loads(row['offsets']) and len(shifts)==len(seasons)
   binary=np.unpackbits(z['packed_binary']).reshape(4,128,128).astype(bool)
  base=field>np.quantile(field,1-cov,method='linear');softbase=np.where(base,field,0).astype(np.float32)
  soft=np.zeros((4,128,128),np.float32);reconstructed=np.zeros((4,128,128),bool)
  for q,shift in zip(seasons,shifts):
   reconstructed[q]=np.roll(base,shift,axis=(0,1));soft[q]=np.roll(softbase,shift,axis=(0,1))
  assert np.array_equal(binary,reconstructed) and np.array_equal(soft>0,binary)
  assert harray(binary)==row['binary_sha256'] and harray(soft)==row['soft_sha256']
  target=json.loads(row['coverage_target']);coverage=[float(binary[q].mean()) for q in seasons]
  assert target==[cov]*len(seasons) and coverage==json.loads(row['coverage_actual'])
  error=max([abs(v-cov) for v in coverage] or [0.0]);assert (row['coverage_pass'].lower()=='true')==(error<=.02)
  strength=levels[row['level']]
  assert float(row['cloud_strength'])==(strength['cloud_strength'] if seasons else 0)
  assert float(row['haze_strength'])==(strength['haze_strength'] if seasons else 0)
  if setting=='strict':assert cov==.7 and row['level']=='heavy'
  if setting.startswith('intensity_'):assert cov==.4 and row['level']==setting[len('intensity_'):]
  if setting.startswith('coverage_'):assert cov==float(setting[len('coverage_'):]) and row['level']=='medium'
  if scene in ('S0','S1'):assert row['pair_id']==''
  else:assert row['pair_id']==f'{STAGE}:validation:{sid}'
  union=binary.any(axis=0);noncloud=~union
  regions.append(dict(sample_id=sid,scene=scene,setting=setting,pair_id=row['pair_id'],
   cloud_union_binary_sha256=harray(union),noncloud_binary_sha256=harray(noncloud),
   cloud_geometry_pixels=int(union.sum()),noncloud_geometry_pixels=int(noncloud.sum()),
   scope='geometry_only; unknown GT excluded later by evaluator; not semantic support'))
  if row['mask_path'] not in binaries:binaries[row['mask_path']]=binary
  records[key]=(row,binaries[row['mask_path']],field,cov,error)
  if (i+1)%1000==0:print(json.dumps(dict(audited_rows=i+1,expected=9000)),flush=True)
 assert {(sid,r['scene']) for sid,setting,scene in records for r in [records[(sid,setting,scene)][0]] if setting=='main'}=={(sid,s) for sid in ids for s in ['S0','S1','S2','S3']}
 audit_rows=[];replay_cache={}
 for setting in settings:
  for sid in sorted(ids):
   a,ba,field,cov,ea=records[(sid,setting,'S2')];b,bb,_,_,eb=records[(sid,setting,'S3')]
   for key in ['pair_id','seasons','coverage_target','level','cloud_strength','haze_strength','seed','base_geometry_sha256','base_field_file_sha256']:
    assert a[key]==b[key]
   seasons=list(map(int,a['seasons'].split(';')))
   assert int(a['seed'])==namespace_seed('physical-degradation',sid)
   assert max(abs(float(ba[q].mean())-float(bb[q].mean())) for q in seasons)<=.02
   cachekey=(sid,cov)
   if cachekey not in replay_cache:
    rr=np.random.default_rng(namespace_seed('independent-placement',sid))
    shifts2=[tuple(map(int,rr.integers(0,128,size=2))) for _ in range(2)]
    base=field>np.quantile(field,1-cov,method='linear')
    rr=np.random.default_rng(namespace_seed('aligned-placement',sid));candidates=[];selected=None
    for attempt in range(1,51):
     delta=tuple(map(int,rr.integers(-8,9,size=2)));shifts3=[shifts2[0],tuple((shifts2[0][i]+delta[i])%128 for i in range(2))]
     one=np.roll(base,shifts3[0],axis=(0,1));two=np.roll(base,shifts3[1],axis=(0,1));union=np.logical_or(one,two).sum()
     overlap=float(np.logical_and(one,two).sum()/union) if union else 0.0
     error=max(abs(float(one.mean())-cov),abs(float(two.mean())-cov))
     item=dict(shifts=shifts3,iou=overlap,error=error,attempt=attempt);candidates.append(item)
     if error<=.02 and overlap>=.6:selected=item;break
    fallback=selected is None
    if fallback:
     eligible=[v for v in candidates if v['error']<=.02]
     selected=max(eligible,key=lambda v:v['iou']) if eligible else min(candidates,key=lambda v:(v['error'],-v['iou']))
    replay_cache[cachekey]=(shifts2,selected,fallback,len(candidates))
   shifts2,selected,fallback,attempts=replay_cache[cachekey]
   assert json.loads(a['offsets'])==[list(v) for v in shifts2] and json.loads(b['offsets'])==[list(v) for v in selected['shifts']]
   assert int(a['attempts'])==1 and a['fallback'].lower()=='false'
   assert int(b['attempts'])==attempts and (b['fallback'].lower()=='true')==fallback
   def overlap(mask):
    x,y=mask[seasons[0]],mask[seasons[1]];u=np.logical_or(x,y).sum()
    return float(np.logical_and(x,y).sum()/u) if u else 0.0
   ia=overlap(ba);ib=overlap(bb);assert ia==float(a['actual_iou']) and ib==float(b['actual_iou'])
   assert (b['iou_pass'].lower()=='true')==(ib>=.6)
   audit_rows.append(dict(sample_id=sid,setting=setting,pair_id=a['pair_id'],S2_iou=ia,S3_iou=ib,
    S2_coverage_error=ea,S3_coverage_error=eb,S2_pass=ea<=.02,S3_pass=eb<=.02 and ib>=.6,
    S3_attempts=attempts,S3_selected_attempt=selected['attempt'],S3_fallback=fallback))
 summary={}
 def distribution(v):return dict(min=float(np.min(v)),max=float(np.max(v)),mean=float(np.mean(v)),
  quantiles={str(q):float(np.quantile(v,q)) for q in [0,.05,.25,.5,.75,.95,1]},histogram=np.histogram(v,bins=np.linspace(0,1,21))[0].tolist())
 for setting in settings:
  group=[r for r in audit_rows if r['setting']==setting];assert len(group)==500
  summary[setting]=dict(pairs=500,S2_pass_rate=sum(r['S2_pass'] for r in group)/500,
   S3_pass_rate=sum(r['S3_pass'] for r in group)/500,S3_fallbacks=sum(r['S3_fallback'] for r in group),
   max_coverage_error=max(max(r['S2_coverage_error'],r['S3_coverage_error']) for r in group),
   S2_iou_distribution=distribution([r['S2_iou'] for r in group]),S3_iou_distribution=distribution([r['S3_iou'] for r in group]))
 csvwrite(assets/'independent_pair_audit.csv',audit_rows);csvwrite(assets/'region_derivation_manifest.csv',regions)
 for setting in settings[1:]:
  for scene in ['S2','S3']:csvwrite(assets/f'paired_manifest_{scene}_{setting}.csv',[r for r in derived if r['setting']==setting and r['scene']==scene])
 accepted=all(min(r['S2_pass_rate'],r['S3_pass_rate'])>=.95 for r in summary.values())
 result=dict(status='P2_SCENE_ASSETS_REVIEW_PASS_PENDING_JOINT_FREEZE' if accepted else 'P2_SCENE_AUDIT_FAILED_RETAINED',
  stage=STAGE,samples=500,main_rows=2000,derived_rows=7000,verified_scene_rows=9000,
  paired_checks=4000,all_assets_file_hashes_checked=len(files),mask_reconstruction_exact=True,
  resampling_and_fallback_replayed=True,all_fallback_rows_retained=True,summary=summary,
  source_hashes=source_hashes,asset_hashes=files,data_manifest_sha256=manifest_sha,
  source='synthetic clouds',masks_include_toroidal_roll=True,labels_read=False,images_read=False,
  official_test_accessed=False,frozen=False,P2_allowed=False)
 save(assets/'independent_audit.json',result)
 if not accepted:raise RuntimeError('Preserve failed scene version; no seed changes or filtering')
 return result
def main():
 ROOT.mkdir(exist_ok=False);(ROOT/'code').mkdir();(ROOT/'inputs').mkdir()
 status('VERIFYING_PINNED_INPUTS')
 package=DATA/'30_附条件批准补数与复审_20261117_v1.zip'
 assert sha(package)=='864e236936a366ef181a8f545b72bb810881f7fc48a568cf9f0f1fbf6951efcc'
 with zipfile.ZipFile(package) as z:protocol=json.loads(z.read('pre3000_附条件补数复审稿_v3.json'))
 expected=protocol['evaluation']['evaluator_sources'];source=BASE/'ruan_delivery_20261117/freeze_execution_20261117/code'
 for rel,digest in expected.items():
  assert sha(source/rel)==digest;target=ROOT/'code/accepted_evaluator'/rel;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(source/rel,target)
 manifest=DATA/'inputs/atomic10_candidate_manifest_3500_FOR_REVIEW.csv'
 physical=json.loads((DATA/'audit/completion.json').read_text());assert sha(manifest)==physical['manifest_sha256']
 assert physical['train_samples']==3000 and physical['validation_samples']==500 and physical['official_test_accessed'] is False
 rows=read(manifest);val=[r for r in rows if r['split']=='validation'];assert len(val)==len({r['sample_id'] for r in val})==500
 shutil.copy2(manifest,ROOT/'inputs/manifest_3500.csv');csvwrite(ROOT/'inputs/validation500.csv',val)
 plan=dict(stage=STAGE,seed=20261116,namespace_declared_before_generation=True,source_manifest_sha256=sha(manifest),
  validation_ids_sha256=hashlib.sha256('\n'.join(map(str,sorted(int(r['sample_id']) for r in val))).encode()).hexdigest(),
  accepted_code=expected,coverage_tolerance=.02,minimum_pass_rate=.95,S3_iou_min=.6,max_attempts=50,
  S2_iou_cap=None,S2_S3_placement_only=True,old_candidate_assets_reused=False,
  numpy_version=np.__version__,python_version=platform.python_version(),rng='numpy.default_rng/PCG64 with SHA256-derived namespaces',
  frozen=False,P2_allowed=False,external_training_threshold_replay_pending=True)
 save(ROOT/'plan_before_generation.json',plan)
 sys.path.insert(0,str(ROOT/'code/accepted_evaluator'))
 from paired_v2 import generate
 from vendor.cloud_haze import LEVEL_PRESETS
 status('GENERATING_NEW_P2_NAMESPACE',expected_ids=500,expected_scene_rows=9000)
 report=generate(ROOT/'inputs/manifest_3500.csv',ROOT/'scenes',STAGE)
 report['upstream_scope_wording']=report['scope'];report['scope']='NEW_P2_VALIDATION_REVIEW_ASSETS_NOT_EXECUTION_RELEASE'
 report['frozen']=False;report['P2_allowed']=False;save(ROOT/'scenes/audit.json',report)
 status('RECONSTRUCTING_AND_AUDITING_ALL9000_ROWS')
 result=independent_audit(ROOT/'scenes',sha(manifest),expected,LEVEL_PRESETS)
 status('P2_SCENES_AND_PAIRING_REVIEW_READY',summary=result['summary'],scene_rows_verified=9000)
 print(json.dumps(dict(status=result['status'],directory=str(ROOT),rows=9000)),flush=True)
if __name__=='__main__':
 try:main()
 except Exception as exc:
  if ROOT.exists():status('FAILED_RETAIN_ALL_FILES',error=repr(exc))
  traceback.print_exc();raise
