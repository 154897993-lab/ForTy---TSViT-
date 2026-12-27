"""Use accepted generator only after actual final-ID data checks have passed."""
from pathlib import Path
import sys,json,argparse,csv,hashlib,collections,time
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE/'accepted_evaluator'))
from paired_v2 import generate,describe
from scenes_v2 import load_scene_rows,load_masks,iou
from common import sha

def load_csv(p):
 with Path(p).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def run(binding,out):
 binding=Path(binding);ref=json.loads(binding.read_text(encoding='utf-8'));out=Path(out)
 if ref.get('status')!='DATA_BINDING_ACCEPTED_FOR_FINAL_REVIEW':raise ValueError('Final-ID data binding not accepted')
 if ref.get('all_data_guards_passed') is not True or ref.get('official_test_accessed') is not False:raise ValueError('Data guards not passed')
 manifest=Path(ref['manifest_path'])
 if sha(manifest)!=ref['manifest_sha256']:raise ValueError('Data manifest changed')
 rows=load_csv(manifest);val={int(r['sample_id']) for r in rows if r['split']=='validation'}
 if len(val)!=500 or sum(r['split']=='train' for r in rows)!=3000 or len(rows)!=3500:raise ValueError('Final data scope mismatch')
 stage='p2_pre3000_data_binding_review_v1_20261117'
 report=generate(manifest,out,stage)
 # The original generator's old scope wording is preserved as historical provenance.
 report['upstream_scope_wording']=report['scope']
 report['scope']='FRESH_P2_NAMESPACE_FINAL_ID_BINDING_FOR_REVIEW_NOT_EXECUTION_RELEASE'
 report['binding_sha256']=sha(binding);report['P2_execution_allowed']=False
 (out/'audit.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
 main=load_scene_rows(out/'eval_manifest.csv',val,stage)
 derived=load_csv(out/'derived_manifest.csv');all_rows=main+derived
 if len(main)!=2000 or len(derived)!=7000:raise ValueError('Expected2000 main and7000 derived rows')
 by={};checks={};source_hashes={}
 for row in all_rows:
  if row['stage']!=stage or row['split']!='validation' or int(row['sample_id']) not in val:raise ValueError('Scene identity scope mismatch')
  key=(int(row['sample_id']),row['setting'],row['scene'])
  if key in by:raise ValueError('Duplicate scene/setting/sample')
  binary,soft=load_masks(row,out/'eval_manifest.csv');by[key]=(row,binary)
  if row['scene'] in ('S2','S3'):
   seasons=list(map(int,row['seasons'].split(';')));target=json.loads(row['coverage_target'])
   error=max(abs(float(binary[q].mean())-cov) for q,cov in zip(seasons,target))
   actual=iou(binary[seasons[0]],binary[seasons[1]])
   if abs(actual-float(row['actual_iou']))>1e-12:raise ValueError('Stored IoU differs from reconstructed masks')
   checks[key]={'coverage_pass':error<=.02,'actual_iou':actual,'fallback':row['fallback'].lower()=='true'}
  for col in ['mask_path','base_field_path']:
   p=out/row[col]
   if row[col] not in source_hashes:source_hashes[row[col]]=sha(p)
 summary={}
 for setting in sorted({r['setting'] for r in derived}|{'main'}):
  collected=[]
  for sid in sorted(val):
   a,ma=by[(sid,setting,'S2')];b,mb=by[(sid,setting,'S3')]
   for field in ['pair_id','seasons','base_geometry_sha256','coverage_target','level','cloud_strength','haze_strength','seed']:
    if a[field]!=b[field]:raise ValueError('Final S2/S3 pairing differs: '+field)
   seasons=list(map(int,a['seasons'].split(';')))
   if any(abs(float(ma[q].mean())-float(mb[q].mean()))>.02 for q in seasons):raise ValueError('Paired coverage differs')
   if not 1<=int(b['attempts'])<=50:raise ValueError('Invalid resampling attempt count')
   ca=checks[(sid,setting,'S2')];cb=checks[(sid,setting,'S3')]
   collected.append((ca['coverage_pass'],cb['coverage_pass'] and cb['actual_iou']>=.60,ca['actual_iou'],cb['actual_iou'],cb['fallback']))
  summary[setting]={'S2_pass_rate':sum(v[0] for v in collected)/500,'S3_pass_rate':sum(v[1] for v in collected)/500,
      'S2_iou_mean':float(np.mean([v[2] for v in collected])),'S3_iou_mean':float(np.mean([v[3] for v in collected])),
      'S2_iou_distribution':describe([v[2] for v in collected]),'S3_iou_distribution':describe([v[3] for v in collected]),
      'S3_fallbacks':sum(v[4] for v in collected),'failed_rows_retained':True}
  if min(summary[setting]['S2_pass_rate'],summary[setting]['S3_pass_rate'])<.95:raise ValueError('Final paired acceptance rate below95%')
 result={'status':'FRESH_P2_ASSETS_INDEPENDENT_REVIEW_PASS_PENDING_JOINT_PROTOCOL','stage':stage,
  'rows_verified':len(all_rows),'asset_files_verified':len(source_hashes),'summary':summary,
  'source_hashes':source_hashes,'official_test_accessed':False,'labels_read':False,'P2_allowed':False,
  'data_manifest_sha256':sha(manifest),'binding_sha256':sha(binding),
  'source_code_sha256':{p.name:sha(p) for p in (HERE/'accepted_evaluator').glob('*.py')}}
 (out/'independent_audit.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
 return result
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--binding',required=True);p.add_argument('--out',required=True);a=p.parse_args()
 print(json.dumps(run(a.binding,a.out),ensure_ascii=False))
