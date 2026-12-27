from pathlib import Path
import sys,json,csv,shutil,hashlib,collections
import numpy as np
HERE=Path(__file__).resolve().parent
BASE=Path(r'G:\第一篇论文');OUT=BASE/'30_附条件批准补数与复审_20261117_v1'
STATS=BASE/'19_本地正式冻结_20261117/续接运行_v2/run_data'
OLD=BASE/'24_同步补齐保护线清单与协议_20261117_v1/inputs'
PROPOSAL=BASE/'26_正式冻结续办核验_20261117_v1/training_repair_EXCEPTION_PROPOSAL_ONLY'
sys.path.insert(0,str(HERE));from data_guard_review import read_rows,arrays,metrics,evaluate
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def write(name,rows):
 p=OUT/name;p.parent.mkdir(parents=True,exist_ok=True)
 with p.open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def save(name,x):
 p=OUT/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf-8')
def main():
 OUT.mkdir(exist_ok=False)
 for d in ['inputs','code','review']: (OUT/d).mkdir()
 decision=Path(r'C:\Users\86187\xwechat_files\wxid_vnvk5uuagjwi22_644b\msg\file\2026-11\1117最新回复.doc')
 shutil.copy2(decision,OUT/'inputs/1117最新回复.doc')
 shutil.copy2(HERE/'1117最新回复_只读转换.docx',OUT/'inputs/1117最新回复_只读转换.docx')
 proposal=json.loads((PROPOSAL/'proposal.json').read_text());shutil.copy2(PROPOSAL/'proposal.json',OUT/'inputs/approved_fixed_atomic10_proposal.json')
 assert len(set(proposal['added_ids']))==len(set(proposal['removed_ids']))==10
 for src,dst in [(STATS/'train_population_audit/official_train_metadata.csv','official_train_metadata.csv'),
  (STATS/'validation_population_audit/official_validation_metadata.csv','official_validation_metadata.csv'),
  (STATS/'dataset_info.json','dataset_info.json'),(STATS/'train_population_audit/source_shards.csv','train_source_shards.csv')]:shutil.copy2(src,OUT/'inputs'/dst)
 for name in ['candidate_manifest_3500.csv','prepared_index.csv','sample_statistics.csv','pilot500_train500_validation_manifest.csv']:shutil.copy2(OLD/name,OUT/'inputs'/name)
 for split,src in [('train',BASE/'25_训练池统计先行交付_20261117_v1/训练保护线建议_待共同确认'),
   ('validation',BASE/'26_正式冻结续办核验_20261117_v1/validation_guard_proposal')]:
  shutil.copy2(src/'numeric_guards_PROPOSED.json',OUT/'inputs'/(split+'_guard_archive.json'))
 for name in ['data_guard_review.py','propose_training_repair.py']:shutil.copy2(HERE/name,OUT/'code'/name)
 (OUT/'code/requirements.txt').write_text('numpy==2.1.3\n',encoding='utf-8')
 pool=read_rows(OUT/'inputs/official_train_metadata.csv');by={int(r['sample_id']):r for r in pool}
 old=read_rows(OLD/'candidate_manifest_3500.csv');fields=list(old[0]);remap=dict(zip(proposal['removed_ids'],proposal['added_ids']))
 new=[{k:by[remap[int(r['sample_id'])]][k] for k in fields} if r['split']=='train' and int(r['sample_id']) in remap else r.copy() for r in old]
 assert len(new)==3500 and len({r['sample_id'] for r in new})==3500
 assert [r for r in new if r['split']=='validation']==[r for r in old if r['split']=='validation']
 pilot=read_rows(OLD/'pilot500_train500_validation_manifest.csv');assert {r['sample_id'] for r in pilot} <= {r['sample_id'] for r in new}
 write('inputs/atomic10_candidate_manifest_3500_FOR_REVIEW.csv',new)
 write('inputs/new10_source_rows.csv',[by[v] for v in proposal['added_ids']])
 write('review/removed10_source_rows.csv',[by[v] for v in proposal['removed_ids']])
 write('review/replacement_ids_atomic_block.csv',[dict(block_id='approved_atomic10_20261117',replacement_id=f'atomic10_{i+1:02d}',
  removed_id=a,added_id=b,operation='one atomic block; pairs are bookkeeping only, no sequential acceptance') for i,(a,b) in enumerate(remap.items())])
 ids,x,g=arrays(pool);lookup={int(v):i for i,v in enumerate(ids)}
 before=[by[int(r['sample_id'])] for r in old if r['split']=='train'];after=[by[int(r['sample_id'])] for r in new if r['split']=='train']
 guards=json.loads((OUT/'inputs/train_guard_archive.json').read_text())['numeric_guards']
 check=evaluate(metrics(x,g,np.array([lookup[int(r['sample_id'])] for r in after])),guards)
 assert all(v['passed'] for v in check);write('review/train19checks_after_atomic_block.csv',check)
 geographic=[];summary=[]
 for c in range(9):
  a=collections.defaultdict(lambda:[0,0]);b=collections.defaultdict(lambda:[0,0])
  for rows,target in [(before,a),(after,b)]:
   for r in rows:
    pixels=int(r['px_c'+str(c)]);target[r['grid_id']][0]+=pixels>0;target[r['grid_id']][1]+=pixels
  for grid in sorted(set(a)|set(b)):
   if a[grid][0] or b[grid][0]:geographic.append(dict(class_id=c,grid_id=grid,before_samples=a[grid][0],after_samples=b[grid][0],
    delta_samples=b[grid][0]-a[grid][0],before_pixels=a[grid][1],after_pixels=b[grid][1],delta_pixels=b[grid][1]-a[grid][1]))
  na=sum(v[0] for v in a.values());nb=sum(v[0] for v in b.values())
  summary.append(dict(class_id=c,before_grids=sum(v[0]>0 for v in a.values()),after_grids=sum(v[0]>0 for v in b.values()),
   before_max_grid_sample_share=max(v[0] for v in a.values())/na if na else None,
   after_max_grid_sample_share=max(v[0] for v in b.values())/nb if nb else None))
 total_before=collections.Counter(r['grid_id'] for r in before);total_after=collections.Counter(r['grid_id'] for r in after)
 write('review/all_samples_grid_before_after.csv',[dict(grid_id=k,before=total_before[k],after=total_after[k],delta=total_after[k]-total_before[k]) for k in sorted(set(total_before)|set(total_after))])
 write('review/all9classes_grid_before_after.csv',geographic);write('review/class_grid_concentration_summary.csv',summary)
 save('review/geographic_impact_summary.json',dict(added10_grids=len({by[v]['grid_id'] for v in proposal['added_ids']}),
  added_grid_counts=dict(collections.Counter(by[v]['grid_id'] for v in proposal['added_ids'])),
  sample_grid_total_variation=sum(abs(total_after[k]-total_before[k]) for k in set(total_before)|set(total_after))/(2*3000),
  before_occupied_grids=len(total_before),after_occupied_grids=len(total_after),
  assessment='Descriptive before/after audit; no new geographical acceptance threshold invented; six-grid concentration retained for reviewer decision',
  fixed_IDs_changed=False,formal_freeze=False))
 save('conditional_approval_scope.json',dict(decision_sha256=sha(decision),approved_fixed_added_ids=proposal['added_ids'],
  approved_fixed_removed_ids=proposal['removed_ids'],method='one atomic10 replacement block',
  guard_method_conditionally_approved=True,train_external_reproduction_pending=True,
  physical_data_preparation_authorized=True,formal_freeze_allowed=False,P2_allowed=False,official_test_accessed=False))
 print(json.dumps(dict(directory=str(OUT),rows=len(new),train_guards_pass=True,validation_unchanged=True,
  total_sample_grid_TV=sum(abs(total_after[k]-total_before[k]) for k in set(total_before)|set(total_after))/(2*3000)),ensure_ascii=False))
if __name__=='__main__':main()
