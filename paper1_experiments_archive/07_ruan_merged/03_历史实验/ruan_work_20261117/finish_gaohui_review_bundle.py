from pathlib import Path
import json,csv,io,hashlib,shutil,zipfile,collections,ast
BASE=Path(r'G:\第一篇论文')
OUT=BASE/'27_高辉共同冻结待确认_20261117_v1'
PREP=BASE/'24_同步补齐保护线清单与协议_20261117_v1'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
raw=json.loads((OUT/'服务器batch证据快照.json').read_text())
pairs=json.loads((OUT/'六组batch配置与源码逐项核对.json').read_text())
tables={Path(t['path']).name:t for t in raw['tables']}
best=list(csv.DictReader(io.StringIO(tables['comparison_best_last.csv']['content'].lstrip('\ufeff'))))
b32=list(csv.DictReader(io.StringIO(tables['comparison_batch32_best.csv']['content'].lstrip('\ufeff'))))
comparisons=[];summary=[]
for pair in pairs:
 def find(rows,name):
  matches=[r for r in rows if r['run']==name and r['selection']=='best']
  assert len(matches)==1
  return matches[0]
 a=find(b32,pair['batch32_run']);b=find(best,pair['batch8_run']);drops=0
 for scene in ('S0','S2','S3'):
  forest=100*(float(a[scene+'_forest_f1'])-float(b[scene+'_forest_f1']))
  miou=100*(float(a[scene+'_miou'])-float(b[scene+'_miou']))
  fail=forest < -1 and miou < -1;drops+=fail
  comparisons.append(dict(group=pair['group'],scene=scene,batch32_minus_batch8_forest_f1_pp=forest,
      batch32_minus_batch8_miou_pp=miou,both_drop_over_1pp=fail,
      source32_run=a['run'],source8_run=b['run'],selection='best'))
 summary.append(dict(group=pair['group'],consistent_degradation=drops>=2,qualifying_scenes=drops,
     thread_confound=pair['group']=='D',source_hashes_same=not pair['source_hash_differences']))
with (OUT/'本次重算18项batch比较.csv').open('w',encoding='utf-8-sig',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(comparisons[0]));w.writeheader();w.writerows(comparisons)
(OUT/'batch规则重算结果_待线程确认.json').write_text(json.dumps(dict(
    groups=summary,all_six_no_consistent_degradation=not any(s['consistent_degradation'] for s in summary),
    automatic_batch_freeze=False,remaining='D threads8vs4 and joint protocol confirmation',
    source_tables={k:v['sha256'] for k,v in tables.items()},new_training_performed=False),ensure_ascii=False,indent=2),encoding='utf-8')
protocol=json.loads((PREP/'04_共同协议整合草案/pre3000_INTEGRATION_NOT_FROZEN.json').read_text())
for rel,expected in protocol['evaluation']['evaluator_sources'].items():assert sha(PREP/'code/accepted_evaluator'/rel)==expected
protocol['version']='pre3000-training-side-confirmation-request-20261117-v1'
protocol['source_audit']={'path':str(BASE/'26_正式冻结续办核验_20261117_v1/联合审计/completion.json'),
 'sha256':sha(BASE/'26_正式冻结续办核验_20261117_v1/联合审计/completion.json'),'samples':179852}
protocol['training_side_response_required']={k:None for k in ['final_training_commit','loss_definition_and_weights',
 'workers_cpu_threads_eval_batch','sampler_shuffle_drop_last','checkpoint_tie_policy','D_thread_difference_decision',
 'D_standalone_boundary_scenes','zero_difference_direction_rule','accepted_protocol_sha256']}
(OUT/'pre3000_训练侧待确认表.json').write_text(json.dumps(protocol,ensure_ascii=False,indent=2),encoding='utf-8')
shutil.copy2(Path(__file__).parent/'高辉共同冻结确认清单.md',OUT/'先发高辉_共同冻结确认清单.md')
shutil.copy2(PREP/'04_共同协议整合草案/proposed_matrix_22.csv',OUT/'P2待冻结矩阵22次.csv')
validation_manifest=PREP/'inputs/candidate_manifest_3500.csv'
with validation_manifest.open(encoding='utf-8-sig',newline='') as f:rows=list(csv.DictReader(f))
val=sorted(int(r['sample_id']) for r in rows if r['split']=='validation');assert len(set(val))==500
scene_job=dict(status='READY_SPEC_AWAIT_FINAL_DATA_BINDING',validation_candidate_ids=val,
 validation_candidate_ids_sha256=hashlib.sha256('\n'.join(map(str,val)).encode()).hexdigest(),
 current_validation_guard_proposal_passed=True,final_data_approved=False,assets_generated_this_turn=False,
 generator_sources=protocol['evaluation']['evaluator_sources'],main_expected_rows=2000,derived_expected_rows=7000,
 prerequisites=['training repair rule decision and final physical data binding','joint protocol'],official_test_accessed=False)
(OUT/'P2场景待执行规格.json').write_text(json.dumps(scene_job,ensure_ascii=False,indent=2),encoding='utf-8')
checks={p.relative_to(OUT).as_posix():sha(p) for p in OUT.rglob('*') if p.is_file() and p.name!='SHA256SUMS.json'}
(OUT/'SHA256SUMS.json').write_text(json.dumps(checks,ensure_ascii=False,indent=2),encoding='utf-8')
archive=OUT.with_suffix('.zip')
with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
 for p in OUT.rglob('*'):
  if p.is_file():z.write(p,p.relative_to(OUT).as_posix())
with zipfile.ZipFile(archive) as z:
 assert z.testzip() is None
 for rel,digest in checks.items():assert hashlib.sha256(z.read(rel)).hexdigest()==digest
print(json.dumps(dict(archive=str(archive),sha256=sha(archive),comparison_rows=len(comparisons),
 all_no_consistent_degradation=not any(s['consistent_degradation'] for s in summary),accepted_evaluator_source_files_verified=9),ensure_ascii=False))
