"""Bind unchanged candidate IDs only if both source-derived guard proposals pass."""
from pathlib import Path
import json,hashlib,shutil,csv
def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def save(path,value):
 path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
 path.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def bind(work):
 work=Path(work);root=Path(json.loads((work/'workflow_inputs.json').read_text())['statistics_root'])
 proof=json.loads((root/'population_audit/completion.json').read_text())
 if proof['samples']!=179852 or proof['candidate_rows_verified']!=3500 or proof['official_test_accessed'] is not False:
  raise ValueError('Complete split and cross-split source audit required')
 reviews={split:json.loads((work/'05_数值保护线待全池后生成'/(split+'_v1/completion.json')).read_text()) for split in ('train','validation')}
 if not all(v['all_checks_passed'] for v in reviews.values()):raise ValueError('Candidate does not pass proposed guard rules; do not bind unchanged IDs')
 target=work/'06_拟最终数据绑定_待共同冻结'
 if target.exists():raise FileExistsError('Preserve prior binding review version')
 target.mkdir()
 inputs=work/'inputs'
 for src,name in [('candidate_manifest_3500.csv','manifest_train3000_validation500.csv'),
                  ('prepared_index.csv','prepared_index.csv')]:shutil.copy2(inputs/src,target/name)
 data_manifest=target/'manifest_train3000_validation500.csv'
 with data_manifest.open(encoding='utf-8-sig',newline='') as f:rows=list(csv.DictReader(f))
 ids={s:{r['sample_id'] for r in rows if r['split']==s} for s in ('train','validation')}
 if len(ids['train'])!=3000 or len(ids['validation'])!=500 or ids['train']&ids['validation']:raise ValueError('Bound data scope mismatch')
 stats_path=inputs/'g_fill_stats_candidate3000_valid_only.json';stats=json.loads(stats_path.read_text())
 expected_ids=hashlib.sha256('\n'.join(sorted(ids['train'])).encode()).hexdigest()
 if stats['sample_count']!=3000 or stats['train_ids_sha256']!=expected_ids or stats['manifest_sha256']!=digest(data_manifest):
  raise ValueError('G statistics do not bind unchanged exact training list')
 stats['purpose']='proposed final review binding; same3000 training IDs; pending joint pre3000 freeze'
 stats['reused_numeric_statistics_source_sha256']=digest(stats_path)
 stats['recomputed']=False;stats['reason']='training ID set and physical source unchanged; retain independently accepted numeric means'
 save(target/'g_fill_stats_proposed_final_train3000.json',stats)
 decisions=[]
 for split in ('train','validation'):
  path=work/'05_数值保护线待全池后生成'/(split+'_v1/candidate_guard_checks.csv')
  with path.open(encoding='utf-8-sig',newline='') as f:checks=list(csv.DictReader(f))
  if not all(r['passed']=='True' for r in checks):raise ValueError('Guard check rows disagree')
  decisions.append({'split':split,'decision':'KEEP_ALL_CURRENT_IDS_NO_REPLACEMENT_NEEDED',
      'all_guard_check_rows':checks,'manifest_seed':20261116,'named_streams':reviews[split]['named_streams'],
      'added_ids':[],'removed_ids':[],'skipped_candidates':[],'RNG_permutations_generated':False,
      'reason':'No search or replacement is required when all predeclared proposed guard checks pass'})
 save(target/'逐项不替换依据及随机流记录.json',decisions)
 mapping=json.loads((work/'02_清单对应与复现准备/candidate_id_index_path_hash_map_check.json').read_text())
 binding={'status':'DATA_BINDING_ACCEPTED_FOR_FINAL_REVIEW','frozen':False,'execution_allowed':False,
  'all_data_guards_passed':True,'guards_are_proposals_not_jointly_frozen':True,'selection_changed':False,
  'manifest_path':str(data_manifest),'manifest_sha256':digest(data_manifest),'index_path':str(target/'prepared_index.csv'),
  'index_sha256':digest(target/'prepared_index.csv'),'G_fill_stats_path':str(target/'g_fill_stats_proposed_final_train3000.json'),
  'G_fill_stats_sha256':digest(target/'g_fill_stats_proposed_final_train3000.json'),
  'server_prepared_root':'/root/autodl-tmp/paper1_forty_unet/data_preparation/ruan_p2_candidate_20261116/02_candidate_data/prepared',
  'data_files_changed':[],'physical_data_retransfer_needed':False,'pilot_subset_check':mapping['pilot_subset_of_candidate'],
  'source_pool_audit_sha256':digest(root/'population_audit/completion.json'),
  'guard_proposal_completion_sha256':{s:digest(work/'05_数值保护线待全池后生成'/(s+'_v1/completion.json')) for s in reviews},
  'official_test_accessed':False,'P2_allowed':False}
 save(target/'data_binding_FOR_FINAL_REVIEW.json',binding)
 return target/'data_binding_FOR_FINAL_REVIEW.json'
