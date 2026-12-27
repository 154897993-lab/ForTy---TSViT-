"""Compute data-only numeric proposals as each audited official split becomes ready."""
from pathlib import Path
import sys,json,time,traceback,subprocess
HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE/'code'))
from data_guard_review import compute,save,sha
ROOT=Path(json.loads((HERE/'workflow_inputs.json').read_text())['statistics_root'])
policy_path=HERE/'01_保护线规则草案/data_guard_policy_PROPOSED.json'
policy=json.loads(policy_path.read_text());policy_sha=sha(policy_path)
def state(stage,**extra):save(HERE/'guard_followup_status.json',{'stage':stage,'updated_unix':time.time(),
 'policy_sha256':policy_sha,'implementation_sha256':sha(HERE/'code/data_guard_review.py'),
 'watcher_sha256':sha(Path(__file__)),'frozen':False,'P2_allowed':False,'official_test_accessed':False,**extra})
try:
 for split in ('train','validation'):
  marker=ROOT/(split+'_delivery_ready.json');out=HERE/'05_数值保护线待全池后生成'/(split+'_v1')
  if (out/'completion.json').exists():continue
  state('WAITING_COMPLETE_OFFICIAL_'+split.upper()+'_AUDIT',split=split)
  while not marker.exists():
   if sha(policy_path)!=policy_sha:raise ValueError('Guard proposal policy changed while waiting')
   execution=json.loads((ROOT/'workflow_status.json').read_text())
   if execution.get('stage')=='INTERRUPTED':raise RuntimeError('Source audit incomplete; retain all proposals and do not emit final binding')
   time.sleep(15)
  state('COMPUTING_NUMERIC_GUARD_PROPOSAL',split=split)
  result=compute(ROOT,split,out,policy)
  state('SPLIT_GUARD_PROPOSAL_READY_FOR_REVIEW',split=split,result=result)
 state('BOTH_SPLIT_NUMERIC_PROPOSALS_READY_NOT_JOINTLY_FROZEN')
 reviews={split:json.loads((HERE/'05_数值保护线待全池后生成'/(split+'_v1/completion.json')).read_text()) for split in ('train','validation')}
 if all(v['all_checks_passed'] for v in reviews.values()):
  state('WAITING_COMBINED_SOURCE_AUDIT_BEFORE_UNCHANGED_ID_BINDING')
  while not (ROOT/'population_audit/completion.json').exists():time.sleep(5)
  from bind_unchanged_data_for_review import bind
  binding=bind(HERE)
  state('GENERATING_FRESH_P2_REVIEW_ASSETS_FROM_BOUND_FINAL_IDS')
  with (HERE/'p2_assets_generation.log').open('a',encoding='utf-8') as log:
   subprocess.run([sys.executable,'-I','-B','-X','utf8',str(HERE/'code/build_p2_assets_after_binding.py'),
       '--binding',str(binding),'--out',str(HERE/'07_全新P2场景_待共同冻结')],stdout=log,stderr=log,check=True)
  protocol_path=HERE/'04_共同协议整合草案/pre3000_INTEGRATION_NOT_FROZEN.json'
  protocol=json.loads(protocol_path.read_text());bound=json.loads(binding.read_text())
  protocol['data_manifest_final']={'path':bound['manifest_path'],'sha256':bound['manifest_sha256'],'status':'PROPOSED_FINAL_BINDING_FOR_REVIEW'}
  protocol['index_final']={'path':bound['index_path'],'sha256':bound['index_sha256']}
  protocol['G_fill_stats_final']={'path':bound['G_fill_stats_path'],'sha256':bound['G_fill_stats_sha256']}
  scene_root=HERE/'07_全新P2场景_待共同冻结'
  protocol['final_P2_manifest_and_mask_hashes']={'directory':str(scene_root),'manifest_sha256':sha(scene_root/'eval_manifest.csv'),
     'independent_audit_sha256':sha(scene_root/'independent_audit.json'),'scope':'REVIEW_PENDING_JOINT_PROTOCOL'}
  protocol['numeric_guard_proposals']={s:json.loads((HERE/'05_数值保护线待全池后生成'/(s+'_v1/numeric_guards_PROPOSED.json')).read_text()) for s in reviews}
  save(HERE/'04_共同协议整合草案/pre3000_WITH_PROPOSED_FINAL_HASHES_NOT_FROZEN.json',protocol)
  state('DATA_AND_FRESH_SCENE_REVIEW_ARTIFACTS_READY_PENDING_JOINT_CONFIRMATION')
 else:
  state('NUMERIC_GUARD_PROPOSALS_READY_CANDIDATE_NEEDS_SELECTION_WORK',failing_criteria={s:v['failing_criteria'] for s,v in reviews.items()})
except Exception as exc:
 state('GUARD_REVIEW_INCOMPLETE',error=repr(exc));traceback.print_exc();raise
