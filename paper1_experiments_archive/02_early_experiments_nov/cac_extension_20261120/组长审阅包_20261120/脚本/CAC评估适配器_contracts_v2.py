"""P2 native contract adapter: exact frozen wrapper lineage, unchanged metrics."""
from pathlib import Path
import json
import numpy as np
from common import sha, checked_file, manifest

VERSION='ruan-fixed-eval-v2.2-cac-20261120'
GROUPS={'A':('A','none',False),'D':('D','none',True),
 'B_ind':('B_ind','additive',False),'B_ind_D':('B_ind+D','additive',True),
 'B_ovl':('B_ovl','additive',False),'B_ovl_D':('B_ovl+D','additive',True),
 'G':('G','rect_erase',False),'B_mul':('B_mul','multiplicative',False),
 'CAC':('CAC','additive',False)}
TRAINING_FILES=('train.py','fit_train32.py','evaluate.py','check_data.py','run_experiments.py','summarize_runs.py',
 'pipeline.py','data.py','record_io.py','model.py','forest_unet.py','forty_adapter.py','metrics_reference.py',
 'ruan_cloud_provider.py','ruan_cloud_provider_v1_2.py','g_erase.py','cac.py')

def read_contract(path):
 p=Path(path).resolve();c=json.loads(p.read_text(encoding='utf-8-sig'))
 if c.get('version')!=VERSION or c.get('frozen') is not True or c.get('P2_allowed') is not True:raise ValueError('Require explicit frozen P2 native contract')
 if c.get('split')!='validation' or c.get('official_test_allowed') is not False:raise ValueError('Official test remains sealed')
 for rel,h in c['evaluator_sources'].items():checked_file(p.parent/'code'/rel,h)
 for rel,h in c['training_sources'].items():checked_file(Path(c['training_source_root'])/rel,h)
 d=c['data'];checked_file(d['manifest'],d['manifest_sha256']);checked_file(d['index'],d['index_sha256'])
 checked_file(c['scenes']['manifest'],c['scenes']['manifest_sha256']);checked_file(c['scenes']['audit'],c['scenes']['audit_sha256'])
 audit=json.loads(Path(c['scenes']['audit']).read_text())
 if audit.get('status')!='P2_SCENE_ASSETS_REVIEW_PASS_PENDING_JOINT_FREEZE' or audit.get('stage')!=c['stage']:raise ValueError('Unexpected scene audit status/stage')
 if audit.get('verified_scene_rows')!=9000 or audit.get('mask_reconstruction_exact') is not True or audit.get('resampling_and_fallback_replayed') is not True or audit.get('all_fallback_rows_retained') is not True:raise ValueError('Incomplete scene audit')
 if any(v['S2_pass_rate']<.95 or v['S3_pass_rate']<.95 or v['max_coverage_error']>.02 for v in audit['summary'].values()):raise ValueError('Scene audit below frozen thresholds')
 checked_file(c['g_fill_stats']['path'],c['g_fill_stats']['sha256'])
 rows=manifest(d['manifest'])
 if {s:sum(r['split']==s for r in rows) for s in ('train','validation')}!=d['counts']:raise ValueError('Exact data counts mismatch')
 lineage=c['training_delivery'];oldp=checked_file(lineage['path'],lineage['sha256']);old=json.loads(oldp.read_text(encoding='utf-8-sig'))
 rp=checked_file(lineage['runtime_path'],lineage['runtime_sha256']);runtime=json.loads(rp.read_text(encoding='utf-8-sig'))
 ackp=checked_file(lineage['confirmation_path'],lineage['confirmation_sha256']);ack=json.loads(ackp.read_text(encoding='utf-8-sig'))
 frozen_hashes={x['sha256'] for x in ack['documents']}
 if not ack.get('content_frozen') or ack.get('ruan_consent')!='CONFIRMED_FOR_THE_TWO_REFERENCED_DOCUMENT_BYTE_VERSIONS':raise ValueError('Missing Ruan confirmation')
 if not {lineage['sha256'],lineage['runtime_sha256']}<=frozen_hashes:raise ValueError('Confirmation names different bytes')
 if old.get('version')!='P2_PROVISIONAL_EVAL_WRAPPER_20261118':raise ValueError('Unsupported original wrapper')
 if old.get('official_test_allowed') is not False or runtime.get('official_test_allowed') is not False:raise ValueError('Lineage test restriction mismatch')
 if old['data']['manifest_sha256']!=d['manifest_sha256'] or runtime['data']['manifest_sha256']!=d['manifest_sha256']:raise ValueError('Lineage data mismatch')
 if old['eval_manifest']['sha256']!=c['scenes']['manifest_sha256'] or runtime['evaluation']['manifest_sha256']!=c['scenes']['manifest_sha256']:raise ValueError('Lineage evaluation list mismatch')
 if old['evaluator_sources']!=c['parent_evaluator_sources']:raise ValueError('Parent evaluator hashes differ')
 if runtime['training_source_hashes']!={k:c['training_sources'][k] for k in TRAINING_FILES}:raise ValueError('Training sources differ from confirmed runtime')
 if old['scope']!=runtime['delivery']['scope']:raise ValueError('Lineage scope mismatch')
 if runtime['training']!=c['confirmed_training_settings']:raise ValueError('Training parameter drift')
 if runtime['g']['fill_stats_sha256']!=c['g_fill_stats']['sha256']:raise ValueError('G statistics drift')
 for g in GROUPS:
  if Path(c['runtime_configs'][g]).resolve()!=rp.resolve():raise ValueError('Unapproved per-group runtime')
 c['_checkpoint_contract_sha256']=lineage['sha256'];c['_checkpoint_scope']=old['scope'];c['_checkpoint_eval_manifest_sha256']=old['eval_manifest']['sha256']
 return c,sha(p),rows

def validate_provenance(saved,c,contract_sha):
 if not isinstance(saved,dict):raise ValueError('Invalid checkpoint structure')
 for k in ['model_version','model_config','state_dict','provenance','format_version','epoch']:
  if k not in saved:raise ValueError('Checkpoint missing '+k)
 if saved['format_version']!=2 or saved['model_version']!='unet_v0.1':raise ValueError('Unsupported checkpoint/model version')
 p=saved['provenance'];g=p.get('group')
 if g not in GROUPS:raise ValueError('Unknown group')
 native,variant,edge=GROUPS[g]
 if p.get('native_group')!=native or p.get('training_variant')!=variant:raise ValueError('Group/variant mismatch')
 if saved['model_config']!={'in_channels':40,'num_classes':8,'base_channels':16,'use_edge':edge} or type(saved['model_config'].get('use_edge')) is not bool:raise ValueError('Model/edge mismatch')
 seed=p.get('train_seed')
 if isinstance(seed,bool) or [g,seed] not in c['allowed_group_seed_pairs']:raise ValueError('Group/seed outside frozen CAC matrix')
 if p.get('protocol_sha256')!=c['_checkpoint_contract_sha256'] or p.get('scope')!=c['_checkpoint_scope']:raise ValueError('Wrong original protocol/scope')
 if p.get('train_manifest_sha256')!=c['data']['manifest_sha256'] or p.get('expected_eval_manifest_sha256')!=c['_checkpoint_eval_manifest_sha256']:raise ValueError('Data/scene identity mismatch')
 for key,rel in {'model_source_sha256':'forest_unet.py','engine_source_sha256':'ruan_vendor/vendor/cloud_haze.py','training_cloud_source_sha256':'ruan_vendor/src/training_clouds.py'}.items():
  if p.get(key)!=c['training_sources'][rel]:raise ValueError('Wrong '+key)
 if set(p.get('source_sha256',{}))!=set(TRAINING_FILES):raise ValueError('Incomplete source provenance')
 for rel,h in p['source_sha256'].items():
  if c['training_sources'][rel]!=h:raise ValueError('Source drift '+rel)
 if not p.get('initial_trunk_sha256'):raise ValueError('Missing initialization identity')
 checked_file(c['runtime_configs'][g],p.get('runtime_protocol_sha256'))
 if p['runtime_protocol_sha256']!=c['training_delivery']['runtime_sha256']:raise ValueError('Unconfirmed runtime bytes')
 for key,want in {'epochs':100,'batch':32,'precision':'float32','selection_metric':'macro_f1','optimizer':'Adam','lr':.001,'weight_decay':0.0,'grad_clip_norm':10.0}.items():
  if p.get(key)!=want:raise ValueError('Unexpected training '+key)
 if g=='G' and (p.get('g_version')!='g-rect-erase-v1.0' or p.get('g_fill_stats_sha256')!=c['g_fill_stats']['sha256']):raise ValueError('G identity mismatch')
 if saved.get('group')!=g or saved.get('seed')!=seed:raise ValueError('Top-level identity mismatch')
 return g,int(seed)

def reject_duplicate_keys(keys):
 if len(keys)!=len(set(keys)):raise ValueError('Duplicate group/seed')

def load_prepared(row,root,index):
 rel=row['split']+'/'+row['sample_id']+'.npz';p=Path(root)/rel;e=index[(int(row['sample_id']),row['split'])]
 if e['npz_path']!=rel:raise ValueError('Prepared path mismatch')
 checked_file(p,e['sha256'])
 with np.load(p,allow_pickle=False) as z:
  x=z['s2'];y=z['labels'];m=z['valid_mask']
  if int(z['sample_id'])!=int(row['sample_id']) or str(z['split'])!=row['split']:raise ValueError('Prepared identity mismatch')
  if str(z['unit'])!='reflectance' or int(z['scale_applied'])!=10000:raise ValueError('Expected one normalization')
  if x.shape!=(4,128,128,10) or x.dtype!=np.float32 or y.shape!=(128,128) or m.shape!=x.shape:raise ValueError('Prepared schema mismatch')
  if not np.isfinite(x).all() or np.max(np.abs(x))>20:raise ValueError('Invalid optical pixels')
  if not np.issubdtype(y.dtype,np.integer) or np.any((y<0)|(y>8)) or np.any((m!=0)&(m!=1)):raise ValueError('Invalid labels/mask')
  return x.copy(),y.copy(),m.copy()
