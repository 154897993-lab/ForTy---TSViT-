"""Strict new contract, kept separate from the historic six-group evaluator."""
from pathlib import Path
import json
import numpy as np
from common import sha,checked_file,manifest

GROUPS={'A':('A','none',False),'D':('D','none',True),
        'B_ind':('B_ind','additive',False),'B_ind_D':('B_ind+D','additive',True),
        'B_ovl':('B_ovl','additive',False),'B_ovl_D':('B_ovl+D','additive',True),
        'G':('G','rect_erase',False),'B_mul':('B_mul','multiplicative',False)}
VERSION='ruan-fixed-eval-v2.1-20261117'
TRAINING_FILES=('train.py','fit_train32.py','evaluate.py','check_data.py','run_experiments.py','summarize_runs.py',
                'pipeline.py','data.py','record_io.py','model.py','forest_unet.py','forty_adapter.py',
                'metrics_reference.py','ruan_cloud_provider.py','ruan_cloud_provider_v1_2.py','g_erase.py')

def read_contract(path):
    p=Path(path).resolve();c=json.loads(p.read_text(encoding='utf-8-sig'))
    if c.get('version')!=VERSION or c.get('frozen') is not True:raise ValueError('Require explicit frozen v2 contract')
    if c.get('split')!='validation' or c.get('official_test_allowed') is not False:raise ValueError('This release never authorizes official test')
    for rel,digest in c['evaluator_sources'].items():checked_file(p.parent/'code'/rel,digest)
    for rel,digest in c['training_sources'].items():checked_file(Path(c['training_source_root'])/rel,digest)
    data=c['data'];checked_file(data['manifest'],data['manifest_sha256']);checked_file(data['index'],data['index_sha256'])
    checked_file(c['scenes']['manifest'],c['scenes']['manifest_sha256'])
    checked_file(c['scenes']['audit'],c['scenes']['audit_sha256'])
    audit=json.loads(Path(c['scenes']['audit']).read_text())
    if audit.get('passed') is not True:raise ValueError('Scene audit failed')
    checked_file(c['g_fill_stats']['path'],c['g_fill_stats']['sha256'])
    rows=manifest(data['manifest'])
    counts={s:sum(r['split']==s for r in rows) for s in ['train','validation']}
    if counts!=data['counts']:raise ValueError('Data counts mismatch')
    lineage=c.get('training_delivery')
    if lineage:
        old_path=checked_file(lineage['path'],lineage['sha256'])
        old=json.loads(old_path.read_text(encoding='utf-8-sig'))
        if old['data']['manifest_sha256']!=data['manifest_sha256'] or old['training_sources']!=c['training_sources']:
            raise ValueError('Training lineage data/source mismatch')
        c['_checkpoint_contract_sha256']=lineage['sha256']
        c['_checkpoint_scope']=old['scope']
        c['_checkpoint_eval_manifest_sha256']=old['scenes']['manifest_sha256']
    return c,sha(p),rows

def validate_provenance(saved,c,contract_sha):
    if not isinstance(saved,dict):raise ValueError('Invalid checkpoint structure')
    for k in ['model_version','model_config','state_dict','provenance','format_version','epoch']:
        if k not in saved:raise ValueError('Checkpoint missing '+k)
    if saved['format_version']!=2 or saved['model_version']!='unet_v0.1':raise ValueError('Unsupported checkpoint/model version')
    p=saved['provenance'];g=p.get('group')
    if g not in GROUPS:raise ValueError('Unknown group')
    native,variant,edge=GROUPS[g]
    if p.get('native_group')!=native or p.get('training_variant')!=variant:raise ValueError('Group/variant provenance mismatch')
    expected={'in_channels':40,'num_classes':8,'base_channels':16,'use_edge':edge}
    if saved['model_config']!=expected or type(saved['model_config'].get('use_edge')) is not bool:raise ValueError('Group/model/edge mismatch')
    if p.get('train_seed') not in c['training_seeds'] or isinstance(p.get('train_seed'),bool):raise ValueError('Unapproved seed')
    if p.get('protocol_sha256')!=c.get('_checkpoint_contract_sha256',contract_sha) or p.get('scope')!=c.get('_checkpoint_scope',c['scope']):raise ValueError('Wrong protocol/scope')
    if p.get('train_manifest_sha256')!=c['data']['manifest_sha256']:raise ValueError('Wrong data manifest')
    if p.get('expected_eval_manifest_sha256')!=c.get('_checkpoint_eval_manifest_sha256',c['scenes']['manifest_sha256']):raise ValueError('Wrong evaluation manifest')
    expected_hashes={'model_source_sha256':'forest_unet.py',
                     'engine_source_sha256':'ruan_vendor/vendor/cloud_haze.py',
                     'training_cloud_source_sha256':'ruan_vendor/src/training_clouds.py'}
    for key,rel in expected_hashes.items():
        if p.get(key)!=c['training_sources'][rel]:raise ValueError('Wrong '+key)
    if set(p.get('source_sha256',{}))!=set(TRAINING_FILES):raise ValueError('Incomplete training source provenance')
    for name,digest in p.get('source_sha256',{}).items():
        if c['training_sources'].get(name)!=digest:raise ValueError('Training source drift '+name)
    if not p.get('source_sha256') or not p.get('initial_trunk_sha256'):raise ValueError('Missing training provenance')
    runtime=Path(c['runtime_configs'][g]);checked_file(runtime,p.get('runtime_protocol_sha256'))
    cfg=json.loads(runtime.read_text(encoding='utf-8-sig'))
    if cfg.get('data',{}).get('manifest_sha256')!=c['data']['manifest_sha256']:raise ValueError('Runtime manifest mismatch')
    if g=='G':
        if p.get('g_version')!='g-rect-erase-v1.0' or p.get('g_fill_stats_sha256')!=c['g_fill_stats']['sha256']:raise ValueError('Wrong G fill statistics/version')
    if saved.get('group')!=g or saved.get('seed')!=p['train_seed']:raise ValueError('Top-level identity contradicts provenance')
    return g,int(p['train_seed'])

def reject_duplicate_keys(keys):
    if len(keys)!=len(set(keys)):raise ValueError('Duplicate delivery group/seed')

def load_prepared(row,root,index):
    rel=row['split']+'/'+row['sample_id']+'.npz';p=Path(root)/rel
    entry=index[(int(row['sample_id']),row['split'])]
    if entry['npz_path']!=rel:raise ValueError('Prepared index path mismatch')
    checked_file(p,entry['sha256'])
    with np.load(p,allow_pickle=False) as z:
        x=z['s2'];y=z['labels'];m=z['valid_mask']
        if int(z['sample_id'])!=int(row['sample_id']) or str(z['split'])!=row['split']:raise ValueError('Prepared identity mismatch')
        if str(z['unit'])!='reflectance' or int(z['scale_applied'])!=10000:raise ValueError('Reflectance must be normalized exactly once')
        if x.shape!=(4,128,128,10) or x.dtype!=np.float32 or y.shape!=(128,128) or m.shape!=x.shape:raise ValueError('Prepared shape/type mismatch')
        if not np.isfinite(x).all() or np.max(np.abs(x))>20:raise ValueError('Bad input values')
        if not np.issubdtype(y.dtype,np.integer) or np.any((y<0)|(y>8)) or np.any((m!=0)&(m!=1)):raise ValueError('Bad mask/labels')
        return x.copy(),y.copy(),m.copy()
