"""Read audited masks from disk; never generate a different random scene in eval."""
from pathlib import Path
import json
import numpy as np
from common import read_csv,checked_file
from vendor.cloud_haze import CloudHazeEngine,LEVEL_PRESETS

SCENES=('S0','S1','S2','S3')
ENGINE=CloudHazeEngine(red_idx=2,nir_idx=6)

def iou(a,b):
    union=np.logical_or(a,b).sum()
    return float(np.logical_and(a,b).sum()/union) if union else 0.0

def load_scene_rows(path,expected_ids,stage,scene_names=SCENES):
    if tuple(scene_names) not in (SCENES,('S0',)):raise ValueError('Only full four scenes or explicit clean-only interface are supported')
    rows=read_csv(path);expected={(sid,s) for sid in expected_ids for s in scene_names};keys=[]
    for r in rows:
        sid=int(r['sample_id']);s=r['scene'];keys.append((sid,s))
        if r['split']!='validation' or r['stage']!=stage:raise ValueError('Wrong scene stage or sealed test split')
        seasons=[int(v) for v in r['seasons'].split(';') if v]
        if len(seasons)!=(0 if s=='S0' else 1 if s=='S1' else 2) or len(set(seasons))!=len(seasons) or any(q not in range(4) for q in seasons):raise ValueError('Invalid scene seasons')
        if s not in SCENES or r['level'] not in LEVEL_PRESETS:raise ValueError('Unknown scene/level')
        if r['variant']!='additive':raise ValueError('All groups must share additive evaluation, independent of training variant')
        for field in ['cloud_strength','haze_strength']:
            v=float(r[field])
            if not np.isfinite(v) or not 0<=v<=1:raise ValueError('Invalid intensity')
        if r.get('pair_id') and not r['pair_id'].startswith(stage+':validation:'):raise ValueError('Pair ID lacks stage/split namespace')
    if len(keys)!=len(set(keys)) or set(keys)!=expected:raise ValueError('Missing/duplicate scene samples')
    by={(int(r['sample_id']),r['scene']):r for r in rows}
    for sid in expected_ids if 'S2' in scene_names else []:
        a,b=by[(sid,'S2')],by[(sid,'S3')]
        for field in ['pair_id','seasons','coverage_target','level','cloud_strength','haze_strength','seed','base_geometry_sha256']:
            if not a.get(field) or a[field]!=b[field]:raise ValueError('S2/S3 are not paired: '+field)
    return rows

def load_masks(row,scene_manifest):
    root=Path(scene_manifest).resolve().parent
    path=(root/row['mask_path']).resolve()
    if root!=path and root not in path.parents:raise ValueError('Mask escapes scene package')
    checked_file(path,row['mask_file_sha256'])
    with np.load(path,allow_pickle=False) as z:
        if 'encoding' in z:
            if str(z['encoding'])!='field-roll-v1':raise ValueError('Unsupported compact mask encoding')
            binary=np.unpackbits(z['packed_binary'],count=4*128*128).reshape(4,128,128).astype(bool)
            seasons=list(map(int,z['seasons']));shifts=z['shifts'].astype(int).tolist();coverage=float(z['coverage'])
            if seasons!=[int(q) for q in row['seasons'].split(';') if q] or shifts!=json.loads(row['offsets']):raise ValueError('Compact mask placement metadata mismatch')
            fp=(root/row['base_field_path']).resolve()
            if root not in fp.parents:raise ValueError('Field escapes scene package')
            checked_file(fp,row['base_field_file_sha256'])
            with np.load(fp,allow_pickle=False) as base:
                field=base['field'].copy()
                if int(base['sample_id'])!=int(row['sample_id']):raise ValueError('Wrong base field sample')
            if field.shape!=(128,128) or field.dtype!=np.float32 or not np.isfinite(field).all():raise ValueError('Invalid base field')
            import hashlib
            if hashlib.sha256(field.tobytes()).hexdigest()!=row['base_geometry_sha256']:raise ValueError('Base geometry mismatch')
            cloud=field>np.quantile(field,1-coverage,method='linear');base_soft=np.where(cloud,field,0).astype(np.float32)
            soft=np.zeros((4,128,128),np.float32);expected_binary=np.zeros((4,128,128),bool)
            for q,offset in zip(seasons,shifts):
                soft[q]=np.roll(base_soft,offset,axis=(0,1));expected_binary[q]=np.roll(cloud,offset,axis=(0,1))
            if not np.array_equal(binary,expected_binary):raise ValueError('Compact binary geometry reconstruction mismatch')
            if hashlib.sha256(binary.tobytes()).hexdigest()!=row['binary_sha256'] or hashlib.sha256(soft.tobytes()).hexdigest()!=row['soft_sha256']:raise ValueError('Expanded mask hash mismatch')
        else:
            binary=z['binary'];soft=z['soft']
        if binary.shape!=(4,128,128) or binary.dtype!=np.bool_ or soft.shape!=binary.shape or soft.dtype!=np.float32:raise ValueError('Invalid scene mask schema')
        if not np.isfinite(soft).all() or np.any((soft<0)|(soft>1)) or not np.array_equal(soft>0,binary):raise ValueError('Soft/binary support mismatch')
        if int(z['sample_id'])!=int(row['sample_id']) or str(z['scene'])!=row['scene']:raise ValueError('Scene mask identity mismatch')
        seasons=[int(q) for q in row['seasons'].split(';') if q]
        if any(binary[q].any() or soft[q].any() for q in range(4) if q not in seasons):raise ValueError('Undeclared season modified')
        return binary.copy(),soft.copy()

def apply_scene(original,row,soft):
    x=np.asarray(original)
    if x.shape!=(4,128,128,10) or x.dtype!=np.float32 or not np.isfinite(x).all():raise ValueError('Expected normalized float32 optical input')
    seasons=[int(q) for q in row['seasons'].split(';') if q]
    if row['scene']=='S0':return x.copy()
    coverage=json.loads(row['coverage_target']);out=x.copy()
    for q,cov in zip(seasons,coverage):
        # Keep the engine bytes unchanged. External soft masks are frozen by
        # this protocol; its quantile-derived binary masks define reporting
        # regions. Engine internal external-mask threshold metadata is not used.
        out,_=ENGINE.degrade(out,seed=int(row['seed']),level=row['level'],variant='additive',
                            seasons=[q],mask=soft[q],cloud_coverage=float(cov),
                            cloud_strength=float(row['cloud_strength']),haze_strength=float(row['haze_strength']))
    if not np.isfinite(out).all():raise ValueError('Nonfinite degraded input')
    return out
