"""Create a separate v2.1 reader; never mutate the accepted v2.0 contract."""
from pathlib import Path
import shutil,tarfile
ROOT=Path(__file__).resolve().parent
dst=ROOT/'task04_paired/code';dst.mkdir(parents=True,exist_ok=True)
src=ROOT/'task01_evaluator_v2/code'
for p in src.rglob('*.py'):
    if p.name=='test_evaluator_v2.py':continue
    q=dst/p.relative_to(src);q.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,q)
shutil.copy2(ROOT/'paired_v2.py',dst/'paired_v2.py')
p=dst/'contracts_v2.py';text=p.read_text(encoding='utf-8').replace("VERSION='ruan-fixed-eval-v2.0-20261117'","VERSION='ruan-fixed-eval-v2.1-20261117'")
needle="    return c,sha(p),rows"
replacement="""    lineage=c.get('training_delivery')
    if lineage:
        old_path=checked_file(lineage['path'],lineage['sha256'])
        old=json.loads(old_path.read_text(encoding='utf-8-sig'))
        if old['data']['manifest_sha256']!=data['manifest_sha256'] or old['training_sources']!=c['training_sources']:
            raise ValueError('Training lineage data/source mismatch')
        c['_checkpoint_contract_sha256']=lineage['sha256']
        c['_checkpoint_scope']=old['scope']
        c['_checkpoint_eval_manifest_sha256']=old['scenes']['manifest_sha256']
    return c,sha(p),rows"""
assert needle in text;text=text.replace(needle,replacement)
text=text.replace("p.get('protocol_sha256')!=contract_sha or p.get('scope')!=c['scope']", "p.get('protocol_sha256')!=c.get('_checkpoint_contract_sha256',contract_sha) or p.get('scope')!=c.get('_checkpoint_scope',c['scope'])")
text=text.replace("p.get('expected_eval_manifest_sha256')!=c['scenes']['manifest_sha256']", "p.get('expected_eval_manifest_sha256')!=c.get('_checkpoint_eval_manifest_sha256',c['scenes']['manifest_sha256'])")
p.write_text(text,encoding='utf-8')
p=dst/'scenes_v2.py';text=p.read_text(encoding='utf-8')
needle="        binary=z['binary'];soft=z['soft']"
replacement="""        if 'encoding' in z:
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
            binary=z['binary'];soft=z['soft']"""
assert needle in text;text=text.replace(needle,replacement);p.write_text(text,encoding='utf-8')
for p in dst.rglob('*.py'):compile(p.read_text(encoding='utf-8'),str(p),'exec')
with tarfile.open(ROOT/'task04_code.tar','w') as t:t.add(dst.parent,arcname='task04_paired')
print('Separate v2.1 compact-mask and explicit-training-lineage code packaged')
