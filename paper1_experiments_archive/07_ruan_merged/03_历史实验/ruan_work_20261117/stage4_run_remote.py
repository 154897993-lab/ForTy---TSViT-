from pathlib import Path
import sys,json,subprocess,os,time
import numpy as np
ROOT=Path('/root/autodl-tmp/paper1_forty_unet/ruan_delivery_20261117');TASK=ROOT/'task04_paired';CODE=TASK/'code'
sys.path.insert(0,str(CODE))
from common import sha,save_json,read_csv
from paired_v2 import generate
from scenes_v2 import load_masks,load_scene_rows

def independently_audit(folder):
    master=read_csv(folder/'eval_manifest.csv');derived=read_csv(folder/'derived_manifest.csv')
    ids={int(r['sample_id']) for r in master};load_scene_rows(folder/'eval_manifest.csv',ids,'s1_paired_candidate500')
    entries={};schema_ok=0
    for r in master+derived:
        key=(r['setting'],int(r['sample_id']),r['scene'])
        if key in entries:raise ValueError('Duplicate scene/setting entry')
        b,s=load_masks(r,folder/'eval_manifest.csv')
        entries[key]=(r,b)
        schema_ok+=1
    summaries={}
    for setting in sorted({r['setting'] for r in master+derived}):
        pairs=[]
        for sid in ids:
            a,ma=entries[(setting,sid,'S2')];b,mb=entries[(setting,sid,'S3')]
            seasons=[int(q) for q in a['seasons'].split(';')]
            for field in ['pair_id','seasons','coverage_target','cloud_strength','haze_strength','base_geometry_sha256','seed']:
                if a[field]!=b[field]:raise ValueError('Pair mismatch '+field)
            targets=json.loads(a['coverage_target']);ea=[abs(float(ma[q].mean())-t) for q,t in zip(seasons,targets)]
            eb=[abs(float(mb[q].mean())-t) for q,t in zip(seasons,targets)]
            gap=max(abs(float(ma[q].mean())-float(mb[q].mean())) for q in seasons)
            union=np.logical_or(mb[seasons[0]],mb[seasons[1]]).sum()
            iou=float(np.logical_and(mb[seasons[0]],mb[seasons[1]]).sum()/union) if union else 0.0
            if abs(iou-float(b['actual_iou']))>1e-12:raise ValueError('Recorded IoU differs')
            pairs.append((max(ea)<=.02 and gap<=.02,max(eb)<=.02 and gap<=.02 and iou>=.6))
        rates=[sum(x[j] for x in pairs)/len(pairs) for j in [0,1]]
        summaries[setting]={'pairs':len(pairs),'S2_pass_rate':rates[0],'S3_pass_rate':rates[1]}
    passed=all(v['S2_pass_rate']>=.95 and v['S3_pass_rate']>=.95 for v in summaries.values())
    result={'passed':passed,'mask_rows_independently_loaded_and_hashed':schema_ok,'samples':len(ids),
            'settings':summaries,'labels_read':False,'official_test_accessed':False}
    save_json(folder/'independent_audit.json',result)
    if not passed:raise ValueError('Independent scene audit below95%')
    return result

def main():
    start=time.time();old=ROOT/'task01_evaluator_v2/eval_contract.json';base=json.loads(old.read_text())
    folder=TASK/'candidate500_scenes'
    if not (folder/'audit.json').exists():generate(base['data']['manifest'],folder,'s1_paired_candidate500')
    audit=independently_audit(folder)
    c=dict(base);c.update(version='ruan-fixed-eval-v2.1-20261117',stage='s1_paired_candidate500',
        scope='S1_PAIRED_REPLAY_ONLY_NOT_P2',training_delivery={'path':str(old),'sha256':sha(old)})
    c['evaluator_sources']={p.relative_to(CODE).as_posix():sha(p) for p in CODE.rglob('*.py')}
    c['scenes']={'manifest':str(folder/'eval_manifest.csv'),'manifest_sha256':sha(folder/'eval_manifest.csv'),
                 'audit':str(folder/'independent_audit.json'),'audit_sha256':sha(folder/'independent_audit.json'),
                 'scene_names':['S0','S1','S2','S3']}
    c['evaluation_limits']='Four-scene interface replay of existing one-epoch weights under an explicit new eval version. Original training provenance preserved. Not P2/full/test.'
    contract=TASK/'eval_contract.json';save_json(contract,c)
    src=ROOT/'task03_real_interface';out=TASK/'four_scene_interface'
    cmd=['/root/miniconda3/bin/python',str(CODE/'evaluate_v2.py'),'--contract',str(contract),
         '--checkpoint',str(src/'training_runs/G/best.pt'),'--checkpoint',str(src/'training_runs/B_mul/best.pt'),
         '--out',str(out),'--device','cuda','--threads','2']
    if not (out/'completion.json').exists():
        if out.exists():raise RuntimeError('Retain partial four-scene evaluation and inspect before rerun')
        with (TASK/'evaluation.log').open('w') as f:code=subprocess.call(cmd,cwd=CODE,stdout=f,stderr=subprocess.STDOUT)
        if code:raise RuntimeError('Four-scene replay failed; see evaluation.log')
    result={'status':'PAIRED_CANDIDATE500_AND_FOUR_SCENE_INTERFACE_PASS','generator_audit':str(folder/'audit.json'),
            'independent_mask_audit':audit,'four_scene_evaluation':json.loads((out/'completion.json').read_text()),
            'contract_sha256':sha(contract),'training_provenance_unchanged':True,'official_test_accessed':False,
            'not_P2':True,'not_100_epoch_acceptance':True,'seconds':time.time()-start}
    save_json(TASK/'completion.json',result);print(json.dumps(result),flush=True)

if __name__=='__main__':main()
