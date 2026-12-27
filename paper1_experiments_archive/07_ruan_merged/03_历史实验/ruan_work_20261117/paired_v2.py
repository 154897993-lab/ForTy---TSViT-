"""Versioned paired synthetic-cloud masks; no labels/images are read here."""
from pathlib import Path
import argparse,hashlib,json,io,time
import numpy as np
from common import sha,save_json,write_csv,manifest
from vendor.cloud_haze import _smooth_noise_field,LEVEL_PRESETS

VERSION='ruan-paired-synthetic-v2.1-20261117'
SEED=20261116

def derived(stage,namespace,*values):
    s='|'.join(map(str,[VERSION,stage,'validation',SEED,namespace,*values]))
    return int.from_bytes(hashlib.sha256(s.encode()).digest()[:4],'little')
def digest_array(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def mask_iou(a,b):
    union=np.logical_or(a,b).sum()
    return float(np.logical_and(a,b).sum()/union) if union else 0.0
def threshold(field,coverage):
    binary=field>np.quantile(field,1-float(coverage),method='linear')
    return binary,np.where(binary,field,0).astype(np.float32)
def expanded(field,coverage,seasons,shifts):
    base,soft0=threshold(field,coverage)
    b=np.zeros((4,128,128),bool);s=np.zeros((4,128,128),np.float32)
    for q,offset in zip(seasons,shifts):b[q]=np.roll(base,offset,axis=(0,1));s[q]=np.roll(soft0,offset,axis=(0,1))
    return b,s
def describe(values):
    return {'mean':float(np.mean(values)),'min':float(np.min(values)),
            'quantiles':{str(q):float(np.quantile(values,q)) for q in [0,.05,.25,.5,.75,.95,1]},
            'histogram':np.histogram(values,bins=np.linspace(0,1,21))[0].tolist()}

def generate(data_manifest,out,stage):
    out=Path(out).resolve()
    if out.exists() and any(out.iterdir()):raise FileExistsError('New scene version must use an empty directory')
    (out/'fields').mkdir(parents=True,exist_ok=True);(out/'masks').mkdir(exist_ok=True)
    val=[r for r in manifest(data_manifest) if r['split']=='validation']
    if len(val)!=500:raise ValueError('This candidate acceptance expects 500 validation IDs')
    main=[];paired={'S2':[],'S3':[]};derived_rows=[];audit=[];asset_cache={};start=time.time()
    for n,data_row in enumerate(sorted(val,key=lambda r:int(r['sample_id']))):
        sid=int(data_row['sample_id']);pair_id=f'{stage}:validation:{sid}'
        rng=np.random.default_rng(derived(stage,'parameters',sid))
        seasons=sorted(map(int,rng.choice(4,2,replace=False)));single=[int(rng.integers(4))]
        cov=float(rng.uniform(.1,.7));level=['light','medium','heavy'][int(rng.integers(3))]
        fields={}
        for kind in ['pair','single']:
            field=_smooth_noise_field(np.random.default_rng(derived(stage,'geometry',sid,kind)),size=128).astype(np.float32)
            path=out/'fields'/f'{sid}_{kind}.npz'
            np.savez_compressed(path,field=field,sample_id=np.int64(sid),kind=kind)
            fields[kind]=(field,path,sha(path))
        settings=[('main',cov,level),('strict',.70,'heavy')]
        settings += [('intensity_'+x,.4,x) for x in ['light','medium','heavy']]
        settings += [('coverage_'+str(x),x,'medium') for x in [.2,.4,.7]]
        positions={}
        for setting,cov0,lev in settings:
            field,fp,fhash=fields['pair'];base,_=threshold(field,cov0)
            if cov0 not in positions:
                rr=np.random.default_rng(derived(stage,'independent-placement',sid))
                s2=[tuple(map(int,rr.integers(0,128,size=2))) for _ in range(2)]
                rr=np.random.default_rng(derived(stage,'aligned-placement',sid))
                candidates=[];accepted=None
                for attempt in range(1,51):
                    delta=tuple(map(int,rr.integers(-8,9,size=2)))
                    s3=[s2[0],tuple((s2[0][i]+delta[i])%128 for i in range(2))]
                    b,_=expanded(field,cov0,seasons,s3);v=mask_iou(b[seasons[0]],b[seasons[1]])
                    actual=[float(b[q].mean()) for q in seasons];err=max(abs(x-cov0) for x in actual)
                    item={'shifts':s3,'iou':v,'error':err,'attempt':attempt};candidates.append(item)
                    if err<=.02 and v>=.60:accepted=item;break
                fallback=accepted is None
                if fallback:
                    eligible=[x for x in candidates if x['error']<=.02]
                    accepted=max(eligible,key=lambda x:x['iou']) if eligible else min(candidates,key=lambda x:(x['error'],-x['iou']))
                positions[cov0]=(s2,accepted,fallback,len(candidates))
            s2,accepted,fallback,attempts=positions[cov0]
            rows_for_setting={}
            for scene,shifts in [('S2',s2),('S3',accepted['shifts'])]:
                b,soft=expanded(field,cov0,seasons,shifts);actual=[float(b[q].mean()) for q in seasons]
                key=(sid,scene,cov0)
                if key not in asset_cache:
                    mp=out/'masks'/(f'{sid}_{scene}_'+hashlib.sha256(repr(cov0).encode()).hexdigest()[:10]+'.npz')
                    np.savez_compressed(mp,encoding='field-roll-v1',packed_binary=np.packbits(b.ravel()),
                        shifts=np.asarray(shifts,np.int16),seasons=np.asarray(seasons,np.int8),
                        sample_id=np.int64(sid),scene=scene,coverage=np.float64(cov0))
                    asset_cache[key]=(mp,sha(mp))
                mp,mhash=asset_cache[key];strength=LEVEL_PRESETS[lev]
                row={'sample_id':sid,'split':'validation','scene':scene,'stage':stage,'setting':setting,
                    'pair_id':pair_id,'seasons':';'.join(map(str,seasons)),'coverage_target':json.dumps([cov0,cov0]),
                    'coverage_actual':json.dumps(actual),'level':lev,'variant':'additive',
                    'cloud_strength':strength['cloud_strength'],'haze_strength':strength['haze_strength'],
                    'seed':derived(stage,'physical-degradation',sid),'base_geometry_sha256':digest_array(field),
                    'base_field_path':fp.relative_to(out).as_posix(),'base_field_file_sha256':fhash,
                    'mask_path':mp.relative_to(out).as_posix(),'mask_file_sha256':mhash,
                    'binary_sha256':digest_array(b),'soft_sha256':digest_array(soft),
                    'offsets':json.dumps(shifts),'actual_iou':mask_iou(b[seasons[0]],b[seasons[1]]),
                    'attempts':1 if scene=='S2' else attempts,'fallback':False if scene=='S2' else fallback,
                    'fallback_reason':'' if scene=='S2' or not fallback else 'max50_coverage_then_best_IoU',
                    'coverage_pass':max(abs(x-cov0) for x in actual)<=.02,
                    'iou_pass':True if scene=='S2' else accepted['iou']>=.60,
                    'geometric_iou_upper_bound':1.0,'rng_stream':f'{VERSION}|{stage}|validation|{SEED}|{sid}'}
                rows_for_setting[scene]=row
                if setting=='main':main.append(row);paired[scene].append(row)
                else:derived_rows.append(row)
            a,b=rows_for_setting['S2'],rows_for_setting['S3']
            paired_coverage=max(abs(x-y) for x,y in zip(json.loads(a['coverage_actual']),json.loads(b['coverage_actual'])))
            audit.append({'sample_id':sid,'pair_id':pair_id,'setting':setting,'S2_iou':a['actual_iou'],'S3_iou':b['actual_iou'],
                'S2_pass':a['coverage_pass'] and paired_coverage<=.02,
                'S3_pass':b['coverage_pass'] and b['iou_pass'] and paired_coverage<=.02,
                'paired_coverage_error':paired_coverage,'S2_fallback':False,'S3_fallback':b['fallback'],
                'coverage_error':max(abs(x-cov0) for x in json.loads(b['coverage_actual']))})
        # S0/S1 have their own entries and no paired ID; all models share them.
        field,fp,fhash=fields['single']
        for scene,seasons0,shifts in [('S0',[],[]),('S1',single,[(0,0)])]:
            b,soft=expanded(field,cov,seasons0,shifts)
            mp=out/'masks'/f'{sid}_{scene}.npz'
            np.savez_compressed(mp,encoding='field-roll-v1',packed_binary=np.packbits(b.ravel()),
                shifts=np.asarray(shifts,np.int16).reshape(-1,2),seasons=np.asarray(seasons0,np.int8),
                sample_id=np.int64(sid),scene=scene,coverage=np.float64(cov))
            strength=LEVEL_PRESETS[level]
            row={'sample_id':sid,'split':'validation','scene':scene,'stage':stage,'setting':'main','pair_id':'',
                'seasons':';'.join(map(str,seasons0)),'coverage_target':json.dumps([cov]*len(seasons0)),
                'coverage_actual':json.dumps([float(b[q].mean()) for q in seasons0]),'level':level,'variant':'additive',
                'cloud_strength':strength['cloud_strength'] if seasons0 else 0.0,'haze_strength':strength['haze_strength'] if seasons0 else 0.0,
                'seed':derived(stage,'single-degradation',sid),'base_geometry_sha256':digest_array(field),
                'base_field_path':fp.relative_to(out).as_posix(),'base_field_file_sha256':fhash,
                'mask_path':mp.relative_to(out).as_posix(),'mask_file_sha256':sha(mp),'binary_sha256':digest_array(b),
                'soft_sha256':digest_array(soft),'offsets':json.dumps(shifts),'actual_iou':0.0,'attempts':1,'fallback':False,
                'fallback_reason':'','coverage_pass':True,'iou_pass':True,'geometric_iou_upper_bound':1.0,
                'rng_stream':f'{VERSION}|{stage}|validation|{SEED}|{sid}'}
            main.append(row)
        if (n+1)%50==0:print(json.dumps({'generated_ids':n+1,'expected':500}),flush=True)
    main.sort(key=lambda r:(int(r['sample_id']),r['scene']))
    write_csv(out/'eval_manifest.csv',main)
    for s,rows in paired.items():write_csv(out/f'paired_manifest_{s}.csv',rows)
    for s in ['S0','S1']:write_csv(out/f'manifest_{s}.csv',[r for r in main if r['scene']==s])
    write_csv(out/'derived_manifest.csv',derived_rows);write_csv(out/'pair_audit_rows.csv',audit)
    summary={}
    for setting in sorted({r['setting'] for r in audit}):
        subset=[r for r in audit if r['setting']==setting]
        summary[setting]={'pairs':len(subset),'S2_pass_rate':sum(r['S2_pass'] for r in subset)/len(subset),
            'S3_pass_rate':sum(r['S3_pass'] for r in subset)/len(subset),'S3_fallbacks':sum(r['S3_fallback'] for r in subset),
            'S2_iou_distribution':describe([r['S2_iou'] for r in subset]),'S3_iou_distribution':describe([r['S3_iou'] for r in subset]),
            'max_coverage_error':max(r['coverage_error'] for r in subset),'max_paired_coverage_difference':max(r['paired_coverage_error'] for r in subset)}
    passed=all(x['S2_pass_rate']>=.95 and x['S3_pass_rate']>=.95 for x in summary.values())
    result={'version':VERSION,'stage':stage,'split':'validation','passed':passed,'samples':500,'main_rows':len(main),
        'derived_rows':len(derived_rows),'summary':summary,'mask_encoding':'field-roll-v1; binary and soft arrays reconstruct exactly and are hashed',
        'source_manifest':str(Path(data_manifest).resolve()),'source_manifest_sha256':sha(data_manifest),
        'numpy_version':np.__version__,'geometry':'shared synthetic field per sample; independent circular placements vs aligned placements; shape/area/strength fixed within each S2/S3 pair',
        'wrapping':'toroidal np.roll preserves mask area; recorded as a geometric simulation limitation',
        'source':'synthetic, not real cloud','normalization':'reflectance; no second /10000',
        'scope':'candidate existing500 validation; regenerate after finalP2 IDs freeze; not approved P2/full/test',
        'official_test_accessed':False,'labels_read':False,'seconds':time.time()-start}
    save_json(out/'audit.json',result)
    save_json(out/'SCHEMA.json',{'scenes':'S0/S1 separate; S2/S3 paired by stage:validation:sample_id',
        'coverage_tolerance':.02,'minimum_pass_rate':.95,'S3_iou_min':.60,'max_attempts':50,
        'S2_iou_cap':None,'failed_samples':'retain all fallback rows; never postfilter',
        'regions':'cloud=season union, noncloud=complement, unknown GT ignored only during evaluation',
        'NA':'zero GT support null; forest requires all three; macro over support>0; ddof=1 only with >=2 seeds',
        'derived_rules':'same pair_id, base field, seasons, physical seed; intensity uses fixedcov.4; coverage uses fixedmedium; strict .7heavy'})
    if not passed:raise RuntimeError('Pair audit failed; retain files, revise version before P2')
    print(json.dumps({'status':'PASS','main_rows':len(main),'derived_rows':len(derived_rows),'settings':len(summary)}),flush=True)
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--manifest',required=True);p.add_argument('--out',required=True);p.add_argument('--stage',required=True)
    a=p.parse_args();generate(a.manifest,a.out,a.stage)
