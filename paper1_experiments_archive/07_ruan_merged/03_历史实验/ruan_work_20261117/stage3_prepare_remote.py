"""Prepare explicit S1 real-data, clean-only interface contracts (not P2)."""
from pathlib import Path
import csv,hashlib,io,json,sys
import numpy as np

ROOT=Path('/root/autodl-tmp/paper1_forty_unet/ruan_delivery_20261117')
TASK=ROOT/'task03_real_interface'
CODE=ROOT/'task01_evaluator_v2/code'
TRAIN=ROOT/'training_494ebd3'
DATA=Path('/root/autodl-tmp/paper1_forty_unet/data/forty_train500_val500_v1_0_20261115')
sys.path.insert(0,str(CODE))
from common import sha,read_csv,write_csv,save_json,manifest
from contracts_v2 import VERSION,TRAINING_FILES

def main():
    if (TASK/'prepared_receipt.json').exists():
        print((TASK/'prepared_receipt.json').read_text());return
    TASK.mkdir(parents=True,exist_ok=True);(TASK/'configs').mkdir(exist_ok=True)
    data_manifest=DATA/'02_固定清单/manifest_train500_validation500_v0.2.csv'
    rows=manifest(data_manifest);train=[r for r in rows if r['split']=='train'];val=[r for r in rows if r['split']=='validation']
    if len(train)!=500 or len(val)!=500:raise ValueError('Need exact existing 500+500')
    index_path=DATA/'prepared/index.csv';index={(int(r['sample_id']),r['split']):r for r in read_csv(index_path)}
    if set(index)!={(int(r['sample_id']),r['split']) for r in rows}:raise ValueError('Original prepared index not exact 1000 samples')
    means=np.zeros(10,np.float64);counts=np.zeros(10,np.int64)
    for row in train:
        sid=row['sample_id'];p=DATA/'prepared/train'/(sid+'.npz')
        if sha(p)!=index[(int(sid),'train')]['sha256']:raise ValueError('Prepared train hash changed')
        with np.load(p,allow_pickle=False) as z:
            if str(z['unit'])!='reflectance' or int(z['scale_applied'])!=10000:raise ValueError('Double normalization risk')
            x=z['s2'];m=z['valid_mask'].astype(bool)
            means+=np.where(m,x,0).reshape(-1,10).sum(0,dtype=np.float64)
            counts+=m.reshape(-1,10).sum(0,dtype=np.int64)
    if np.any(counts<=0):raise ValueError('Empty valid optical band')
    fill=TASK/'g_fill_stats_train500_valid_only.json'
    bands=['B2','B3','B4','B5','B6','B7','B8','B8A','B11','B12']
    save_json(fill,{'version':'g-fill-stats-v1.0','bands':bands,'mean':(means/counts).tolist(),
        'sample_count':500,'pixel_count':500*4*128*128,'valid_pixel_counts_per_band':counts.tolist(),
        'source':'current_training_manifest_only','manifest_sha256':sha(data_manifest),'split':'train',
        'train_ids_sha256':hashlib.sha256('\n'.join(sorted(r['sample_id'] for r in train)).encode()).hexdigest(),
        'definition':'four-season per-band mean over original valid optical pixels only; unknown semantic labels are retained; validation excluded; reflectance already divided once by10000',
        'statistic_implementation':'ruan-valid-optical-mean-v1.0','purpose':'S1 interface only; recompute for final3000/full training'})
    scene_dir=TASK/'s0_interface_scenes';(scene_dir/'masks').mkdir(parents=True,exist_ok=True)
    scene_rows=[]
    for row in val:
        sid=int(row['sample_id']);p=scene_dir/'masks'/(str(sid)+'_S0.npz')
        np.savez_compressed(p,binary=np.zeros((4,128,128),bool),soft=np.zeros((4,128,128),np.float32),sample_id=np.int64(sid),scene='S0')
        scene_rows.append({'sample_id':sid,'split':'validation','scene':'S0','stage':'s1_interface500',
            'seasons':'','coverage_target':'[]','level':'medium','variant':'additive','cloud_strength':0.0,'haze_strength':0.0,
            'pair_id':'','seed':20261116,'base_geometry_sha256':'0'*64,'mask_path':p.relative_to(scene_dir).as_posix(),'mask_file_sha256':sha(p)})
    write_csv(scene_dir/'eval_manifest.csv',scene_rows)
    save_json(scene_dir/'audit.json',{'passed':True,'scope':'S1 clean-only interface; not the new P2 paired protocol',
        'samples':500,'rows':500,'all_masks_empty':True,'S2_S3_paired_audit':'not_applicable_clean_interface','official_test_accessed':False})
    cfg_paths={g:str(TASK/'configs'/('G.interface.json' if g=='G' else 'B_mul.interface.json')) for g in ['G','B_mul']}
    hashes={p.relative_to(TRAIN).as_posix():sha(p) for p in sorted(TRAIN.rglob('*')) if p.is_file() and '__pycache__' not in p.parts}
    evaluator_sources={p.relative_to(CODE).as_posix():sha(p) for p in sorted(CODE.rglob('*.py'))}
    contract={'version':VERSION,'frozen':True,'scope':'S1_REAL500_INTERFACE_ONLY_NOT_P2','stage':'s1_interface500',
        'split':'validation','official_test_allowed':False,'training_seeds':[20261113],
        'training_source_root':str(TRAIN),'training_sources':hashes,'evaluator_sources':evaluator_sources,
        'data':{'manifest':str(data_manifest),'manifest_sha256':sha(data_manifest),'counts':{'train':500,'validation':500},
                'prepared_root':str(DATA/'prepared'),'index':str(index_path),'index_sha256':sha(index_path),'divisor':1.0,'unit':'reflectance'},
        'scenes':{'manifest':str(scene_dir/'eval_manifest.csv'),'manifest_sha256':sha(scene_dir/'eval_manifest.csv'),
                  'audit':str(scene_dir/'audit.json'),'audit_sha256':sha(scene_dir/'audit.json'),'scene_names':['S0']},
        'g_fill_stats':{'path':str(fill),'sha256':sha(fill)},'runtime_configs':cfg_paths,
        'evaluation_limits':'S0 only for one-epoch interface. Four-scene and nonempty-cloud numeric tests are separate; not 500+500/100epoch acceptance.'}
    contract_path=ROOT/'task01_evaluator_v2/eval_contract.json';save_json(contract_path,contract)
    cfg=json.loads((TRAIN/'configs/protocol.s1_interface.example.json').read_text())
    cfg.update(version='S1_REAL500_G_BMUL_INTERFACE_1EPOCH_STOP_20261117',frozen=True,purpose='synthetic')
    cfg['data'].update(root=str(DATA/'prepared'),manifest=str(data_manifest),manifest_sha256=sha(data_manifest),
                       index_sha256=sha(index_path),divisor=1.0,limits={},cache_samples=True)
    cfg['g'].update(fill_stats=str(fill),fill_stats_sha256=sha(fill))
    cfg['clouds']['sha256']=sha(TRAIN/'ruan_cloud_provider_v1_2.py')
    cfg['evaluation']['manifest_sha256']=sha(scene_dir/'eval_manifest.csv')
    cfg['delivery']={'protocol':str(contract_path),'scope':contract['scope'],'eval_manifest':str(scene_dir/'eval_manifest.csv'),
        'engine_source':str(TRAIN/'ruan_vendor/vendor/cloud_haze.py'),'training_cloud_source':str(TRAIN/'ruan_vendor/src/training_clouds.py')}
    cfg['interface_only']={'real_train_samples':500,'real_validation_samples':500,'stop_after_epoch':1,
                           'not_100_epoch_acceptance':True,'not_P2':True,'not_scientific_result':True}
    for g,path in cfg_paths.items():save_json(path,cfg)
    receipt={'status':'PREPARED','data_counts':{'train':500,'validation':500},'contract':str(contract_path),
             'contract_sha256':sha(contract_path),'g_fill_stats':str(fill),'g_fill_stats_sha256':sha(fill),
             'configs':{g:{'path':p,'sha256':sha(p)} for g,p in cfg_paths.items()},'training_source_commit':'494ebd32aa07a2c527bfa1bb80ff0cb306b5c7f0'}
    save_json(TASK/'prepared_receipt.json',receipt);print(json.dumps(receipt))

if __name__=='__main__':main()
