from pathlib import Path
import json,hashlib,sys,csv
import numpy as np
import torch
ROOT=Path('/root/autodl-tmp/paper1_forty_unet/ruan_delivery_20261117');TASK=ROOT/'task03_real_interface'
sys.path.insert(0,str(ROOT/'task01_evaluator_v2/code'))
from common import sha,read_csv,save_json
from metrics_v2 import boundary_band
torch.set_num_threads(2)
done=json.loads((TASK/'completion.json').read_text());checks=[];trunks=[]
DATA=Path('/root/autodl-tmp/paper1_forty_unet/data/forty_train500_val500_v1_0_20261115/prepared/validation')
for train in done['training']:
    group=train['group'];checkpoint=Path(train['best'])
    if sha(checkpoint)!=train['best_sha256']:raise ValueError('Weight hash mismatch')
    ck=torch.load(checkpoint,map_location='cpu',weights_only=True)
    if ck['epoch']!=1 or ck['model_config']['use_edge'] is not False:raise ValueError('Wrong interface training')
    trunks.append(ck['provenance']['initial_trunk_sha256'])
    out=TASK/'fixed_evaluation_clean'/(group+'_seed20261113')
    recorded=json.loads((out/'confusion_matrices.json').read_text())
    metrics=json.loads((out/'metrics.json').read_text())
    full=np.zeros((9,9),np.int64);boundary=full.copy();n=0
    for row in read_csv(out/'prediction_manifest.csv'):
        path=out/row['prediction']
        if sha(path)!=row['sha256']:raise ValueError('Prediction hash mismatch')
        with np.load(path,allow_pickle=False) as z:pred=z['pred_raw'];sid=int(z['sample_id'])
        with np.load(DATA/(str(sid)+'.npz'),allow_pickle=False) as z:y=z['labels']
        keep=y!=0
        full+=np.bincount(9*y[keep].astype(np.int64)+pred[keep],minlength=81).reshape(9,9)
        band=boundary_band(y);boundary+=np.bincount(9*y[band].astype(np.int64)+pred[band],minlength=81).reshape(9,9)
        n+=1
    if n!=500 or not np.array_equal(full,np.asarray(recorded['S0']['whole'])) or not np.array_equal(boundary,np.asarray(recorded['S0']['boundary'])):raise ValueError('CM recount mismatch')
    if not np.array_equal(full,np.asarray(recorded['S0']['noncloud'])) or np.asarray(recorded['S0']['cloud']).sum()!=0:raise ValueError('S0 cloud region wrong')
    cloud=metrics['scenes']['S0']['cloud']
    if cloud['forest_macro_f1'] is not None or cloud['valid_classes']!=0 or cloud['f1']!=[None]*8:raise ValueError('Empty-region NA failed')
    a=full.astype(np.float64);tp=np.diag(a)[1:];sup=a[1:].sum(1);pr=a[:,1:].sum(0)
    f1=np.where(sup>0,2*tp/np.maximum(sup+pr,1),np.nan)
    value=float(f1[:3].mean()) if (sup[:3]>0).all() else None
    if abs(value-metrics['scenes']['S0']['whole']['forest_macro_f1'])>1e-14:raise ValueError('Metric recount mismatch')
    checks.append({'group':group,'checkpoint_epoch':1,'prediction_files_hashed_and_recounted':n,
                   'whole_boundary_CM_exact':True,'S0_cloud_empty_NA_correct':True,
                   'forest_macro_f1_recount_exact':True,'checkpoint_sha256':train['best_sha256']})
if len(set(trunks))!=1:raise ValueError('Same-seed no-edge initial trunks differ')
result={'status':'PASS','checks':checks,'same_seed_no_edge_initialization_exact':True,
        'acceptance_scope':'500+500 real data, 1epoch G/B_mul, S0 fixed-entry loading/inference; nonempty regions tested in task02',
        'not_100_epoch_acceptance':True,'not_P2':True,'official_test_accessed':False}
save_json(TASK/'independent_verification.json',result);print(json.dumps(result))
