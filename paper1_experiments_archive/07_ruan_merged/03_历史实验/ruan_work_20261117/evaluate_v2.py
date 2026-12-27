"""New strict fixed evaluator: 8 groups, four regions, NA, frozen paired masks.

This validation-only release does not unlock or read official test. Historical
v1 pilot outputs retain their original implementation and are never rewritten.
"""
import argparse,json,os,time
from pathlib import Path
import numpy as np
import torch
from common import sha,read_csv,write_csv,save_json,checked_file
from contracts_v2 import read_contract,validate_provenance,reject_duplicate_keys,load_prepared
from metrics_v2 import REGIONS,NAMES,score_regions,summarize
from scenes_v2 import load_scene_rows,load_masks,apply_scene,SCENES
from vendor.forest_unet import ForestUNet

def load_model(path,contract,contract_sha,device):
    saved=torch.load(path,map_location='cpu',weights_only=True)
    key=validate_provenance(saved,contract,contract_sha)
    state=saved['state_dict']
    if not isinstance(state,dict) or any(not torch.is_tensor(v) or not bool(torch.isfinite(v).all()) for v in state.values()):raise ValueError('Nonfinite or invalid checkpoint state')
    net=ForestUNet(**saved['model_config'])
    net.load_state_dict(state,strict=True);net.to(device);net.eval()
    return net,saved,key

def configure_runtime(device,threads):
    if threads<1:raise ValueError('threads must be positive')
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
    torch.set_num_threads(threads);torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.allow_tf32=False;torch.backends.cuda.matmul.allow_tf32=False
    if device.startswith('cuda') and not torch.cuda.is_available():raise ValueError('CUDA unavailable')

def evaluate(checkpoints,contract_path,out,device='cpu',threads=2):
    begin=time.perf_counter();configure_runtime(device,threads)
    contract,contract_sha,rows=read_contract(contract_path)
    items=[(str(Path(p).resolve()),*load_model(p,contract,contract_sha,device)) for p in checkpoints]
    reject_duplicate_keys([item[3] for item in items])
    out=Path(out).resolve()
    if out.exists():raise FileExistsError('Use a new output directory; no overwrite of old evaluation')
    data=contract['data'];val=[r for r in rows if r['split']=='validation'];ids={int(r['sample_id']) for r in val}
    index_rows=read_csv(data['index']);index={}
    for r in index_rows:
        key=(int(r['sample_id']),r['split'])
        if key in index:raise ValueError('Duplicate prepared index entry')
        index[key]=r
    if set(index)!={(int(r['sample_id']),r['split']) for r in rows}:raise ValueError('Prepared index differs from exact data list')
    scene_path=contract['scenes']['manifest']
    scene_names=tuple(contract['scenes'].get('scene_names',SCENES))
    if scene_names==('S0',) and not contract['stage'].startswith('s1'):raise ValueError('Clean-only is restricted to interface acceptance')
    scenes=load_scene_rows(scene_path,ids,contract['stage'],scene_names)
    # Validate every input file and every mask before creating output.
    samples={int(r['sample_id']):load_prepared(r,data['prepared_root'],index) for r in val}
    assets={}
    for row in scenes:
        key=(int(row['sample_id']),row['scene']);assets[key]=load_masks(row,scene_path)
    out.mkdir(parents=True)
    matrix_outputs=[]
    for checkpoint,net,saved,key in items:
        group,seed=key;run=out/(group+'_seed'+str(seed));(run/'predictions').mkdir(parents=True)
        before=sha(checkpoint);totals={s:{region:np.zeros((9,9),np.int64) for region in REGIONS} for s in scene_names}
        predictions=[]
        with torch.inference_mode():
            for row in scenes:
                sid=int(row['sample_id']);scene=row['scene'];x,y,valid=samples[sid]
                binary,soft=assets[(sid,scene)];affected=apply_scene(x,row,soft)
                tensor=torch.from_numpy(np.ascontiguousarray(affected.transpose(0,3,1,2).reshape(1,40,128,128))).to(device)
                logits=net(tensor)
                if tuple(logits.shape)!=(1,8,128,128) or not bool(torch.isfinite(logits).all()):raise ValueError('Invalid model logits')
                pred=(logits.argmax(1)[0].cpu().numpy()+1).astype(np.uint8)
                cms=score_regions(pred,y,binary)
                for region in REGIONS:totals[scene][region]+=cms[region]
                if not np.array_equal(cms['whole'],cms['cloud']+cms['noncloud']):raise AssertionError('Cloud/noncloud do not partition whole')
                path=run/'predictions'/(str(sid)+'_'+scene+'.npz')
                np.savez_compressed(path,pred_raw=pred,sample_id=np.int64(sid),scene=scene,
                                    group=group,train_seed=np.int64(seed),mask_file_sha256=row['mask_file_sha256'],pair_id=row['pair_id'])
                predictions.append({'sample_id':sid,'scene':scene,'prediction':path.relative_to(run).as_posix(),'sha256':sha(path)})
        scores=[];classes=[];cm_json={}
        for scene in scene_names:
            cm_json[scene]={}
            for region in REGIONS:
                cm=totals[scene][region];v=summarize(cm);cm_json[scene][region]=cm.tolist()
                scores.append({'group':group,'native_group':saved['provenance']['native_group'],
                    'training_variant':saved['provenance']['training_variant'],'train_seed':seed,'scene':scene,'region':region,
                    'n_samples':len(ids),'forest_macro_f1':v['forest_macro_f1'],'planted_f1':v['planted_f1'],
                    'macro_f1':v['macro_f1'],'miou':v['miou'],'valid_classes':v['valid_classes'],
                    'valid_pixels':v['valid_pixels'],'na_reason':v['na_reason']})
                for j,name in enumerate(NAMES):classes.append({'group':group,'train_seed':seed,'scene':scene,'region':region,
                    'class_id':j+1,'class_name':name,'f1':v['f1'][j],'iou':v['iou'][j],'support':v['support'][j]})
        if sha(checkpoint)!=before:raise ValueError('Checkpoint changed during evaluation')
        write_csv(run/'scene_metrics.csv',scores);write_csv(run/'per_class.csv',classes)
        write_csv(run/'prediction_manifest.csv',predictions);save_json(run/'confusion_matrices.json',cm_json)
        save_json(run/'metrics.json',{'group':group,'seed':seed,'units':'ratio_0_1',
            'scenes':{s:{r:summarize(totals[s][r]) for r in REGIONS} for s in scene_names}})
        provenance={'checkpoint':checkpoint,'checkpoint_sha256':before,'training_provenance':saved['provenance'],
                    'contract_sha256':contract_sha,'eval_manifest_sha256':contract['scenes']['manifest_sha256'],
                    'data_manifest_sha256':data['manifest_sha256'],'evaluator_version':contract['version'],
                    'stage':contract['stage'],'scope':contract['scope'],'checkpoint_epoch':int(saved['epoch']),
                    'units':'ratio_0_1','official_test_accessed':False,'scientific_result':False if contract['stage'].startswith('s1') else None,
                    'torch':str(torch.__version__),'device':device,'deterministic_algorithms':True,
                    'boundary':'4-neighbor valid GT transition pixels; 3x3 square dilation twice; exclude unknown dilation twice',
                    'predictions':len(predictions)}
        save_json(run/'provenance.json',provenance)
        matrix_outputs.append({'group':group,'seed':seed,'directory':str(run),'checkpoint_sha256':before,'predictions':len(predictions)})
    result={'status':'PASS','stage':contract['stage'],'contract_sha256':contract_sha,'runs':matrix_outputs,
            'official_test_accessed':False,'seconds':time.perf_counter()-begin,'training_performed_by_evaluator':False}
    save_json(out/'completion.json',result);return result

def main():
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',action='append',required=True)
    p.add_argument('--contract',required=True);p.add_argument('--out',required=True)
    p.add_argument('--device',default='cpu');p.add_argument('--threads',type=int,default=2)
    a=p.parse_args();print(json.dumps(evaluate(a.checkpoint,a.contract,a.out,a.device,a.threads),ensure_ascii=False))

if __name__=='__main__':main()
