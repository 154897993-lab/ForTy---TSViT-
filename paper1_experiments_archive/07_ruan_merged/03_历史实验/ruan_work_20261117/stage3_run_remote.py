from pathlib import Path
import os,subprocess,json,sys,time
ROOT=Path('/root/autodl-tmp/paper1_forty_unet/ruan_delivery_20261117')
TASK=ROOT/'task03_real_interface';TRAIN=ROOT/'training_494ebd3';CODE=ROOT/'task01_evaluator_v2/code'
sys.path.insert(0,str(CODE));from common import sha,save_json

def main():
    env=os.environ.copy();env.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='4',MKL_NUM_THREADS='4')
    commands=[];started=time.time()
    for group in ['G','B_mul']:
        config=TASK/'configs'/(group+'.interface.json');out=TASK/'training_runs'/group
        cmd=['/root/miniconda3/bin/python','-u',str(TRAIN/'train.py'),'--config',str(config),'--group',group,
             '--seed','20261113','--output',str(out),'--device','cuda','--stop-after-epoch','1']
        log=TASK/(group+'_train.log')
        if not (out/'last.pt').exists():
            if out.exists():raise RuntimeError('Partial training run exists; inspect and resume with the same config')
            with log.open('w') as f:
                code=subprocess.call(cmd,cwd=TRAIN,env=env,stdout=f,stderr=subprocess.STDOUT)
            if code:raise RuntimeError(group+' training failed; see '+str(log))
        commands.append({'group':group,'command':cmd,'config_sha256':sha(config),'best':str(out/'best.pt'),
                         'last':str(out/'last.pt'),'best_sha256':sha(out/'best.pt'),'last_sha256':sha(out/'last.pt')})
        print(json.dumps({'group':group,'training_status':'ONE_EPOCH_COMPLETE'}),flush=True)
    out=TASK/'fixed_evaluation_clean'
    cmd=['/root/miniconda3/bin/python',str(CODE/'evaluate_v2.py'),'--contract',str(ROOT/'task01_evaluator_v2/eval_contract.json'),
         '--checkpoint',commands[0]['best'],'--checkpoint',commands[1]['best'],'--out',str(out),'--device','cuda','--threads','2']
    if not (out/'completion.json').exists():
        if out.exists():raise RuntimeError('Partial eval directory exists; retain it and use a new versioned output')
        with (TASK/'fixed_evaluation.log').open('w') as f:
            code=subprocess.call(cmd,cwd=CODE,env=env,stdout=f,stderr=subprocess.STDOUT)
        if code:raise RuntimeError('Fixed evaluator failed; see fixed_evaluation.log')
    accepted=json.loads((out/'completion.json').read_text())
    result={'status':'S1_CLEAN_INTERFACE_ACCEPTED','training':commands,'evaluation_command':cmd,'evaluation':accepted,
            'real_train':500,'real_validation':500,'epochs_completed_per_group':1,
            'not_100_epoch_acceptance':True,'not_P2':True,'not_scientific_result':True,
            'cloud_region_on_S0':'empty as intended, returns NA; nonempty cases verified by task02 software tests',
            'official_test_accessed':False,'elapsed_seconds':time.time()-started}
    save_json(TASK/'completion.json',result);print(json.dumps(result),flush=True)

if __name__=='__main__':main()
