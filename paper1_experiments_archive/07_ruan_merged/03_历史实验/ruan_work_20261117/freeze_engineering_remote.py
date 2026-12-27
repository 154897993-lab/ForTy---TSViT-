from pathlib import Path
import json,hashlib,os,subprocess,sys,time,shutil
R=Path('/root/autodl-tmp/paper1_forty_unet/ruan_delivery_20261117');T=R/'freeze_execution_20261117';TRAIN=R/'training_494ebd3'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,o):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(o,ensure_ascii=False,indent=2,allow_nan=False))
def main():
 T.mkdir(exist_ok=True)
 if not (T/'code').exists():shutil.copytree(R/'task04_paired/code',T/'code',ignore=shutil.ignore_patterns('__pycache__'))
 contract=json.loads((R/'task01_evaluator_v2/eval_contract.json').read_text())
 contract['scope']='S1_REAL500_ENGINEERING_100EPOCH_NOT_P2'
 contract['runtime_configs']={g:str(T/'configs'/(g+'.json')) for g in ['G','B_mul']}
 contract['evaluation_limits']='100epoch engineering on existing500+500, S0 selection; separate four-scene verification; not P2'
 cp=T/'engineering_contract.json'
 if not cp.exists():save(cp,contract)
 for g in ['G','B_mul']:
  p=T/'configs'/(g+'.json')
  if not p.exists():
   cfg=json.loads((R/'task03_real_interface/configs'/(g+'.interface.json')).read_text())
   cfg['version']='S1_REAL500_ENGINEERING100_20261117';cfg.pop('interface_only',None)
   cfg['engineering_only']={'real_samples':True,'epochs':100,'not_P2':True}
   cfg['delivery']['protocol']=str(cp);cfg['delivery']['scope']=contract['scope'];save(p,cfg)
 env={**os.environ,'OMP_NUM_THREADS':'4','OPENBLAS_NUM_THREADS':'1','MKL_NUM_THREADS':'4'}
 commands=[]
 for g in ['G','B_mul']:
  out=T/'runs'/g
  cmd=[sys.executable,'-u',str(TRAIN/'train.py'),'--config',str(T/'configs'/(g+'.json')),'--group',g,'--seed','20261113','--output',str(out),'--device','cuda']
  if out.exists():raise RuntimeError('Existing run: inspect history and resume explicitly, do not overwrite')
  save(T/'progress.json',{'stage':'training','group':g,'epochs_expected':100,'time':time.time()})
  with (T/(g+'_training.log')).open('w') as f:rc=subprocess.call(cmd,cwd=TRAIN,env=env,stdout=f,stderr=subprocess.STDOUT)
  if rc:raise RuntimeError(g+' training failed')
  commands.append({'group':g,'command':cmd,'best_sha256':sha(out/'best.pt'),'last_sha256':sha(out/'last.pt')})
 ev=json.loads((R/'task04_paired/eval_contract.json').read_text())
 ev['training_delivery']={'path':str(cp),'sha256':sha(cp)}
 ev['runtime_configs']=contract['runtime_configs'];ev['scope']='S1_ENGINEERING100_FOUR_SCENE_CHECK_NOT_P2'
 ep=T/'four_scene_contract.json';save(ep,ev)
 cmd=[sys.executable,str(R/'task04_paired/code/evaluate_v2.py'),'--contract',str(ep),'--checkpoint',str(T/'runs/G/best.pt'),'--checkpoint',str(T/'runs/B_mul/best.pt'),'--out',str(T/'four_scene_evaluation'),'--device','cuda','--threads','2']
 with (T/'evaluation.log').open('w') as f:rc=subprocess.call(cmd,cwd=R/'task04_paired/code',env=env,stdout=f,stderr=subprocess.STDOUT)
 if rc:raise RuntimeError('Four-scene engineering evaluation failed; inspect contract linkage')
 save(T/'completion.json',{'status':'ENGINEERING100_TRAIN_AND_FOUR_SCENE_EVAL_FINISHED_NEEDS_INDEPENDENT_REVIEW','training':commands,'formal_P2_frozen':False,'test_accessed':False})
if __name__=='__main__':
 try:main()
 except Exception as e:save(T/'failure.json',{'error':repr(e),'time':time.time()});raise
