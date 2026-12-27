from pathlib import Path
import base64,sys,json,hashlib
sys.path.insert(0,str(Path(__file__).parent));import s3_server_gateway as s
worker=Path(__file__).parent/'supplement17_worker.py';encoded=base64.b64encode(worker.read_bytes()).decode();h=hashlib.sha256(worker.read_bytes()).hexdigest()
code=f'''from pathlib import Path
import base64,json,subprocess,hashlib,shutil
t=Path('/root/autodl-tmp/paper1_forty_unet/ruan_delivery_20261117/s3_supplement17_20261118_v1')
assert json.loads((t/'preflight.json').read_text())['status']=='PASS'
p=t/'supplement17_worker.py';assert not p.exists(),'Never duplicate a launched job';p.write_bytes(base64.b64decode({encoded!r}));assert hashlib.sha256(p.read_bytes()).hexdigest()=={h!r}
assert shutil.disk_usage(t).free>4*1024**3,'Insufficient output space'
profile={{'driver_sha256':{h!r},'main_contract_sha256':'1ac97baa8e5e6884ddfbc7be05be85989cfd8f2bf00bde59a5af5dfb8f126840','derived_contract_sha256':'57d14a8660a6b2302fd59b84fd813bc93423c738721ede23740c10a5bfecc418','inference_batch':1,'threads':1,'scope':'17 supplementary model-seed items; validation only','metrics_model_engine_scene_sources_changed':False,'reuse':'share identical degraded input and region masks; exact-input deduplication only; verify 32 prior predictions first','official_test_allowed':False}}
(t/'execution_profile.json').write_text(json.dumps(profile,ensure_ascii=False,indent=2)+'\\n',encoding='utf-8')
with (t/'worker.log').open('wb') as f:
 proc=subprocess.Popen(['/root/miniconda3/bin/python',str(p)],stdout=f,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True)
print(json.dumps({{'status':'LAUNCHED','pid':proc.pid,'task':str(t),'driver_sha256':{h!r}}}))
'''
r=s.run('/root/miniconda3/bin/python -',code.encode(),False);out=Path(__file__).parent/'35_高辉S3接收与17项补评_20261118_v1';(out/'launch.stdout').write_bytes(r.stdout);(out/'launch.stderr').write_bytes(r.stderr);print(r.stdout.decode());print(r.stderr.decode());raise SystemExit(r.returncode)
