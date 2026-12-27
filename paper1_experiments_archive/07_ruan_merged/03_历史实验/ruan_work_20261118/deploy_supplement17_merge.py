from pathlib import Path
import sys,base64,json,hashlib,ast
sys.path.insert(0,str(Path(__file__).parent));import s3_server_gateway as s
base=Path(__file__).parent;script=base/'merge_supplement17_remote.py';ast.parse(script.read_text(encoding='utf-8'))
plan_source=Path(r'C:\Users\86187\xwechat_files\wxid_vnvk5uuagjwi22_644b\msg\file\2026-11\11.16AI Earth-X 森林 第一篇论文实验方案_最终版_20261116(2).md')
rules={'source_filename':plan_source.name,'source_sha256':hashlib.sha256(plan_source.read_bytes()).hexdigest(),'source_sections':['2.4 P2验收门槛','2.5 决策点1'],'source_excerpt':'\n'.join(plan_source.read_text(encoding='utf-8-sig').splitlines()[246:284]),'mean_thresholds_use_unrounded_percentage_point_differences':True,'sample_std_ddof':1,'zero_difference':'neutral','required_seeds':[20261113,20261114,20261115],'B_mul_seed_only':20261113,'D_standalone_scenario':'S0, as previously confirmed by Ruan; latest Gaohui handoff wording still pending joint alignment','official_test_allowed':False,'full_experiment_auto_start':False}
code64=base64.b64encode(script.read_bytes()).decode()
watch='''from pathlib import Path
import json,subprocess,time,sys
t=Path('/root/autodl-tmp/paper1_forty_unet/ruan_delivery_20261117/s3_supplement17_20261118_v1')
for attempt in range(1440):
 state=json.loads((t/'progress.json').read_text())['status']
 if state=='COMPLETED':sys.exit(subprocess.call(['/root/miniconda3/bin/python',str(t/'merge_supplement17.py')]))
 if state=='FAILED':raise RuntimeError('Supplemental evaluation failed; do not publish merged results')
 time.sleep(5)
raise TimeoutError('No supplemental completion within 2 hours')
'''
watch64=base64.b64encode(watch.encode()).decode()
payload=f'''from pathlib import Path
import base64,json,subprocess
t=Path('/root/autodl-tmp/paper1_forty_unet/ruan_delivery_20261117/s3_supplement17_20261118_v1')
p=t/'merge_supplement17.py';assert not p.exists();p.write_bytes(base64.b64decode({code64!r}))
(t/'analysis_rules.json').write_text({json.dumps(rules,ensure_ascii=False,indent=2)!r}+'\\n',encoding='utf-8')
w=t/'merge_after_evaluation.py';w.write_bytes(base64.b64decode({watch64!r}))
with (t/'merge.log').open('wb') as f:
 proc=subprocess.Popen(['/root/miniconda3/bin/python',str(w)],stdout=f,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True)
print(json.dumps({{'status':'MERGE_QUEUED_AFTER_EVALUATION','pid':proc.pid}}))
'''
r=s.run('/root/miniconda3/bin/python -',payload.encode(),False);out=base/'35_高辉S3接收与17项补评_20261118_v1';(out/'merge_launch.stdout').write_bytes(r.stdout);(out/'merge_launch.stderr').write_bytes(r.stderr);print(r.stdout.decode());print(r.stderr.decode());raise SystemExit(r.returncode)
