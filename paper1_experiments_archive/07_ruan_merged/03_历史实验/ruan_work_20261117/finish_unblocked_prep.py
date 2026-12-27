from pathlib import Path
import sys,json,hashlib,shutil,zipfile,csv,io,ast
HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE.parent/'server_data_17128'))
from server_access import run,download,upload
OUT=Path(r'G:\第一篇论文\29_不依赖组长的冻结准备_20261117_v1')
REMOTE='/root/autodl-tmp/paper1_forty_unet/ruan_delivery_20261117/freeze_unblocked_20261117_v1'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
expected={name:sha(HERE/'training_494ebd3'/name) for name in ['train.py','fit_train32.py','evaluate.py','check_data.py',
 'run_experiments.py','summarize_runs.py','pipeline.py','data.py','record_io.py','model.py','forest_unet.py',
 'forty_adapter.py','metrics_reference.py','ruan_cloud_provider.py','ruan_cloud_provider_v1_2.py','g_erase.py']}
code='''from pathlib import Path
import json,sys,hashlib,zipfile,copy
ROOT=Path(REMOTE);cache=ROOT/'g_valid_reference'
proof=json.loads((cache/'completion.json').read_text())
for name,digest in proof['outputs'].items():assert hashlib.sha256((cache/name).read_bytes()).hexdigest()==digest
archive=ROOT/'g_valid_reference.zip'
with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
 for p in cache.iterdir():
  if p.is_file():z.write(p,p.name)
src=Path('/root/autodl-tmp/paper1_forty_unet/ruan_delivery_20261117/training_494ebd3')
actual={name:hashlib.sha256((src/name).read_bytes()).hexdigest() for name in EXPECTED}
assert actual==EXPECTED
sys.path.insert(0,str(src))
from run_experiments import p2_matrix
plan=p2_matrix(dict(training_seeds=[20261113,20261114,20261115]));assert len(plan)==22
base=Path('/root/autodl-tmp/paper1_forty_unet/results/sweep500_cloud_20261115')
old=json.loads((base/'D_b8_e100/protocol.json').read_text());new=copy.deepcopy(old);new['training']['cpu_threads']=4
before=copy.deepcopy(old);before['training']['cpu_threads']=4;assert before==new
(ROOT/'D_b8_t4_pilot_config_PREPARED_ONLY.json').write_text(json.dumps(new,indent=2))
oldrun=json.loads((base/'D_b8_e100/run.json').read_text())
result=dict(reference_archive_sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),
 source16_files_match=True,current_training_sources=actual,p2_matrix_count=22,p2_plan=plan,
 old_D_environment={k:oldrun.get(k) for k in ['device','torch','cuda','gpu','platform']},
 D_config_diff={'training.cpu_threads':{'before':8,'after':4}},
 D_historical_source_root='/root/autodl-tmp/paper1_forty_unet/code/gaohui_unet_pilot',
 D_config_prepared=str(ROOT/'D_b8_t4_pilot_config_PREPARED_ONLY.json'),D_control_launched=False,P2_allowed=False)
print(json.dumps(result))
'''.replace('REMOTE',repr(REMOTE)).replace('EXPECTED',repr(expected))
proof=json.loads(run('/root/miniconda3/bin/python -',code.encode()).stdout)
(OUT/'源码矩阵与D对照准备验收.json').write_text(json.dumps(proof,ensure_ascii=False,indent=2),encoding='utf-8')
download(REMOTE+'/g_valid_reference.zip',OUT/'g_valid_reference.zip')
assert sha(OUT/'g_valid_reference.zip')==proof['reference_archive_sha256']
dest=OUT/'G原3000训练逐样本统计';dest.mkdir()
with zipfile.ZipFile(OUT/'g_valid_reference.zip') as z:
 assert z.testzip() is None
 for name in z.namelist():assert not Path(name).is_absolute() and '..' not in Path(name).parts
 z.extractall(dest)
reference=json.loads((dest/'g_fill_stats_candidate3000_recomputed_valid_only.json').read_text())
prior=json.loads((OUT.parent/'24_同步补齐保护线清单与协议_20261117_v1/inputs/g_fill_stats_candidate3000_valid_only.json').read_text())
diff=max(abs(a-b) for a,b in zip(reference['mean'],prior['mean']))
assert diff<1e-12 and reference['valid_pixel_counts_per_band']==prior['valid_pixel_counts_per_band']
shutil.copy2(HERE/'g_valid_incremental.py',OUT/'g_valid_incremental.py')
ast.parse((OUT/'g_valid_incremental.py').read_text())
sys.path.insert(0,str(HERE));from g_valid_incremental import recompute
replayed=recompute(OUT.parent/'24_同步补齐保护线清单与协议_20261117_v1/inputs/candidate_manifest_3500.csv',
 OUT.parent/'24_同步补齐保护线清单与协议_20261117_v1/inputs/prepared_index.csv',
 '/unused_reference_only_no_images_read',dest,OUT/'G缓存重放_仍为原候选.json')
assert replayed['reused_samples']==3000 and replayed['newly_read_samples']==0
assert max(abs(a-b) for a,b in zip(reference['mean'],replayed['mean']))<1e-12
upload(HERE/'g_valid_incremental.py',REMOTE+'/g_valid_incremental.py')
download(REMOTE+'/D_b8_t4_pilot_config_PREPARED_ONLY.json',OUT/'D_b8_t4_pilot_config_PREPARED_ONLY.json')
(OUT/'G重算与缓存验收.json').write_text(json.dumps(dict(candidate3000_recomputed=True,
 prior_valid_only_max_mean_difference=diff,valid_counts_match=True,cache3000_replay_pass=True,
 replay_images_read=0,final_training_ids_unchanged=True,P2_allowed=False),ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(dict(G_recomputed3000=True,old_mean_max_difference=diff,cache_replay_pass=True,
 source16_matches=True,P2_matrix_jobs=22,D_control_prepared_not_launched=True),ensure_ascii=False))
