from pathlib import Path
import json,sys,shutil
HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE.parent/'server_data_17128'))
from server_access import run,upload
OUT=Path(r'G:\第一篇论文\29_不依赖组长的冻结准备_20261117_v1')
OUT.mkdir(exist_ok=False)
REMOTE='/root/autodl-tmp/paper1_forty_unet/ruan_delivery_20261117/freeze_unblocked_20261117_v1'
run('/root/miniconda3/bin/python -',('from pathlib import Path\np=Path('+repr(REMOTE)+')\nassert p.parent.is_dir()\np.mkdir(exist_ok=True)\n').encode())
script=HERE/'g_valid_reference_remote.py';shutil.copy2(script,OUT/script.name);upload(script,REMOTE+'/'+script.name)
spec=(OUT.parent/'28_高辉核对回复处理_20261117_v1/D_b8_t4_待高辉补跑规格.json').read_text(encoding='utf-8')
code=(HERE/'unblocked_remote_inventory.py').read_text().replace('json.loads(SPEC)','json.loads('+repr(spec)+')')
r=run('/root/miniconda3/bin/python -',code.encode());data=json.loads(r.stdout)
(OUT/'历史D源码及当前环境核验.json').write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf-8')
# Foreground managed SSH session is used by a separate command; this preparation does not launch a trainer.
print(json.dumps(dict(local=str(OUT),remote_script=REMOTE+'/'+script.name,
 historical_complete_roots=[v['root'] for v in data['candidate_source_roots'] if v['all_required_source_files_match']],
 environment=data['current_environment']),ensure_ascii=False))
