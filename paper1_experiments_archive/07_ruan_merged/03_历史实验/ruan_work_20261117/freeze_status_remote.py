from pathlib import Path
import json
p=Path('/root/autodl-tmp/paper1_forty_unet/ruan_delivery_20261117/freeze_execution_20261117')
out={}
for n in ['progress.json','failure.json','completion.json']:
 if (p/n).exists():out[n]=json.loads((p/n).read_text())
for g in ['G','B_mul']:
 h=p/'runs'/g/'history.json'
 if h.exists():
  v=json.loads(h.read_text());out[g+'_history_type']=type(v).__name__;out[g+'_history_count']=len(v);out[g+'_last']=v[-1] if isinstance(v,list) else list(v)[-4:]
print(json.dumps(out))
