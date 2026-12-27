from pathlib import Path
import json,subprocess
p=Path('/root/autodl-tmp/paper1_forty_unet/ruan_delivery_20261117/task03_real_interface')
out={}
for name in ['driver.log','G_train.log','B_mul_train.log','fixed_evaluation.log']:
 f=p/name
 if f.exists():out[name]=f.read_text(errors='replace').splitlines()[-5:]
for name in ['training_runs/G/last.pt','training_runs/B_mul/last.pt','completion.json']:
 f=p/name
 if f.exists():out[name]={'bytes':f.stat().st_size}
if (p/'completion.json').exists():out['completion']=json.loads((p/'completion.json').read_text())
print(json.dumps(out,ensure_ascii=False))
