from pathlib import Path
import json
p=Path('/root/autodl-tmp/paper1_forty_unet/ruan_delivery_20261117/freeze_execution_20261117/population_sources')
v=json.loads((p/'dataset_info.json').read_text());out=[]
for s in v['splits']:
 if s.get('name') not in ['train','validation']:continue
 out.append(s)
print(json.dumps({'train_validation_metadata':out,'listed_objects':json.loads((p/'small_objects.json').read_text())},ensure_ascii=False))
