from pathlib import Path
import json,csv,statistics
R=Path('/root/autodl-tmp/paper1_forty_unet/results')
rows=[]
for root in [R/'P2_formal_validation_20261118_v1/main_four_scenes',R/'P2_formal_validation_supplement17_20261118_v1/main_four_scenes']:
 for p in root.glob('*/scene_metrics.csv'):
  with p.open(encoding='utf-8-sig',newline='') as f:rows.extend(list(csv.DictReader(f)))
lookup={(r['group'],int(r['train_seed']),r['scene'],r['region']):r for r in rows}
assert len(rows)==352
seeds=[20261113,20261114,20261115];out={}
for pair in [('B_ind','A'),('B_ind','G'),('B_ovl','B_ind'),('B_ovl','A'),('D','A'),('B_ind_D','B_ind'),('B_ovl_D','B_ovl')]:
 key='-'.join(pair);out[key]={}
 for scene in ['S0','S1','S2','S3']:
  arr=[(float(lookup[pair[0],s,scene,'whole']['forest_macro_f1'])-float(lookup[pair[1],s,scene,'whole']['forest_macro_f1']))*100 for s in seeds]
  out[key][scene]={'mean_forest_delta_pp':statistics.mean(arr),'std_pp':statistics.stdev(arr),'values':arr}
print(json.dumps({'main_rows':len(rows),'pair_forest_differences':out},ensure_ascii=False))
