from pathlib import Path
import csv,math,json
P=Path(__file__).parent/'36_P2全22项统一评估与交接_20261118_v1'
def read(name):
 with (P/name).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
rows=read('01_22项逐种子全部场景指标.csv');diff=read('05_同种子配对差值_百分点.csv');stats=read('06_配对差三种子统计_百分点.csv')
lookup={(r['group'],int(r['train_seed']),r['setting'],r['scene'],r['region']):r for r in rows}
assert len(lookup)==1584
for row in diff:
 left,right=row['comparison'].split('-');seed=int(row['seed']);key=(seed,row['setting'],row['scene'],row['region']);a=lookup[(left,*key)][row['metric']];b=lookup[(right,*key)][row['metric']]
 if a=='' or b=='':assert row['delta_pp']==''
 else:assert abs((float(a)-float(b))*100-float(row['delta_pp']))<1e-12
for row in stats:
 vals=[float(row[k]) for k in ['seed13_pp','seed14_pp','seed15_pp'] if row[k]!='']
 if not vals:assert row['mean_pp']=='' and row['std_ddof1_pp']=='';continue
 mean=sum(vals)/len(vals);assert abs(mean-float(row['mean_pp']))<1e-12
 if len(vals)>1:
  sd=math.sqrt(sum((v-mean)**2 for v in vals)/(len(vals)-1));assert abs(sd-float(row['std_ddof1_pp']))<1e-12
 else:assert row['std_ddof1_pp']==''
assert {(r['group'],int(r['train_seed'])) for r in rows if r['group']=='B_mul'}=={('B_mul',20261113)}
result={'status':'PASS','unique_metric_rows':len(rows),'paired_differences_checked':len(diff),'paired_summary_rows_checked':len(stats),'B_mul_no_extra_seeds':True,'std_implementation':'separate sum-of-squares n-1 calculation','max_allowed_roundoff':1e-12}
(Path(__file__).parent/'36_统计独立算式复核.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8');print(json.dumps(result,ensure_ascii=False))
