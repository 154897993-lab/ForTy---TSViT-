"""Extract only metadata and count checks for the figure cases, without predictions."""
import csv,io,zipfile,hashlib,json,gzip
from pathlib import Path
from datetime import datetime
P=Path(__file__).resolve().parent
H=lambda x:hashlib.sha256(x).hexdigest()
def write(n,data):(P/n).write_text(json.dumps(data,ensure_ascii=False,indent=1),'utf-8')
def local(f):return json.loads(Path(f).read_text('utf-8-sig'))
us=Path('output/Paper2_Start/02_US')
files={}
U='external-forest/us-nlcd2021-s2-v1/'
release=(us/'source_release.json').read_bytes()
assert H(release)=='6ead05e983c645445884774b6aee2307939ac39bcb36fa0c07c63c00f1469e87'
for r in json.loads(release)['artifacts']:
 if r[0].endswith('plan.json.gz'):files['plan']=[U+r[0],r[1],r[2],*r[-2:]]
for r in csv.DictReader((us/'artifact_receipts.csv').read_text('utf-8-sig').splitlines()):
 if r['relative_key'].endswith('site_counts.json.gz'):files['counts']=[U+r['relative_key'],int(r['bytes']),r['sha256'],r['put_request'],r['get_request']]
for j in (0,1):
 a=local(f'D:/forest2/gate{j}_v2/s3_verified.json')
 pre=a['prefix'].split('7a4c/')[1]
 for n,size,d,u,g in a['objects']:
  if n in ['selected.json','dev_selection.json','reference/forty_zero_forest_unet.py','reference/norm_stats.json'] or (n.startswith(('clear_','block')) and n.endswith('.npz')):
   files[n]=[pre+n,size,d,u,g]
assert len(files)==38
write('us_verified_index.json',files)
with (P/'historical_receipts.csv').open('w',encoding='utf-8-sig',newline='') as dst:
 w=csv.writer(dst);w.writerow(['key','bytes','sha256','historical_put','historical_get']);w.writerows(files.values())
models=local('D:/forest2/gate0_v2/weights.reconstructed.json')
a=zipfile.ZipFile(next(Path('外部森林迁移调研/overnight_verified').glob('*主线结果*.zip')))
b=a.read('01_主结果/FLAIR_frozen_night.zip')
assert H(b)==a.read('01_主结果/S3回执.txt').decode('utf-8-sig').split()[0]
f=zipfile.ZipFile(io.BytesIO(b))
for k in ('norm_stats.json','forty_zero_forest_unet.py'):
 raw=f.read('forty-zero/'+k);assert H(raw)==files['reference/'+k][2]
 (P/k).write_bytes(raw)
for folder,values in json.loads(f.read('matched_weight_hashes.json')).items():
 for name,h in values.items():assert models[name][1]==h
for name in ['DualSup13','DualSup14','DualSup15']:
 assert models[name][1] in f.read('six_eval.py').decode()
write('weights.json',models)
sites=list(csv.DictReader(a.read('01_主结果/coverage.csv').decode('utf-8-sig').splitlines()))
geom,dt=json.loads(gzip.decompress(f.read('six_meta.gz')))
cases=[];used=set()
for season in range(4):
 opts=[]
 for r in sites:
  roi=r['roi'];p=json.loads(f.read('night/plans/'+roi+'.json'))
  if p['group']!='test_seen' or p['domain'] in used or None in p['base']:continue
  line=next(t for t in csv.reader(f.read('night/out/'+roi+'.csv').decode('utf-8-sig').splitlines()) if t[:4]==['overall','cloudy','all','A13'])
  share=(int(line[4])+int(line[6]))/int(line[7])
  if not .20<=share<=.80:continue
  for i,d,k,bin,frac,ref,seen in p['obs']:
   if season!=k or not bin or ref==None or not .25<=frac<=.55:continue
   dates=sorted({d for key in geom[roi] if key in dt for d in dt[key].values()})
   if i>=len(dates) or dates[i]!=d or [dates[t] for t in p['base']]!=p['base_dates']:continue
   gap=abs((datetime.strptime(d,'%Y%m%d')-datetime.strptime(dates[ref],'%Y%m%d')).days)
   if not 1<=gap<=5:continue
   opts.append(((abs(frac-.4),gap,roi,d),dict(roi=roi,season=k,cloud=d,ref=dates[ref],gap=gap,fraction=frac,roi_forest_label_share=share,index=i,ref_index=ref)))
 assert opts
 case=min(opts,key=lambda z:z[0])[1];roi=case['roi'];used.add(roi.split('_')[0])
 p=json.loads(f.read('night/plans/'+roi+'.json'));case['base']=p['base'];case['base_dates']=p['base_dates'];case['obs']=p['obs']
 case['counts']=[t for t in csv.reader(f.read('night/out/'+roi+'.csv').decode('utf-8-sig').splitlines()) if t[0] in ('overall','pair') and t[3].endswith('13')]
 cases.append(case)
write('fr_cases.json',cases)
with (P/'fr_pairs.csv').open('w',encoding='utf-8-sig',newline='')as out:
 cols='roi season cloud ref gap fraction roi_forest_label_share'.split();w=csv.DictWriter(out,fieldnames=cols,extrasaction='ignore');w.writeheader();w.writerows(cases)
print(len(files),[list(r.values())[:6]for r in cases],cases[0]['counts'][:2])



