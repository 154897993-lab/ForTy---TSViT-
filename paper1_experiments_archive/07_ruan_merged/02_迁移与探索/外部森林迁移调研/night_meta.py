import json,gzip,sqlite3,collections
from pathlib import Path
c=sqlite3.connect('flair_metadata/GLOBAL_ALL_MTD_GEOM.gpkg')
c.execute("attach 'flair_metadata/GLOBAL_ALL_MTD_SPLIT.gpkg' as s")
seen={r['roi'] for r in json.load(open('flair_main_frozen_candidates.json'))['records']}
bounds={};parts={}
for r,a,b,d,e,s in c.execute('select distinct ROI_id,ROI_xmin,ROI_xmax,ROI_ymin,ROI_ymax,split_1 from GLOBAL_ALL_MTD_GEOM join s.GLOBAL_ALL_MTD_SPLIT using(patch_id)'):
 bounds[r]=list(map(float,(a,b,d,e)));parts[r]=s
used=seen|{r for r in parts if parts[r]=='test'}
selected={}
for r in sorted(set(bounds)-used):
 a,b,d,e=bounds[r]
 if any(min(b,y)-max(a,x)>.001 and min(e,w)-max(d,z)>.001 for x,y,z,w in (bounds[q] for q in used)):continue
 selected[r]=parts[r];used.add(r)
print(collections.Counter(selected.values()))
m=collections.defaultdict(dict)
for k,r,i,j,h,w in c.execute('select patch_id,ROI_id,patch_row,patch_col,ROI_nbpatchy,ROI_nbpatchx from GLOBAL_ALL_MTD_GEOM'):
 if r in selected:m[r][k]=[i,j,h,w]
dates={k:json.loads(t) for k,t in sqlite3.connect('flair_metadata/GLOBAL_SENTINEL2_MTD_DATES.gpkg').execute('select patch_id,acquisition_dates from GLOBAL_SENTINEL2_MTD_DATES') if k.rsplit('_',1)[0] in m}
print(len(m),len(dates),len(set(r.split('_')[0] for r in m)))
with gzip.open('night_meta.gz','wt',compresslevel=2) as f:json.dump([m,dates],f)
Path('night_split.json').write_text(json.dumps(selected,sort_keys=True))
for s in ['fetch','rebuild']:
 src=Path('six_'+s+'.py').read_text().replace('six_meta.gz','night_meta.gz').replace("Path('six')","Path('night')").replace("ThreadPoolExecutor(5)","ThreadPoolExecutor(3)")
 Path('night_'+s+'.py').write_text(src)
