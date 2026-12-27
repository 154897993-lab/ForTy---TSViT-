from pathlib import Path
import csv,collections,numpy as np,math
p=next(Path('..').rglob('train_manifest.csv')).parent
pts=collections.defaultdict(list)
for source in ['train_manifest.csv','validation_manifest.csv']:
 for r in csv.DictReader(open(p/source)):
  lat,lon=float(r['lat']),float(r['lon'])
  pts[math.floor(lat),math.floor(lon)].append((lat,lon))
with open('eu_geo.csv','w',newline='') as f:
 w=csv.writer(f);w.writerow(['id','lon','lat','nearest_km_capped_10','geo_group'])
 for r in csv.DictReader(open(next(Path('overnight_verified').glob('SSL*候选.csv')))):
  x=(float(r['west'])+float(r['east']))/2;y=(float(r['south'])+float(r['north']))/2
  near=[pt for i in range(math.floor(y)-1,math.floor(y)+2) for j in range(math.floor(x)-1,math.floor(x)+2) for pt in pts[i,j]]
  d=10.
  if near:
   a,b=np.array(near).T;d=min(d,111.195*np.hypot(a-y,(b-x)*np.cos(np.deg2rad(y))).min())
  w.writerow([r['id'],x,y,round(d,4),str(math.floor(y))+'_'+str(math.floor(x))])
print(sum(float(r['nearest_km_capped_10'])<4 for r in csv.DictReader(open('eu_geo.csv'))))
