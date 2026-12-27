from math import *
import numpy as np, hashlib,datetime as dt,sys
exec(open('probe_ign_transfer.py',encoding='utf8').read().split('with ThreadPoolExecutor')[0].replace("'--max-time','16','--retry','2'","'--compressed','--max-time','65','--retry','1'"))
root=Path('ign_pairs')
def utm(lon,lat):
 p=radians(lat);e=.00669437999014;E=e/(1-e);n=6378137/sqrt(1-e*sin(p)**2);t=tan(p)**2;c=E*cos(p)**2;a=cos(p)*radians(lon+3)
 m=6378137*((1-e/4-3*e**2/64-5*e**3/256)*p-(3*e/8+3*e**2/32+45*e**3/1024)*sin(2*p)+(15*e**2/256+45*e**3/1024)*sin(4*p)-35*e**3/3072*sin(6*p))
 return 500000+.9996*n*(a+(1-t+c)*a**3/6+(5-18*t+t*t+72*c-58*E)*a**5/120),.9996*(m+n*tan(p)*(a*a/2+(5-t+9*c+4*c*c)*a**4/24+(61-58*t+t*t+600*c-330*E)*a**6/720))
def getmask(lon,lat,x,y,pad=750):
 u,v=map(round,lambert(lon,lat))
 path=root/f'm{u}_{v}.json'
 if not path.exists():
  j=fetch('https://data.geopf.fr/wfs/ows',dict(service='WFS',version='2.0.0',request='GetFeature',typeNames='IGNF_MASQUE-FORET.2021-2023:masque_foret',count=500,outputFormat='application/json',bbox=f'{u-pad},{v-pad},{u+pad},{v+pad},EPSG:2154',srsName='EPSG:32630'))
  path.write_text(json.dumps(j))
 j=json.loads(path.read_text());assert len(j['features'])<500 and j['crs']['properties']['name'].endswith('32630')
 dst=np.zeros((128,128),bool)
 for f in j['features']:
  prop=f['properties']
  if prop['nature']!='Forêt':raise ValueError(str(prop))
  if prop['millesime']!=2021:raise ValueError('year')
  g=f['geometry']
  for poly in (g['coordinates'] if g['type']=='MultiPolygon' else [g['coordinates']]):
   lines=[[] for _ in range(128)]
   for ring in poly:
    for (a,b),(c,d) in zip(ring,ring[1:]):
     if b>d:a,b,c,d=c,d,a,b
     for i in range(max(0,ceil((b-y+635)/10)),min(128,ceil((d-y+635)/10))):
      lines[i].append(a+(y-635+10*i-b)*(c-a)/(d-b))
   for i,line in enumerate(lines):
    line.sort();assert len(line)%2==0
    for l,r in zip(line[::2],line[1::2]):dst[127-i,max(0,ceil((l-x+635)/10)):max(0,ceil((r-x+635)/10))]=1
 return dst
points=[(-.82,44.24),(-.73,44.14)]
if 'expand' in sys.argv:points+=[(round(-.99+.025*i,5),round(44.22-.02*k,5)) for k in range(10) for i in range(12)]
windows={}
for lon,lat in points:
 u,v=lambert(lon,lat);dist=min(hypot(max(a-u-700,u-700-b,0),max(c-v-700,v-700-d,0)) for a,b,c,d in published)
 x,y=[round(a/20)*20 for a in utm(lon,lat)]
 if dist>=1000 and all(hypot(x-i,y-j)>1800 for i,j in windows):windows[x,y]=(lon,lat,round(dist))
scenes={}
for f in json.load(open(root/'catalog.json'))['features']:
 p=root/(f['id']+'.tif')
 if int(f['id'][15:17])<7 or not p.exists() or hashlib.sha256(p.read_bytes()).hexdigest()!=f['assets']['scl']['file:checksum'][4:]:continue
 top=f['assets']['scl']['proj:transform'][-1];assert f['assets']['scl']['proj:transform']==[20,0,600000,0,-20,top]
 im=np.asarray(Image.open(p)); date=dt.date.fromisoformat(f['id'].split('_')[2][:8])
 for x,y in windows:
  if (y>4899380)!=(top==5000040):continue
  i=(top-y)//20;j=(x-600000)//20;assert 32<=i<=5458 and 32<=j<=5458
  scenes.setdefault((x,y),{})[date]=im[i-32:i+32,j-32:j+32].copy()
assert all(len(scenes.get(x,{}))==19 for x in windows)
print(len(windows),set(len(scenes.get(x,{})) for x in windows),flush=True)
def check(xy):
 x,y=xy;lon,lat,d=windows[xy];row=[lon,lat,x,y,d]
 try:m=getmask(lon,lat,x,y)
 except Exception as ex:
  try:m=getmask(lon,lat,x,y,770)
  except Exception as ex:return row+['','error',str(ex)[:90]],[]
 row+=[round(100*m.mean(),2)]
 if not .2<=m.mean()<=.85:return row+['forest_filter'],[]
 clear=[];cloud=[]
 for date,z in scenes.get(xy,{}).items():
  assert z.shape==(64,64)
  if np.isin(z,[4,5,6]).all():clear.append(date)
  mask=np.isin(z,[8,9,10])
  if np.isin(z,[0,1,11]).any() or not .1<=mask.mean()<=.75:continue
  a=mask.repeat(2,0).repeat(2,1);pos=(a&m).sum();neg=(a&~m).sum()
  pure=m.reshape(64,2,64,2).sum(axis=(1,3))
  npos=int((mask&(pure==4)).sum());nneg=int((mask&(pure==0)).sum())
  if min(pos,neg)>=100:cloud.append((date,round(100*mask.mean(),2),pos,neg,int((z==9).sum()),npos,nneg,int(((z==9)&(pure==4)).sum()),int(((z==9)&(pure==0)).sum())))
 pairs=sorted([row+[s,t,abs((s-t).days),pct,pos,neg,high,*extra] for s in clear for t,pct,pos,neg,high,*extra in cloud if abs((s-t).days)<=30],key=lambda a:(a[8],a[7],a[6]))
 return row+['pass' if pairs else 'no_pair',len(clear),len(cloud),len(pairs)],pairs
head='lon lat x_32630 y_32630 FLAIR_buffer_m forest_pct'.split()
with ThreadPoolExecutor(5) as pool, open(root/'audit.csv','w',newline='') as f,open(root/'all.csv','w',newline='') as g:
 w=csv.writer(f);v=csv.writer(g);w.writerow(head+'status clear_dates cloud_dates pairs'.split());v.writerow(head+'clear cloud gap_days cloud_pct cloud_forest_10m cloud_nonforest_10m scl9_20m pure_forest_20m pure_nonforest_20m scl9_pure_forest scl9_pure_nonforest'.split())
 for row,pairs in pool.map(check,windows):
  print(row,pairs[:1],flush=True);w.writerow(row);v.writerows(pairs);f.flush();g.flush()

