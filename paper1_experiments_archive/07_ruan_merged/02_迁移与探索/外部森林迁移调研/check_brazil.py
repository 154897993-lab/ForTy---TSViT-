import urllib.request as u,zipfile,io,csv,collections
z=zipfile.ZipFile(io.BytesIO(u.urlopen('https://brasil.mapbiomas.org/wp-content/uploads/sites/4/2024/08/mapbiomas_85k_col2_1_points_w_edge_and_edited_v1.csv_-1.zip',timeout=15).read()))
r=csv.DictReader(io.TextIOWrapper(z.open(z.namelist()[0]),encoding='utf8'))
a,b,c=collections.Counter(), collections.Counter(), collections.Counter()
import hashlib
print('Archive sha256',hashlib.sha256(z.fp.getvalue()).hexdigest())
labels=('FLORESTA PLANTADA','FORMAÇÃO FLORESTAL')
n=0
for p in r:
 n+=1
 k=p['CLASS_2021']
 if k not in labels: continue
 a[k]+=1
 if not all(p['CLASS_'+str(y)]==k for y in (2020,2021,2022)):continue
 if p['COUNT_2021'] not in ('2','3') or p['BORDA_2021']!='0':continue
 b[k]+=1
 c[k,p['BIOMA_250K']]+=1
print(n,a,b,c)
