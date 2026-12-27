from eu_match import *
import rasterio as rio,boto3,hashlib,json,base64,os
from botocore.config import Config
s3=boto3.client('s3',region_name='us-west-2',config=Config(max_pool_connections=32))
bucket='paper1-forty-20261125-7a4c'
prefix='external-forest/ssl4eo-eu-forest-2018-v1/'
bands='B02 B03 B04 B05 B06 B07 B08 B8A B11 B12'.split()
def put(k,data,verify=False):
 h=hashlib.sha256(data);cs=base64.b64encode(h.digest()).decode()
 args=dict(Bucket=bucket,Key=prefix+k)
 res=s3.put_object(**args,Body=data,ChecksumSHA256=cs,Metadata={'sha256':h.hexdigest()})
 head=s3.head_object(**args)
 assert head['ContentLength']==len(data) and head['Metadata']['sha256']==h.hexdigest()
 if verify:assert s3.get_object(**args)['Body'].read()==data
 return [k,len(data),h.hexdigest(),head['ETag'],res['ResponseMetadata']['RequestId']]
def records(name):
 with open(base/name,encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def obs(r,verify=False):
 try:
  x=r['id'];l=labels[x];X,Y=float(l['x']),float(l['y'])
  scl=window(l,r['scl'][len(host):])
  if r['kind']=='clear': assert np.isin(scl,[4,5,6]).all()
  else:assert .10<=np.isin(scl,[8,9,10]).mean()<=.75
  arr=[]
  with rio.Env(GDAL_DISABLE_READDIR_ON_OPEN='EMPTY_DIR',CPL_VSIL_CURL_ALLOWED_EXTENSIONS='.tif',GDAL_HTTP_MAX_RETRY=2,GDAL_HTTP_TIMEOUT=35,GDAL_CACHEMAX=128*1024*1024):
   for band in bands:
    with rio.open('/vsicurl/'+r['scl'].replace('SCL.tif',band+'.tif')) as ds:
     assert ds.crs.to_epsg()==int(l['epsg']) and ds.res[0] in [10,20]
     win=ds.window(X,Y-2640,X+2640,Y)
     assert win.col_off>=0 and win.row_off>=0 and win.col_off+win.width<=ds.width and win.row_off+win.height<=ds.height
     a=ds.read(1,window=win,out_shape=(264,264),resampling=rio.enums.Resampling.bilinear)
     assert a.shape==(264,264) and a.min()>0,(band,a.min())
     arr.append(a)
  b=io.BytesIO()
  np.savez_compressed(b,dn=np.stack(arr),bands=bands,scl=scl,forest_type=np.asarray(Image.open(mask(l))),epsg=int(l['epsg']),transform=[10,0,X,0,-10,Y],source=r['scl'],date=r['date'],kind=r['kind'])
  return put('chips/'+x+'/'+r['date']+'.npz',b.getvalue(),verify)
 except Exception as e:return ['error',r['id'],r['date'],repr(e)[:220]]
if __name__=='__main__':
 labels={r['id']:r for r in records('labels.csv')}
 if 'probe' in sys.argv:
  print(put('checkpoints/start.json',(base/'counts.json').read_bytes(),True))
  for r in records('observations.csv')[:2]:print(obs(r,True),flush=True)
  sys.exit()
 done=set()
 if Path('receipts.csv').exists():done={r[0] for r in csv.reader(open('receipts.csv')) if len(r)==5}
 def checkpoint():
  for n in ['counts.json','combined.csv','observations.csv','full_audit.csv','labels.csv','progress.csv','alternate.csv','verified.csv','extra.csv']:
   put('manifests/'+n,(base/n).read_bytes())
  put('manifests/receipts.csv',Path('receipts.csv').read_bytes())
  print(time.ctime(),len(done),flush=True)
 with open('receipts.csv','a',newline='') as f,open('errors.csv','a',newline='') as g,concurrent.futures.ThreadPoolExecutor(12) as pool:
  w=csv.writer(f);v=csv.writer(g);tries=collections.Counter()
  while True:
   labels={r['id']:r for r in records('labels.csv')}
   summary=json.loads((base/'counts.json').read_text())
   todo=[r for r in records('observations.csv') if 'chips/'+r['id']+'/'+r['date']+'.npz' not in done and tries[r['id'],r['date']]<3]
   checkpoint()
   if not todo:
    if summary['finished']:break
    time.sleep(60);continue
   for j in concurrent.futures.as_completed([pool.submit(obs,r) for r in todo[:250]]):
    res=j.result()
    if res[0]=='error':tries[res[1],res[2]]+=1;v.writerow(res);g.flush()
    else:w.writerow(res);done.add(res[0]);f.flush()
