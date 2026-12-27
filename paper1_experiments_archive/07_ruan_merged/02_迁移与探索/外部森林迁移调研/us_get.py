from us_full import *
from PIL import Image
import zlib
Image.MAX_IMAGE_PIXELS=130000000
@lru_cache(9000)
def header(u):
 h=fetch(u,(0,16383))
 assert h[:2]==b'II'
 im=Image.open(io.BytesIO(h));t=im.tag_v2
 side=t[322]
 assert side in [512,1024] and t[323]==side and t[317]==2 and t[259]==8 and len(t[324])==121
 assert t[33550][:2]==(10240/side,)*2 and im.size==((10980 if side==1024 else 5490),)*2
 assert t[258][0]==(8 if u.endswith('SCL.tif') else 16)
 geo=t[34735]
 assert 32600+int(u.split('/')[-2].split('_')[1][1:3]) in geo
 return side,t[33922][3:5],t[324],t[325]
@lru_cache(2000)
def offset(u):
 m=json.loads(fetch(u[:-7]+u.split('/')[-2]+'.json'))
 values=set()
 for b in bands:
  a,=[a for a in m['assets'].values() if a['href'].endswith('/'+b+'.tif')]
  r=a['raster:bands'][0]
  assert r['scale']==.0001
  values.add(round(-10000*r['offset']))
 v,=values
 assert v in (0,1000)
 return int(v)
def part(d,u,b):
 url=u[:-7]+b+'.tif'
 side,(x,y),off,size=header(url)
 i,j=d['i'],d['j']
 r,c=d.get('r',380),d.get('c',380)
 assert (x+j*10240+c*10,y-i*10240-r*10)==(d['x'],d['y'])
 k=i*11+j
 raw=zlib.decompress(fetch(url,(off[k],off[k]+size[k]-1)))
 dtp=np.uint8 if b=='SCL' else np.uint16
 z=np.frombuffer(raw,dtype=dtp).reshape(side,side)
 if side==1024:return z[r:r+264,:c+264].cumsum(axis=1,dtype=dtp)[:,c:]
 r,c=r//2,c//2
 a=z[r-1:r+133,:c+133].cumsum(axis=1,dtype=dtp)[:,c-1:]
 if b=='SCL':return a[1:-1,1:-1].repeat(2,0).repeat(2,1)
 assert a.min()>0
 l,w=np.divmod(2*np.arange(264,dtype='uint32')+3,4)
 a=a[:,l]*(4-w)+a[:,l+1]*w
 return ((a[l]*(4-w[:,None])+a[l+1]*w[:,None]+8)//16).astype('uint16')
def validate(d,u,b):
 a=part(d,u,b);x,y=d['x'],d['y']
 with rio.Env(GDAL_DISABLE_READDIR_ON_OPEN='EMPTY_DIR',GDAL_HTTP_MAX_RETRY=2,GDAL_HTTP_TIMEOUT=24):
  with rio.open('/vsicurl/'+u[:-7]+b+'.tif') as f:
   assert f.crs.to_epsg()==d['epsg']
   z=f.read(1,window=f.window(x,y-2640,x+2640,y),out_shape=(264,264),resampling=rio.enums.Resampling.nearest if b=='SCL' else rio.enums.Resampling.bilinear)
 diff=np.abs(z.astype(int)-a)
 return [b,int(diff.max()),int(np.count_nonzero(diff))]
if __name__=='__main__':
 with ThreadPoolExecutor(8) as pool:
  for t in ['16SEB']+[t for t in tiles()[2:] if (R/'tiles'/(t+'.json')).exists() and read(R/'tiles'/(t+'.json'))['sites']][:1]:
   d=read(R/'tiles'/(t+'.json'))['sites'][0]
   for u in [d['rows'][0][k+'_scl'] for k in ['clear','cloud']]:
    print(t,offset(u),u)
    out=list(pool.map(lambda b:validate(d,u,b),bands+['SCL']))
    print(out)
    assert not any(a[1] for a in out)
    put('protocol/rasterio_check_'+d['id']+'_'+str(dt(u))+'.json',dump(dict(id=d['id'],url=u,result=out)))
 print('QA_OK')
