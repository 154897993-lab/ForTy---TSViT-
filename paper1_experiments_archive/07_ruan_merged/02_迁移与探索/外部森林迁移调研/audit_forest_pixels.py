import csv, gzip, io, json
from collections import Counter
from pathlib import Path
from zipfile import ZipFile
import numpy as np
import tifffile
from PIL import Image,ImageDraw,ImageFont
from flair_prepare_main import MODES,archive_index,annotation

R=Path('delivery/pixel_audit');R.mkdir(exist_ok=True)
metadata,_=json.load(gzip.open('six_meta.gz','rt'))
plans=[json.loads(p.read_text()) for p in sorted(Path('night/plans').glob('*.json'))]
cols='id roi patch row col label_purity grid_purity right_shift left_shift down_shift up_shift edge_3x3_purity grid_dx_left_m grid_dy_top_m grid_dx_right_m grid_dy_bottom_m s2_mask_origin_shift_m date clear_dates ndvi adjacent_background_ndvi geometry_keys_equal'.split()
rows=[]; tiles=[]; cache={}
nearest=Image.Resampling.NEAREST
font='/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'
def textfont(size):return ImageFont.truetype(font,size)
def affine(raw):
 with tifffile.TiffFile(io.BytesIO(raw)) as z:
  tags=z.pages[0].tags
  s=tags[33550].value;t=tags[33922].value
  keys=tuple(tags[34735].value) if 34735 in tags else ()
  return t[3]-t[0]*s[0],t[4]+t[1]*s[1],s[0],s[1],keys
def coverage(mask,x0,y0,x1,y1):
 h,w=mask.shape
 xx=np.maximum(0,np.minimum(np.arange(w)+1,x1)-np.maximum(np.arange(w),x0))
 yy=np.maximum(0,np.minimum(np.arange(h)+1,y1)-np.maximum(np.arange(h),y0))
 area=xx.sum()*yy.sum()
 return float(yy@mask@xx/area) if area else np.nan
def grayscale(rgb):
 return np.rint(255*np.clip(rgb/3500,0,1)**.72).astype(np.uint8)
for plan in plans:
 if plan['group']!='test_other':continue
 roi=plan['roi'];domain=plan['domain']
 with np.load(Path('six')/(roi+'.npz')) as f:y,x,c,s,dates=[f[n] for n in ('y','x','c','s','dates')]
 if not (y==1).any():continue
 if domain not in cache:
  cache[domain]=[(z,archive_index(z,mode)) for mode in MODES for z in [ZipFile(Path('six')/f'{domain}_{mode}.zip')]]
 for patch,coords in sorted(metadata[roi].items()):
  a,b=map(int,coords[:2]);rr=10*(a-1);cc=10*(b-1)
  forest=np.argwhere(y[rr:rr+10,cc:cc+10]==1)
  if not len(forest):continue
  raw=[z.read(keys[patch]) for z,keys in cache[domain]]
  ax,ay,asx,asy,ak=affine(raw[0])
  mx,my,msx,msy,mk=affine(raw[1])
  sx,sy,ssx,ssy,sk=affine(raw[2])
  assert (msx,msy)==(ssx,ssy)
  with Image.open(io.BytesIO(raw[0])) as im:lab=np.asarray(im).copy()
  assert np.array_equal(annotation(raw[0]),y[rr:rr+10,cc:cc+10])
  mask=np.isin(lab,[12,13]).astype(float);steps=np.rint(np.linspace(0,512,11)).astype(int)
  for i,j in forest:
   r,q=rr+i,cc+j
   date_ids=np.flatnonzero((c[:,r,q]==0)&(s[:,r,q]<20)&(x[:,:,r,q]!=0).any(1))
   vis=min(date_ids,key=lambda k:(-int(((c[k]==0)&(s[k]<20)&(x[k]!=0).any(0))[max(0,r-2):r+3,max(0,q-2):q+3].sum()), dates[k])) if len(date_ids) else None
   x0=(sx+j*ssx-ax)/asx;y0=(ay-sy+i*ssy)/asy
   w=ssx/asx;h=ssy/asy
   purity=mask[steps[i]:steps[i+1],steps[j]:steps[j+1]].mean()
   values=[coverage(mask,x0+dx,y0+dy,x0+w+dx,y0+h+dy) for dx,dy in [(0,0),(10/asx,0),(-10/asx,0),(0,10/asy),(0,-10/asy)]]
   around=coverage(mask,x0-w,y0-h,x0+2*w,y0+2*h)
   ndvi=np.nan;background=np.nan
   if vis is not None:
    red=x[vis,2].astype(float);nir=x[vis,6].astype(float)
    idx=(nir-red)/np.maximum(nir+red,1)
    ndvi=idx[r,q]
    window=np.s_[max(0,r-2):r+3,max(0,q-2):q+3]
    near=(y[window]==0)&(c[vis][window]==0)&((nir+red)[window]>0)
    if near.any():background=np.median(idx[window][near])
   ident=len(rows)+1
   rows.append([ident,roi,patch,r,q,purity,*values,around,sx-ax,sy-ay,sx+10*ssx-(ax+512*asx),sy-10*ssy-(ay-512*asy),max(abs(sx-mx),abs(sy-my)),str(dates[vis]) if vis is not None else '',len(date_ids),ndvi,background,ak==sk==mk])
   rg=np.full((512,512,3),[46,55,67],np.uint8);rg[lab==12]=[55,171,92];rg[lab==13]=[99,224,159];rg[(lab>13)]=[142,110,84]
   xlo=max(0,int(x0-w));ylo=max(0,int(y0-h));xhi=min(512,int(np.ceil(x0+2*w)));yhi=min(512,int(np.ceil(y0+2*h)))
   label=Image.fromarray(rg[ylo:yhi,xlo:xhi]).resize((100,100),nearest)
   d=ImageDraw.Draw(label)
   d.rectangle(((x0-xlo)*100/(xhi-xlo),(y0-ylo)*100/(yhi-ylo),(x0+w-xlo)*100/(xhi-xlo)-1,(y0+h-ylo)*100/(yhi-ylo)-1),outline='#fff395',width=2)
   optical=Image.new('RGB',(100,100),'#5e6471')
   if vis is not None:
    buff=np.zeros((5,5,3),np.uint16)
    for dr in range(-2,3):
     for dq in range(-2,3):
      if 0<=r+dr<y.shape[0] and 0<=q+dq<y.shape[1]:buff[dr+2,dq+2]=x[vis,[2,1,0],r+dr,q+dq]
    optical=Image.fromarray(grayscale(buff)).resize((100,100),nearest)
    ImageDraw.Draw(optical).rectangle((40,40,59,59),outline='#fff395',width=2)
   tile=Image.new('RGB',(232,164),'#ffffff');tile.paste(label,(9,23));tile.paste(optical,(119,23));d=ImageDraw.Draw(tile)
   d.text((9,4),f'{ident:03d} {roi[-13:]} ({r},{q})',font=textfont(12),fill='#192633')
   d.text((9,127),f'Label {100*purity:.0f}% | Grid {100*values[0]:.0f}% | {dates[vis] if vis is not None else "No clear RGB"}',font=textfont(11),fill='#192633')
   d.text((9,143),'COSIA label              Sentinel-2 RGB',font=textfont(11),fill='#51616e')
   tiles.append(tile)
assert len(rows)==130
with (R/'130_pixels.csv').open('w',newline='') as f:
 writer=csv.writer(f);writer.writerow(cols);writer.writerows(rows)
for page in range(0,len(tiles),30):
 sheet=Image.new('RGB',(1180,1022),'#dce6eb')
 for index,tile in enumerate(tiles[page:page+30]):sheet.paste(tile,(8+(index%5)*234,27+(index//5)*165))
 ImageDraw.Draw(sheet).text((9,5),f'Forest-pixel audit | {page+1}-{min(page+30,len(tiles))} | Yellow = target footprint',font=textfont(16),fill='#192633')
 sheet.save(R/f'contact_{page//30+1}.png',optimize=True)
for i,k in enumerate(cols[5:],5):
 if k in ('date','geometry_keys_equal'):print(k,Counter('present' if r[i] else 'missing' for r in rows));continue
 ar=np.asarray([r[i] for r in rows],float);print(k,np.nanmin(ar),np.nanmedian(ar),np.nanmax(ar))
print('PURITY',Counter(int(np.searchsorted([.75,.90,.98,1.000000001],r[5],side='right')) for r in rows))
print('GRID_LT75',sum(r[6]<.75 for r in rows),'DELTA_GT05',sum(abs(r[6]-r[5])>.05 for r in rows),'EDGE_LT_HALF',sum(r[11]<.5 for r in rows),'SHIFT_LT75',sum(min(r[7:11])<.75 for r in rows),'NO_CLEAR',sum(r[18]==0 for r in rows),'PATCHES',len({r[2] for r in rows}))
