"""Render only verified image pairs, no model execution."""
import numpy as np, json, csv
from pathlib import Path
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.colors import ListedColormap
mpl.rcParams.update({'font.family':'DejaVu Sans','pdf.fonttype':42,'svg.fonttype':'none','savefig.facecolor':'white','svg.hashsalt':'p1qual'})
D=Path('work');O=Path('art');O.mkdir(exist_ok=True)
load=lambda n:np.load(D/(n+'.npz'),allow_pickle=False)
us,uc,uz,fr,fx=[load(n)for n in ('US_inputs','US_clear','US_cloudy','FR_inputs','FR_matched')]
cases=json.load(open('fr_cases.json'))
audit=list(csv.DictReader((D/'FR_audit.csv').open()))
assert len(audit)==141 and max(abs(float(q['delta_F1pp']))for q in audit)<.011
get=lambda src,i,j:src[f'p{i}_{j}']
rows=[];stats=[]
for country in ['France','US']:
 for i in range(4):
  inp=fr if country=='France' else us
  ref,cloud,mask,gt=[get(inp,i,j) for j in range(4)]
  if country=='France':
   info=cases[i];site=info['roi']
   def fmt(d):return d[:4]+'-'+d[4:6]+'-'+d[6:]
   start=fmt(info['ref']);stop=fmt(info['cloud']);coverage=info['fraction']
   for j,t in enumerate([ref,cloud]):
    assert np.array_equal(gt,get(fx,2*i+j,1)) and np.array_equal(t,get(fx,2*i+j,0))
   predictions=[[get(fx,2*i+j,k)for k in [2,3,4]] for j in [0,1]]
  else:
   name=str(us[f'row{i}']);assert name==str(uz[f'row{i}'])
   site,start,_,stop,*_=name.split();coverage=mask.mean()
   assert np.array_equal(gt,get(uc,i,0)) and np.array_equal(gt,get(uz,i,1)) and np.array_equal(mask,get(uz,i,0))
   predictions=[[get(uc,i,k)for k in [1,2,3]],[get(uz,i,k)for k in [2,3,4]]]
  valid=gt!=2
  assert np.array_equal(mask!=2,valid)
  for state,maps in zip(['ref','cloudy'],predictions):
   for method,z in zip(['A','DualSup','CAC'],maps):
    assert np.array_equal(z!=2,valid)
    for area,scope in [('common',valid),('cloud_flag',valid&(mask==1))]:
     t,p=gt[scope]==1,z[scope]==1;tp=int((t&p).sum());fp=int((~t&p).sum());fn=int((t&~p).sum())
     stats.append([country,site,start,stop,coverage,method,13,state,area,len(t),tp,fp,fn,200*tp/(2*tp+fp+fn) if tp+fp+fn else ''])
  rows.append((country,site,start,stop,coverage,ref,cloud,mask,gt,predictions))
with (O/'case_counts.csv').open('w',newline='')as f:
 w=csv.writer(f);w.writerow('region site reference_date cloudy_date scene_cloud_fraction method seed input area pixels tp fp fn forest_f1_pct'.split());w.writerows(stats)
W=510
navy='#112e41';blue='#285c76';text2='#425e6d';teal='#007266';purple='#715397';other='#f1f4f3';invalid='#aab6bd';orange='#d55e00';cyan='#2186c3'
def page(h):
 global H,fig
 H=h;fig=plt.figure(figsize=(W/72,h/72))
def label(x,y,s,fs=8,color=navy,bold=False,align='left'):
 fig.text(x/W,1-y/H,s,fontsize=fs,color=color,weight='bold'if bold else'normal',ha=align,va='center')
def rect(x,y,w,h,c):
 fig.patches.append(Rectangle((x/W,1-(y+h)/H),w/W,h/H,transform=fig.transFigure,facecolor=c,edgecolor='none',linewidth=0))
def put(x,y,w,h,img,cl=()):
 ax=fig.add_axes((x/W,1-(y+h)/H,w/W,h/H))
 assert abs(h/w-img.shape[0]/img.shape[1])<.0001
 if len(cl):ax.imshow(img.astype(int),interpolation='none',vmin=0,vmax=len(cl)-1,cmap=ListedColormap(cl))
 else:ax.imshow(img,interpolation='none')
 ax.set_axis_off()
def key(x,y,c,s):
 rect(x,y-3.1,6.2,6.2,c);label(x+9,y,s,7.2,text2)
def end(n):
 fig.canvas.draw();ren=fig.canvas.get_renderer()
 for t in fig.texts:
  b=t.get_window_extent(ren).transformed(fig.transFigure.inverted())
  assert min(b.x0,b.y0,1-b.x1,1-b.y1)>-.001,(t.get_text(),b)
 for ext in ['svg','pdf','png']:
  fig.savefig(O/(n+'.'+ext),dpi=600 if ext=='png' else 144)
 plt.close(fig)
def desc(row,i,y):
 c,n,d,e,p,*_=row
 label(3,y,'('+chr(97+i)+')   '+n,7.65,navy,True)
 label(149,y,['Winter','Spring','Summer','Autumn'][i%4],7.4,blue,True)
 label(210,y,d+'  /  '+e,7.4,text2)
 label(507,y,f'{p:.1%} cloud cover',7.4,text2,False,'right')
def usfig():
 w=123;page(586)
 for j,t in enumerate(['Reference RGB','Cloudy RGB','SCL cloud flag','NLCD forest']):
  label(3+j*127+w/2,8,t,8.6,navy,True,'center')
 rect(3,16,504,.65,navy)
 for i,row in enumerate(rows[4:]):
  desc(row,i,24+i*137)
  for j,img in enumerate(row[5:9]):put(3+127*j,30+i*137,w,w,img,[]if j<2 else [other,purple if j==2 else teal])
 key(3,578,purple,'Cloud flag');key(93,578,teal,'Forest');key(170,578,other,'Other')
 label(507,578,'2.64 km × 2.64 km per site   •   Sentinel-2, 2021',7.2,text2,False,'right')
 end('T7_US_observations')
def panel(kind):
 w=69;gap=3.5
 heights=[w*r[8].shape[0]/r[8].shape[1] for r in rows]
 page(sum(heights)+8*14+2*31+18)
 y=0
 for i,(row,h)in enumerate(zip(rows,heights)):
  if i in (0,4):
   label(3,y+6,'France   /   FLAIR-HUB' if not i else 'United States   /   NLCD 2021 × Sentinel-2',9.2,navy,True)
   label(507,y+6,{'map':'Cloudy input   •   Forest predictions','clear':'Reference input   •   Forest predictions','error':'Cloudy input   •   Prediction errors'}[kind],7.5,text2,False,'right')
   rect(3,y+14,504,.65,navy)
   for j,t in enumerate(['Ref. RGB','Cloudy RGB','Cloud flag','Forest label','A','DualSup','CAC']):
    label(3+j*(gap+w)+w/2,y+23,t,7.7,blue,True,'center')
   y+=31
  desc(row,i,y+5);y+=11
  gt=row[8]
  for j,img in enumerate([*row[5:9],*row[9][int(kind!='clear')]]):
   cl=[]if j<2 else [other,purple if j==2 else teal,invalid]
   if j>=4 and kind=='error':
    img=np.where(gt==2,4,np.where(img==1,np.where(gt==1,1,2),np.where(gt==1,3,0)))
    cl=[other,teal,cyan,orange,invalid]
   put(3+j*(gap+w),y,w,h,img,cl)
  y+=h+3
 key(3,y+9,purple,'Cloud flag');key(70,y+9,teal,'Forest / TP' if kind=='error' else 'Forest')
 if kind=='error':
  key(138,y+9,cyan,'False positive');key(215,y+9,orange,'False negative')
  key(304,y+9,other,'Other / TN');key(370,y+9,invalid,'Excluded')
 else:
  key(133,y+9,other,'Other');key(190,y+9,invalid,'Excluded')
  label(507,y+9,'Dates: reference / cloudy   •   Frozen seed 13',7.2,text2,False,'right')
 end({'map':'T8_cloudy_predictions','clear':'T8a_reference_predictions','error':'T8b_cloudy_errors'}[kind])
usfig()
import sys
if '--only-us' not in sys.argv:
 for k in ['map','clear','error']:panel(k)
print('RENDERED',len(stats),flush=True)


