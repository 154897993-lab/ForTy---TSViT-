from collect_adaptive10 import *
d=Path('zeroLR')
def read(name):
 return {(r['mode'],r['seed']):np.array([float(r[k]) for k in ['clear_forest_iou','cloud_pixels_forest_iou','cloud_pixels_recall']]) for r in csv.DictReader(open(name+'/summary.csv')) if int(r['epoch'])<=1}
new=read('zeroLR')
old=read('cohort10')
f=io.StringIO()
w=csv.writer(f)
w.writerow(['学习率','种子','晴空森林IoU','云区森林IoU','云区森林召回率','晴空变化pp','云区变化pp','召回率变化pp'])
for seed in ('mean','13','14','15'):
 base=new['before',seed]
 assert np.allclose(base,old['before',seed])
 for m in ['before','1e-5','5e-6','2e-6','1e-6','5e-7','1e-7']:
  x=old['zero',seed] if m=='1e-5' else new[m,seed]
  w.writerow([m,seed,*x,*(x-base)])
  if seed=='mean': print(m,x.round(4),(x-base).round(4))
  elif m!='before' and min((x-base)[:2])>=0:print('both',seed,m)
with zipfile.ZipFile('FLAIR_零云单轮_学习率对照.zip','w',8) as z:
 z.writestr('三种子对比.csv',f.getvalue().encode('utf-8-sig'))
 for p in [*d.glob('*.txt'),*d.glob('*/log.json'),d/'summary.csv',Path('flair_zeroLR.py'),*Path('cohort10').glob('s*_e1.tar.txt')]:z.write(p)
 z.writestr('说明.txt','FLAIR-HUB 验证集，500条晴空及500条真实云观测。按种子计算森林IoU，再取三种子均值。before为各自CAC*微调前权重，1e-5复用上轮zero第1轮，其余为本轮。使用相同564对参考图未检出云的晴云训练配对，每组AdamW更新47步，晴空交叉熵+0.2倍云图交叉熵+按1减云概率衰减的KL。回执对应S3归档，权重留在S3。'.encode('utf-8-sig'))
with zipfile.ZipFile('FLAIR_零云单轮_学习率对照.zip') as z:assert not z.testzip()
