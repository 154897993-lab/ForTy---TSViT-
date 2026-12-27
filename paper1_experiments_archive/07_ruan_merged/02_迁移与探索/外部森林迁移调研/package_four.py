import csv,io,zipfile,json,hashlib
from pathlib import Path
import numpy as np
d=Path('fourSpot')
rows=list(csv.DictReader(open(d/'summary.csv')))
names=dict(before='原模型',full='全参数对照',decoder='仅解码器及分类头',head='仅分类头',cloud='云区标签监督并关闭云区KL',mix25='插值25%',mix50='插值50%',mix75='插值75%')
assert len(rows)==32
f=io.StringIO()
w=csv.writer(f)
w.writerow(['方法','种子','晴空森林IoU','云区森林IoU','晴空变化pp','云区变化pp','云区森林精确率','云区森林召回率','云区二类mIoU','双目标满足'])
for seed in ['mean','13','14','15']:
 a={r['mode']:r for r in rows if r['seed']==seed}
 for mode,label in names.items():
  r=a[mode]
  x,y=[float(r[k]) for k in ('clear_forest_iou','cloud_pixels_forest_iou')]
  dx=x-float(a['before']['clear_forest_iou'])
  dy=y-float(a['before']['cloud_pixels_forest_iou'])
  w.writerow([label,seed,x,y,dx,dy,r['cloud_pixels_precision'],r['cloud_pixels_recall'],r['cloud_pixels_miou'],'是' if dx>=0 and dy>0 else '否'])
  if seed=='mean' or (dx>=0 and dy>0):print(seed,mode,*np.round([x,y,dx,dy],5))
 if seed!='mean':
  h=json.load(open(d/seed/'log.json'))
  assert h[1]['steps']=={k:0 if k.startswith('mix') else 47 for k in names if k!='before'}
path=Path('FLAIR-HUB_零云四项实验_三种子与S3回执.zip')
with zipfile.ZipFile(path,'w',8) as z:
 z.writestr('结果对照.csv',f.getvalue().encode('utf-8-sig'))
 z.writestr('说明.txt','''FLAIR-HUB 验证集，晴空500条、有云500条。指标为森林IoU百分数，按种子计算后等权平均。判断标准为相对各自微调前晴空变化≥0且云区变化>0，使用未四舍五入的数值。微小差异不能证明稳定收益。
起点为各自CAC*微调前权重。每个种子564对晴空参考图未检出云的训练样本，AdamW 5e-6，1轮47步。保留晴空标签监督。全参数对照采用0.2倍有云视图监督及1减云概率加权KL。冻结编码器组只更新d、e和分类头。仅分类头组只更新out。云区组将有云图标签监督限定在云概率≥60%的有效像素，并关闭这些像素的KL。插值采用原模型与全参数对照的权重线性组合，百分比为微调权重占比，不额外训练。
summary.csv 由逐观测混淆矩阵复算。cloud_pixels为云区，cloud_full为有云全图。每个种子一份S3回执，对应包含所有实验权重的归档。训练脚本依赖原项目，ZIP不含权重。未使用独立测试集。'''.encode('utf-8-sig'))
 for p in [*d.glob('*.txt'),*d.glob('*/log.json'),d/'summary.csv',Path('flair_fourSpot.py')]:z.write(p)
with zipfile.ZipFile(path) as z:assert z.testzip() is None and len([x for x in z.namelist() if x.endswith('.tar.txt')])==3
