from reportlab.pdfgen.canvas import Canvas
from reportlab.pdfbase import pdfmetrics as pm
from reportlab.pdfbase.ttfonts import TTFont
import fitz,zipfile,csv,io,pathlib,tempfile
p=next(pathlib.Path('.').glob('FLAIR-HUB_5组*.zip'))
z=zipfile.ZipFile(p)
r={(d['method'],d['stage'],d['coverage_pct'],d['region']):d for d in csv.DictReader(io.StringIO(z.read('test_regions.csv').decode('utf-8-sig'))) if d['seed']=='mean'}
groups=['A','DualSup','CACstar','ACloudAug','CACNoKL']
names=['A 晴空基线','DualSup','CAC*','普通云增强','CAC* 去 KL']
def pair(g,b='5-100',region='cloud_pixels',metric='forest_IoU'):
 return ' → '.join('%.2f'%float(r[g,t,b,region][metric]) for t in ['before','after'])
for f,s in [('Y',''),('B','bd')]:pm.registerFont(TTFont(f,'C:/Windows/Fonts/msyh'+s+'.ttc'))
file='FLAIR-HUB_真实云森林分割_五组外测总结.pdf'
c=Canvas(file,pagesize=(600,840))
c.setTitle('FLAIR-HUB 真实云森林分割 | 五组外测总结')
ink='#142D41';teal='#006F69'
def tx(y,s,size=13,x=30,b=False,color=ink,mid=False):
 font='B' if b else 'Y'
 w=pm.stringWidth(s,font,size)
 assert mid or x+w<590,(s,w)
 c.setFillColor(color);c.setFont(font,size)
 (c.drawCentredString if mid else c.drawString)(x,840-y,s)
def head(n,s):
 tx(34,'PAPER 01     /     FLAIR-HUB     •     真实云外部验证',11,b=True,color=teal)
 tx(34,f'{n}   /   2',11,x=530)
 tx(78,s,23,b=True)
 tx(814,'阮业诚     /     五组方法 × 三个随机种子     /     2026.12.17',10,color=teal)
def table(y,rows,widths,h=29,size=12):
 for i,row in enumerate(rows):
  c.setFillColor(ink if i==0 else ('#E6F4F1' if 'CAC*' in row else ('#EEF3F7' if i%2 else '#F8FAFC')))
  c.rect(30,840-y-h,540,h,fill=1,stroke=0)
  x=30
  for t,w in zip(row,widths):
   assert pm.stringWidth(t,'B',size)<w,(t,w)
   tx(y+h*.65,t,size,x+w/2,i==0 or 'CAC*' in row,'white' if not i else ink,True)
   x+=w
  y+=h
def para(y,lines,size=13):
 for i,l in enumerate(lines):tx(y+21*i,l,size)
head(1,'真实云下能找回更多森林，但误报也增加')
para(111,['微调前，DualSup 和 CAC* 的云区森林 IoU 比 A 高 13.79 和 11.99 个百分点。','同一批云区内，二类 mIoU 分别低 6.66 和 4.66 个百分点。两类合看，收益有限。'])
tx(177,'五组外测均值   /   微调前 → 微调后，单位为 %',15,b=True,color=teal)
table(191,[['方法','晴空森林 IoU','云区森林 IoU','云区二类 mIoU','云区误报率']]+[[n,pair(g,'0-5','full'),pair(g),pair(g,metric='mIoU'),pair(g,metric='FPR')] for g,n in zip(groups,names)],[96,111,111,115,107],30,11.5)
para(392,['晴空按覆盖率低于 5% 的场景全图计分。云区只统计有云场景中被云掩膜标记的像素。','二类 mIoU 对森林与非森林等权。误报率为真实非森林像素中被预测成森林的比例。'],11.5)
tx(452,'晴空代价与温和训练',15,b=True,color=teal)
para(480,['相对同期 A，CAC* 晴空森林 IoU 微调前低 1.68 个百分点，微调后低 2.07 个点。','DualSup 对应低 2.46 和 2.63 个点。微调没有消除晴空差距。','CAC* 微调后，云区误报率从 43.49% 降至 17.10%，森林召回率从 51.83% 降至','24.12%。二类 mIoU 提高 4.24 个点，森林 IoU 下降 7.93 个点，漏检增多。'])
tx(584,'KL 的贡献取决于评价指标和训练阶段',15,b=True,color=teal)
para(611,['与去 KL 组相比，CAC* 微调前云区森林 IoU 高 4.21 个点，95% 区间为 2.53 至','6.06 个点。微调后优势缩至 1.51 个点，区间为 −0.15 至 3.16，跨过零。','普通云增强微调后的云区二类 mIoU 最高（41.44%），比 A 高 1.12 个点，','95% 区间为 −0.47 至 2.76 个点，尚难确认整体优势。'])
para(726,['单日期 U-Net 森林二分类。每组训练 100 轮，每 5 轮验证，以晴空和云区森林 IoU 等权选优。','温和训练使用 1,210 对训练样本，学习率 0.00001，追加 1 轮。A 只使用晴空侧。','种子 13、14、15 等权平均。差值用未舍入数据计算，单位为百分点。'],11)
c.showPage()
head(2,'云覆盖率分档与同位置晴云对比')
para(111,['测试集共 1,500 条观测，来自 520 个地理区域，晴空和有云各 750 条。','下表按场景覆盖率分档，仅计算各档云遮挡像素的森林 IoU。'])
tx(174,'云区森林 IoU（%）  /  微调前 → 微调后',15,b=True,color=teal)
bands=['5-20','20-40','40-60','60-80','80-100']
table(190,[['覆盖率','条数','A','DualSup','CAC*','普通云增强','去 KL']]+[[b+'%',r['A','before',b,'cloud_pixels']['n_obs']]+[pair(g,b) for g in groups] for b in bands],[63,37,88,88,88,88,88],29,10.4)
para(388,['微调后，60%–80% 档的 CAC* 为 23.31%，A 为 13.75%。到 80%–100% 档，','两者降至 13.02% 和 9.11%。最高档的 CAC* 二类 mIoU 为 37.84%，低于 A 的','39.01%。分档反映遮挡面积，云掩膜采用概率阈值 60，无法据此区分云的厚度。'],12.5)
tx(470,'同位置森林 IoU（%）  /  微调前 → 微调后',15,b=True,color=teal)
table(484,[['方法','同位置晴天','同位置云天']]+[[n,pair(g,region='paired_clear'),pair(g,region='paired_cloud')] for g,n in zip(groups,names)],[160,190,190],26)
para(662,['161 个区域共 179 对影像，日期相隔最多 30 天，仅比较云天被遮挡、晴天有效且','无云的同一批像素。微调后，DualSup 和 CAC* 的配对云区森林 IoU 比 A 高 1.36','和 1.87 个点，两项 95% 区间均跨零。同位置子集上的优势仍有不确定性。'],12.4)
para(749,['按地理区域配对重采样 2,000 次，报告百分位 95% 区间。云量分档为探索性分析，末档含 100%。','样本按含林条件筛选。该地理留出集此前用于短训练评估，本轮权重均按验证集选择。'],11)
c.save()
doc=fitz.open(file)
for i,page in enumerate(doc):
 assert '森林' in page.get_text()
 out=pathlib.Path(tempfile.gettempdir())/f'flairbrief{i}.png'
 page.get_pixmap(matrix=fitz.Matrix(.62,.62)).save(str(out));print(out)
