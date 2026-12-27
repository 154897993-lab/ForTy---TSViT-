from pathlib import Path
import csv, json, statistics as st, zipfile, hashlib
from docx import Document
from docx.shared import Pt, Inches, RGBColor
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
E=Path('evidence')
def read(n):
 with (E/(n+'.csv')).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def k(r):return r['cohort'],r['slice'],r['method']
scores={k(r):float(r['forest_F1_pct']) for r in read('metrics')}
seeds={}
for r in read('by_seed'):
 t,p,n=[int(r[x]) for x in ('tp','fp','fn')]
 v=200*t/(2*t+p+n)
 assert abs(v-float(r['F1_pct']))<1e-9
 seeds.setdefault(k(r),[]).append(v)
assert len(scores)==128 and all(len(seeds[i])==3 and abs(st.mean(seeds[i])-v)<1e-9 for i,v in scores.items())
for r in read('contrasts'):
 if '_minus_' in r['contrast']:
  a,b=r['contrast'].split('_minus_')
  assert abs(scores[r['cohort'],r['slice'],a]-scores[r['cohort'],r['slice'],b]-float(r['delta_pp']))<1e-9
print('Rechecked',len(scores),len(read('by_seed')),len(read('contrasts')))
D=Document()
sec=D.sections[0]
sec.page_width=Inches(8.5);sec.page_height=Inches(11)
sec.left_margin=sec.right_margin=sec.top_margin=sec.bottom_margin=Inches(1)
sec.header_distance=sec.footer_distance=Inches(.5)
def elem(tag,**kw):
 o=OxmlElement('w:'+tag)
 for x,y in kw.items():o.set(qn('w:'+x),str(y))
 return o
for name,sz,bold in [('Normal',12,False),('Title',18,True),('Heading 1',15,True),('Caption',10.5,True),('Header',9,False),('Footer',10,False)]:
 s=D.styles[name];s.font.name='Times New Roman';s.font.size=Pt(sz);s.font.bold=bold;s.font.color.rgb=RGBColor.from_string('151515');s.font.italic=False
 f=s.element.get_or_add_rPr().rFonts
 for x in list(f.attrib):
  if 'theme' in x.lower():del f.attrib[x]
 f.set(qn('w:eastAsia'),'黑体' if bold else '宋体')
 pf=s.paragraph_format;pf.line_spacing=1.1;pf.space_before=Pt(10 if name=='Heading 1' else 0);pf.space_after=Pt(6);pf.keep_with_next=bold
 for z in s.element.xpath('./w:pPr/w:pBdr'):z.getparent().remove(z)
sec.header.paragraphs[0].add_run('ForTy 冻结权重跨域验证　　美国真实云配对实验').font.color.rgb=RGBColor.from_string('575757')
ft=sec.footer.paragraphs[0];ft.alignment=1;ft._p.append(elem('fldSimple',instr='PAGE'))
def title(txt,page=False):
 p=D.add_paragraph(txt,'Title');p.paragraph_format.page_break_before=page
def h(txt):D.add_paragraph(txt,'Heading 1')
def p(t,b='',small=False):
 a=D.add_paragraph()
 if b:a.add_run(b+'　').bold=True
 r=a.add_run(t)
 if small:
  r.font.size=Pt(10.5);r.font.color.rgb=RGBColor.from_string('414141')
  a.paragraph_format.space_before=Pt(4)
 return a
def table(headers,rows,widths,bold=(),left=1,sz=11,pad=65):
 tab=D.add_table(rows=0,cols=len(headers));tab.autofit=False
 for col,w in zip(tab.columns,widths):col.width=Pt(w)
 pr=tab._tbl.tblPr
 bd=elem('tblBorders')
 for side in ['top','bottom','insideH']:bd.append(elem(side,val='single',sz=5,color='CCD5D4'))
 pr.append(bd);mg=elem('tblCellMar')
 for side in ['top','bottom','left','right']:mg.append(elem(side,w=pad if side in ['top','bottom'] else 90,type='dxa'))
 pr.append(mg)
 for i,vals in enumerate([headers]+rows):
  row=tab.add_row();pr=row._tr.get_or_add_trPr();pr.append(elem('cantSplit'))
  if i==0:pr.append(elem('tblHeader'))
  for j,(txt,w,c) in enumerate(zip(vals,widths,row.cells)):
   c.width=Pt(w);c.vertical_alignment=WD_CELL_VERTICAL_ALIGNMENT.CENTER
   if i==0 or i in bold or i%2==0:c._tc.get_or_add_tcPr().append(elem('shd',fill='284B47' if i==0 else 'E1F0EB' if i in bold else 'F3F6F6'))
   a=c.paragraphs[0];a.alignment=0 if j<left else 2
   a.paragraph_format.space_before=a.paragraph_format.space_after=Pt(0);a.paragraph_format.line_spacing=1.06;a.paragraph_format.keep_with_next=i==0
   r=a.add_run(txt);r.bold=i==0 or i in bold;r.font.size=Pt(sz)
   if i==0:r.font.color.rgb=RGBColor.from_string('FFFFFF')
def cap(txt):D.add_paragraph(txt,'Caption')
allc='all_1045';sub='four_paired_seasons_560'
sc=['clear','cloudy','covered']
methods=[('A 晴空基线','A_raw'),('DualSup 双视图监督','DualSup_raw'),('CAC* 双视图监督加 KL','CACstar_raw'),('统一掩膜 DualSup','DualSup_mask'),('旧方案（晴空用 A）','FSG_111'),('改进方案（晴空融合）','Fusion_route')]
def results(c):
 rows=[[label]+[f'{scores[c,q,m]:.2f}' for q in sc] for label,m in methods]
 rows.append(['改进方案相对统一掩膜的变化']+[f"{scores[c,q,'Fusion_route']-scores[c,q,'DualSup_mask']:+.2f}" for q in sc])
 table(['推理方法','晴空','有云全图','云遮挡区'],rows,[209,75,90,94],(7,),pad=37)
title('森林分割零训练迁移补充实验')
p('在美国 1,045 个地块上直接使用 ForTy 的 9 份冻结权重。与晴空基线 A 相比，改进方案的森林 F1 在晴空平均高 0.11 个百分点，在有云全图和云遮挡区分别高 5.26 和 15.57 个百分点。晴空表现基本保持，真实云下有提升。')
cap('表 1　全量 1,045 个地块，8,373 组真实晴云配对')
results(allc)
h('四季均有配对的地块，结果方向一致')
cap('表 2　四季配对子集 560 个地块，5,172 组真实晴云配对')
results(sub)
p('表 1、表 2 的森林 F1 单位为 %，末行单位为百分点。差值按未舍入分数计算。560 个地块包含在全量中，仅用于核查结果的一致性。',small=True)
h('晴空是否保住，云下是否提升')
p('晴空由单独用 A 改为三模型融合，F1 从 81.55% 到 81.66%。差值的 95% 区间为 [−0.11, +0.33] 个百分点，支持晴空基本保持，尚不能确认稳定提升。')
p('有云时沿用旧分区融合策略，分数与旧方案相同。相对统一掩膜 DualSup，改进方案的晴空、有云全图、云区分别高 0.26、0.54、0.81 个百分点。')
title('实验思路与实施过程',True)
h('为什么要把云内、云外分开处理')
p('无云时，将 A、CAC* 和 DualSup 的判断加权融合。有云时，云内依赖其余三季，云外保留当季可用信息，再用光谱规则检查云掩膜。新旧方案只改变了晴空分支。')
h('如何构建同地点的晴云对照')
p('采用美国 2021 年 Sentinel-2 L2A 十波段影像。每块为 264 × 264 像素，网格间距 10 米。选取四季晴空影像各一张，再找同地同季、相隔 1 至 30 天的真实有云观测。每次仅替换一季，另外三季保持不变。','配对')
p('晴空整块只允许场景分类图（SCL）的 4、5、6 类。云区取 8、9、10 类，覆盖率为 10% 至 75%。云区内须有足量森林和非森林，避免只靠单一类别取得高分。','筛选')
p('采用 USGS Annual NLCD 2021 的 41、42、43 类作为森林，30 米标签按最近邻映射至 10 米。另用 ESA WorldCover 2021 树木覆盖类做筛选复核。两者均为土地覆盖产品，林缘像素存在不确定性。','标签')
p('全量共 12,553 张地块日期影像，其中晴空 4,180 张、有云 8,373 张，来自 4,232 个不同卫星产品。560 个地块四季均可配对，合计 7,412 张。','规模')
h('如何逐步检验新方案')
table(['实验步骤','具体做法'],[
['冻结权重','A、DualSup、CAC* 各使用 ForTy 原始种子 13、14、15 的权重，共 9 份。全程只推理，不训练、不微调。'],
['统一掩膜','将当前季云像素设为训练均值，其他位置保留原值。整幅图使用同一份 DualSup 预测。'],
['简单分区','云内取屏蔽当前整季后的预测，依赖另外三季。云外取仅屏蔽云像素后的预测。'],
['模型融合 F','对同种子 A、CAC*、DualSup 的森林与非森林分类分数差减半后做双曲正切变换，再按 1∶1∶2 加权判别。'],
['自适应选择 S','按 21 × 21 邻域云占比衰减当前季信号。只在云外采用此预测，云内仍固定屏蔽当前整季。'],
['光谱保护 G','用蓝光反射率及其与其他三季的差异核查云掩膜。若支持判云的像素不足云区的 15%，整图退回 A。']
],[98,370],left=2,sz=10.5,pad=50)
p('四季配对表示每季都可单独替换为有云观测。本轮没有评估多季同时受云遮挡的情况。',small=True)
title('有云分支消融与结果解读',True)
p('以简单分区为起点，分别开关模型融合 F、自适应选择 S 和光谱保护 G，得到 8 种组合。不同组合沿用同一批地块、影像、掩膜和标签。')
cap('表 3　全量地块的三因素消融，森林 F1（%）')
labels=['简单分区','仅加光谱保护','仅加自适应选择','选择＋光谱保护','仅加模型融合','融合＋光谱保护','融合＋自适应选择','完整方案']
rows=[[label]+['开' if n&b else '关' for b in (4,2,1)]+[f"{scores[allc,q,'FSG_'+format(n,'03b')]:.3f}" for q in sc[1:]] for n,label in enumerate(labels)]
table(['分区基础上的组合','F','S','G','有云全图','云遮挡区'],rows,[168,40,40,40,90,90],(5,8),pad=42)
p('表中 8 组为旧版有云分支消融。改进方案沿用最后一行的有云分支，晴空另用三模型融合。',small=True)
h('哪些步骤真正改变了结果')
p('从统一掩膜改为简单分区，云遮挡区提高 0.250 个百分点。再加入融合，提高 0.554 个百分点，95% 区间为 [0.439, 0.667]。直接融合未经掩膜处理的预测仅得 75.50%，低于统一掩膜的 78.98%。','分区与融合')
p('在分区融合上加入 S，有云全图仅提高 0.009 个百分点，95% 区间为 [−0.009, 0.030]。云区预测路径固定，因此 S 的云区增量必为零。当前实验尚未验证在云内动态选择参考季节的价值。','自适应选择')
p('在融合与选择上再加 G，有云全图下降 0.025 个百分点，云区提高 0.006 个百分点，两项区间均跨零。完整版相对分区融合的额外收益有限。','光谱保护')
h('三个种子的结果是否一致')
p('改进方案较统一掩膜的有云全图、云区增益的 95% 区间分别为 [0.36, 0.74]、[0.49, 1.18] 个百分点。三个种子的云区增益分别为 +1.39、+0.04、+1.00 个百分点，幅度有差异。')
p('相对 A，三个种子的晴空变化为 +0.13、+0.33、−0.13 个百分点。复测使用同一批已分析地块，结论限于本次筛选的样本和单季受云场景。')
p('统计方法　每个种子汇总森林 TP、FP、FN 后计算正类 F1，三个种子等权平均。按 1° 空间块配对重抽样 5,000 次。全量 130 块、子集 105 块。区间未做多重比较校正。',small=True)
D.core_properties.title='真实云下的森林分割迁移与消融实验'
D.core_properties.author='森林分割研究组'
D.save('森林分割零训练迁移_补充实验.docx')

