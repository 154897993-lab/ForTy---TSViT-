import sys,zipfile,collections
sys.argv.append('expand')
exec(open('ign_screen.py',encoding='utf-8-sig').read().split('with ThreadPoolExecutor(5)')[0])
audit=list(csv.DictReader(open(root/'audit.csv')))
assert len(audit)==len(windows)
print(collections.Counter(r['status'] for r in audit))
data=list(csv.DictReader(open(root/'all.csv')))
assert len(data)==sum(int(r['pairs']) for r in audit if r['status']=='pass')
selected={}
good=[]
for r in data:
 if min(int(r[k]) for k in ['pure_forest_20m','pure_nonforest_20m'])<100:continue
 good.append(r)
 key=int(r['x_32630']),int(r['y_32630'])
 selected.setdefault(key,r)
print(len(data),len(good),len(selected),len(set((r['lon'],r['lat'],r['cloud']) for r in good)))
print('high',len({(r['lon'],r['lat']) for r in good if min(int(r['scl9_pure_forest']),int(r['scl9_pure_nonforest']))>=25}))
print('days',collections.Counter(r['cloud'] for r in selected.values()))
arrays={}
for (x,y),r in selected.items():
 m=getmask(float(r['lon']),float(r['lat']),x,y);tag=f'{x}_{y}'
 arrays[tag+'_forest']=m
 for date,z in scenes[x,y].items():arrays[tag+'_'+date.isoformat()]=z
 assert np.isin(arrays[tag+'_'+r['clear']],[4,5,6]).all()
 a=np.isin(arrays[tag+'_'+r['cloud']],[8,9,10])
 assert (a&(m.reshape(64,2,64,2).sum(axis=(1,3))==4)).sum()==int(r['pure_forest_20m'])
np.savez_compressed(root/'masks.npz',**arrays)
for filename,rows in [('selected.csv',selected.values()),('strict_pairs.csv',good)]:
 with open(root/filename,'w',newline='') as fp:
  w=csv.DictWriter(fp,fieldnames=list(data[0]));w.writeheader();w.writerows(rows)
(root/'说明.txt').write_text(f"""Landes 晴云配对筛查 | 2021 年 7–9 月 | 仅数据筛查
两个原地块及120个规则网格候选，先排除与已知 FLAIR ROI 距离不足 1 km 或与已保留中心距离不超过 1.8 km 的地块。剩 {len(audit)} 个，中心对齐 UTM 30N 网格，边长 1280 m。距离列为 Lambert 93 下保守估算。
audit.csv 初筛记录。森林占比限定 20%–85%，避免几乎全是森林导致无法衡量误报。配对相差不超过30天。晴空全窗仅SCL 4/5/6，云图无0/1/11，8/9/10占10%–75%，阴影不作云，云下两类各至少100个10m标签像素。
all.csv 初筛 {len(data)} 对。strict_pairs.csv 加严后 {len(good)} 对。每个20m格内4个10m中心标签一致才计入纯格，两类云下各至少100格。纯格只是标签一致，不保证实景完全均一。scl9是高概率云，不代表物理厚度。
selected.csv 每地块取一对，共 {len(selected)} 个，先选间隔最短，同间隔取最早云日再取最早晴日。多日期配对不独立。结果只适用于筛选后的森林混合景观。
masks.npz 键为中心东坐标_北坐标_forest（128×128布尔值）或中心东坐标_北坐标_日期（64×64原始SCL），北向上。catalog.json 为 Earth Search 目录，按日期取北侧第一个地块 T30TXQ，其余 T30TXP。输入SCL均通过目录SHA256校验。
森林矢量来自 https://data.geopf.fr/wfs/ows 图层 IGNF_MASQUE-FORET.2021-2023:masque_foret ，使用2021年标签。影像目录 https://earth-search.aws.element84.com/v1/search 。SCL 自动分类仍需目视抽检，未做模型推理或四季可用性验证。
""",encoding='utf-8-sig')
with zipfile.ZipFile('overnight_verified/Landes_晴云配对筛查.zip','w',zipfile.ZIP_DEFLATED) as z:
 for n in ['说明.txt','audit.csv','all.csv','strict_pairs.csv','selected.csv','masks.npz','catalog.json']:z.write(root/n,n)
 for n in ['ign_screen.py','ign_report.py','probe_ign_transfer.py']:z.write(n,n)
