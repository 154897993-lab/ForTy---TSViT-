from pathlib import Path
import json,csv,zipfile,statistics,hashlib
p=next(Path('.').glob('FLAIR-HUB_5组*.zip'))
assert hashlib.sha256(p.read_bytes()).hexdigest()==p.with_suffix('.sha256.txt').read_text().split()[1]
z=zipfile.ZipFile(p)
rows=[]
for g in ['A','DualSup','CACstar','ACloudAug','CACNoKL']:
 for s in (13,14,15):
  path=f'{g}/seed{s}/'
  raw=z.read(path+'curve.json')
  assert hashlib.sha256(raw).hexdigest() in z.read(path+'valid_receipt.txt').decode()
  curve=[r for r in json.loads(raw) if 'metric' in r]
  base=max(curve,key=lambda r:r['metric'])
  available=[r for r in curve if r['epoch']%10==0 or r==base]
  for label,pool in [('原等权',[base]),('晴空优先',curve),('可恢复候选',available),('云区最多损失2pp',[r for r in available if r['cloud']>=base['cloud']-.02]),('末轮',[curve[-1]])]:
   r=max(pool,key=lambda x:x['clear'])
   rows.append([g,s,label,r['epoch'],r['clear']*100,r['cloud']*100,(r['clear']-base['clear'])*100,(r['cloud']-base['cloud'])*100])
with open('晴空权重对照_验证集.csv','w',encoding='utf-8-sig',newline='') as out:
 w=csv.writer(out)
 w.writerow(['模型','种子','规则','轮次','晴空IoU%','云区IoU%','晴空变化pp','云区变化pp'])
 w.writerows(rows)
 for g in dict.fromkeys(r[0] for r in rows):
  for label in dict.fromkeys(r[2] for r in rows):
   rr=[r for r in rows if r[0]==g and r[2]==label]
   line=[g,'平均',label,'',*[round(statistics.mean(a),3) for a in list(zip(*rr))[4:]]]
   w.writerow(line)
   if g in ('A','DualSup','CACstar'):print(line)
