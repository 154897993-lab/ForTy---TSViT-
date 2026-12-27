from pathlib import Path
import os,json
root=Path('/root/autodl-tmp/paper1_forty_unet')
found=[]
for parent,dirs,files in os.walk(root):
 dirs[:]=[d for d in dirs if d not in {'.git','prepared','predictions','raw','__pycache__','masks','npz','node_modules'}]
 for name in files:
  if any(x in name.lower() for x in ['batch','pre3000','补格','共同协议','训练侧','confirmed']):
   p=Path(parent)/name
   found.append(dict(path=str(p),bytes=p.stat().st_size,mtime=p.stat().st_mtime))
print(json.dumps(sorted(found,key=lambda v:v['mtime'],reverse=True)[:70],ensure_ascii=False))
