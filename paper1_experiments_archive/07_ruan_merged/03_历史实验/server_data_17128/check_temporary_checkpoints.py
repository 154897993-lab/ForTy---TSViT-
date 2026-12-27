"""Read-only checkpoint inventory; inspect saved metadata, never run inference."""
from pathlib import Path
from collections import Counter
import os,json,hashlib
import torch

roots=[Path('/root/autodl-tmp'),Path('/root/autodl-fs'),Path('/tmp'),Path('/root')]
skip={'miniconda3','anaconda3','.cache','.ssh','.git','.vscode-server','node_modules','site-packages','__pycache__'}
seen=set();weights=[];handoffs=[];archives=[];scan_errors=[]
def walk_error(e):scan_errors.append({'path':e.filename,'error':type(e).__name__})
for root in roots:
 if not root.exists():continue
 for base,dirs,files in os.walk(root,topdown=True,followlinks=False,onerror=walk_error):
  dirs[:]=[d for d in dirs if d not in skip and not (root==Path('/root') and Path(base)==root and d in ['autodl-tmp','autodl-fs'])]
  for name in files:
   p=Path(base)/name
   try:
    resolved=str(p.resolve())
    if resolved in seen:continue
    seen.add(resolved)
    if p.suffix.lower() in {'.pt','.pth','.ckpt','.safetensors'}:weights.append(p)
    if 'handoff' in name.lower() and p.suffix=='.json':handoffs.append(p)
    if p.suffix.lower() in {'.zip','.gz','.tar','.7z'} and any(x in str(p).lower() for x in ['smoke','b_mul','bmul','interface','checkpoint']):archives.append({'path':str(p),'bytes':p.stat().st_size})
   except OSError as e:scan_errors.append({'path':str(p),'error':type(e).__name__})

cache={};entries=[];errors=[]
for p in sorted(weights):
 try:
  st=p.stat();key=(st.st_dev,st.st_ino)
  if key not in cache:
   try:ck=torch.load(p,map_location='cpu',weights_only=True,mmap=True)
   except RuntimeError as e:
    if 'mmap' not in str(e).lower():raise
    ck=torch.load(p,map_location='cpu',weights_only=True)
   if not isinstance(ck,dict):raise ValueError('Checkpoint is not a dictionary')
   prov=ck.get('provenance',{})
   if not isinstance(prov,dict):prov={}
   meta={'group':prov.get('group',ck.get('group')),'native_group':prov.get('native_group'),
         'training_variant':prov.get('training_variant',ck.get('training_variant')),
         'train_seed':prov.get('train_seed',ck.get('seed')),'epoch':ck.get('epoch'),
         'model_config':ck.get('model_config'),'provenance_fields':sorted(prov)}
   cache[key]=meta
   del ck
  entries.append({'path':str(p),'bytes':st.st_size,**cache[key]})
 except Exception as e:errors.append({'path':str(p),'error':repr(e)[:400]})

targets=[e for e in entries if e['group'] in ['G','B_mul'] or e['native_group'] in ['G','B_mul'] or e['training_variant'] in ['rect_erase','multiplicative']]
for e in targets:
 h=hashlib.sha256()
 with open(e['path'],'rb') as f:
  for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
 e['sha256']=h.hexdigest()
handoff_groups=[]
for p in handoffs:
 try:
  v=json.loads(p.read_text());records=v.get('checkpoints',[]) if isinstance(v,dict) else []
  handoff_groups.append({'path':str(p),'groups':sorted({str(r.get('delivery_group',r.get('group'))) for r in records if isinstance(r,dict)})})
 except Exception as e:errors.append({'path':str(p),'error':repr(e)[:200]})
print(json.dumps({'scope':[str(p) for p in roots],'checkpoint_files_found':len(weights),'metadata_read':len(entries),
                 'group_counts':dict(Counter(str(e['group']) for e in entries)),
                 'G_B_mul_matches':targets,'unreadable':errors,'scan_errors':scan_errors,
                 'handoffs':handoff_groups,'possible_smoke_archives':archives,
                 'all_checkpoint_metadata':entries,'training_or_inference_run':False,'official_test_accessed':False},ensure_ascii=False))
