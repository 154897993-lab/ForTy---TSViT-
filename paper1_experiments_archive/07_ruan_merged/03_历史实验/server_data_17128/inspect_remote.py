import importlib.util, json, os, pathlib, shutil
p = pathlib.Path('/root/autodl-tmp/paper1_forty_unet')
out = {'dependencies': {m:bool(importlib.util.find_spec(m)) for m in ['numpy','tensorflow','google_crc32c','torch']},
       'disk':dict(zip(['total','used','free'],shutil.disk_usage(p))), 'review_files':[],'datasets':[]}
for d in (p/'data').iterdir():
    if d.is_dir():
        files = list(d.rglob('*.npz'))
        out['datasets'].append({'path':str(d),'npz':len(files),'bytes':sum(f.stat().st_size for f in files)})
if (p/'review').exists():
    for f in (p/'review').rglob('*'):
        if f.is_file() and f.suffix in ('.md','.json') and len(f.relative_to(p/'review').parts)<4:
            info={'path':str(f),'bytes':f.stat().st_size}
            if f.stat().st_size<18000:
                info['content']=f.read_text(errors='replace')
            out['review_files'].append(info)
print(json.dumps(out,ensure_ascii=False,indent=2))
