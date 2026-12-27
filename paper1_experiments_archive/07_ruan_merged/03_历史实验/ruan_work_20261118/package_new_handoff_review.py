from pathlib import Path
import sys,json,hashlib,shutil,zipfile
HERE=Path(__file__).resolve().parent;OUT=HERE/'31_新交接核对_v1'
sys.path.insert(0,str(HERE.parent/'server_data_17128'));from server_access import upload,run
SRC=Path(r'C:\Users\86187\xwechat_files\wxid_vnvk5uuagjwi22_644b\msg\file\2026-11')
for name in ['00_交接结论与必须条件.md','1118  -2一.docx']:shutil.copy2(SRC/name,OUT/name)
for name in ['new_handoff_probe_remote.py','verify_new_handoff_remote.py']:shutil.copy2(HERE/name,OUT/name)
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
checks={p.relative_to(OUT).as_posix():sha(p) for p in OUT.rglob('*') if p.is_file() and p.name!='SHA256SUMS.json'}
(OUT/'SHA256SUMS.json').write_text(json.dumps(checks,ensure_ascii=False,indent=2),encoding='utf-8')
archive=OUT.with_suffix('.zip')
with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
 for p in OUT.rglob('*'):
  if p.is_file():z.write(p,p.relative_to(OUT).as_posix())
with zipfile.ZipFile(archive) as z:
 assert z.testzip() is None
 for rel,digest in checks.items():assert hashlib.sha256(z.read(rel)).hexdigest()==digest
dest='/root/autodl-tmp/paper1_forty_unet/ruan_delivery_20261117/new_handoff_review_v1/'+archive.name
upload(archive,dest)
code='from pathlib import Path\nimport hashlib,json\np=Path('+repr(dest)+')\nassert hashlib.sha256(p.read_bytes()).hexdigest()=='+repr(sha(archive))+'\nprint(json.dumps(dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest(),verified=True)))'
receipt=json.loads(run('/root/miniconda3/bin/python -',code.encode()).stdout)
(HERE/'31_新交接核对_服务器回执.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(dict(local_archive=str(archive),server_receipt=receipt,G_drive_available=False),ensure_ascii=False))
