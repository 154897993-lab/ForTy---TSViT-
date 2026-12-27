from pathlib import Path
import zipfile,json,hashlib,csv,io,sys
source=Path(r'C:\Users\86187\xwechat_files\wxid_vnvk5uuagjwi22_644b\msg\file\2026-11\给阮_S3完成与17项补评交付包_20261118_v1.zip')
root=Path(__file__).parent/'35_高辉S3接收与17项补评_20261118_v1';root.mkdir(exist_ok=True)
sha=lambda b:hashlib.sha256(b).hexdigest()
with zipfile.ZipFile(source) as z:
 assert z.testzip() is None
 checks_name=next(n for n in z.namelist() if n.endswith('/SHA256SUMS.json'));checks=json.loads(z.read(checks_name))
 prefix=checks_name.rsplit('/',1)[0]+'/'
 passed=[]
 for rel,h in checks.items():
  if isinstance(h,dict):h=h['sha256']
  name=rel if rel in z.namelist() else prefix+rel
  assert sha(z.read(name))==h,rel;passed.append(rel)
 for name in z.namelist():
  if name.endswith('/'):continue
  rel=name[len(prefix):];p=(root/'incoming'/rel).resolve();assert p.is_relative_to((root/'incoming').resolve());p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(z.read(name))
 files=list((root/'incoming').rglob('*.csv'))
 table=next(p for p in files if p.name.startswith('交阮_待补评17项'))
 with table.open(encoding='utf-8-sig',newline='') as f:rows=list(csv.DictReader(f))
 assert len(rows)==17
 report={'archive_sha256':sha(source.read_bytes()),'hash_files_verified':len(passed),'root':str(root),'17_index':str(table),'columns':list(rows[0]),'remaining':rows}
 (root/'01_接收校验.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
 print(json.dumps({'archive_sha256':report['archive_sha256'],'verified':len(passed),'columns':list(rows[0]),'first_row':rows[0],'rows':len(rows)},ensure_ascii=False))
