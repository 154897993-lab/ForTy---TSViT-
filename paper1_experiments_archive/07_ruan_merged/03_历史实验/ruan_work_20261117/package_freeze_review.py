from pathlib import Path
import shutil,json,hashlib,zipfile
ROOT=Path(r'G:\第一篇论文\26_正式冻结续办核验_20261117_v1')
STAT=Path(r'G:\第一篇论文\19_本地正式冻结_20261117\续接运行_v2\run_data')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
shutil.copy2(Path(__file__).parent/'正式冻结续办说明.md',ROOT/'先看这里_正式冻结续办说明.md')
shutil.copy2(Path(__file__).parent/'propose_training_repair.py',ROOT/'替换建议演算代码.py')
for name in ['completion.json','class_support_and_geography.csv','grid_class_distribution.csv','source_shards.csv']:
    target=ROOT/'联合审计';target.mkdir(exist_ok=True)
    shutil.copy2(STAT/'population_audit'/name,target/name)
shutil.copy2(STAT/'validation_population_statistics_VERIFIED.zip',ROOT/'validation_population_statistics_VERIFIED.zip')
checks={p.relative_to(ROOT).as_posix():sha(p) for p in ROOT.rglob('*') if p.is_file() and p.name!='SHA256SUMS.json'}
(ROOT/'SHA256SUMS.json').write_text(json.dumps(checks,ensure_ascii=False,indent=2),encoding='utf-8')
archive=ROOT.with_suffix('.zip')
with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
    for p in ROOT.rglob('*'):
        if p.is_file():z.write(p,p.relative_to(ROOT).as_posix())
with zipfile.ZipFile(archive) as z:
    assert z.testzip() is None
    for rel,digest in checks.items():assert hashlib.sha256(z.read(rel)).hexdigest()==digest
print(json.dumps(dict(archive=str(archive),sha256=sha(archive),files=len(checks)+1),ensure_ascii=False))
