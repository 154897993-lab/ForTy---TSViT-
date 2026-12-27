from pathlib import Path
import os,json,hashlib,zipfile
BASE=Path('/root/autodl-tmp/paper1_forty_unet')
package=BASE/'data_preparation/ruan_atomic10_review_20261117_v1/30_附条件批准补数与复审_20261117_v1.zip'
assert hashlib.sha256(package.read_bytes()).hexdigest()=='864e236936a366ef181a8f545b72bb810881f7fc48a568cf9f0f1fbf6951efcc'
with zipfile.ZipFile(package) as z:protocol=json.loads(z.read('pre3000_附条件补数复审稿_v3.json'))
expected=protocol['evaluation']['evaluator_sources'];found=[]
for parent,dirs,files in os.walk(BASE):
 dirs[:]=[d for d in dirs if d not in {'.git','prepared','predictions','masks','raw','source_records','01_source_records','full','__pycache__'}]
 if 'paired_v2.py' not in files:continue
 root=Path(parent);checks={rel:(root/rel).is_file() and hashlib.sha256((root/rel).read_bytes()).hexdigest()==digest for rel,digest in expected.items()}
 found.append(dict(root=str(root),all_match=all(checks.values()),checks=checks))
result=dict(accepted_evaluator_sources=expected,found=found,metadata=protocol['data_manifest_final'],
 physical_proof=json.loads((BASE/'data_preparation/ruan_atomic10_review_20261117_v1/audit/completion.json').read_text()))
print(json.dumps(result))
