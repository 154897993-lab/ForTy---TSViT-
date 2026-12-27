from pathlib import Path
import json,sys,shutil
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'server_data_17128'))
from server_access import run,upload,download
REMOTE='/root/autodl-tmp/paper1_forty_unet/ruan_delivery_20261117'
G=Path(r'G:\第一篇论文\15_评估器与配对审计交付_20261117')

def py(code,check=True):
    r=run('/root/miniconda3/bin/python -',code.encode('utf-8'),check=False)
    if r.stderr:sys.stderr.buffer.write(r.stderr)
    if check:r.check_returncode()
    return r.stdout.decode('utf-8','replace')

def stage1():
    print(py('from pathlib import Path\nPath('+repr(REMOTE)+').mkdir(parents=True,exist_ok=True)'))
    upload(ROOT/'task01_evaluator_v2.tar',REMOTE+'/task01_evaluator_v2.tar')
    print(py("""from pathlib import Path
import tarfile,json,hashlib,subprocess
p=Path(REMOTE)
target=p/'task01_evaluator_v2'
if target.exists():raise RuntimeError('Stage1 target already exists; preserve it')
with tarfile.open(p/'task01_evaluator_v2.tar') as t:t.extractall(p,filter='data')
record=json.loads((target/'source_manifest.json').read_text())
for rel,digest in record['files'].items():
 f=target/'code'/rel
 if hashlib.sha256(f.read_bytes()).hexdigest()!=digest:raise ValueError('Source hash mismatch '+rel)
r=subprocess.run(['/root/miniconda3/bin/python',str(target/'code/evaluate_v2.py'),'--help'],capture_output=True,text=True)
if r.returncode:raise RuntimeError(r.stderr)
receipt={'stage':1,'status':'CODE_COMPILE_IMPORT_AND_CLI_PASS','source_files':len(record['files']),'runtime_cli_help':r.stdout,'end_to_end_accepted':False}
(target/'code_import_receipt.json').write_text(json.dumps(receipt,indent=2))
print(json.dumps(receipt))
""".replace('REMOTE',repr(REMOTE))))
    G.mkdir(parents=True,exist_ok=True)
    shutil.copytree(ROOT/'task01_evaluator_v2',G/'01_正式评估器v2',dirs_exist_ok=True)
    download(REMOTE+'/task01_evaluator_v2/code_import_receipt.json',G/'01_正式评估器v2/code_import_receipt.json')
    print(json.dumps({'G_delivery':str(G/'01_正式评估器v2'),'server':REMOTE+'/task01_evaluator_v2'},ensure_ascii=False))

if __name__=='__main__':
    if sys.argv[1]=='stage1':stage1()
    elif sys.argv[1]=='pyfile':print(py(Path(sys.argv[2]).read_text(encoding='utf-8')))
