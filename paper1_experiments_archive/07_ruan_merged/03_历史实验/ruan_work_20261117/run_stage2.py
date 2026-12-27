from pathlib import Path
import json,sys,tarfile,shutil
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT));from dispatch import REMOTE,G,py,upload,download

if __name__=='__main__':
    # Before real contracts exist, refinements discovered by tests can update
    # this new code version; no historic or scientific runs are touched.
    import package_stage1
    code=ROOT/'task01_evaluator_v2/code';shutil.copy2(ROOT/'test_evaluator_v2.py',code/'test_evaluator_v2.py')
    archive=ROOT/'task02_update.tar'
    with tarfile.open(archive,'w') as t:t.add(code.parent,arcname='task01_evaluator_v2')
    upload(archive,REMOTE+'/task02_update.tar')
    text=py("""from pathlib import Path
import tarfile,subprocess,json
p=Path(REMOTE);target=p/'task01_evaluator_v2'
if (target/'eval_contract.json').exists():raise RuntimeError('An evaluation contract already exists; create a new code version instead')
with tarfile.open(p/'task02_update.tar') as t:t.extractall(p,filter='data')
r=subprocess.run(['/root/miniconda3/bin/python',str(target/'code/test_evaluator_v2.py')],cwd=target/'code',capture_output=True,text=True)
print(r.stdout)
if r.returncode:raise RuntimeError(r.stderr)
""".replace('REMOTE',repr(REMOTE)))
    print(text)
    target=G/'02_评估器自测';target.mkdir(parents=True,exist_ok=True)
    download(REMOTE+'/task01_evaluator_v2/task02_tests/test_result.json',target/'test_result.json')
    shutil.copy2(ROOT/'test_evaluator_v2.py',target/'test_evaluator_v2.py')
    shutil.copytree(ROOT/'task01_evaluator_v2',G/'01_正式评估器v2',dirs_exist_ok=True)
