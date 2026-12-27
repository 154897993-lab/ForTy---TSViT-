from pathlib import Path
import sys,json,tarfile,hashlib
ROOT=Path(__file__).resolve().parent;sys.path.insert(0,str(ROOT))
from dispatch import REMOTE,G,py,download
JOB='/root/autodl-tmp/paper1_forty_unet/data_preparation/ruan_p2_candidate_20261116'

if __name__=='__main__':
 archive_remote=REMOTE+'/task05_delivery.tar'
 report=json.loads(py('''from pathlib import Path
import tarfile,json,hashlib
p=Path(REMOTE);job=Path(JOB);task=p/'task05_data_acceptance'
result=json.loads((task/'completion.json').read_text())
if result['status']!='CANDIDATE3500_DATA_AND_GAOHUI_LOADER_ACCEPTED':raise RuntimeError('Data acceptance not passed')
with tarfile.open(ARCHIVE,'w') as t:
 t.add(task,arcname='task05_data_acceptance')
 for name in ['03_audit','00_inputs','code','04_logs','01_source_records/receipts']:
  t.add(job/name,arcname='candidate3500/'+name)
 for name in ['02_candidate_data/candidate_manifest_3500.csv','02_candidate_data/prepared/index.csv','README_候选数据状态.md']:
  t.add(job/name,arcname='candidate3500/'+name)
 t.add(p/'stage5_finalize_remote.py',arcname='stage5_finalize_remote.py')
print(json.dumps({'bytes':Path(ARCHIVE).stat().st_size,'sha256':hashlib.sha256(Path(ARCHIVE).read_bytes()).hexdigest(),'result':result}))
'''.replace('REMOTE',repr(REMOTE)).replace('JOB',repr(JOB)).replace('ARCHIVE',repr(archive_remote))))
 dest=G/'05_3000训练500验证_数据验收';dest.mkdir(parents=True,exist_ok=True)
 archive=dest/'数据清单与验收凭据.tar';download(archive_remote,archive)
 if hashlib.sha256(archive.read_bytes()).hexdigest()!=report['sha256']:raise ValueError('G archive transfer hash mismatch')
 with tarfile.open(archive) as t:
  selected=[m for m in t.getmembers() if 'receipts' not in Path(m.name).parts and '__pycache__' not in Path(m.name).parts]
  t.extractall(dest,members=selected,filter='data')
 (dest/'README_交给高辉的数据路径.md').write_text('''# 第5项：3000训练＋500验证候选数据

实际数据已经在服务器补齐，并通过逐文件SHA256、2500条新下载原始TFRecord的CRC32C复算、原500＋500字节不变核验、32条新原始记录逐数组独立解码比对及高辉读取器全3500条CPU预检。原500训练＋500验证是当前候选3500清单的严格子集。跨根目录的旧符号链接已经内部化为硬链接或复制文件，读取器可以直接使用；不要原地修改任何数据文件。

服务器数据根目录：
`/root/autodl-tmp/paper1_forty_unet/data_preparation/ruan_p2_candidate_20261116/02_candidate_data/prepared`

服务器候选清单：
`/root/autodl-tmp/paper1_forty_unet/data_preparation/ruan_p2_candidate_20261116/02_candidate_data/candidate_manifest_3500.csv`

本地看：task05_data_acceptance/completion.json、candidate_manifest_3500_with_hashes.csv、source_receipt_checks.csv、gaohui_preflight/data_check.json、optical_duplicate_audit.json。原始新数据和实际NPZ只保留服务器；本包不重复复制影像。完整逐条下载凭据在tar中，摘要和全部数据哈希已展开。

S2为float32四季×128×128×10，已除10000转换到反射率，读取divisor必须是1；标签0忽略、1—8有效；valid_mask是光学原始有效性，不能当作真实云掩膜。波段顺序B2/B3/B4/B5/B6/B7/B8/B8A/B11/B12。

这是补齐数据和读取接口验收，不是P2清单正式冻结。官方split全池分布依据、数值保护线和共同协议尚待完成；不得直接用数据预检配置开正式训练。未执行P2、全量或官方test。本轮G/B_mul只各训练过1轮用于接口联调，另见03/04目录。
''',encoding='utf-8')
 (dest/'归档校验.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
 print(json.dumps({'task5':'COMPLETE_CANDIDATE_DATA_AND_LOADER_ACCEPTANCE','delivery':str(dest),'sha256':report['sha256']},ensure_ascii=False))
