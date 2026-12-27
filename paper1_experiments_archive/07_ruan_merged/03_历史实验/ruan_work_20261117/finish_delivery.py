from pathlib import Path
import sys,json,tarfile,hashlib,shutil,datetime
ROOT=Path(__file__).resolve().parent;sys.path.insert(0,str(ROOT))
from dispatch import REMOTE,G,py,download
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(4194304),b''):h.update(b)
 return h.hexdigest()
result=json.loads(py('''from pathlib import Path
import json,tarfile,hashlib
p=Path(REMOTE);t=p/'task06_protocol_materials'
c=json.loads((t/'completion.json').read_text())
assert c['status']=='DATA_STATISTICS_AND_PROTOCOL_MATERIALS_PREPARED'
for name,digest in c['outputs'].items():assert hashlib.sha256((t/name).read_bytes()).hexdigest()==digest
a=p/'task06_delivery.tar'
with tarfile.open(a,'w') as f:f.add(t,arcname='task06_protocol_materials')
print(json.dumps({'sha256':hashlib.sha256(a.read_bytes()).hexdigest()}))
'''.replace('REMOTE',repr(REMOTE))))
d=G/'06_分布统计与协议待冻结材料';d.mkdir(exist_ok=True)
a=d/'统计与协议材料.tar';download(REMOTE+'/task06_delivery.tar',a)
assert sha(a)==result['sha256']
with tarfile.open(a) as t:t.extractall(d,filter='data')
out=G/'07_交接说明与总校验';out.mkdir(exist_ok=True)
shutil.copytree(ROOT/'training_494ebd3',out/'高辉训练源码_494ebd3',dirs_exist_ok=True,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
for name in ['stage5_finalize_remote.py','stage6_remote.py','test_evaluator_v2.py']:
 shutil.copy2(ROOT/name,out/name)
receipt5=json.loads((G/'05_3000训练500验证_数据验收/task05_data_acceptance/completion.json').read_text())
assert receipt5['new_records_crc32c_rechecked']==2500 and receipt5['gaohui_all3500_loaded_on_CPU']
checks={}
for n in ['01_正式评估器v2','02_评估器自测','03_临时训练与接口验收','04_配对场景与审计','05_3000训练500验证_数据验收','06_分布统计与协议待冻结材料']:
 p=G/n;assert p.is_dir();checks[n]=sum(x.is_file() for x in p.rglob('*'))
weights=list((G/'03_临时训练与接口验收').rglob('best.pt'));assert len(weights)==2
report={'date':'2026-11-17','tasks1_to5':'completed and independently verified','task6':'statistics and protocol materials delivered; numerical thresholds and joint formal freeze remain incomplete','task7':'handoff and checksums delivered','actual_data':receipt5['actual_counts'],'source_integrity':{'new_raw_CRC32C':2500,'unchanged_old_pilot_SHA256':1000,'independent_raw_array_decode':32},'temporary_weights':[{ 'file':str(p.relative_to(G)),'sha256':sha(p),'epochs_completed':1} for p in weights],'directory_file_counts':checks,'formal_P2_started':False,'formal_test_accessed':False,'P2_release':'NO_GO','server_project':'/root/autodl-tmp/paper1_forty_unet','server_delivery':REMOTE,'raw_data_on_server_only':True,'remaining':['official train/validation full-pool distributions and numerical protection thresholds','matched batch selection evidence and common batch freeze','G/B_mul500+500100epoch engineering acceptance','final P2 namespace manifests after final sample list freeze','joint pre3000 protocol freeze']}
(out/'交付总回执.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
(G/'当前进度.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
(G/'先看这里_交付说明.md').write_text('''# 本轮交付（2026-11-17）

3000训练＋500验证实际数据已经在服务器补齐并通过验收；原始记录和NPZ不重复搬回G盘。前5项已完成，第6项的统计、均值、协议材料已交付，但正式数值门槛和共同冻结尚未完成；第7项交接及校验文件齐全。

| 文件夹 | 用途 |
|---|---|
|01|新版固定评估器源码与初版合同|
|02|28项软件测试报告|
|03|真实500+500各训练1轮的G/B_mul临时权重、配置、日志、S0接口验收|
|04|新版v2.1评估器、候选500四场景及9000条掩膜审计、两模型4000份预测验收；全部资产在tar|
|05|3000+500服务器数据路径、清单、逐文件哈希、CRC来源凭据、全3500条高辉读取器预检|
|06|八类与人工林地理分布、3000训练均值、协议草案及P2未放行原因|
|07|高辉对应版本源码、交接回执和复核脚本|

现在可给高辉：本说明、05中的数据路径/清单/复核结果、06中的G训练均值和未冻结协议材料、04的新固定评估入口。原500+500仍保留，旧临时权重只对应旧500训练均值，不能改成3000均值后继续冒充同一配置。

可以复制给高辉：
“3000训练＋500验证实际数据已补齐，通过源记录校验和你这版读取器全量预检，位置见05。固定评估器已支持G/B_mul、NA和四区域，临时模型四场景接口验收已过。03临时权重各只训练1轮，不能代替100轮工程验收。06附训练均值和协议待冻结项；先核对batch补格和G/B_mul100轮验收证据，正式P2等清单保护线、P2场景清单和共同协议冻结后再开。”

正式P2尚未开跑。方案要求官方split全池分布支持数值门槛；当前3500只是子集，不能用其分布冒充全池依据。相应保护线保留null，不擅自换样或放行。test未读取。全部模型效果只属一轮接口诊断，不是论文结论。
''',encoding='utf-8')
cmd=f'''# 在服务器执行；以下只复现接口评估，不启动正式训练。
cd {REMOTE}/task04_paired/code
/root/miniconda3/bin/python evaluate_v2.py --contract {REMOTE}/task04_paired/eval_contract.json --checkpoint {REMOTE}/task03_real_interface/training_runs/G/best.pt --checkpoint {REMOTE}/task03_real_interface/training_runs/B_mul/best.pt --out {REMOTE}/manual_replay_唯一新目录名 --device cuda --threads 2

# 数据路径和读取器预检证据
# {receipt5['data_root']}
# {receipt5['manifest']}
# {REMOTE}/task05_data_acceptance/gaohui_preflight/data_check.json
# 预检配置仅作读取验收，不是正式训练协议。
'''
(out/'服务器复现命令.txt').write_text(cmd,encoding='utf-8')
entries=[]
for p in sorted(G.rglob('*')):
 if p.is_file() and p.name not in ['SHA256SUMS.txt','总校验结果.json']:
  entries.append((p.relative_to(G).as_posix(),sha(p)))
(G/'SHA256SUMS.txt').write_text('\n'.join(d+'  '+n for n,d in entries)+'\n',encoding='utf-8')
for name,digest in entries:
 assert sha(G/name)==digest
(G/'总校验结果.json').write_text(json.dumps({'files_rehashed':len(entries),'all_match':True,'data_samples_on_server':3500,'formal_p2_frozen':False},indent=2),encoding='utf-8')
print(json.dumps({'delivery':str(G),'files_rehashed':len(entries),'all_match':True,'task6_formal_freeze':'PENDING_EVIDENCE'},ensure_ascii=False))
