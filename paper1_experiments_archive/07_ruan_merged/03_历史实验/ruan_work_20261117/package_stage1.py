from pathlib import Path
import json,hashlib,shutil,tarfile
ROOT=Path(__file__).resolve().parent
bundle=json.loads((ROOT/'training_source_bundle.json').read_text(encoding='utf-8'))
tree={x['path']:x for x in bundle['tree']['tree']}
training=ROOT/'training_494ebd3'
for path,src in bundle['files'].items():
    raw=src.encode('utf-8');blob=hashlib.sha1(('blob '+str(len(raw))+'\0').encode()+raw).hexdigest()
    if blob!=tree[path]['sha']:raise ValueError('Git blob mismatch '+path)
    p=training/path;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(raw)
code=ROOT/'task01_evaluator_v2'/'code'
code.mkdir(parents=True,exist_ok=True)
for name in ['common.py','metrics_v2.py','contracts_v2.py','scenes_v2.py','evaluate_v2.py']:
    shutil.copy2(ROOT/name,code/name)
(code/'vendor').mkdir(exist_ok=True)
for dest,src in [('forest_unet.py','forest_unet.py'),('cloud_haze.py','ruan_vendor/vendor/cloud_haze.py')]:
    shutil.copy2(training/src,code/'vendor'/dest)
(code/'vendor/__init__.py').write_text('',encoding='utf-8')
info={'version':'ruan-fixed-eval-v2.0-20261117','source_commit':'494ebd32aa07a2c527bfa1bb80ff0cb306b5c7f0',
      'features':['eight groups','strict provenance and state_dict','GT support NA','whole/boundary/cloud/noncloud',
                  'frozen external masks','paired S2/S3 manifest validation','duplicate group/seed rejection','official test sealed'],
      'status':'CODE_READY_NOT_YET_END_TO_END_ACCEPTED','files':{p.relative_to(code).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(code.rglob('*.py'))}}
(code.parent/'source_manifest.json').write_text(json.dumps(info,ensure_ascii=False,indent=2),encoding='utf-8')
(code.parent/'README.md').write_text('''# 第1项：新版固定评估器v2

独立新目录，不覆盖历史六组评估器。支持G/B_mul与六个核心组；严格8类U-Net、组名/训练变体/来源/数据与场景哈希；零GT support为null；累计全图、边界、云区、非云区的9x9混淆矩阵再算指标。

运行：python code/evaluate_v2.py --contract CONTRACT_JSON --checkpoint CHECKPOINT --out NEW_OUTPUT --device cuda

重复--checkpoint可一次接收多个组；同一group/seed重复即拒绝。每次输出metrics.json、scene_metrics.csv、per_class.csv、confusion_matrices.json、prediction_manifest.csv、predictions与provenance。JSON NA为null，CSV NA为空。

场景输入来自明确冻结的外部掩膜，正常要求S0-S3完整及S2/S3同样本、季节、覆盖率、强度、基础几何、随机种子配对。允许显式s1接口阶段仅验收S0；其空云区返回NA，不能冒充完整四场景科学验收。官方test在本版本始终禁止。

当前为代码交付，单独测试、真实临时checkpoint和最终新paired场景在后续顺序任务中完成；不可仅据源码宣称端到端通过。
''',encoding='utf-8')
archive=ROOT/'task01_evaluator_v2.tar'
with tarfile.open(archive,'w') as t:t.add(code.parent,arcname='task01_evaluator_v2')
print(json.dumps({'archive':str(archive),'evaluator_files':len(info['files']),'training_sources':len(bundle['files'])},ensure_ascii=False))
