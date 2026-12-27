from pathlib import Path
import json,csv,hashlib,sys,zipfile,platform,importlib.metadata,shutil
ROOT=Path('/root/autodl-tmp/paper1_forty_unet/ruan_delivery_20261117/p2_assets_atomic10_review_20261118_v1')
ASSETS=ROOT/'scenes';sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):
 with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def save(p,value):p.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def main():
 status=json.loads((ROOT/'job_status.json').read_text());assert status['stage']=='P2_SCENES_AND_PAIRING_REVIEW_READY'
 audit=json.loads((ASSETS/'independent_audit.json').read_text());assert audit['verified_scene_rows']==9000
 assert audit['status']=='P2_SCENE_ASSETS_REVIEW_PASS_PENDING_JOINT_FREEZE'
 sys.path.insert(0,str(ROOT/'code/accepted_evaluator'))
 from scenes_v2 import load_scene_rows,load_masks
 data=read(ROOT/'inputs/manifest_3500.csv');ids={int(r['sample_id']) for r in data if r['split']=='validation'}
 main=load_scene_rows(ASSETS/'eval_manifest.csv',ids,audit['stage']);derived=read(ASSETS/'derived_manifest.csv')
 rows=main+derived
 for i,row in enumerate(rows):
  binary,soft=load_masks(row,ASSETS/'eval_manifest.csv')
  assert hashlib.sha256(binary.tobytes()).hexdigest()==row['binary_sha256']
  assert hashlib.sha256(soft.tobytes()).hexdigest()==row['soft_sha256']
  if (i+1)%3000==0:print(json.dumps(dict(native_reader_rows=i+1,expected=9000)),flush=True)
 save(ASSETS/'fixed_evaluator_reader_acceptance.json',dict(status='ACCEPTED_V2_1_READER_ALL9000_ROWS_PASS',
  rows=9000,stage=audit['stage'],frozen=False,P2_allowed=False,official_test_accessed=False))
 summary=[]
 for setting,r in audit['summary'].items():summary.append(dict(setting=setting,pairs=r['pairs'],
  S2_pass_rate=r['S2_pass_rate'],S3_pass_rate=r['S3_pass_rate'],S3_fallbacks=r['S3_fallbacks'],
  max_coverage_error=r['max_coverage_error'],S2_iou_mean=r['S2_iou_distribution']['mean'],S3_iou_mean=r['S3_iou_distribution']['mean']))
 with (ROOT/'P2_audit_summary.csv').open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(summary[0]));w.writeheader();w.writerows(summary)
 binding=dict(status='P2_VALIDATION_SCENE_BINDING_FOR_JOINT_REVIEW',frozen=False,P2_allowed=False,
  stage=audit['stage'],split='validation',validation_samples=500,source_manifest_sha256=audit['data_manifest_sha256'],
  source_data_root='/root/autodl-tmp/paper1_forty_unet/data_preparation/ruan_atomic10_review_20261117_v1',
  scene_directory=str(ASSETS),eval_manifest=dict(path=str(ASSETS/'eval_manifest.csv'),sha256=sha(ASSETS/'eval_manifest.csv'),rows=2000),
  derived_manifest=dict(path=str(ASSETS/'derived_manifest.csv'),sha256=sha(ASSETS/'derived_manifest.csv'),rows=7000),
  scene_manifests={name:dict(path=str(ASSETS/name),sha256=sha(ASSETS/name),rows=500) for name in
   ['manifest_S0.csv','manifest_S1.csv','paired_manifest_S2.csv','paired_manifest_S3.csv']},
  independent_audit_sha256=sha(ASSETS/'independent_audit.json'),
  region_manifest_sha256=sha(ASSETS/'region_derivation_manifest.csv'),
  region_scope='geometric unions/complements only; semantic support computed later with unknown GT ignored',
  source_code_hashes=audit['source_hashes'],official_test_accessed=False,
  remaining=['non-generator training threshold replay','source-baseline marker clarification',
   'actual budget and both-side pre3000 signature; no automatic training launch'])
 save(ROOT/'P2_manifest_binding_FOR_REVIEW.json',binding)
 versions={}
 for name in ['numpy','scipy','torch']:
  try:versions[name]=importlib.metadata.version(name)
  except importlib.metadata.PackageNotFoundError:pass
 save(ROOT/'runtime_versions.json',dict(python=platform.python_version(),packages=versions))
 (ROOT/'README_交给高辉与组长.md').write_text('''# P2场景与配对清单复审交付

## 本轮已完成

基于已落地的固定原子替换版3000train+500validation（全清单SHA256=996d78bd3bca6421adba799bb4833195229b9ab3c9fbadcc358af7238adce919），仅使用500个validation标识，不读取影像或标签，独立生成P2资产。全部模型应共用同一版评价清单。

- 主四场景2000行：S0不额外加云；S1单季合成云；S2双季独立放置合成云；S3双季空间重叠合成云。
- S0/S1各有独立清单；S2/S3各500行配对清单，共用pair_id、源几何、季节、覆盖率、强度、物理随机种子，仅空间放置不同。
- 七种派生设置共7000行：strict(.7/heavy)，intensity_light/medium/heavy（覆盖率.4），coverage_.2/.4/.7（medium）。派生S2/S3继续继承同一pair_id。
- 9000行场景记录已独立重建二值/软掩膜并校验文件和数组哈希；4000对(setting,sample_id)完成配对、覆盖率、IoU、重采/回退复放。已验收固定评估器v2.1又复读9000行并逐项核对数组哈希。
- 8种设置S2/S3分别要求至少95%达标；覆盖率容差±.02；S3逐对IoU>=.60作为合格条件，最多50次重采。全部fallback保留，未删行、未换种子、未更换命名空间重新挑结果。各设置实际数值见P2_audit_summary.csv及scenes/independent_pair_audit.csv。
- S2不设IoU上限、不按IoU筛选，只报告真实分布。合成几何采用toroidal np.roll保面积；环绕边界是模拟局限，不宣称是真实云。
- 云区/非云区几何并集与补集及哈希见region_derivation_manifest.csv；这是几何像素数，不是排除unknown后的语义support。边界及语义support由正式评价器在读取GT后按已定规则计算。

## 高辉接收入口

共享服务器本目录下：scenes/eval_manifest.csv是主2000行；scenes/derived_manifest.csv是派生7000行；P2_manifest_binding_FOR_REVIEW.json给出绝对路径、stage和全部清单哈希。解析掩膜须相对于清单所在的scenes目录，解压时保留fields/masks相对结构。

代码采用已验收v2.1原件，9个源码SHA与上一轮完全一致；本次没有修改云引擎、模型或评价实现。新stage=p2_pre3000_atomic10_review_v1_20261118，seed=20261116，事前声明在plan_before_generation.json。旧candidate500资产未复用。

## 仍是复审版

本次只完成P2场景数据准备与审计，没有运行模型训练或产生模型效果指标。训练保护线非生成者复放、源码基线标记、预算和共同签署仍需关闭。frozen=false、P2_allowed=false。不要将掩膜审计通过直接理解为P2训练放行。官方test继续物理封存。

压缩包包含清单、掩膜、源场、已验收源码、独立审计、读取验收和SHA256SUMS.json；不包含原始影像或模型权重。旧生成器audit中的candidate措辞保存在upstream_scope_wording，当前scope已明确为本版P2复审资产；历史资产未改写。
''',encoding='utf-8')
 for name in ['p2_assets_job_remote_20261118_v1.py']:
  shutil.copy2(ROOT.parent/name,ROOT/'code'/name)
 # Do not include a self-referential ZIP or checksum file in the manifest.
 files=[p for p in ROOT.rglob('*') if p.is_file() and p.name!='SHA256SUMS.json' and p.suffix!='.zip']
 hashes={p.relative_to(ROOT).as_posix():sha(p) for p in files};save(ROOT/'SHA256SUMS.json',hashes)
 archive=ROOT.parent/'32_P2场景与配对清单复审_v1.zip'
 if archive.exists():raise FileExistsError('Preserve previous P2 delivery')
 with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
  for p in files+[ROOT/'SHA256SUMS.json']:z.write(p,p.relative_to(ROOT).as_posix())
 with zipfile.ZipFile(archive) as z:
  assert z.testzip() is None
  for rel,digest in hashes.items():assert hashlib.sha256(z.read(rel)).hexdigest()==digest
 result=dict(status='P2_SCENE_PACKAGE_SERVER_VERIFIED_REVIEW_ONLY',archive=str(archive),sha256=sha(archive),
  bytes=archive.stat().st_size,files=len(hashes)+1,rows=9000,summary=summary,P2_allowed=False)
 save(ROOT.parent/'32_P2场景与配对清单复审_v1_服务器回执.json',result)
 print(json.dumps(result),flush=True)
if __name__=='__main__':main()
