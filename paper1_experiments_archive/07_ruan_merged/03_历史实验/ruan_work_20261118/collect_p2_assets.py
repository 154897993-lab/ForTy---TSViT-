from pathlib import Path
import sys,json,hashlib,zipfile,shutil
HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE.parent/'server_data_17128'))
from server_access import run,download
REMOTE='/root/autodl-tmp/paper1_forty_unet/ruan_delivery_20261117'
OUT=HERE/'32_P2场景与配对清单复审_v1';OUT.mkdir(exist_ok=False)
receipt_remote=REMOTE+'/32_P2场景与配对清单复审_v1_服务器回执.json'
download(receipt_remote,OUT/'服务器回执.json')
receipt=json.loads((OUT/'服务器回执.json').read_text(encoding='utf-8'))
archive=OUT.with_suffix('.zip');download(receipt['archive'],archive)
assert hashlib.sha256(archive.read_bytes()).hexdigest()==receipt['sha256']
with zipfile.ZipFile(archive) as z:
 assert z.testzip() is None
 checks=json.loads(z.read('SHA256SUMS.json'))
 for rel,digest in checks.items():assert hashlib.sha256(z.read(rel)).hexdigest()==digest
 for rel in ['README_交给高辉与组长.md','P2_audit_summary.csv','P2_manifest_binding_FOR_REVIEW.json',
   'scenes/independent_audit.json','scenes/fixed_evaluator_reader_acceptance.json','plan_before_generation.json']:
  target=OUT/rel;target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(z.read(rel))
audit=json.loads((OUT/'scenes/independent_audit.json').read_text(encoding='utf-8'))
assert audit['verified_scene_rows']==9000 and all(min(r['S2_pass_rate'],r['S3_pass_rate'])>=.95 for r in audit['summary'].values())
handoff='''高辉，P2场景与配对清单已生成并完成复审准备：主四场景2000行、七种派生7000行，8种设置S2/S3均达标。9000行掩膜重建、50次重采/回退复放和固定评估器读取全部通过；fallback全部保留。

服务器资产目录：
/root/autodl-tmp/paper1_forty_unet/ruan_delivery_20261117/p2_assets_atomic10_review_20261118_v1

请从P2_manifest_binding_FOR_REVIEW.json读取准确stage、数据绑定及清单哈希；主清单是scenes/eval_manifest.csv，派生清单是scenes/derived_manifest.csv。所有组共用本版评价资产；同一包解压时保持fields/masks相对路径。

这是独立新P2命名空间，不是将旧candidate500改名。共同冻结时确认本版哈希和stage；如果最终验证ID或生成规则变化，另升版本，不能改stage字符串来复用旧结果。训练保护线非生成者复放、源码基线标记、预算和共同签署仍待关闭，本包没有自动放行P2。
'''
(OUT/'可直接发高辉.txt').write_text(handoff,encoding='utf-8')
destination=None
g=Path(r'G:\第一篇论文')
if g.is_dir():
 destination=g/archive.name
 if destination.exists():assert hashlib.sha256(destination.read_bytes()).hexdigest()==receipt['sha256']
 else:shutil.copy2(archive,destination)
 assert hashlib.sha256(destination.read_bytes()).hexdigest()==receipt['sha256']
 target=g/OUT.name;target.mkdir(exist_ok=True)
 for p in OUT.rglob('*'):
  if p.is_file():
   dest=target/p.relative_to(OUT);dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,dest)
final=dict(status='SERVER_AND_LOCAL_P2_ASSET_PACKAGE_VERIFIED',local_archive=str(archive),G_archive=str(destination) if destination else None,
 sha256=receipt['sha256'],zip_files=len(checks)+1,verified_rows=9000,summary=receipt['summary'],P2_allowed=False)
(OUT/'本地接收验收.json').write_text(json.dumps(final,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(final,ensure_ascii=False))
