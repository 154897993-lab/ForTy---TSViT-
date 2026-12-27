from pathlib import Path
import json,hashlib,shutil,zipfile,sys,subprocess
base=Path(__file__).parent;root=base/'37_论文一P2预实验组长审阅_20261118_v1'
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
source=base/'36_P2全22项统一评估与交接_20261118_v1.zip'
assert sha(source)=='90f1de3b68b2b747aff5323443a53f8b2aef8a3e7f58fabc2886c68f2ef72940'
assert (root/'00_论文一P2预实验组长审阅报告_20261118.pdf').stat().st_size>1000
shutil.copy2(source,root/'04_完整技术底稿_36号原件.zip')
shutil.copy2(base/'36_统计独立算式复核.json',root/'05_独立算式统计复核.json')
message='''组长，P2的22项训练和统一验证评估已全部完成，三种子统计、配对差和门槛表见附件。建议先看三页PDF，Word可编辑，完整技术底稿也一并附上。

云增强在受扰场景下有效，但本轮没有全部通过验收：B_ind原始场景森林宏F1平均下降1.61个百分点，超过1点上限；D及两个B+D的边界增量未达要求；重叠训练相对独立云的S3收益存在种子方向不一致。

按原方案目前暂不直接开全量。请您审阅后决定，是否另立版本做一次开发重试，以及优先处理主B的干净场景代价、边界收益还是重叠稳定性。本轮所有结果和配置保留，官方test未使用。
'''
(root/'给组长的发送文字.txt').write_text(message,encoding='utf-8')
(root/'先看这里_文件说明.md').write_text('''# 论文一P2预实验组长审阅包

先阅读三页PDF，Word为同内容可编辑版本。随后查看02逐项门槛表，01为主场景全部指标的三种子汇总，03为完整配对差统计。04保留原36号完整技术底稿ZIP，未改原字节；05为独立算式统计复核结果。

本轮训练与评估均22/22完成，但不代表科研门槛全部通过。主B的原始场景代价、边界增量、重叠种子稳定性存在未通过项；组长待决定事项列在报告第三页。当前未启动全量，官方test继续封存。

给组长发本ZIP即可；聊天文字直接使用“给组长的发送文字.txt”。原始数据、权重和预测本体继续留在服务器。
''',encoding='utf-8')
qa={'pages':3,'renderer':'Microsoft Word native ExportAsFixedFormat; bundled Poppler PNG conversion','all_pages_visually_inspected':True,'layout_findings':'No clipping, overlap, missing glyphs or extra pages observed','source_36_zip_sha256':sha(source),'numerical_tables':'generated directly from frozen 36 CSVs; means, sample SD and paired differences retained','packaged_renderer_fallback_reason':'Packaged render_docx.py attempted; native LibreOffice unavailable on Windows, used installed Word instead'}
(root/'审阅报告复核记录.json').write_text(json.dumps(qa,ensure_ascii=False,indent=2),encoding='utf-8')
checks={p.name:sha(p) for p in root.iterdir() if p.is_file() and p.name!='SHA256SUMS.json'}
(root/'SHA256SUMS.json').write_text(json.dumps(checks,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
archive=base/'37_论文一P2预实验组长审阅交付包_20261118_v1.zip'
with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
 for p in sorted(root.iterdir()):
  if p.is_file():z.write(p,p.name)
with zipfile.ZipFile(archive) as z:
 assert z.testzip() is None
 for name,h in checks.items():assert hashlib.sha256(z.read(name)).hexdigest()==h
result={'status':'PASS','archive':str(archive),'sha256':sha(archive),'bytes':archive.stat().st_size,'PDF':str(root/'00_论文一P2预实验组长审阅报告_20261118.pdf'),'Word':str(root/'00_论文一P2预实验组长审阅报告_20261118.docx'),'G_archive':None}
g=Path('G:/第一篇论文')
if g.is_dir():
 dest=g/archive.name;shutil.copy2(archive,dest);assert sha(dest)==sha(archive)
 folder=g/root.name
 if not folder.exists():shutil.copytree(root,folder)
 else:
  for p in root.iterdir():
   if p.is_file():shutil.copy2(p,folder/p.name)
 result.update(G_archive=str(dest),G_PDF=str(folder/'00_论文一P2预实验组长审阅报告_20261118.pdf'))
sys.path.insert(0,str(base));import s3_server_gateway as s
remote='/root/autodl-tmp/paper1_forty_unet/ruan_delivery_20261117/37_论文一P2预实验组长审阅交付包_20261118_v1.zip'
for attempt in range(3):
 try:
  subprocess.run([s.original.SCP,'-P',s.PORT,*s.options(),str(archive),s.HOST+':'+remote],check=True);break
 except subprocess.CalledProcessError:
  if attempt==2:raise
code=f"from pathlib import Path\nimport hashlib,json\np=Path({remote!r})\nassert hashlib.sha256(p.read_bytes()).hexdigest()=={result['sha256']!r}\nprint(json.dumps({{'server_archive':str(p),'server_verified':True}}))"
r=s.run('/root/miniconda3/bin/python -',code.encode(),False)
if r.returncode:raise RuntimeError(r.stderr.decode())
result.update(json.loads(r.stdout))
(base/'37_组长审阅交付回执.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(result,ensure_ascii=False))
