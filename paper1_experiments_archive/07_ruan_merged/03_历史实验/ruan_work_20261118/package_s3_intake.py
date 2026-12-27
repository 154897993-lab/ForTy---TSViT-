from pathlib import Path
import json,hashlib,shutil,zipfile
root=Path(__file__).parent/'35_高辉S3接收与17项补评_20261118_v1'
out=root/'delivery';out.mkdir(exist_ok=True)
source_sha='f7507b782028f7fccc697ef999bf4a7477601c8adce164da04bc0d9618582b0a'
raw=(root/'live_preflight.stdout').read_text(encoding='utf-8').strip();verified=json.loads(raw)
assert verified['status']=='PASS' and verified['strict_loads']==44
report={'status':'MATERIAL_AND_LIVE_TRAINING_INTAKE_PASS_EVALUATION_NOT_LAUNCHED','source_archive_sha256':source_sha,'package_files_verified':16,'live_training_matrix':22,'live_best_last_strict_loads':44,'already_evaluated_model_seed_items':5,'supplement_items':17,'supplement_predictions_expected':153000,'official_test_accessed':False,'training_started_or_modified':False,'supplement_evaluation_started':False,'blocker':'New server SSH port22291 repeatedly timed out after successful intake/preflight; connectivity must return before launch','new_server':'ssh -p 22291 root@connect.westb.seetacloud.com','server_batch_plan':'/root/autodl-tmp/paper1_forty_unet/ruan_delivery_20261117/s3_supplement17_20261118_v1/batch_plan.json'}
(out/'01_接收状态.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
text='''# 高辉S3交付接收回执

本轮材料接收通过；补评尚未启动。

## 已完成

- 原ZIP完整性及16份包内文件SHA256核验通过。
- 已连上新服务器autodl-container-94dd45abcd-122b3057，并现场核对22个组别×种子，44份best/last严格加载通过。
- 核对100轮连续历史、best首次最大选模、配置与原协议一致，权重/history/cloud_audit哈希一致。
- 17项与此前5项无重复、无缺口，合起来恰好22项；B_mul仍只有seed20261113一次。
- 已在服务器建立17项独立权重快照与批次计划；现有5项权重及结果保留。

## 现在的实际状态

训练22/22；此前正式评估5/22；剩余17项待补评。服务器连接在接收后多次超时，启动命令未成功，因此不能写成“17项正在评估”。原合同、指标、场景不需要重改，不需要重训或重传数据。

恢复连接后按已准备的批次运行：17项×500验证样本×（4个主场景+7种派生设置的S2/S3）=153000份新增预测，再与此前45000份归并为全22项的198000份预测，汇总三种子与配对差值。这里是计划数量，尚未完成。

新SSH：`ssh -p 22291 root@connect.westb.seetacloud.com`。

## 可发给高辉

高辉，包收到了，文件哈希和服务器上的22项训练产物已核对通过，44份best/last严格加载也通过。训练侧这轮可以交接给我，剩余17项不用重训。我按原34号合同和冻结场景另建批次补评，保留此前5项，补齐后统一汇总三种子结果。

目前新地址22291连接连续超时，17项补评还未启动，麻烦保持实例开机并核对SSH地址；如地址变化发最新命令即可，不用重发数据。官方test继续封存。D−A的S0/零差中性沿用此前阮方确认记录，最终科学门槛判断前再核对共同口径，先补全场景指标。
'''
(out/'00_接收回执与给高辉的话.md').write_text(text,encoding='utf-8')
for p in (root/'incoming').rglob('*'):
 if p.is_file():
  dst=out/'incoming'/p.relative_to(root/'incoming');dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,dst)
for name in ['supplement17_worker.py','supplement17_preflight_remote.py']:
 shutil.copy2(Path(__file__).parent/name,out/name)
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
checks={p.relative_to(out).as_posix():sha(p) for p in out.rglob('*') if p.is_file()}
(out/'SHA256SUMS.json').write_text(json.dumps(checks,ensure_ascii=False,indent=2),encoding='utf-8')
archive=Path(__file__).parent/'35_高辉S3接收回执_待启动17项补评_20261118_v1.zip'
with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
 for p in out.rglob('*'):
  if p.is_file():z.write(p,p.relative_to(out).as_posix())
with zipfile.ZipFile(archive) as z:assert z.testzip() is None
g=Path('G:/第一篇论文');result={'archive':str(archive),'sha256':sha(archive),'G_archive':None}
if g.is_dir():
 target=g/archive.name;shutil.copy2(archive,target);assert sha(target)==sha(archive)
 folder=g/'35_高辉S3接收回执_20261118_v1';folder.mkdir(exist_ok=True)
 for name in ['00_接收回执与给高辉的话.md','01_接收状态.json']:shutil.copy2(out/name,folder/name)
 result.update(G_archive=str(target),G_readme=str(folder/'00_接收回执与给高辉的话.md'))
(root/'35_接收回执交付.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(result,ensure_ascii=False))
