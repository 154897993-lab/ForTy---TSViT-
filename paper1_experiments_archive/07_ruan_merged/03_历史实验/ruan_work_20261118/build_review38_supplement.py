from pathlib import Path
import json,hashlib,zipfile,shutil,csv,sys,subprocess
base=Path(__file__).parent;out=base/'39_组长38号审查补证与执行边界_20261118_v1';out.mkdir(exist_ok=True)
source38=Path(r'C:\Users\86187\xwechat_files\wxid_vnvk5uuagjwi22_644b\msg\file\2026-11\38_论文一P2预实验组长审查回复清单_20261118.md')
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
archive32=base/'32_P2场景与配对清单复审_v1.zip';assert sha(archive32)=='c916967e996efb03ea2ae1193189923ca6984213260701d542c8e28b54bf3abb'
with zipfile.ZipFile(archive32) as z:
 assert z.testzip() is None
 names=['P2_audit_summary.csv','P2_manifest_binding_FOR_REVIEW.json','plan_before_generation.json','runtime_versions.json']
 names += [n for n in z.namelist() if n.startswith('scenes/') and (n.endswith('manifest.csv') or n.split('/')[-1].startswith(('paired_manifest','manifest_S','independent','pair_audit')) or n.endswith('/audit.json'))]
 for name in sorted(set(names)):
  p=out/'01_场景清单与审计原件'/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(z.read(name))
 audit=json.loads(z.read('scenes/independent_audit.json'))
 assert hashlib.sha256(z.read('scenes/independent_audit.json')).hexdigest()=='57a8885eb8b80c0aa45498d8b198f91f6ced4a17895d65db30ac1b0a5c1a74ce'
 for scene in ['S2','S3']:
  text=z.read('scenes/paired_manifest_'+scene+'.csv').decode('utf-8-sig');assert len(list(csv.DictReader(text.splitlines())))==500
freeze=out/'02_协议原件与真实确认记录';freeze.mkdir(exist_ok=True)
src33=base/'33_两份协议确认冻结_20261118_v1'
for name in ['pre3000_protocol_PROVISIONAL_20261118.json','P2_eval_contract_PROVISIONAL_20261118.json','02_阮业诚协议冻结确认.json']:shutil.copy2(src33/name,freeze/name)
src36=base/'36_P2全22项统一评估与交接_20261118_v1'
for name in ['P2_eval_contract_FROZEN_20261118_v2.json','P2_derived_contract_FROZEN_20261118_v1.json','11_来源与预测服务器索引.json','12_全22项评估验收.json','preflight.json','execution_profile.json','merge_supplement17.py']:
 dest=out/'03_执行与复核范围'/name;dest.parent.mkdir(exist_ok=True);shutil.copy2(src36/name,dest)
shutil.copy2(source38,out/source38.name)
runtime=json.loads((freeze/'pre3000_protocol_PROVISIONAL_20261118.json').read_text());ack=json.loads((freeze/'02_阮业诚协议冻结确认.json').read_text())
timeline={'status':'PRESTART_JOINT_FREEZE_NOT_PROVEN_BY_CURRENT_MATERIALS','temporary_execution_authorization_as_recorded_in_runtime':runtime['provisional_authorization'],'Ruan_content_confirmation_recorded_at':ack['recorded_at'],'clock_scope':'These are authorization/confirmation record fields, not independently verified start timestamps for every training run. File modification times are not substituted for approval evidence.','content_confirmation_is_not_retroactive':True,'earlier_joint_approval_evidence_provided_in_this_package':False,'action_if_no_earlier_evidence':'依38号决定，本轮保留为开发实验记录，不补造、倒填或重命名充当事前共同冻结；原数值与失败结果继续保留','official_test_allowed':False}
(out/'02_协议原件与真实确认记录/冻结链证据边界.json').write_text(json.dumps(timeline,ensure_ascii=False,indent=2),encoding='utf-8')
summary=[]
for setting,v in audit['summary'].items():summary.append({'setting':setting,'S2_pass_rate':v['S2_pass_rate'],'S3_pass_rate':v['S3_pass_rate'],'S3_fallbacks_retained':v['S3_fallbacks'],'max_coverage_error':v['max_coverage_error']})
with (out/'01_场景清单与审计原件/审计数值摘要.csv').open('w',encoding='utf-8-sig',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(summary[0]));w.writeheader();w.writerows(summary)
readme='''# 对38号审查的核对与补证

数值审查与现有结果一致，接受“不直接开全量、不解封test、补证和诊断后再申请开发重试”的决定。本包不启动任何训练或重试。

## 可以立即补交的证据

01目录补交未改字节的S2/S3 paired manifest、主/派生清单、independent_audit.json、逐pair审计与汇总。主S3达标98.2%，覆盖率0.2的S3最低96%，均超过95%；主S3保留9个fallback，coverage0.2保留20个，未删失败样本。IoU分布、覆盖率误差和重采/回退数据在原件中。这里只补齐清单和审计证据，不改变场景生成时序或审核状态。

## 不能靠补写文件解决的冻结链

当前runtime记载2026-11-18 02:25高辉侧临时执行授权，同时明确阮同意待定；阮方内容确认回执记录08:56:43。两条记录本身不证明每项训练实际开跑时刻，更不证明开跑前双方共同冻结。33号回执也明确不把后补确认变成历史提前批准。

现有材料未提供更早的同版本双方批准原件。应向高辉查找是否另有真实书面证据；若没有，按38号决定把本轮作为开发记录保留。不得删除PROVISIONAL字样、改frozen标志、改文件日期或倒填确认来伪造事前冻结。此前“冻结完成”应准确解释为内容锁定和评估入口可运行，不代表事前共同冻结链补齐。

## D口径需要双方真实回复

建议用现有S0和精确零差中性口径形成明确回复，但不能把阮方建议直接写成双方最终同意。04目录模板不含任何伪造签名或确认时间；是否同意需双方实际回复。现在确认也不能伪装成原训练开跑前约定。主B干净代价已经失败，不受此口径问题影响。

## 小规模诊断与正式重试需要分清

此前500训练+500验证、单种子短程排查只是一项建议，尚未执行。38号明确正式开发重试仍须既定三种子、相同验收规则且需组长审批。因此只需向组长澄清：是否允许先做一个独立的500样本单种子工程诊断，且不计作正式重试、不作筛选后的确认性结论；正式重试的数据规模和轮数也应在批准版本里写清楚。不能将该建议当作已批准的单种子正式重试。

## 预测证据边界

此前198000份预测的逐文件SHA核对是在执行服务器完成。组长本地轻量审查没有PT/NPZ本体，不能称作组长已逐份复验。03目录提供执行脚本、来源索引和回执供有权限者在服务器重放；本包也不宣称全池影像payload已全部通过CRC。

## 当前待完成

- 场景清单及审计原件：本包已补。
- 开跑前共同冻结链：当前未证实，查真实历史记录；无则按38号降级。
- D口径共同书面关闭：等待双方真实回复。
- 主B原因诊断与已验证修复：尚未完成，不能把假设写成原因结论。
- 小规模工程诊断是否独立允许、正式重试版本和预算：待组长明确与批准，当前不开跑。
'''
(out/'00_38号回复核对与补证说明.md').write_text(readme,encoding='utf-8')
messages=out/'04_可发送回复与待确认模板';messages.mkdir(exist_ok=True)
(messages/'给组长的回复.txt').write_text('''哥，数值结论和不直接开全量的决定我这边都认可，场景配对清单与审计原件已补齐。

冻结链我会按真实时序补材料：目前文件明确是临时执行授权加后续内容确认，不能证明开跑前双方共同冻结；我会和高辉查是否另有更早的真实书面记录，没有就按您的规则将本轮保留为开发记录，不倒填。

有一点想请您明确：您前面提到先缩小规模，是否允许先做独立的500训练＋500验证、单种子工程诊断，仅用于排查且不计作正式开发重试？正式重试仍按这份清单的既定三种子、同一门槛，规模和轮数写入新版本，审批前不开跑。D口径我和高辉另行书面关闭。
''',encoding='utf-8')
(messages/'给高辉的补证请求.txt').write_text('''高辉，组长38号要求补开跑前共同冻结链。现有runtime是临时授权且阮同意待定，后续回执只能证明当时的内容确认，不能倒证此前已共同批准。请查是否有更早的双方书面确认原件，能对应这版协议/清单/代码哈希；有就交原件，没有请如实保留时间线，我们按组长规定将本轮作为开发记录，不改文件名或倒填时间。

D−A口径请单独明确回复是否同意“S0、精确零差中性、不算三个种子同向非零收益”。请保留真实回复时间，不追认成开跑前约定。场景审计原件我已补交；目前不启动重训、全量或test。
''',encoding='utf-8')
template={'status':'PENDING_ACTUAL_REPLIES_NOT_A_SIGNED_AGREEMENT','proposed_D_minus_A_boundary_scene':'S0','proposed_exact_zero_rule':'中性，不计作三个种子同向的非零收益','Ruan_reply':None,'Gaohui_reply':None,'actual_reply_times':None,'scope':'若现在达成一致，按真实时间记录；不作为此前训练开跑前约定的证据','does_not_change_existing_predictions_or_metrics':True}
(messages/'D口径共同确认_待双方真实回复.json').write_text(json.dumps(template,ensure_ascii=False,indent=2),encoding='utf-8')
files={p.relative_to(out).as_posix():sha(p) for p in out.rglob('*') if p.is_file()}
(out/'SHA256SUMS.json').write_text(json.dumps(files,ensure_ascii=False,indent=2),encoding='utf-8')
archive=base/'39_组长38号审查补证与执行边界_20261118_v1.zip'
with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
 for p in out.rglob('*'):
  if p.is_file():z.write(p,p.relative_to(out).as_posix())
with zipfile.ZipFile(archive) as z:
 assert z.testzip() is None
 for rel,h in files.items():assert hashlib.sha256(z.read(rel)).hexdigest()==h
g=Path('G:/第一篇论文');result={'status':'PASS','archive':str(archive),'readme':str(out/'00_38号回复核对与补证说明.md'),'sha256':sha(archive),'files':len(files)+1,'G_archive':None,'no_training_or_retry_started':True}
if g.is_dir():
 dest=g/archive.name;shutil.copy2(archive,dest);assert sha(dest)==sha(archive);result['G_archive']=str(dest)
(base/'39_补证交付回执.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(result,ensure_ascii=False))
