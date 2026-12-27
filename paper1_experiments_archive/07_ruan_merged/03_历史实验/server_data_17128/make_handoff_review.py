from pathlib import Path
import csv,hashlib,json,re,shutil,datetime
BASE=Path(r'D:\codex工作区\森林')
SOURCE=Path(r'C:\Users\86187\xwechat_files\wxid_vnvk5uuagjwi22_644b\msg\file\2026-11\给阮_待补材料与数据清单_20261117.md')
OUT=BASE/'对接高辉_20261117';OUT.mkdir(exist_ok=True)
body=SOURCE.read_text(encoding='utf-8-sig')
items=re.findall(r'^### (R\d+-\d+) (.+)$',body,re.M)
old='/root/autodl-tmp/paper1_forty_unet/data/forty_train500_val500_v1_0_20261115'
job='/root/autodl-tmp/paper1_forty_unet/data_preparation/ruan_p2_candidate_20261116'
source_hash=hashlib.sha256(SOURCE.read_bytes()).hexdigest()
state=json.loads((BASE/'server_data_17128/latest_status.json').read_text(encoding='utf-8'))
new=state['verified_download_receipts']
evidence={
 'R1-01':('部分',old+'/01_代码','已核对服务器源码及2000行旧清单哈希；新评估版本另立，不覆盖旧pilot'),
 'R2-01':('部分','官方 forest_typology/forty_v1/README.md','已有官方口径依据；需整理成独立可复算计数交付文件'),
 'R2-02':('部分',job+'/02_candidate_data','已有500训练+500验证；新增'+str(new)+'个训练样本核验通过；历史3500候选尚非最终清单'),
 'R2-03':('部分',job+'/03_audit/pilot1000_existing_data','已有1000实际样本support/网格统计；缺最终3500与官方全池依据的数值门槛/保护线'),
 'R2-04':('缺失','','尚未完成最新版门槛冻结及等数替换，不能宣称最终子集关系已验收'),
 'R2-05':('部分',job+'/03_audit/pilot1000_existing_data/audit_summary.json','已确认prepared反射率且只除10000一次；现有均值仅基于500训练，最终3000训练需重算'),
 'R2-06':('缺失','','旧2000行pilot清单不符合新paired验收要求'),
 'R2-07':('缺失','','需随新评估器和paired生成器交付一致规范及审计'),
 'R3-01':('缺失',old+'/01_代码/src/contracts.py','本次只读核实仍为六组；未完成G/B_mul正式评估入口升级'),
 'R3-02':('缺失',old+'/01_代码/src/metrics.py','本次核实仍为zero_when_denominator_zero；新NA规则待实现'),
 'R3-03':('部分',old+'/01_代码/src/metrics.py','已核对四邻接及膨胀2次的边界实现；四区域统一输出和NA测试未验收'),
 'R3-04':('缺失','','新增variant/G统计哈希等provenance尚未在正式入口验收'),
 'R3-05':('部分','','既定组名G/B_mul和无边缘语义有方案依据；需形成双方可核验的接口确认文件'),
 'R3-06':('缺失','','需先接收高辉G/B_mul临时checkpoint及完整provenance；仅接口验收不替代100轮验收'),
 'R3-07':('缺失','','高辉来件报告训练侧14/14小冒烟；阮侧本次尚未独立核对新代码和参数证据'),
 'R3-08':('缺失','','G/B_mul各一次500+500/100轮训练与正式入口评估尚未签收'),
 'R3-09':('缺失','','严口径/分层/区域冻结包待新评估器和paired验收'),
 'R4-01':('缺失','','正式评估接口和清单尚未闭合，pre3000不可冻结'),
 'R4-02':('缺失','','未形成共同冻结协议；本回执不代签'),
 'R4-03':('缺失','','D−A边界判定场景及零差值规则需书面确认；S0仅为高辉建议'),
 'R4-04':('部分','','已有batch32比较证据；按来件D存在cpu_threads混杂，需在共同记录如实说明'),
 'R4-05':('缺失','','当前租用单价/余额/已花费未从计费界面核实，不能用历史示例代填'),
}
records=[]
for ident,title in items:
 if ident in evidence:
  status,path,note=evidence[ident]
 else:
  status='不适用';path='';note='当前尚未进入该阶段，后续按总计划交付；不表示取消该任务'
 records.append({'编号':ident,'事项':title,'状态':status,'现有证据绝对路径或出处':path,
                 'SHA256说明':'见核对说明及SHA256SUMS；正式交付物尚未验收的不得按已交认领','备注':note})
with (OUT/'逐项回执_当前状态非冻结协议.csv').open('w',encoding='utf-8-sig',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
summary=f'''# 高辉待补清单核对与当前回执

日期：{datetime.datetime.now().isoformat(timespec='seconds')}。已阅读全文，并对照服务器实际文件。

## 核对结论

- 来件所引总计划SHA256与阮本地最终版(2)完全一致：7c0620bef3cc4d4911c6441442f5272cbbb7b311a15d9158e953f617e6db505b。
- 高辉指出的正式评估器六组限制与旧零support算法，本次已在服务器源码核实。
- 高辉训练侧G/B_mul的14/14小冒烟是来件报告；本次未独立重跑，不作为阮已签收。
- 数据补齐在后台继续。当前原有500训练+500验证复核通过，新增{new}个训练样本已有CRC与来源统计核验凭据；剩余{2500-new}个训练样本待补。
- 历史3500清单仍是候选，补齐实际数组不等于已通过最新planted门槛、等数替换及paired审计。
- 本地G盘本次不可访问，当前文件先存D盘工作区；服务器计算不受影响。G盘恢复后再同步。

## 当前优先顺序

1. R3-01至R3-06：新建评估版本，支持G/B_mul、NA、四区域、provenance，接临时checkpoint做接口验收；保留旧pilot评估版本。
2. R2-02至R2-05：继续补齐数据，完成最终清单、分布与门槛/替换记录，训练均值随最终清单重算。
3. R2-06至R2-07与R3-09：生成新paired清单、掩膜及审计，统一严口径与分层规范。
4. R4：双方确认共同协议、D边界场景/零差值、batch与实际计费。上述完成前不开P2。

## 需要对接的信息

- 向高辉接收：新G/B_mul训练代码的版本/路径、临时checkpoint与provenance、运行命令；若只在其本机D盘，不能假定服务器已收到。
- 由双方/组长确认：D−A边界门槛对应场景与零差值。用户此前选择暂不讨论的方案问题，本次仅记录待确认，不擅自改规则。
- 计费：需要真实租用单价、已花费和余额；本次未访问计费界面。
- G填充值按方案采用训练集10个逐波段均值、跨季合并且排除无效光学像素；最终由高辉计算冻结，阮独立复算核验。已有pilot均值不能充当最终值。

## 已核实旧资产

- 正式旧评估器：{old}/01_代码。
- 旧pilot清单：{old}/02_固定清单/eval_manifest_v1.0.csv，2000行，SHA256为94b3a47bd209c843aa15876ac9fac4e5076d46083b0fbe6180baf0e7ce296fee。
- 已有1000样本复核：{job}/03_audit/pilot1000_existing_data/audit_summary.json。
- 数据补齐日志：{job}/04_logs/data_job.log。

逐项CSV中“部分/缺失”是实际验收状态；“不适用”仅表示后续阶段尚未到，不表示删除任务。本回执不替代任何正式评估包、数值门槛或共同冻结签字。
'''
(OUT/'核对说明与执行顺序.md').write_text(summary,encoding='utf-8')
shutil.copy2(SOURCE,OUT/SOURCE.name)
shutil.copy2(BASE/'server_data_17128/latest_status.json',OUT/'服务器进度快照.json')
with (OUT/'SHA256SUMS').open('w',encoding='utf-8') as f:
 for p in sorted(OUT.iterdir()):
  if p.is_file() and p.name!='SHA256SUMS':f.write(hashlib.sha256(p.read_bytes()).hexdigest()+'  '+p.name+'\n')
print(json.dumps({'folder':str(OUT),'items':len(records),'source_document_sha256':source_hash,'new_training_samples_verified':new},ensure_ascii=False))
