from pathlib import Path
import json,hashlib,shutil,csv,os
R=Path(os.environ.get('RUAN_RECEIPT_ROOT',r'G:\第一篇论文\20_高辉第二批回执处理_20261117'));R.mkdir(parents=True,exist_ok=True)
S=Path(r'C:\Users\86187\xwechat_files\wxid_vnvk5uuagjwi22_644b\msg\file\2026-11')
sources={}
for name in ['01_核验报告.md','04_给阮的接收回执.md']:
 p=S/name;shutil.copy2(p,R/name);sources[name]=hashlib.sha256(p.read_bytes()).hexdigest()
state={'version':'receipt_followup_20261117_v1','evidence':sources,'accepted_by_gaohui':['package1756/1756 hashes','evaluator8groups NA regions provenance','software tests28/28','G_Bmul500+500100epochs','4000 predictions32 regional CM and server replay','candidate3000+500 data and loader','candidate500 paired audit'], 'engineering100':'PASS','evaluator_end_to_end':'PASS','candidate_data':'PASS_AS_CANDIDATE_ONLY','candidate_scenes':'PASS_AS_CANDIDATE_ONLY','final_data_freeze':False,'final_paired_freeze':False,'batch_freeze':'PENDING_CONFOUND_REVIEW','pre3000_frozen':False,'P2_release':'NO_GO','official_test':'PHYSICALLY_SEALED_NO_CURRENT_SAMPLE_ACCESS','superseded_statements':[{'old':'G/B_mul100epoch not executed','current':'completed and independently accepted by both sides'},{'old':'fixed evaluator not end-to-end accepted','current':'end-to-end server replay accepted; output files byte-identical per receiver'}],'sealed_old_zip_unchanged':True,'population_scan':'running locally; do not confuse ongoing counts with complete official split population','scope_note':'S5/S6/S7 are later full-data/final-test work, not tasks completed by this receipt. Current test mask/sample preparation stays postponed under newest rule.'}
(R/'P2_GO_NO_GO_最新接收状态.json').write_text(json.dumps(state,ensure_ascii=False,indent=2),encoding='utf-8')
items=[['F1','官方train/validation全池分布与数值保护线','阮业诚/助手','本地扫描中；保护线未冻结','完整179852条统计、来源及固定数值，不使用test'],['F2','最终3000+500及必要各split等数替换','阮业诚/助手','待F1','manifest_seed、命名随机流、跳过/替换记录、最终哈希'],['F3','最终P2 S0/S1/S2/S3与派生场景','阮业诚/助手','待最终validation确定','P2独立命名空间、配平/IoU/回退审计'],['F4','batch32对照与D线程/源码confound','高辉出训练侧材料；阮复核','待高辉材料','六组×S0/S2/S3共18项比较；参数和源码差异表；必要时同线程D补对照'],['F5','pre3000评估字段与训练字段合并','双方','待F1-F4','协议、清单、schema、源码哈希闭合；各自确认，不代签'],['F6','当前计费和预算输入','阮提供后台实况；高辉核算','报价/余额未核实','现价、计费模式、余额和预算范围；不猜填'],['LATER','全量分布/full paired/数据节/test最终阶段','按方案后续分工','后续阶段','当前不接触test样本，不把此项混作本轮已完成']]
with (R/'待办分工与验收证据.csv').open('w',encoding='utf-8-sig',newline='') as f:
 w=csv.writer(f);w.writerow(['编号','事项','负责人','状态','闭环证据']);w.writerows(items)
(R/'给高辉的回复.md').write_text('''收到，第二批核验结论我已确认：任务1—5、7及S1/S2-1通过，任务6部分完成，P2仍NO_GO。

我这边继续完成train/validation全池分布、数值保护线、最终3000+500和最终P2场景清单。目前全池统计已在本地实际运行，完成后先自检，再交你验收。

麻烦你按回执中的下一步准备batch32对照和pre3000训练侧字段，重点列清D组cpu_threads=8/4、源码版本等差异；18项比较按六组×S0/S2/S3逐项对齐，必要时再确定同线程D补对照，暂不依据有confound的比较直接放行。

旧文档“100轮未执行/未端到端验收”已在独立补充状态表关闭，原ZIP不覆盖，后续以最新接收状态表和02的100轮证据为准。

另按组长最新要求，当前test物理封存，不读取test样本或标签；最终test场景/mask-only审计推迟至全部结果定型、最终阶段明确放行之后。本轮只处理train/validation。
''',encoding='utf-8')
(R/'回执解读与状态修正.md').write_text('''# 高辉第二批接收结论

这份回执已经确认此前接口交付可用，并由接收侧复跑验证；没有要求重做已通过的训练、评估器或3000+500补数据。

当前需要推进的核心是F1至F5的数据与共同冻结。预算输入另核实，后续S5/S6/S7按阶段排队；官方test仍封存。不能把100轮工程验收通过解释为P2科学结论或P2已放行。

两处旧状态通过P2_GO_NO_GO_最新接收状态.json予以更新，保留旧压缩包及SHA不变。该新文件只纠正状态和职责，不把尚缺的全池统计、数值保护线、最终清单或共同签署改写为完成。

需要区分：报告中独立复算32份区域指标最大差0、接收侧服务器回放输出逐字节一致，关闭的是实现与复现疑问；数据是否满足预声明保护线、是否能正式开P2，仍须后续实物证据。
''',encoding='utf-8')
files={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in R.iterdir() if p.is_file() and p.name!='CHECKSUMS.json'}
(R/'CHECKSUMS.json').write_text(json.dumps(files,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps({'archive':str(R),'input_reports_archived':2,'current_status':'P2_NO_GO_ENGINEERING_ACCEPTED','old_zip_unchanged':True},ensure_ascii=False))
