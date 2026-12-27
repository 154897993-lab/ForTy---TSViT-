from pathlib import Path
import csv,hashlib,json,shutil,zipfile
P=Path(r'G:\第一篇论文');OLD=P/'15_评估器与配对审计交付_20261117';ENG=P/'16_正式冻结执行_20261117'
DEST=P/'17_交给高辉_任务1-7标准交接_20261117_v1'
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(4194304),b''):h.update(b)
 return h.hexdigest()
accept=json.loads((ENG/'engineering100/independent_acceptance.json').read_text(encoding='utf-8'))
assert accept['status']=='ENGINEERING100_AND_4000_PREDICTIONS_INDEPENDENT_REVIEW_PASS'
if DEST.exists():raise RuntimeError('Target already exists: preserve existing delivery and create new version')
DEST.mkdir();docs=DEST/'00_交接入口';docs.mkdir()
shutil.copytree(OLD,DEST/'01_任务1-7既有交付_历史版本')
shutil.copytree(ENG,DEST/'02_最新100轮工程验收')
items=[(1,'新版固定评估器','完成','8组、NA、全图/边界/云区/非云区','01/01_正式评估器v2；新版代码见原04'),(2,'评估器软件测试','完成','28项测试PASS','01/02_评估器自测'),(3,'G/B_mul训练与接口验收','完成并升级','各500+500×100轮；best/last哈希；独立四场景复核通过','02/engineering100/independent_acceptance.json'),(4,'配对场景与审计','候选500范围完成','9000条主/派生记录；不等于最终P2场景冻结','01/04_配对场景与审计'),(5,'3000训练500验证实物补齐','完成','2500新原始CRC；旧1000不变；3500读取器检查','01/05_3000训练500验证_数据验收'),(6,'分布、保护线与正式冻结','部分完成，禁止按完成验收','分布/均值/协议草案已交；全池依据、保护线、最终P2清单与共同冻结待完成','01/06_分布统计与协议待冻结材料'),(7,'交接打包与总校验','完成','本交接入口、对接清单、SHA256、ZIP','00_交接入口')]
with (docs/'任务1-7验收状态.csv').open('w',encoding='utf-8-sig',newline='') as f:
 w=csv.writer(f);w.writerow(['任务','交付项','状态','验收内容与边界','索引提示']);w.writerows(items)
doc='''# 给高辉：任务1—7标准交接

交付人：阮业诚；接收人：高辉；交付日期：2026-11-17；版本：v1。

## 先确认状态

任务1—5和7已交付，第6项的统计/均值/协议草案已交，正式冻结尚未完成。本包不是P2放行书。未完成项详见“待闭环事项.md”，不能把“已打包”等同于“所有实验前置条件通过”。

两组最新G/B_mul已各在真实500训练＋500验证上训练100轮，并完成新版四场景评估；4000份预测与32份区域混淆矩阵已独立复算通过。latest权重见02_最新100轮工程验收/engineering100/runs，配置、日志、history、provenance与独立验收报告同时交付。last权重保留服务器，SHA与路径记录齐全。

01目录保留此前任务交付原貌，包括旧一轮接口权重与旧状态说明，仅作历史证据；本轮最新状态以本入口和02目录为准。不得拿旧一轮模型当本次100轮模型，也不能用3000训练均值替换500训练模型的均值。

## 数据及服务器

连接：`ssh -p 17128 root@connect.weste.seetacloud.com`。登录使用各自已配置密钥，包内不提供密码或私钥。

项目：`/root/autodl-tmp/paper1_forty_unet`。

3000+500 prepared：`/root/autodl-tmp/paper1_forty_unet/data_preparation/ruan_p2_candidate_20261116/02_candidate_data/prepared`。

候选清单：上述02_candidate_data内`candidate_manifest_3500.csv`；读取索引为prepared/index.csv，逐样本SHA已归档。

最新100轮验收：`/root/autodl-tmp/paper1_forty_unet/ruan_delivery_20261117/freeze_execution_20261117`。

原始TFRecord与实际NPZ只在服务器，本交付包包含清单/校验凭据，不包含原始影像。输入为四季10波段反射率float32，prepared divisor=1，不得再除10000。原始标签0忽略，1—8有效；实际编码以冻结适配器为准，不按README的类别列举顺序猜编码。

## 接收方验收顺序

1. 解压到独立目录，按SHA256SUMS.txt校验文件，核对本包版本。
2. 阅读任务1-7验收状态.csv与待闭环事项.md，确认第6项未正式冻结。
3. 核对服务器3000+500路径、index与manifest哈希，再使用包内读取器预检证据验证输入约定。
4. 核对02中的G/B_mul各100条history、best/last对应关系、配置及provenance；临时验收仅单种子，不作论文正式主表结论。
5. 按复现入口核对同一权重、同一场景清单的评估输出。重新评估须使用新的输出目录，不能覆盖已有结果。
6. 完成待闭环项后共同生成pre3000冻结协议。未放行前不运行P2、全量或官方test。

复现命令参考01目录原07中的命令只对应旧一轮权重；本轮100轮请使用02/engineering100/driver.log、completion.json中的原训练命令，以及工程目录four_scene_contract.json。新评估器代码为02/engineering100/code/evaluate_v2.py，权重为同目录runs/G/best.pt及runs/B_mul/best.pt。合同中的绝对路径对应当前服务器，跨服务器迁移必须重建路径并升版本，不能静默改合同哈希。
'''
(docs/'01_交接说明_先读.md').write_text(doc,encoding='utf-8')
(docs/'02_发给高辉的话.md').write_text('''高辉，任务1—7的交接包已整理好。3000训练＋500验证实际数据已在服务器补齐，路径、清单、归一化说明和复核报告都附上了；G/B_mul也已各完成500＋500的100轮工程训练，并通过新版固定入口四场景评估和独立复算。最新权重、配置、日志和验收在02目录，01目录的一轮产物保留作历史记录。

请先按00目录的对接清单核对接收结果。正式P2目前尚未放行：我这边还需补全池分布依据、数值保护线和最终P2场景清单；我们再共同核对batch依据、配置与源码版本后冻结协议。暂时不要直接把候选清单当正式冻结清单开跑。

附件：本交接ZIP及同名ZIP.sha256；收到后先看00_交接入口/01_交接说明_先读.md。
''',encoding='utf-8')
checklist=[['确认ZIP及全部文件SHA','高辉','待接收验收','回传校验通过或具体失败文件'],['确认3000+500服务器路径、单位、标签映射','高辉','待接收核对','确认divisor=1，不重复归一化'],['确认最新G/B_mul各100轮及权重provenance','高辉','待接收核对','使用02目录，不混旧一轮权重'],['复核旧六组batch对照的配置一致性','阮业诚/高辉','待闭环','原记录存在，仍须核实线程/源码等差异'],['补官方split全池分布依据、保护线及必要等数替换','阮业诚/助手','未完成','当前3500统计不能代替全池'],['在最终数据清单下生成P2独立命名空间及审计','阮业诚/助手','未完成','不得直接改名复用S1候选场景'],['共同冻结pre3000协议','阮业诚/高辉','未完成','包含清单、均值、batch、源码与协议哈希'],['正式P2放行与异常范围决策','依方案执行/组长处理例外','尚未放行','不读test，不擅改数值规则']]
with (docs/'03_和高辉对接清单.csv').open('w',encoding='utf-8-sig',newline='') as f:
 w=csv.writer(f);w.writerow(['事项','负责人','状态','需要反馈或证据']);w.writerows(checklist)
(docs/'待闭环事项.md').write_text('''# 尚未完成的正式冻结条件

- 阮业诚/助手：官方train/validation全池逐类及地理统计依据尚未取得；本次公开小型元数据仅确认规模/字段，不能支撑数值保护线冻结。当前保护线仍为null，未按模型结果挑样。
- 阮业诚/高辉：旧batch补格对照已找到，须完成训练参数/源码/线程差异的一致性复核后按方案冻结batch。
- 阮业诚/助手：数据保护线、必要的各split内等数替换确认后，另冻最终P2场景清单和IoU审计，不跨阶段复用S1清单。
- 双方：共同协议及全部哈希闭合后才能解除P2 NO_GO。100轮训练完成只关闭工程训练缺项，不自动关闭其余缺项。

若决定改变原方案“全池分布依据”的要求，须书面调整方案范围；本包没有替组长批准例外，也没有伪造已共同签署。
''',encoding='utf-8')
(docs/'04_接收验收回执_待填写.md').write_text('''# 接收验收回执

交付版本：20261117_v1；交付人：阮业诚；接收人：高辉。

- 接收时间：待填写。
- ZIP SHA及逐文件校验：待填写。
- 数据路径/清单/单位/标签接口：待填写。
- 最新权重/配置/日志与评估复现：待填写。
- 不通过项及对应文件、错误记录：待填写。
- 正式P2：尚未放行，本回执不替代共同冻结。
- 接收人确认：待填写，不代签。
''',encoding='utf-8')
checks=[]
for p in sorted(DEST.rglob('*')):
 if p.is_file():checks.append((p.relative_to(DEST).as_posix(),sha(p)))
(DEST/'SHA256SUMS.txt').write_text('\n'.join(d+'  '+n for n,d in checks)+'\n',encoding='utf-8')
for n,d in checks:assert sha(DEST/n)==d
archive=DEST.with_suffix('.zip')
with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_STORED,allowZip64=True) as z:
 for p in sorted(DEST.rglob('*')):
  if p.is_file():z.write(p,str(p.relative_to(DEST.parent)))
with zipfile.ZipFile(archive) as z:assert z.testzip() is None
digest=sha(archive);archive.with_suffix('.zip.sha256').write_text(digest+'  '+archive.name+'\n',encoding='utf-8')
print(json.dumps({'folder':str(DEST),'zip':str(archive),'bytes':archive.stat().st_size,'sha256':digest,'files_verified':len(checks),'zip_crc_pass':True,'formal_freeze_complete':False},ensure_ascii=False))
