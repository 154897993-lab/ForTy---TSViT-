"""Partial handoff of verified evaluation fields and candidate training references."""
from pathlib import Path
import ast,csv,hashlib,json,shutil,time,zipfile

HERE=Path(__file__).resolve().parent
PROJECT=Path(r'G:\第一篇论文')
OUT=PROJECT/'22_先行交付高辉_评估字段与候选训练材料_20261117_v1'
if OUT.exists():raise RuntimeError('Preserve existing version')
OUT.mkdir(parents=True)
ENGINEERING=PROJECT/'16_正式冻结执行_20261117/engineering100'
CONTRACT=json.loads((ENGINEERING/'four_scene_contract.json').read_text(encoding='utf-8'))
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def save(name,value):
    p=OUT/name;p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8')
def copy(src,name):
    p=OUT/name;p.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(src,p)
def csvwrite(name,rows,fields=None):
    p=OUT/name;p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields or list(rows[0]));writer.writeheader();writer.writerows(rows)

# Preserve the exact receiver-accepted v2.1 sources rather than the earlier v2.0 workspace copy.
for name,expected in CONTRACT['evaluator_sources'].items():
    src=ENGINEERING/'code'/name
    if sha(src)!=expected:raise ValueError('Accepted evaluator source mismatch: '+name)
    copy(src,'01_评估侧字段与已验收源码/code/'+name)
tree=ast.parse((ENGINEERING/'code/contracts_v2.py').read_text(encoding='utf-8'))
groups=None
for node in tree.body:
    if isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='GROUPS' for t in node.targets):groups=ast.literal_eval(node.value)
assert groups is not None and len(groups)==8
eval_fields={
 'scope':'EVALUATION_FIELDS_FOR_TRAINING_SIDE_INTEGRATION_NOT_FROZEN_P2',
 'evaluator_version':CONTRACT['version'],'evaluator_sources':CONTRACT['evaluator_sources'],
 'frozen':False,'execution_allowed':False,'P2_allowed':False,'official_test_allowed':False,
 'training_commit':'494ebd32aa07a2c527bfa1bb80ff0cb306b5c7f0',
 'group_mapping':{key:{'native_group':v[0],'training_variant':v[1],'use_edge':v[2]} for key,v in groups.items()},
 'metrics':{'primary':'forest_macro_f1, raw label IDs1/2/3, all three must have GT support',
 'separate':'planted_f1','auxiliary':['eight-class miou','eight-class macro_f1','boundary miou','boundary macro_f1'],
 'units':'ratio_0_1; convert to percentage points explicitly for comparisons',
 'aggregation':'sum 9x9 confusion matrices over samples, then calculate metrics',
 'NA':'zero GT support -> null; macro only supported classes; any missing forest class -> forest null; empty region -> null'},
 'regions':{'whole':'all nonunknown GT pixels','cloud':'union of four season binary cloud masks; unknown GT excluded',
 'noncloud':'complement of cloud union; unknown GT excluded',
 'boundary':'4-neighbor nonunknown class changes; 3x3 square dilation twice; exclude unknown dilation twice'},
 'scenes':{'main':['S0','S1','S2','S3'],'evaluation_variant':'additive for every training group including G/B_mul',
 'S0':'no extra cloud; independent frozen S0 manifest','S1':'one affected season; independent frozen S1 manifest',
 'S2_S3':'same IDs/seasons/base geometry/coverage/intensity/physical seed; only placements differ',
 'paired_audit':{'coverage_tolerance':0.02,'minimum_pass_rate':0.95,'S3_iou_min':0.60,'max_attempts':50,
 'S2_iou_cap':None,'failed_samples':'retain and log fallback; no postfilter'},
 'derived':{'strict':'coverage0.7/heavy','intensity':'coverage0.4; light/medium/heavy',
 'coverage':'medium; coverage0.2/0.4/0.7','namespace':'P2 independent of engineering candidate500 and later stages'}},
 'model_input':{'shape':[4,128,128,10],'prepared_unit':'reflectance','prepared_divisor':1,
 'raw_divisor':10000,'channels_to_unet':40,'logits':8,'labels':'0 unknown;1 natural;2 planted;3 tree_crops;4 other_vegetation;5 built;6 water;7 ice;8 bare'},
 'checkpoint_checks':['model_version/model_config/state_dict','native_group/training_variant/use_edge',
 'training seed and training/evaluation contract lineage','data manifest and expected eval manifest SHA256',
 'runtime configuration and model/engine/wrapper/training source SHA256','G fill stats source and SHA256',
 'no duplicate group/seed; strict state_dict; no source/weight/data overwrite'],
 'final_dependencies_pending':['full-pool evidence and numeric guards','final3000+500/index/Gmeans',
 'final P2 S0/S1/S2/S3/derived manifests and audits','batch32 confound review','training fields and both-side confirmation'],
 'test_policy':'physically sealed; no current test sample/label/mask/manifest preparation'}
save('01_评估侧字段与已验收源码/pre3000_eval_fields_FOR_REVIEW.json',eval_fields)
sample_run=ENGINEERING/'four_scene_evaluation/G_seed20261113'
if not sample_run.exists():
    sample_run=next((ENGINEERING/'four_scene_evaluation').glob('G_seed*'))
schema={}
for name in ['scene_metrics.csv','per_class.csv','prediction_manifest.csv']:
    with (sample_run/name).open(encoding='utf-8-sig',newline='') as f:schema[name]=next(csv.reader(f))
save('01_评估侧字段与已验收源码/output_schema.json',{'csv_fields':schema,
 'json_files':['metrics.json','confusion_matrices.json','provenance.json','completion.json'],
 'prediction_npz':['pred_raw','sample_id','scene','group','train_seed','mask_file_sha256','pair_id'],
 'schema_from_accepted_engineering_outputs':True})

reference=HERE/'local_freeze_staging_20261117/candidate_reference'
if sha(reference/'candidate_manifest_3500.csv')!='1b733e69c165bdf32217c00a78ba9022e8b60d17801cd85569f2d1c48eb8876f':raise ValueError('Candidate manifest changed')
for name in ['candidate_manifest_3500.csv','candidate_manifest_3500_with_hashes.csv','sample_statistics.csv']:
    copy(reference/name,'02_候选3000训练_非正式冻结/参考原始3500/'+name)
with (reference/'sample_statistics.csv').open(encoding='utf-8-sig',newline='') as f:rows=list(csv.DictReader(f))
train=[r for r in rows if r['split']=='train'];assert len(train)==3000
csvwrite('02_候选3000训练_非正式冻结/candidate_train3000_statistics.csv',train)
fields=['sample_id','split','shard','index_in_shard','byte_offset','lat','lon','grid_id','npz_path','sha256','label_sha256','optical_sha256']
csvwrite('02_候选3000训练_非正式冻结/candidate_train3000_manifest.csv',[{k:r[k] for k in fields} for r in train],fields)
materials=PROJECT/'15_评估器与配对审计交付_20261117/06_分布统计与协议待冻结材料/task06_protocol_materials'
for name in ['g_fill_stats_candidate3000_valid_only.json','train_band_means_reflectance.json','split_and_normalization.json','class_support_and_geography.csv']:
    copy(materials/name,'02_候选3000训练_非正式冻结/'+name)
save('02_候选3000训练_非正式冻结/数据使用范围.json',{
 'status':'CANDIDATE_ALREADY_ACCEPTED_NOT_FINAL_P2','candidate_train_samples':3000,'candidate_validation_samples':500,
 'official_train_population':160191,'official_validation_population':19661,
 'server_prepared_root':'/root/autodl-tmp/paper1_forty_unet/data_preparation/ruan_p2_candidate_20261116/02_candidate_data/prepared',
 'server_manifest':'/root/autodl-tmp/paper1_forty_unet/data_preparation/ruan_p2_candidate_20261116/02_candidate_data/candidate_manifest_3500.csv',
 'manifest_sha256':'1b733e69c165bdf32217c00a78ba9022e8b60d17801cd85569f2d1c48eb8876f',
 'raw_npz_not_duplicated_in_this_package':True,'final_guards_applied':False,'P2_allowed':False,
 'warning':'A 3000-row training candidate is not the full160191 training pool. Recompute G means after any final training replacements.'})

batch=HERE.parent/'组长回复核对_20261116/v3执行整理_20261116'
for name in ['batch32按v3规则核算.csv','batch冻结核算证据.json']:
    copy(batch/name,'03_batch证据待复核/'+name)
with (batch/'batch32按v3规则核算.csv').open(encoding='utf-8-sig',newline='') as f:comparisons=list(csv.DictReader(f))
assert len(comparisons)==18 and {r['scene'] for r in comparisons}=={'S0','S2','S3'}
save('03_batch证据待复核/复核意见_尚未共同冻结.json',{
 'status':'PENDING_GAOHUI_TRAINING_MATERIAL_AND_JOINT_REVIEW','batch_frozen':False,
 'comparisons':'6 groups x S0/S2/S3 =18; not 18 S0-only comparisons',
 'existing_observation':'No row has both forest_macroF1 and eight-class mIoU dropping more than1 percentage point',
 'unresolved':['D cpu_threads8vs4','matching training code hashes and other configuration budgets','whether a matched-thread D control is needed'],
 'gaohui_next':'provide batch32 verification materials and pre3000 training fields',
 'ruan_next':'review exact training evidence and merge evaluation fields; do not approve batch solely from historical CSV',
 'P2_allowed':False})
copy(ENGINEERING/'independent_acceptance.json','04_已验收证据与封存规则/100轮工程验收_原件.json')
copy(PROJECT/'18_冻结补充约束_20261117/官方test物理封存_执行补充_20261117.md','04_已验收证据与封存规则/官方test封存_最新规则.md')
incoming=Path(r'C:\Users\86187\xwechat_files\wxid_vnvk5uuagjwi22_644b\msg\file\2026-11')
copy(incoming/'04_给阮的接收回执.md','04_已验收证据与封存规则/高辉接收回执_原件.md')

(OUT/'00_先看这里.md').write_text('''# 可先交付高辉的补充材料

本包支持先核对评估字段、训练接口及候选训练数据；P2仍NO_GO，不是正式冻结版，不授权开展P2、全量或test。

## 现在先交

1. `01_评估侧字段与已验收源码`：接收侧已通过的v2.1源码9个文件，逐项匹配工程合同SHA；新整理评估字段、NA/边界/云区规则、严口径与分层设置、实际输出schema。高辉可先与训练侧字段合并核对。
2. `02_候选3000训练_非正式冻结`：已验收候选的3000条训练统计、来源与NPZ哈希清单、候选G均值和归一化说明；原始NPZ已在双方共享服务器，无需重复传送。本包3000条统计不等于官方160191条训练全池统计。
3. `03_batch证据待复核`：已有18项对照证据及本次复核意见。训练材料/线程/源码差异仍需高辉补齐并共同核对，本包未把batch冻结成32。
4. `04_已验收证据与封存规则`：100轮通过证据和最新test封存规则，便于避免旧状态误读。

## 随后补交

官方train/validation全池分布与实际数值保护线；最终3000+500及必要的split内等数替换/RNG日志；最终独立P2四场景和派生清单/掩膜/审计；双方确认的pre3000正式协议。全池先满足训练split完整验收时，可先交训练全池统计，验证随后补；未完成的部分不能写作已完成。

## 高辉可以先做

核对01评估字段和输出schema，提供pre3000训练侧字段；补batch32材料并解释D线程8/4与源码差异。候选材料仅用于已有验收和冻结准备，当前不得据此启动P2。

## 版本与历史口径

旧包不覆盖；旧文档“100轮未执行/未端到端验收”已由100轮验收和高辉独立回放证据关闭。工程四场景历史合同里的evaluation_limits仍含one-epoch旧描述，属于过时说明；本包不修改其已锁定哈希，100轮事实以independent_acceptance及接收回执为准。该历史合同只属于工程candidate500，不能作为最终P2合同直接复用。

预算输入（当前单价、计费状态、余额）仍需后台实况，不猜填。本包没有账号密码、私钥、原始影像或重复权重。
''',encoding='utf-8')
(OUT/'给高辉的对接文字.md').write_text('''其他能先给的我先整理了一包：评估侧字段、v2.1版本与源码哈希、输出schema、NA/边界/云区规则，以及现有3000条候选训练的清单、统计和归一化说明；数据实物仍在共享服务器原路径。

你可以先核对评估侧字段并准备训练侧字段，batch32材料也先对齐，特别是D线程8/4和源码差异。这个包是先行核对材料，不是P2冻结版。

全池统计、实际数值保护线、最终3000+500和独立P2场景我继续补。你提到先给训练的，训练全池160191条统计完整验收后我先交，验证部分随后补；目前3000条候选统计不会冒充训练全池。
''',encoding='utf-8')
save('交接范围.json',{'type':'PARTIAL_EARLY_HANDOFF','created_unix':time.time(),'evaluator_sources_verified':len(CONTRACT['evaluator_sources']),
 'candidate_train_rows':3000,'historical_batch_comparisons':18,'final_population_statistics_included':False,
 'numeric_guards_frozen':False,'final_data_frozen':False,'final_P2_scenes_frozen':False,'batch_frozen':False,
 'pre3000_frozen':False,'P2_allowed':False,'official_test_accessed':False})
files={str(p.relative_to(OUT)).replace('\\','/'):sha(p) for p in OUT.rglob('*') if p.is_file()}
save('SHA256SUMS.json',files)
for name,expected in files.items():
    if sha(OUT/name)!=expected:raise ValueError('Output verification mismatch')
archive=OUT.with_suffix('.zip')
with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
    for p in OUT.rglob('*'):
        if p.is_file():z.write(p,str(Path(OUT.name)/p.relative_to(OUT)))
with zipfile.ZipFile(archive) as z:
    if z.testzip() is not None:raise ValueError('ZIP CRC failed')
print(json.dumps({'folder':str(OUT),'zip':str(archive),'bytes':archive.stat().st_size,'sha256':sha(archive),
 'files_verified':len(files),'status':'PARTIAL_HANDOFF_PACKAGE_PASS_P2_NO_GO'},ensure_ascii=False))
