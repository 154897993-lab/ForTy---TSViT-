"""Prepare screenshot items1-4 while the official metadata downloads continue."""
from pathlib import Path
import sys,json,csv,hashlib,shutil,ast,subprocess,os,time
HERE=Path(__file__).resolve().parent
PROJECT=Path(r'G:\第一篇论文')
OUT=PROJECT/'24_同步补齐保护线清单与协议_20261117_v1'
if OUT.exists():raise RuntimeError('Preserve prior preparation version')
OUT.mkdir(parents=True);(OUT/'code').mkdir();(OUT/'inputs').mkdir()
sys.path.insert(0,str(HERE))
from data_guard_review import POLICY,save,sha
save(OUT/'01_保护线规则草案/data_guard_policy_PROPOSED.json',POLICY)
for name in ['data_guard_review.py','build_p2_assets_after_binding.py']:
 ast.parse((HERE/name).read_text());shutil.copy2(HERE/name,OUT/'code'/name)
shutil.copy2(HERE/'watch_guard_reviews.py',OUT/'watch_guard_reviews.py')
E=PROJECT/'22_先行交付高辉_评估字段与候选训练材料_20261117_v1'
checks=json.loads((E/'SHA256SUMS.json').read_text())
for p in (E/'01_评估侧字段与已验收源码/code').rglob('*'):
 if p.is_file():
  rel=p.relative_to(E).as_posix()
  if sha(p)!=checks[rel]:raise ValueError('Accepted source changed')
  dst=OUT/'code/accepted_evaluator'/p.relative_to(E/'01_评估侧字段与已验收源码/code')
  dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,dst)
for name in ['candidate_manifest_3500.csv','candidate_manifest_3500_with_hashes.csv','sample_statistics.csv']:
 shutil.copy2(HERE/'local_freeze_staging_20261117/candidate_reference'/name,OUT/'inputs'/name)
for name in ['g_fill_stats_candidate3000_valid_only.json','split_and_normalization.json']:
 shutil.copy2(E/'02_候选3000训练_非正式冻结'/name,OUT/'inputs'/name)
sys.path.insert(0,str(HERE.parent/'server_data_17128'))
from server_access import download
server='/root/autodl-tmp/paper1_forty_unet/'
download(server+'data_preparation/ruan_p2_candidate_20261116/02_candidate_data/prepared/index.csv',OUT/'inputs/prepared_index.csv')
download(server+'data/forty_train500_val500_v1_0_20261115/02_固定清单/manifest_train500_validation500_v0.2.csv',OUT/'inputs/pilot500_train500_validation_manifest.csv')
if sha(OUT/'inputs/prepared_index.csv')!='36ffe23c877e3835d64a019bb4a695c8852ce9f821965bda6c7d0ae9d80a6b8a':raise ValueError('Accepted index changed')
def rows(path):
 with path.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
manifest=rows(OUT/'inputs/candidate_manifest_3500.csv');index=rows(OUT/'inputs/prepared_index.csv')
hashed=rows(OUT/'inputs/candidate_manifest_3500_with_hashes.csv');pilot=rows(OUT/'inputs/pilot500_train500_validation_manifest.csv')
key=lambda r:(r['split'],int(r['sample_id']))
sets=[{key(r) for r in rs} for rs in [manifest,index,hashed]]
if any(len(rs)!=3500 for rs in [manifest,index,hashed]) or not (sets[0]==sets[1]==sets[2]) or len(sets[0])!=3500:raise ValueError('ID/split/index scope mismatch')
byindex={key(r):r for r in index};byhash={key(r):r for r in hashed}
for r in manifest:
 k=key(r);idx=byindex[k];h=byhash[k]
 if idx['npz_path']!=f"{r['split']}/{r['sample_id']}.npz" or idx['sha256']!=h['sha256'] or idx['npz_path']!=h['npz_path']:raise ValueError('Path/hash map mismatch')
pilotkeys={key(r) for r in pilot}
train={int(r['sample_id']) for r in manifest if r['split']=='train'};val={int(r['sample_id']) for r in manifest if r['split']=='validation'}
if len(train)!=3000 or len(val)!=500 or train&val:raise ValueError('Candidate counts/overlap mismatch')
save(OUT/'02_清单对应与复现准备/candidate_id_index_path_hash_map_check.json',{
 'status':'CANDIDATE_ID_SPLIT_INDEX_PATH_HASH_MAP_PASS_NOT_FINAL_FREEZE','rows':3500,
 'candidate_train':3000,'candidate_validation':500,'train_validation_overlap':0,
 'pilot1000_count':len(pilotkeys),'pilot_subset_of_candidate':pilotkeys<=sets[0],
 'candidate_index_sha256':sha(OUT/'inputs/prepared_index.csv'),
 'candidate_manifest_sha256':sha(OUT/'inputs/candidate_manifest_3500.csv'),
 'physical_npz_scope':'reuse previous independent3500 loader acceptance; no new image read in this path/index check',
 'replacement_performed':False,'final_data_frozen':False,'P2_allowed':False})
save(OUT/'02_清单对应与复现准备/replacement_rules_PREPARED_NOT_EXECUTED.json',{
 'manifest_seed':20261116,'sizes':{'train':3000,'validation':500},
 'named_streams':['train_add','train_remove','val_add','val_remove'],
 'keep_ids_if_all_guards_pass':True,'force_replacement':False,
 'scope':'each corresponding official split only; no cross-split selection',
 'add':'planted-containing candidates; prioritize undercovered selected grids; stable sample-ID sorting then one seeded permutation',
 'remove':'nonplanted selected samples; prioritize densely selected grids; stable sample-ID sorting then one seeded permutation',
 'required_logs':['grid priorities','initial candidate sorting','seeded one-time permutations','RNG/library versions and states','every skipped candidate and reason','every added/removed sample_id','final hashes'],
 'validation_hard_failure':'pause, do not disguise other-class/upper-bound failures as planted support shortage',
 'unchanged_data_files':'reference existing server files; transfer only changed data if replacements become necessary',
 'replacements_performed':False,'P2_allowed':False})
fields=json.loads((E/'01_评估侧字段与已验收源码/pre3000_eval_fields_FOR_REVIEW.json').read_text())
training=json.loads((HERE/'local_freeze_staging_20261117/candidate_reference/pre3000_protocol_DRAFT.json').read_text())['training']
shared={
 'version':'pre3000-integration-review-v1-20261117','frozen':False,'execution_allowed':False,'P2_allowed':False,
 'model':{'version':'unet_v0.1','in_channels':40,'num_classes':8,'base_channels':16,'use_edge':'group-dependent'},
 'training':training,'evaluation':fields,
 'pair_differences':{'order':'same seed group score minus same seed reference score; then mean/std',
 'raw_units':'ratio_0_1','threshold_units':'percentage_points; difference multiplied by100',
 'std_ddof':1,'std_for_less_than2_seeds':None,'missing_or_zero_forest_support':'NA; block corresponding main gate'},
 'D_standalone':{'difference':'D-A','boundary_metric':'boundary miou','mean_min_pp':1,
 'boundary_scene_set':None,'boundary_scene_set_status':'requires joint confirmation; final plan2.4 row does not name scenes',
 'S0_whole_miou_mean_min_pp':0,'S0_forest_macro_f1_mean_min_pp':-1},
 'D_under_independent_cloud':{'difference':'B_ind+D-B_ind','boundary_scenes':['S2','S3'],'each_boundary_mean_min_pp':1,
 'forest_cost_scenes':['S0','S2','S3'],'each_forest_mean_min_pp':-1},
 'D_under_overlap_cloud':{'difference':'B_ovl+D-B_ovl','boundary_scenes':['S3'],'each_boundary_mean_min_pp':1,
 'forest_cost_scenes':['S0','S2','S3'],'each_forest_mean_min_pp':-1},
 'seed_stability':{'applies_to':{'mainB':'S1/S2/S3 forest_macro_f1','D':'applicable paired boundary miou','overlapB':'S3 forest_macro_f1'},
 'zero_delta_direction_rule':None,'proposal_for_review':'zero is neutral; three strictly positive or three strictly negative required for same nonzero direction',
 'zero_rule_jointly_confirmed':False},
 'data_manifest_final':None,'index_final':None,'G_fill_stats_final':None,'final_P2_manifest_and_mask_hashes':None,
 'batch_jointly_frozen':False,'training_fields_confirmed_by_gaohui':False,'confirmed_by_ruan_and_gaohui':False,
 'billing_actual':{'unit_price':None,'billing_mode':None,'balance':None,'source':'requires real account records; never use example quote'},
 'official_test_allowed':False}
save(OUT/'04_共同协议整合草案/pre3000_INTEGRATION_NOT_FROZEN.json',shared)
matrix=[{'group':g,'train_seed':seed,'scope':'P2_NOT_AUTHORIZED'} for g in ['A','D','B_ind','B_ind+D','B_ovl','B_ovl+D','G'] for seed in [20261113,20261114,20261115]]
matrix.append({'group':'B_mul','train_seed':20261113,'scope':'P2_NOT_AUTHORIZED'})
p=OUT/'04_共同协议整合草案/proposed_matrix_22.csv'
with p.open('w',encoding='utf-8-sig',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(matrix[0]));w.writeheader();w.writerows(matrix)
save(OUT/'03_P2场景准备/依赖与不复用检查.json',{
 'implementation':'accepted paired generator v2.1 and same frozen engine; no geometry algorithm redesign',
 'new_stage':'p2_pre3000_data_binding_review_v1_20261117','candidate500_assets_reused':False,
 'actual_P2_assets_generated':False,'requires':'final500 validation IDs and accepted data guard/binding record',
 'ready_program':'code/build_p2_assets_after_binding.py',
 'main_rows_expected':2000,'derived_rows_expected':7000,'independent_mask_checks_required':9000,
 'coverage_tolerance':.02,'minimum_pass_rate':.95,'S3_iou_min':.60,'max_attempts':50,
 'fallbacks_retained':True,'S2_and_S3_iou_distributions_required':True,'P2_allowed':False})
save(OUT/'workflow_inputs.json',{'statistics_root':str(PROJECT/'19_本地正式冻结_20261117/续接运行_v2/run_data')})
(OUT/'先看这里_同步处理范围.md').write_text('''# 截图四项同步处理

1. 全池继续由本地/服务器按分片分工读取。保护线计算草案已落代码：仅用对应官方完整split生成固定规模随机子集参考分布，预先固定seed、2000次、2.5%/97.5%参考分位；不看模型结果、不用候选观测倒填。注意这是提出的数值规则，尚未共同确认或冻结。
2. 现有3500清单、index、数据相对路径及NPZ哈希的映射已核对，train/validation无ID交叉，pilot子集关系单列。保护线全满足就保留原ID；不强制换样本。四随机流及替换日志规则已准备，尚未进行替换，也不把候选改名冒充最终冻结。
3. 复用已验收生成算法，准备了门禁包装和9000行独立掩膜复核程序。实际P2生成须等待最终ID绑定；当前没有复用或改名candidate500资产。
4. 评估字段、训练草案、单位/ddof、22次矩阵、各D配对门槛已合并。D独立边界门槛的具体场景与零差方向判定仍待双方确认；batch/训练字段/计费实况也未冒充确认。

guard_followup_status.json会记录按训练、验证顺序等待完整全池验收并计算数值保护线提案的实际状态。提案即使数值全部算出，仍不等于P2放行。官方test持续物理封存。
''',encoding='utf-8')
tasks=[{'item':1,'deliverable':'full-pool statistics + actual numeric guard proposal','now':'pool reading; guard policy/code prepared','dependency':'complete official split audit; then numeric values; joint protocol freeze'},
 {'item':2,'deliverable':'final3000+500 correspondence and replacement/no-replacement evidence','now':'candidate mapping verified; reproducibility rules prepared','dependency':'numeric guard evaluation; changed IDs need actual data and G means before final binding'},
 {'item':3,'deliverable':'fresh P2 manifests/masks/derived assets and independent audit','now':'accepted algorithm and gated runner prepared; no final assets generated','dependency':'final data binding'},
 {'item':4,'deliverable':'complete shared pre3000 protocol','now':'integration draft and22-run matrix prepared','dependency':'final hashes, batch/training confirmation, D scene/zero rule, real billing data'}]
save(OUT/'四项依赖与状态.json',{'tasks':tasks,'frozen':False,'P2_allowed':False,'official_test_accessed':False})
save(OUT/'已准备文件校验.json',{str(p.relative_to(OUT)).replace('\\','/'):sha(p) for p in OUT.rglob('*') if p.is_file()})
env={**os.environ,'OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1'}
with (OUT/'guard_watcher.log').open('a',encoding='utf-8') as log,(OUT/'guard_watcher_error.log').open('a',encoding='utf-8') as err:
 proc=subprocess.Popen([sys.executable,'-I','-B','-X','utf8',str(OUT/'watch_guard_reviews.py')],cwd=str(OUT),env=env,stdout=log,stderr=err,creationflags=subprocess.CREATE_NO_WINDOW)
print(json.dumps({'path':str(OUT),'candidate_index_path_hash_check':'PASS','proposed_run_count':len(matrix),
 'guard_watcher_pid':proc.pid,'formal_freeze':False,'P2_allowed':False},ensure_ascii=False))
