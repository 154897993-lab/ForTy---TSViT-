from pathlib import Path
import json,csv,hashlib,shutil
R=Path('/root/autodl-tmp/paper1_forty_unet/ruan_delivery_20261117');J=Path('/root/autodl-tmp/paper1_forty_unet/data_preparation/ruan_p2_candidate_20261116');T=R/'task06_protocol_materials'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(name,obj):(T/name).write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def rows(p):
 with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
accepted=json.loads((R/'task05_data_acceptance/completion.json').read_text())
assert accepted['status']=='CANDIDATE3500_DATA_AND_GAOHUI_LOADER_ACCEPTED'
T.mkdir(exist_ok=True)
for name in ['class_support_and_geography.csv','grid_class_distribution.csv','train_band_means_reflectance.json']:
 shutil.copy2(J/'03_audit'/name,T/name)
stats=rows(J/'03_audit/sample_statistics.csv');means=json.loads((T/'train_band_means_reflectance.json').read_text());support=rows(T/'class_support_and_geography.csv')
train=[r for r in stats if r['split']=='train'];val=[r for r in stats if r['split']=='validation']
save('g_fill_stats_candidate3000_valid_only.json',{'version':'g-fill-stats-v1.0','bands':means['band_order'],'mean':means['mean'],'sample_count':3000,'pixel_count':3000*4*128*128,'valid_pixel_counts_per_band':means['valid_count'],'source':'current_training_manifest_only','manifest_sha256':accepted['manifest_sha256'],'split':'train','train_ids_sha256':hashlib.sha256('\n'.join(sorted(r['sample_id'] for r in train)).encode()).hexdigest(),'definition':'mean of original valid optical pixels; keep unknown semantic GT; validation excluded; already reflectance','purpose':'candidate3500 only; regenerate if any train ID changes; not approved formal protocol'})
save('split_and_normalization.json',{'counts':{'train':3000,'validation':500},'old500_train500_validation_exact_subset':accepted['pilot_exact_subset'],'id_overlap':accepted['train_validation_overlap'],'same_full_optical_cross_split_groups':accepted['cross_split_duplicate_optical_groups'],'prepared_divisor':1,'original_TFRecord_divisor':10000,'shape':[4,128,128,10],'dtype':'float32','raw_label_mapping':{'unknown':0,'natural':1,'planted':2,'tree_crops':3,'other_vegetation':4,'built':5,'water':6,'ice':7,'bare':8},'mapping_source':'frozen execution adapter and existing source statistics; README prose class list is not numeric label encoding','grid':'floor(lat):floor(lon), 1 degree; 90/180 assigned last grid; not equal area and not official split block','mask_semantics':'original optical validity, not verified real-cloud annotation','formal_p2_frozen':False})
thresholds={}
for split in ['train','validation']:
 p=next(r for r in support if r['split']==split and r['class_name']=='planted')
 thresholds[split]={'candidate_observed':p,'planted_samples_min':None,'planted_pixels_min':None,'planted_grids_min':None,'max_grid_share':None,'planted_sample_share_max':None,'other7_protection':{r['class_name']:{'samples_min':None,'pixels_min':None,'observed_samples':int(r['containing_samples']),'observed_pixels':int(r['valid_label_pixels'])} for r in support if r['split']==split and r['class_name']!='planted'}}
save('thresholds_NOT_FROZEN.json',{'status':'NEEDS_OFFICIAL_SPLIT_POPULATION_EVIDENCE','manifest_seed':20261116,'named_streams':['train_add','train_remove','val_add','val_remove'],'thresholds':thresholds,'reason':'current3500 distribution cannot stand in for corresponding official split full-pool distribution; no thresholds guessed or replacements performed'})
save('pre3000_protocol_DRAFT.json',{'frozen':False,'execution_allowed':False,'training_commit':'494ebd32aa07a2c527bfa1bb80ff0cb306b5c7f0','model':'ForestUNet unet_v0.1 base16','training':{'epochs':100,'batch_size':None,'batch_candidates':[16,32],'optimizer':'Adam','lr':0.001,'betas':[0.9,0.9999],'eps':1e-8,'weight_decay':0,'grad_clip':10,'precision':'float32','deterministic':True,'seeds':[20261113,20261114,20261115],'best_selection':'clean validation eight-class macro F1'},'manifest_sha256':accepted['manifest_sha256'],'index_sha256':accepted['index_sha256'],'G_fill_stats_sha256':sha(T/'g_fill_stats_candidate3000_valid_only.json'),'main_metric':'forest3 macro F1; null if any forest GT support zero','boundary':'four-neighbor valid class transitions, 3x3 dilation twice, exclude unknown radius2','stages_do_not_share_paired_manifests':['S1 candidate500','P2','full validation','official test'],'cloud_source':'synthetic procedural clouds, frozen vendor blob fe65c15f0ecc91535633efee544639d2a51e652e','groups_core':['A','D','B_ind','B_ind+D','B_ovl','B_ovl+D','G'],'B_mul_seeds':[20261113],'planned_P2_runs':22,'test_allowed':False})
gates=[{'item':'candidate3000+500 data, hashes, loader','status':'PASS','owner':'阮业诚','evidence':'task05_data_acceptance/completion.json'}, {'item':'fixed evaluator, NA, regions, G/B_mul interface','status':'PASS_INTERFACE_ONLY','owner':'阮业诚','evidence':'task01..04; each temporary model only 1 epoch'}, {'item':'official split full-pool distribution and numerical protection thresholds','status':'MISSING_EVIDENCE','owner':'阮业诚','evidence':'thresholds_NOT_FROZEN.json'}, {'item':'G/B_mul500+500100epoch acceptance','status':'NOT_EXECUTED','owner':'高辉','evidence':'one epoch temporary checkpoint is not 100epoch acceptance'}, {'item':'batch32 vs8 matched configuration selection and common batch freeze','status':'NOT_VERIFIED_IN_THIS_DELIVERY','owner':'高辉','evidence':'latest plan batch freeze rule'}, {'item':'P2 namespace masks after final data freeze','status':'PENDING_FINAL_DATA_FREEZE','owner':'阮业诚','evidence':'task04 is candidate500 S1 namespace only'}, {'item':'joint final pre3000 protocol','status':'NOT_FROZEN','owner':'阮业诚+高辉','evidence':'pre3000_protocol_DRAFT.json'}]
save('P2_GO_NO_GO.json',{'decision':'NO_GO','gates':gates,'no_P2_or_test_started':True,'no_existing_runs_modified':True})
(T/'统计说明与当前边界.md').write_text('''# 第6项：真实分布、归一化和协议材料

统计只来自已验收3000训练＋500验证，八类含类样本/有效像素、逐1度网格分布和人工林集中度均已落表。原500＋500是严格子集；不把分片当区域、不把本子集当官方全池。

3000训练有效光学像素均值已计算，并转换为高辉G接口格式。均值不得用于旧500临时checkpoint；训练清单变化必须重新计算。源TFRecord除10000一次，本prepared读取divisor=1。

数值门槛文件保留null，因为方案要求以各官方split全池分布为依据；现有3500不足以支持该冻结。没有换种子、按模型结果选样或进行未经规则批准的替换。batch补格证据、本轮G/B_mul100轮工程验收、最终P2清单和共同协议也未冒充完成，逐项见P2_GO_NO_GO.json。

官方口径：每个split各有1024存储分片；train160191、validation19661、test20148。来源：[ForTy官方README](https://github.com/google-deepmind/forest_typology/blob/main/forty_v1/README.md)，Dataset characteristics / Data Access。分片不等于官方100km地理块，类别叙述顺序也不能替代实际标签编码。
''',encoding='utf-8')
save('completion.json',{'status':'DATA_STATISTICS_AND_PROTOCOL_MATERIALS_PREPARED','formal_p2_frozen':False,'thresholds_frozen':False,'P2_decision':'NO_GO','outputs':{p.name:sha(p) for p in T.iterdir() if p.is_file() and p.name!='completion.json'},'official_test_accessed':False})
print((T/'completion.json').read_text())
