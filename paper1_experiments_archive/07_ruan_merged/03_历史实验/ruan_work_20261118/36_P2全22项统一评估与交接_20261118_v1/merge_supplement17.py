from pathlib import Path
import json,csv,statistics,hashlib,shutil,sys,zipfile,time
import numpy as np
R=Path('/root/autodl-tmp/paper1_forty_unet');T=R/'ruan_delivery_20261117/s3_supplement17_20261118_v1';OLD=R/'contracts/P2_formal_eval_20261118_v2'
OUT=R/'ruan_delivery_20261117/36_P2全22项统一评估与交接_20261118_v1'
sys.path.insert(0,str(OLD/'code'))
from common import sha,read_csv,write_csv,save_json
from metrics_v2 import summarize

def main():
 start=time.perf_counter();plan=json.loads((T/'batch_plan.json').read_text());job=json.loads((T/'progress.json').read_text());assert job['status']=='COMPLETED';assert not OUT.exists()
 assert json.loads((T/'golden_equivalence.json').read_text())['status']=='PASS'
 OUT.mkdir(parents=True);save_json(T/'merge_progress.json',{'status':'RUNNING','step':'verify_saved_metrics_and_all_prediction_hashes'})
 metrics=[];perclass=[];keys=set();support={};prediction_count=0;matrix_checks=[];coverage={};source_runs=[]
 for batch,root in [('existing5',Path(plan['old_results_root'])),('supplement17',Path(plan['new_results_root']))]:
  for phase in ['main_four_scenes','derived_scenes']:
   completion=json.loads((root/phase/'completion.json').read_text());assert completion['status']=='PASS'
   expected_hash=plan['main_contract_sha256'] if phase=='main_four_scenes' else plan['derived_contract_sha256'];assert completion['contract_sha256']==expected_hash
   for item in completion['runs']:
    group=item['group'];seed=int(item['seed']);run=Path(item['directory']);coverage.setdefault((group,seed),set()).add(phase)
    dest=OUT/'per_run'/phase/run.name;dest.mkdir(parents=True)
    for name in ['scene_metrics.csv','per_class.csv','prediction_manifest.csv','confusion_matrices.json','metrics.json','provenance.json']:
     if (run/name).exists():shutil.copy2(run/name,dest/name)
    data=read_csv(run/'scene_metrics.csv')
    for row in data:
     row.setdefault('setting','main');row['source_batch']=batch;row['phase']=phase
     key=(group,seed,row['setting'],row['scene'],row['region']);assert key not in keys;keys.add(key);metrics.append(row)
    for row in read_csv(run/'per_class.csv'):
     row.setdefault('setting','main');row['source_batch']=batch;row['phase']=phase;perclass.append(row)
    matrices=json.loads((run/'confusion_matrices.json').read_text());settings={'main':matrices} if phase=='main_four_scenes' else matrices
    for setting,scenes in settings.items():
     for scene,regions in scenes.items():
      assert np.array_equal(np.array(regions['whole']),np.array(regions['cloud'])+np.array(regions['noncloud']))
      for region,mat in regions.items():
       summary=summarize(mat);row=next(x for x in data if x['setting']==setting and x['scene']==scene and x['region']==region)
       sk=(setting,scene,region)
       if sk in support:assert support[sk]==summary['support']
       else:support[sk]=summary['support']
       if region=='whole':assert summary['valid_pixels']==7090206
       for field in ['forest_macro_f1','planted_f1','macro_f1','miou']:
        got=None if row[field]=='' else float(row[field]);assert got==summary[field]
       matrix_checks.append({'group':group,'seed':seed,'setting':setting,'scene':scene,'region':region,'metrics_exact':True,'valid_pixels':summary['valid_pixels'],'forest_class_missing':summary['forest_macro_f1'] is None})
    preds=read_csv(run/'prediction_manifest.csv');assert len(preds)==item['predictions']
    for row in preds:
     p=(run/row['prediction']).resolve();assert p.is_relative_to(run.resolve());assert sha(p)==row['sha256'];prediction_count+=1
    source_runs.append({'group':group,'seed':seed,'batch':batch,'phase':phase,'directory':str(run),'predictions':len(preds),'contract_sha256':expected_hash})
    save_json(T/'merge_progress.json',{'status':'RUNNING','step':'verify_saved_metrics_and_all_prediction_hashes','prediction_hashes_verified':prediction_count,'run_phase_outputs_verified':len(source_runs)})
 assert set(coverage)=={tuple(x) for x in plan['required_matrix']}
 assert all(x=={'main_four_scenes','derived_scenes'} for x in coverage.values())
 assert len(metrics)==1584 and len(perclass)==12672 and prediction_count==198000
 def allfields(rows):return list(dict.fromkeys(k for row in rows for k in row))
 write_csv(OUT/'01_22项逐种子全部场景指标.csv',metrics,allfields(metrics));write_csv(OUT/'02_逐类别指标_support.csv',perclass,allfields(perclass));write_csv(OUT/'03_混淆矩阵复算与区域支持核对.csv',matrix_checks)
 lookup={(r['group'],int(r['train_seed']),r['setting'],r['scene'],r['region']):r for r in metrics}
 fields=['forest_macro_f1','planted_f1','macro_f1','miou'];seeds=[20261113,20261114,20261115]
 def number(x):return None if x=='' else float(x)
 aggregates=[]
 for group,setting,scene,region in sorted({(r['group'],r['setting'],r['scene'],r['region']) for r in metrics}):
  rr=[r for r in metrics if (r['group'],r['setting'],r['scene'],r['region'])==(group,setting,scene,region)]
  for field in fields:
   vv=[number(r[field]) for r in rr];valid=[x for x in vv if x is not None]
   aggregates.append({'group':group,'setting':setting,'scene':scene,'region':region,'metric':field,'n_seeds':len(rr),'n_valid_seeds':len(valid),'mean_percent':statistics.mean(valid)*100 if valid else None,'std_ddof1_percent':statistics.stdev(valid)*100 if len(valid)>1 else None})
 write_csv(OUT/'04_三种子均值与样本标准差_百分数.csv',aggregates)
 pairs=[('B_ind','A'),('B_ind','G'),('D','A'),('B_ind_D','B_ind'),('B_ovl_D','B_ovl'),('B_ovl','B_ind'),('B_ovl','A'),('B_mul','B_ind')]
 diff=[];pair_stats=[];stats_index={}
 conditions=sorted({(r['setting'],r['scene'],r['region']) for r in metrics})
 for left,right in pairs:
  for setting,scene,region in conditions:
   for field in fields:
    dd={}
    for seed in seeds:
     a=lookup.get((left,seed,setting,scene,region));b=lookup.get((right,seed,setting,scene,region))
     if a is None or b is None:continue
     va=number(a[field]);vb=number(b[field]);delta=None if va is None or vb is None else (va-vb)*100;dd[seed]=delta
     diff.append({'comparison':left+'-'+right,'seed':seed,'setting':setting,'scene':scene,'region':region,'metric':field,'delta_pp':delta,'direction':'NA' if delta is None else 'positive' if delta>0 else 'negative' if delta<0 else 'neutral'})
    valid=[x for x in dd.values() if x is not None]
    row={'comparison':left+'-'+right,'setting':setting,'scene':scene,'region':region,'metric':field,'seed13_pp':dd.get(seeds[0]),'seed14_pp':dd.get(seeds[1]),'seed15_pp':dd.get(seeds[2]),'n_valid':len(valid),'mean_pp':statistics.mean(valid) if valid else None,'std_ddof1_pp':statistics.stdev(valid) if len(valid)>1 else None,'same_nonzero_direction':len(valid)==3 and (all(x>0 for x in valid) or all(x<0 for x in valid))}
    pair_stats.append(row);stats_index[left+'-'+right,setting,scene,region,field]=row
 write_csv(OUT/'05_同种子配对差值_百分点.csv',diff);write_csv(OUT/'06_配对差三种子统计_百分点.csv',pair_stats)
 def stat(pair,scene,metric='forest_macro_f1',region='whole'):return stats_index[pair,'main',scene,region,metric]
 checks=[]
 def check(gate,pair,scene,metric,region,operator,threshold):
  s=stat(pair,scene,metric,region);v=s['mean_pp'];ok=None if s['n_valid']!=3 else v>=threshold if operator=='>=' else v>threshold
  r={'gate':gate,'comparison':pair,'scene':scene,'region':region,'metric':metric,'operator':operator,'threshold_pp':threshold,**{k:s[k] for k in ['seed13_pp','seed14_pp','seed15_pp','mean_pp','std_ddof1_pp','same_nonzero_direction']},'passed':ok};checks.append(r);return ok
 def direction(gate,pair,scene,metric='forest_macro_f1',region='whole'):
  s=stat(pair,scene,metric,region);r={'gate':gate,'comparison':pair,'scene':scene,'region':region,'metric':metric,'operator':'same strict nonzero sign in all 3 seeds','threshold_pp':None,**{k:s[k] for k in ['seed13_pp','seed14_pp','seed15_pp','mean_pp','std_ddof1_pp','same_nonzero_direction']},'passed':s['same_nonzero_direction'] if s['n_valid']==3 else None};checks.append(r);return r['passed']
 gate_results={}
 bb=[]
 for scene in ['S1','S2','S3']:
  bb.extend([check('主B有效性','B_ind-A',scene,'forest_macro_f1','whole','>=',2),direction('主B种子稳定性','B_ind-A',scene)])
 gate_results['main_B_effectiveness_and_seed_stability']=all(x is True for x in bb)
 gate_results['main_B_clean_cost']=check('主B干净代价','B_ind-A','S0','forest_macro_f1','whole','>=',-1)
 bg=[check('专门增强相对G','B_ind-G',scene,'forest_macro_f1','whole','>',0) for scene in ['S1','S2','S3']]
 bg.append(check('相对G干净代价','B_ind-G','S0','forest_macro_f1','whole','>=',-1));bg_two=sum(stat('B_ind-G',s)['mean_pp']>=1 for s in ['S1','S2','S3'])
 gate_results['specific_cloud_extra_benefit_vs_G']=all(x is True for x in bg) and bg_two>=2
 d=[check('D单独有效性_沿用阮方S0口径','D-A','S0','miou','boundary','>=',1),check('D全图mIoU代价','D-A','S0','miou','whole','>=',0),check('D干净森林代价','D-A','S0','forest_macro_f1','whole','>=',-1),direction('D边界种子稳定性_阮方S0口径','D-A','S0','miou','boundary')]
 gate_results['D_standalone_numeric_under_Ruan_S0_scope']=all(x is True for x in d)
 de=[]
 for scene in ['S2','S3']:de.extend([check('独立云下D增量','B_ind_D-B_ind',scene,'miou','boundary','>=',1),direction('独立云下D稳定性','B_ind_D-B_ind',scene,'miou','boundary')])
 for scene in ['S0','S2','S3']:de.append(check('独立云下D森林代价','B_ind_D-B_ind',scene,'forest_macro_f1','whole','>=',-1))
 gate_results['D_increment_independent']=all(x is True for x in de)
 doe=[check('重叠云下D增量','B_ovl_D-B_ovl','S3','miou','boundary','>=',1),direction('重叠云下D稳定性','B_ovl_D-B_ovl','S3','miou','boundary')]
 for scene in ['S0','S2','S3']:doe.append(check('重叠云下D森林代价','B_ovl_D-B_ovl',scene,'forest_macro_f1','whole','>=',-1))
 gate_results['D_increment_overlap']=all(x is True for x in doe)
 oe=[check('重叠训练S0代价','B_ovl-A','S0','forest_macro_f1','whole','>=',-1),check('重叠训练S2代价','B_ovl-B_ind','S2','forest_macro_f1','whole','>=',-1),direction('重叠训练S3稳定性','B_ovl-B_ind','S3')]
 gate_results['overlap_eligibility_numeric']=all(x is True for x in oe)
 delta=stat('B_ovl-B_ind','S3')['mean_pp'];gate_results['overlap_S3_mean_gain_pp']=delta
 gate_results['overlap_gain_band']='below_1pp_do_not_expand_overlap' if delta<1 else '1_to_3pp_keep_two_no_advantage_claim' if delta<3 else 'at_least_3pp_protocol_S3_advantage'
 gate_results['core_full_experiment_prerequisites_pass']=gate_results['main_B_effectiveness_and_seed_stability'] and gate_results['main_B_clean_cost']
 gate_results['D_scope_note']='Latest Gaohui handoff still marks D-A scene/zero rule pending. Numeric table uses Ruan previously confirmed S0 and exact-zero neutral; confirm same wording before final joint claim. Does not block reporting all scenes.'
 gate_results['official_test_allowed']=False;gate_results['full_training_started']=False;gate_results['final_full_group_list_authority']='组长；本包仅按原门槛出数，不自动开全量或test'
 write_csv(OUT/'07_P2门槛逐项数值判定.csv',checks);save_json(OUT/'08_P2门槛结论.json',gate_results)
 interaction=[]
 for b,be in [('B_ind','B_ind_D'),('B_ovl','B_ovl_D')]:
  for scene,region,field in [('S2','boundary','miou'),('S3','boundary','miou'),('S0','whole','forest_macro_f1'),('S2','whole','forest_macro_f1'),('S3','whole','forest_macro_f1')]:
   values={}
   for seed in seeds:
    vv=[number(lookup[g,seed,'main',scene,region][field]) for g in [be,b,'D','A']]
    values[seed]=None if any(v is None for v in vv) else (vv[0]-vv[1]-vv[2]+vv[3])*100
   valid=[v for v in values.values() if v is not None]
   interaction.append({'B':b,'scene':scene,'region':region,'metric':field,'seed13_pp':values[seeds[0]],'seed14_pp':values[seeds[1]],'seed15_pp':values[seeds[2]],'mean_pp':statistics.mean(valid) if len(valid)==3 else None,'std_ddof1_pp':statistics.stdev(valid) if len(valid)==3 else None,'scope':'P2探索性附表；非显著性或真实云证据'})
 write_csv(OUT/'09_预声明范围P2探索性交互量.csv',interaction)
 class_support=[{'setting':setting,'scene':scene,'region':region,'class_id':j+1,'support':v} for (setting,scene,region),arr in support.items() for j,v in enumerate(arr)]
 write_csv(OUT/'10_冻结验证集分区support.csv',class_support)
 save_json(OUT/'11_来源与预测服务器索引.json',{'incoming_zip_sha256':sha(T/'incoming_original.zip'),'batch_plan':plan,'execution_profile':json.loads((T/'execution_profile.json').read_text()),'run_outputs':source_runs})
 for name in ['preflight.json','batch_plan.json','execution_profile.json','golden_equivalence.json','progress.json','supplement17_worker.py','worker.log','merge_supplement17.py']:
  shutil.copy2(T/name,OUT/name)
 for name in ['P2_eval_contract_FROZEN_20261118_v2.json','P2_derived_contract_FROZEN_20261118_v1.json']:shutil.copy2(OLD/name,OUT/name)
 rules=json.loads((T/'analysis_rules.json').read_text());save_json(OUT/'analysis_rules.json',rules)
 status={'status':'ALL_22_P2_VALIDATION_EVALUATIONS_COMPLETED_AND_MERGED','models':22,'core_three_seed_groups':7,'B_mul_seeds':[20261113],'validation_samples':500,'main_predictions':44000,'derived_predictions':154000,'prediction_file_hashes_verified':prediction_count,'metrics_rows':len(metrics),'confusion_matrices_recomputed':len(matrix_checks),'preserved_old5':True,'new17':True,'official_test_accessed':False,'full_experiment_started':False,'note':'仅P2小样本正式轮（预实验），非全量论文主表','seconds':time.perf_counter()-start}
 save_json(OUT/'12_全22项评估验收.json',status)
 primary=[x for x in aggregates if x['setting']=='main' and x['region']=='whole' and x['metric']=='forest_macro_f1']
 lines=['# 全22项P2统一评估交付','','**训练22/22；统一验证评估22/22。** 核心7组三种子+B_mul单种子。17项新增153000份预测，保留原5项45000份，合计198000份预测逐文件哈希核对通过。','',
  '本轮属于3000训练+500验证的P2预实验，不是全量论文主实验。官方test保持封存。','', '## 森林三类宏F1（均值±样本标准差，%）','', '| 组别 | S0 | S1 | S2 | S3 |','|---|---:|---:|---:|---:|']
 for group in ['A','D','B_ind','B_ind_D','B_ovl','B_ovl_D','G','B_mul']:
  values=[]
  for scene in ['S0','S1','S2','S3']:
   row=next(x for x in primary if x['group']==group and x['scene']==scene);m=row['mean_percent'];s=row['std_ddof1_percent'];values.append('NA' if m is None else f'{m:.2f}'+(' ± '+f'{s:.2f}' if s is not None else '（单种子）'))
  lines.append('| '+group.replace('_D','+D')+' | '+' | '.join(values)+' |')
 decision=lambda value:'通过' if value is True else '未通过' if value is False else '待判定'
 lines+=['','## 直接结论','',f'- 主B三个受扰场景的有效性与种子稳定性：{decision(gate_results["main_B_effectiveness_and_seed_stability"])}。',f'- 主B的S0干净代价：{decision(gate_results["main_B_clean_cost"])}；实际均值差{stat("B_ind-A","S0")["mean_pp"]:.4f}个百分点，要求不低于−1点。',f'- 相对G的专门增强额外收益门槛：{decision(gate_results["specific_cloud_extra_benefit_vs_G"])}。',f'- 独立云下D增量：{decision(gate_results["D_increment_independent"])}；重叠云下D增量：{decision(gate_results["D_increment_overlap"])}。',f'- 重叠训练相对独立云的S3森林宏F1均值差：{delta:.4f}个百分点；三种子方向一致性：{decision(stat("B_ovl-B_ind","S3")["same_nonzero_direction"])}。增益档位：{gate_results["overlap_gain_band"]}。',
  '', '**全量是否放行仍由组长按门槛决定；主B任一必要门槛未过时，不直接开全量，不换种子、不删除不利结果，不擅自调整本轮清单或参数。重叠训练的增益档位也仅在其资格门槛先通过后适用。**',
  '', 'D−A按此前阮方S0、精确零差为中性口径给出数值；高辉最新说明仍列“待共同明确”，这处文字需对齐。D单独去留不连带决定两个B+D的去留。',
  '', '## 文件与复核范围','',
  '- 01/02：22项全部主/派生场景、四个区域的逐种子指标与逐类support。',
  '- 04/05/06：均值、ddof=1标准差、同种子配对差；B_mul仅单种子，标准差为NA。',
  '- 07/08：按原方案2.4/2.5逐项算出的数值门槛与条件说明。',
  '- 09：仅原方案预声明的S2/S3边界mIoU及S0/S2/S3森林F1的探索性交互量，不称统计显著协同。',
  '- 11：全部权重与预测的服务器位置、哈希和来源。预测本体及原始数据留服务器，此轻量包含完整索引。',
  '- 12：全22项评估验收。指标、模型、云引擎及场景读取源码均沿用原哈希；新批次在32个旧预测上逐像素等价，未覆盖旧结果或重训。',
  '', 'S0仅表示不额外施加合成云；云场景是合成退化，不表述为真实云。无全量数据结果、无test结果，不写“显著改善”。人工林结论须单独看planted F1及其配对差与覆盖区域。']
 (OUT/'00_给阮与高辉_全22项交付说明.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
 (OUT/'13_可发高辉.txt').write_text('高辉，交付包和服务器训练产物已核对接收。剩余17项已按原合同、原冻结场景补评完成，连同原5项合计22/22项统一评估。配置、权重和旧结果均保留，没有重训；三种子统计、配对差及门槛表见36号包。主B的原始场景森林宏F1平均下降约'+f'{abs(stat("B_ind-A","S0")["mean_pp"]):.2f}'+'个百分点，超过原定1点上限，暂不能直接开全量。我先把结果上报组长，本轮结果保留，不自动改参数或换种子重跑。D−A的S0/零差中性文字请与此前阮方记录对齐。官方test继续封存。\n',encoding='utf-8')
 (OUT/'14_可发组长.txt').write_text('组长，P2训练22/22和统一验证评估22/22均已完成，完整三种子结果已归档。B_ind相对A在S1/S2/S3的森林宏F1平均分别提升'+ '/'.join(f'{stat("B_ind-A",s)["mean_pp"]:.2f}' for s in ['S1','S2','S3'])+'个百分点，但S0平均下降'+f'{abs(stat("B_ind-A","S0")["mean_pp"]):.2f}'+'个百分点，超过1点上限；B_ovl相对B_ind的S3结果也存在种子方向不一致。按原门槛暂不直接开全量，请您审阅门槛表后决定是否另立版本做一次开发重试。本轮配置、种子及所有不利结果均保留，官方test未使用。\n',encoding='utf-8')
 sums={p.relative_to(OUT).as_posix():sha(p) for p in OUT.rglob('*') if p.is_file()};save_json(OUT/'SHA256SUMS.json',sums)
 archive=OUT.with_suffix('.zip')
 with zipfile.ZipFile(archive,'x',zipfile.ZIP_DEFLATED) as z:
  for p in sorted(OUT.rglob('*')):
   if p.is_file():z.write(p,p.relative_to(OUT).as_posix())
 with zipfile.ZipFile(archive) as z:assert z.testzip() is None
 receipt={'status':'PASS','archive':str(archive),'sha256':sha(archive),'bytes':archive.stat().st_size,'files':len(sums)+1,'evaluation':status,'gates':gate_results}
 save_json(T/'final_delivery_receipt.json',receipt);save_json(T/'merge_progress.json',{'status':'COMPLETED','receipt':receipt});print(json.dumps(receipt,ensure_ascii=False),flush=True)

if __name__=='__main__':
 try:main()
 except BaseException:
  import traceback
  save_json(T/'merge_progress.json',{'status':'FAILED','traceback':traceback.format_exc()});raise
