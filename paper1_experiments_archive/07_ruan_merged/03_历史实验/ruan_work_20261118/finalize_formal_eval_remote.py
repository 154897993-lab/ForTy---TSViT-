from pathlib import Path
import json,hashlib,csv,shutil,sys,zipfile,statistics,datetime
import numpy as np
T=Path('/root/autodl-tmp/paper1_forty_unet/contracts/P2_formal_eval_20261118_v2')
R=Path('/root/autodl-tmp/paper1_forty_unet/results/P2_formal_validation_20261118_v1')
PACKAGE=Path('/root/autodl-tmp/paper1_forty_unet/ruan_delivery_20261117/34_P2正式评估_20261118_v1')
sys.path.insert(0,str(T/'code'))
from common import sha,read_csv,write_csv,save_json
from metrics_v2 import summarize

def collect():
 assert json.loads((T/'evaluation_job_status.json').read_text())['status']=='COMPLETED'
 assert json.loads((T/'derived_job_status.json').read_text())['status']=='COMPLETED'
 assert not PACKAGE.exists(),'Never overwrite published evaluation'
 main=json.loads((R/'main_four_scenes/completion.json').read_text());derived=json.loads((R/'derived_scenes/completion.json').read_text())
 plan=json.loads((T/'evaluation_plan.json').read_text());contract=json.loads(Path(plan['contract']).read_text())
 PACKAGE.mkdir(parents=True)
 metrics=[];classes=[];rechecks=[];supports={}
 for kind in ['main_four_scenes','derived_scenes']:
  comp=json.loads((R/kind/'completion.json').read_text())
  for item in comp['runs']:
   run=Path(item['directory']);dst=PACKAGE/'results'/kind/run.name;dst.mkdir(parents=True)
   for name in ['scene_metrics.csv','per_class.csv','prediction_manifest.csv','confusion_matrices.json','metrics.json','provenance.json']:
    src=run/name
    if src.exists():shutil.copy2(src,dst/name)
   rows=read_csv(run/'scene_metrics.csv')
   for row in rows:
    row.setdefault('setting','main');row['evaluation_kind']=kind;metrics.append(row)
   perclass=read_csv(run/'per_class.csv')
   for row in perclass:row.setdefault('setting','main');row['evaluation_kind']=kind;classes.append(row)
   cm=json.loads((run/'confusion_matrices.json').read_text())
   nested={'main':cm} if kind=='main_four_scenes' else cm
   for setting,scenes in nested.items():
    for scene,regions in scenes.items():
     assert np.array_equal(np.array(regions['whole']),np.array(regions['cloud'])+np.array(regions['noncloud']))
     for region,matrix in regions.items():
      v=summarize(matrix);row=next(x for x in rows if x.get('setting','main')==setting and x['scene']==scene and x['region']==region)
      support_key=(setting,scene,region)
      if support_key in supports:assert supports[support_key]==v['support'],'GT support changed across models'
      else:supports[support_key]=v['support']
      if region=='whole':assert v['valid_pixels']==7090206,'Validation effective pixels differ'
      for field in ['forest_macro_f1','planted_f1','macro_f1','miou']:
       reported=None if row[field]=='' else float(row[field]);expected=v[field]
       assert reported is None if expected is None else reported==expected,(item['group'],setting,scene,region,field)
      if scene=='S0' and region=='cloud':assert v['valid_pixels']==0 and v['forest_macro_f1'] is None
      rechecks.append({'group':item['group'],'seed':item['seed'],'setting':setting,'scene':scene,'region':region,'valid_pixels':v['valid_pixels'],'metrics_recomputed_exact':True})
   pred_manifest=read_csv(run/'prediction_manifest.csv')
   assert len(pred_manifest)==item['predictions']
   # Verify all output prediction file SHA256s; raw imagery remains server-side.
   for row in pred_manifest:assert sha(run/row['prediction'])==row['sha256']
 write_csv(PACKAGE/'01_全部场景分区指标.csv',metrics)
 write_csv(PACKAGE/'02_逐类别指标与support.csv',classes)
 write_csv(PACKAGE/'03_保存混淆矩阵复算核对.csv',rechecks)
 lookup={(r['group'],int(r['train_seed']),r['setting'],r['scene'],r['region']):r for r in metrics}
 pairs=[]
 for left,right in [('B_ind','A'),('B_ovl','A'),('D','A'),('B_ind_D','B_ind'),('B_ovl_D','B_ovl'),('G','A'),('B_mul','A')]:
  for (group,seed,setting,scene,region),a in lookup.items():
   if group!=left:continue
   b=lookup.get((right,seed,setting,scene,region))
   if b is None:continue
   for field in ['forest_macro_f1','planted_f1','macro_f1','miou']:
    delta=None if a[field]=='' or b[field]=='' else (float(a[field])-float(b[field]))*100
    pairs.append({'comparison':left+'-'+right,'seed':seed,'setting':setting,'scene':scene,'region':region,'metric':field,'delta_percentage_points':delta,'interpretation':'NA' if delta is None else 'positive' if delta>0 else 'negative' if delta<0 else 'neutral','three_seed_decision':'PENDING_REQUIRED_SEEDS'})
 write_csv(PACKAGE/'04_同种子配对差值_百分点.csv',pairs)
 aggregates=[]
 for group,setting,scene,region in sorted({(r['group'],r['setting'],r['scene'],r['region']) for r in metrics}):
  selected=[r for r in metrics if (r['group'],r['setting'],r['scene'],r['region'])==(group,setting,scene,region)]
  for field in ['forest_macro_f1','planted_f1','macro_f1','miou']:
   valid=[float(r[field]) for r in selected if r[field]!='']
   aggregates.append({'group':group,'setting':setting,'scene':scene,'region':region,'metric':field,'n_seeds_available':len(selected),'n_valid_seeds':len(valid),'mean_ratio':statistics.mean(valid) if valid else None,'std_ddof1_ratio':statistics.stdev(valid) if len(valid)>1 else None,'all_three_seeds_complete':len(selected)==3})
 write_csv(PACKAGE/'05_种子汇总_单种子标准差NA.csv',aggregates)
 # Complete interaction is only described for cells that actually exist; no statistical synergy claim.
 interaction=[]
 for b,be in [('B_ind','B_ind_D'),('B_ovl','B_ovl_D')]:
  for (group,seed,setting,scene,region),row in lookup.items():
   if group!='A':continue
   keys=[(x,seed,setting,scene,region) for x in [be,b,'D','A']]
   if not all(k in lookup for k in keys):continue
   for field in ['forest_macro_f1','miou']:
    vals=[lookup[k][field] for k in keys]
    delta=None if '' in vals else (float(vals[0])-float(vals[1])-float(vals[2])+float(vals[3]))*100
    interaction.append({'B_group':b,'seed':seed,'setting':setting,'scene':scene,'region':region,'metric':field,'interaction_percentage_points':delta,'status':'DESCRIPTIVE_SINGLE_SEED_NOT_STATISTICAL_SYNERGY'})
 write_csv(PACKAGE/'06_四单元齐全时的描述性交互量.csv',interaction)
 missing=[{'group':g,'seed':s,'status':'PENDING_TRAINING_OR_COMPLETION'} for g,s in contract['allowed_group_seed_pairs'] if (g,s) not in {(x['group'],x['seed']) for x in plan['ready']}]
 write_csv(PACKAGE/'07_22次矩阵缺项.csv',missing)
 main_table=[{k:r[k] for k in ['group','train_seed','scene','forest_macro_f1','planted_f1','macro_f1','miou']} for r in metrics if r['setting']=='main' and r['region']=='whole']
 write_csv(PACKAGE/'08_主场景整图指标.csv',main_table)
 for name in ['P2_eval_contract_FROZEN_20261118_v2.json','P2_derived_contract_FROZEN_20261118_v1.json','native_contract_acceptance.json','evaluation_plan.json','adapter_diff.patch','evaluation_job_status.json','derived_job_status.json','evaluation_job.log','derived_job.log','prediction_to_confusion_recheck.json']:
  shutil.copy2(T/name,PACKAGE/name)
 shutil.copytree(T/'code',PACKAGE/'code',ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
 weights=[]
 for item in plan['ready']:
  assert sha(item['snapshot'])==item['sha256'];weights.append(item)
 save_json(PACKAGE/'09_评估权重及服务器路径.json',weights)
 status={'status':'FORMAL_VALIDATION_EVALUATION_COMPLETED_FOR_CURRENT_FINISHED_RUNS','completed_model_seed_runs':len(plan['ready']),'planned_model_seed_runs':22,'missing_runs':len(missing),'validation_samples':500,'main_predictions':sum(x['predictions'] for x in main['runs']),'derived_predictions':sum(x['predictions'] for x in derived['runs']),'main_contract_sha256':plan['contract_sha256'],'derived_contract_sha256':derived['contract_sha256'],'metric_region_rows':len(metrics),'confusion_matrices_recomputed':len(rechecks),'prediction_file_hashes_verified':sum(x['predictions'] for x in main['runs'])+sum(x['predictions'] for x in derived['runs']),'official_test_accessed':False,'three_seed_gate_decision':'NOT_YET_EVALUABLE','training_restarted_or_modified':False,'original_weight_hashes_unchanged':True,'predictions_root_server':str(R),'contract_root_server':str(T),'full_P2_matrix_completed':False}
 save_json(PACKAGE/'10_交付验收结论.json',status)
 def pct(v):return 'NA' if v=='' else f'{float(v)*100:.2f}'
 lines=['# P2正式验证评估交付说明','','已接通正式合同并实际运行验证集评估。当前完成5组单种子权重的四场景及7种派生场景，共45,000份预测。','',
  '**这是现有已训练权重的正式验证结果，22次训练矩阵尚未齐全；三种子标准差、稳定性门槛和最终放行均不能据此宣布通过。**','',
  '## 主场景结果（森林三类宏F1，%）','', '| 组别 | S0原始输入 | S1单季 | S2独立云 | S3重叠云 |','|---|---:|---:|---:|---:|']
 for group in ['A','D','B_ind','B_ind_D','B_ovl']:
  vals=[lookup[(group,20261113,'main',s,'whole')]['forest_macro_f1'] for s in ['S0','S1','S2','S3']]
  label={'B_ind_D':'B_ind+D','B_ovl_D':'B_ovl+D'}.get(group,group)
  lines.append('| '+label+' | '+' | '.join(pct(v) for v in vals)+' |')
 lines+=['','S0是不额外施加合成云，不承诺原图天然无云。全部场景使用冻结的合成云及配对清单；未改种子、指标或已有权重。代码/CSV中的B_ind_D、B_ovl_D分别对应B_ind+D、B_ovl+D。',
  '', '## 交付内容','',
  '- 两份可加载正式合同、11项来源错误拒绝检查、原始包装器/训练协议哈希追溯。',
  '- S0/S1/S2/S3；strict、强度light/medium/heavy、覆盖率0.2/0.4/0.7。',
  '- whole/boundary/cloud/noncloud混淆矩阵、森林宏F1、人工林F1、八类mIoU、逐类support与NA。',
  '- 同种子差值、现有四单元描述性交互量；单种子标准差为空，不以0替代。',
  '- 45,000份预测逐文件SHA核对；预测本体及原始数据保留服务器，交付包包含索引与哈希。',
  '', '## 高辉使用位置','',f'正式合同：`{plan["contract"]}`。',f'派生合同：`{T/"P2_derived_contract_FROZEN_20261118_v1.json"}`。',f'结果目录：`{R}`。',
  '', '后续训练完成后，沿用已冻结的数据、场景、原始协议来源绑定和22次组别种子矩阵，另建结果目录逐项补评。此包仅包含本次快照中跑满100轮的5项，不能把正在训练的权重加入主表。',
  '', '## 适配说明','',
  '合同适配器升为v2.2：补原始包装器及运行协议的严格追溯、阮方确认、真实场景审计字段、原资产stage绑定和22次矩阵限制。指标实现、模型、云引擎、场景读取器保持原SHA256。正式评估采用batch1；派生场景将完全相同的退化输入供各模型使用，并只对完全相同输入及参数作精确去重。旧协议、checkpoint和旧结果均保留原版本。',
  '', '官方test继续物理封存；本次未读取test、未启动或修改训练。']
 (PACKAGE/'00_正式评估交付说明.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
 (PACKAGE/'11_可直接发高辉.txt').write_text('高辉，正式评估合同已接通并完成验收。现有5组seed20261113的100轮权重已完成500验证样本、四主场景及7种派生场景评估，共45000份预测。请使用34号包的正式合同、场景分区指标和矩阵缺项表；原始协议哈希及权重未改。剩余17次训练完成后按同一规则补评，当前不宣布三种子门槛通过。官方test继续封存。\n',encoding='utf-8')
 sums={p.relative_to(PACKAGE).as_posix():sha(p) for p in PACKAGE.rglob('*') if p.is_file()};save_json(PACKAGE/'SHA256SUMS.json',sums)
 archive=PACKAGE.with_suffix('.zip')
 with zipfile.ZipFile(archive,'x',zipfile.ZIP_DEFLATED) as z:
  for p in sorted(PACKAGE.rglob('*')):
   if p.is_file():z.write(p,p.relative_to(PACKAGE).as_posix())
 with zipfile.ZipFile(archive) as z:assert z.testzip() is None
 receipt={'status':'PASS','archive':str(archive),'sha256':sha(archive),'bytes':archive.stat().st_size,'files':len(sums)+1,'result':status,'main_table':main_table}
 save_json(T/'delivery_receipt.json',receipt)
 old=T.parent/'P2_formal_eval_20261118_v1'
 if old.exists():save_json(old/'INVALID_NOT_FOR_EXECUTION.json',{'status':'FAILED_PREFLIGHT_SUPERSEDED','reason':'Original audit schema uses an explicit status and reconstruction/rate checks rather than passed=true. No evaluation was launched using this failed contract.','use_instead':plan['contract']})
 for p in [T/'P2_eval_contract_FROZEN_20261118_v2.json',T/'P2_derived_contract_FROZEN_20261118_v1.json',*list((T/'code').rglob('*.py'))]:p.chmod(0o444)
 print(json.dumps(receipt,ensure_ascii=False))

if __name__=='__main__':collect()
