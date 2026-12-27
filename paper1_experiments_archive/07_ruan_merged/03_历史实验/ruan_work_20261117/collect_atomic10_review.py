from pathlib import Path
import sys,json,csv,hashlib,tarfile,shutil,zipfile
HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE.parent/'server_data_17128'))
from server_access import run,download,upload
BASE=Path(r'G:\第一篇论文');OUT=BASE/'30_附条件批准补数与复审_20261117_v1'
REMOTE='/root/autodl-tmp/paper1_forty_unet/data_preparation/ruan_atomic10_review_20261117_v1'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):
 with Path(p).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def save(name,obj):(OUT/name).write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf-8')
def csvsave(path,rows):
 with path.open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def main():
 code='from pathlib import Path\nimport hashlib,json\np=Path('+repr(REMOTE+'/atomic10_audit_artifacts.tar')+')\nprint(json.dumps(dict(sha256=hashlib.sha256(p.read_bytes()).hexdigest())))'
 proof=json.loads(run('/root/miniconda3/bin/python -',code.encode()).stdout)
 archive=OUT/'atomic10_audit_artifacts.tar';download(REMOTE+'/atomic10_audit_artifacts.tar',archive);assert sha(archive)==proof['sha256']
 dest=OUT/'server_acceptance';dest.mkdir(exist_ok=False)
 with tarfile.open(archive) as t:t.extractall(dest,filter='data')
 checks=json.loads((dest/'audit_bundle_sha256.json').read_text())
 for rel,digest in checks.items():assert sha(dest/rel)==digest
 physical=json.loads((dest/'audit/completion.json').read_text());assert physical['new_train_records']==10 and physical['new10_full_payload_crc']
 assert physical['manifest_sha256']==sha(OUT/'inputs/atomic10_candidate_manifest_3500_FOR_REVIEW.csv')
 original=read(OUT/'inputs/candidate_manifest_3500.csv');candidate=read(OUT/'inputs/atomic10_candidate_manifest_3500_FOR_REVIEW.csv')
 pilot=read(OUT/'inputs/pilot500_train500_validation_manifest.csv')
 actual=read(dest/'audit/sample_statistics.csv');oldidx={r['sample_id']:r for r in read(OUT/'inputs/prepared_index.csv')}
 newidx={r['sample_id']:r for r in read(dest/'prepared/index.csv')}
 after_ids={r['sample_id'] for r in candidate};before_ids={r['sample_id'] for r in original}
 assert len(actual)==len(newidx)==len(after_ids)==3500
 for sid in before_ids&after_ids:assert oldidx[sid]['sha256']==newidx[sid]['sha256']
 assert {r['sample_id'] for r in pilot}<=after_ids
 assert {r['sample_id'] for r in candidate if r['split']=='train'}.isdisjoint({r['sample_id'] for r in candidate if r['split']=='validation'})
 for split,n in [('train',3000),('validation',500)]:
  source={r['sample_id']:r for r in read(OUT/'inputs'/('official_'+split+'_metadata.csv'))}
  selected=[r for r in actual if r['split']==split];assert len(selected)==n
  for row in selected:
   ref=source[row['sample_id']]
   assert all(int(row['px_c'+str(c)])==int(ref['px_c'+str(c)]) for c in range(9))
 csvsave(OUT/'inputs/original_train3000_manifest.csv',[r for r in original if r['split']=='train'])
 csvsave(OUT/'inputs/original_validation500_manifest.csv',[r for r in original if r['split']=='validation'])
 csvsave(OUT/'inputs/pilot_train500_manifest.csv',[r for r in pilot if r['split']=='train'])
 for name in ['replay_guard_archive.py','atomic10_data_remote.py','atomic10_finish_remote.py','g_valid_incremental.py']:
  shutil.copy2(HERE/name,OUT/'code'/name)
 for codefile in ['data_job.py','record_io.py']:shutil.copy2(dest/'code'/codefile,OUT/'code'/codefile)
 versions=json.loads((dest/'audit/runtime_versions.json').read_text())
 (OUT/'code/requirements_data_preparation.txt').write_text('\n'.join(k+'=='+versions['packages'][k] for k in ['numpy','protobuf','google-crc32c','requests'])+'\n',encoding='utf-8')
 geography=json.loads((OUT/'review/geographic_impact_summary.json').read_text())
 stats=json.loads((dest/'audit/g_fill_stats_atomic10_train3000_valid_only.json').read_text())
 protocol=json.loads((BASE/'28_高辉核对回复处理_20261117_v1/pre3000_合并高辉回复_待共同确认_v2.json').read_text())
 protocol['version']='pre3000-conditional-atomic10-data-review-v3-20261117'
 protocol['conditional_data_decision']=json.loads((OUT/'conditional_approval_scope.json').read_text())
 protocol['sampling_reproducibility']=dict(pool_order='numeric ascending sample_id',
  rng='NumPy2.1.3 Generator(PCG64), archived initial and final states',
  call='rng.choice(official_split_count,size=3000 or500,replace=False), repeated2000 times',
  lower='quantile0.025 method=lower; positive class floor1',upper='quantile0.975 method=higher',
  thresholds='inputs/train_guard_archive.json and validation_guard_archive.json',
  atomic_block='one fixed block of10 removals and10 additions; per-pair IDs bookkeeping only',
  resampling_or_new_ID_selection=False,external_non_generator_replay_pending=True)
 protocol['data_manifest_final']=dict(path=REMOTE+'/inputs/atomic10_candidate_manifest_3500_FOR_REVIEW.csv',
  sha256=physical['manifest_sha256'],status='PHYSICAL_REVIEW_CANDIDATE_NOT_FORMAL_FREEZE')
 protocol['index_final']=dict(path=REMOTE+'/prepared/index.csv',sha256=physical['index_sha256'])
 protocol['G_fill_stats_final']=dict(path=REMOTE+'/audit/g_fill_stats_atomic10_train3000_valid_only.json',
  sha256=physical['G_stats_sha256'],status='RECOMPUTED_ON_NEW_TRAIN3000_PENDING_JOINT_CONFIRMATION')
 protocol['frozen']=False;protocol['execution_allowed']=False;protocol['P2_allowed']=False
 save('pre3000_附条件补数复审稿_v3.json',protocol)
 save('复审验收总状态.json',dict(status='CONDITIONAL_PREPARATION_COMPLETED_PENDING_EXTERNAL_REPLAY_AND_JOINT_REVIEW',
  fixed_atomic10_applied_to_isolated_review_dataset=True,original_data_preserved=True,
  actual_samples=dict(train=3000,validation=500),new10_full_record_crc_pass=True,
  loader3500_pass=True,G_full_and_incremental_match=True,validation_rows_and_files_unchanged=True,
  pilot500_preserved=True,all19guards_both_splits_pass=True,source_provenance_all3500_matches=True,
  external_non_generator_replay='PENDING; Ruan-side numerical replay is not external signoff',
  geographic_review='Six added grids disclosed; before2270/after2276; total grid TV0.0033333; acceptance pending review',
  final_P2_assets='PENDING_FINAL_RELEASE_AND_PROTOCOL',batch='PENDING_MATCHED_D_ENGINEERING_CONTROL_AND_JOINT_CONFIRMATION',
  formal_freeze=False,P2_allowed=False,official_test_accessed=False))
 (OUT/'官方1024口径出处.md').write_text('''# 官方1024口径

官方ForTy v1 README的Data Access段明确说明每个split各分1024个TFRecord存储分片。

来源：https://github.com/google-deepmind/forest_typology/blob/main/forty_v1/README.md#data-access

原文短句：“Each split is further divided into 1024 shards”。本次已在线核对该段，并与归档dataset_info.json中train和validation各1024项shardLengths交叉核对。

因此本次train1024＋validation1024＝2048个存储分片；1024不是全部数据合起来的数量。分片编号不作为地理区域编号；项目1°网格仍由lat/lon定义。

test只涉及公开文档或dataset_info内既有大小元数据，未下载、解压或读取test样本、标签、掩膜或模型结果。
''',encoding='utf-8')
 (OUT/'地理影响说明.md').write_text(f'''# 固定10条增样的地理影响

新增10条分布于6个1°网格：{geography['added_grid_counts']}。这些网格同属纬度索引-10的带内，不应描述为全球均匀增样；未因此重新挑选ID。

总训练图块覆盖网格由2270增至2276，前后网格图块分布总变差为0.0033333333（约0.3333%）。自然林覆盖网格由1554增至1560，最大单网格含类图块占比约0.5503%→0.5475%；人工林覆盖网格1124不变，最大单网格占比约1.0127%→0.7006%。

八类及unknown的逐网格样本数、标签像素数、差额，以及总图块网格分布均在review目录。这里只给出实际描述，没有另外发明整体地理通过阈值，也不能据此保证跨区域泛化。
''',encoding='utf-8')
 (OUT/'先看这里_给组长与高辉复审.md').write_text('''# 本轮附条件批准执行结果

## 已完成

- 严格使用组长批准的原10删10增ID，一次原子替换，仅在隔离复审目录落地；旧候选、旧pilot和旧结果保留。10组replacement_id是记账对应，不声称逐对顺序替换均达标。
- 新10条真实train记录已下载，记录头及完整payload CRC、ID、坐标、标签计数和raw→prepared数组逐元素核验通过；其余3490文件哈希不变。新版实际3000训练＋500验证、无跨split重复，500训练pilot保留，validation行与文件完全不变。
- 新旧清单、20条来源、替换日志、逐样本标签统计、19项保护线检查、全池元数据和完整生成依赖现已集中在同一包内。
- 新3000训练有效光学像素的G均值已全部重算，另用2990缓存＋10新样本交叉核对，通过；不排除unknown语义标签，不使用validation/test计算均值。
- 高辉当前数据加载器3500条复读通过；未运行训练或模型评价。全池审计仍只涵盖选定元数据与TFRecord headers，不将179852条表述为全载荷CRC通过。
- 补齐官方1024来源说明和前后九类/总图块网格表。增样6个网格的局部集中事实保留供复审。

## 请非生成者复放

训练全池逐样本表：inputs/official_train_metadata.csv；验证表同目录。

原3000训练、原500验证、500训练pilot已分别提供实际清单。原保护线生成代码和其依赖在code/data_guard_review.py及requirements.txt；归档PCG64初末状态、分位方法和数值在inputs的两份guard_archive.json。

可用另一实现复放（不依赖生成者绝对路径）：

```text
python -m pip install -r code/requirements.txt
python code/replay_guard_archive.py --inputs inputs --out independent_replay_YOUR_NAME --reviewer YOUR_NAME
```

请先核对SHA256SUMS.json，运行时使用归档的NumPy2.1.3。复放比较两侧全部19项阈值、最终RNG状态、原候选及原子替换后19项检查，并保留报告。review里的本侧另实现复放已逐值一致，但不冒充非生成者签署。若第三方复放不一致，按组长要求停止P2并升版本请示，不改种子。

## 尚未完成或放行

非生成者训练侧复放及数据联合复审；D同线程工程补对照与batch确认；D场景/零差规则、预算和共同协议签署；最终P2场景清单与审计。当前正式冻结=false，P2=false，test仍物理封存。请不要使用本包的复审候选状态直接开P2。
''',encoding='utf-8')
 shutil.copy2(HERE/'collect_atomic10_review.py',OUT/'code/collect_atomic10_review.py')
 selected=[]
 for folder in ['inputs','code','review','server_acceptance']:
  selected.extend(p for p in (OUT/folder).rglob('*') if p.is_file())
 selected.extend(p for p in OUT.iterdir() if p.is_file() and p.suffix in ['.json','.md'])
 checks={p.relative_to(OUT).as_posix():sha(p) for p in selected if p.name!='SHA256SUMS.json'}
 save('SHA256SUMS.json',checks)
 archive=OUT.with_suffix('.zip')
 with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
  for rel in checks:z.write(OUT/rel,rel)
  z.write(OUT/'SHA256SUMS.json','SHA256SUMS.json')
 with zipfile.ZipFile(archive) as z:
  assert z.testzip() is None
  for rel,digest in checks.items():assert hashlib.sha256(z.read(rel)).hexdigest()==digest
 destzip=REMOTE+'/'+archive.name;digest=sha(archive);upload(archive,destzip+'.incoming')
 code='''from pathlib import Path
import json,hashlib,zipfile
p=Path(DEST);q=Path(str(p)+'.incoming')
assert hashlib.sha256(q.read_bytes()).hexdigest()==DIGEST
with zipfile.ZipFile(q) as z:
 assert z.testzip() is None
 for name,digest in json.loads(z.read('SHA256SUMS.json')).items():assert hashlib.sha256(z.read(name)).hexdigest()==digest
q.replace(p)
print(json.dumps(dict(server_file=str(p),sha256=DIGEST,verified=True)))
'''.replace('DEST',repr(destzip)).replace('DIGEST',repr(digest))
 receipt=json.loads(run('/root/miniconda3/bin/python -',code.encode()).stdout)
 (BASE/(OUT.name+'_服务器回执.json')).write_text(json.dumps(receipt,ensure_ascii=False,indent=2),encoding='utf-8')
 print(json.dumps(dict(archive=str(archive),files=len(checks)+1,server_receipt=receipt,formal_freeze=False),ensure_ascii=False))
if __name__=='__main__':main()
