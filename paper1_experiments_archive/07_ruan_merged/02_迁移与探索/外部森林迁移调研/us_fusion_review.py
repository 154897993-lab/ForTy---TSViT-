"""Package summary-only results after the frozen evaluation and S3 verification."""
from pathlib import Path
import csv, gzip, hashlib, io, json, statistics, zipfile
from us_eval import download, sha, csv_bytes
from us_full import bucket,prefix,put,dump,atomic
from us_fusion_route import RESULT_DIR as base, KEY, VARIANTS
def readref(r):
    name,n,digest,*_=r
    blob=download(name,digest)
    assert len(blob)==n
    return blob
def rows(blob):
    return list(csv.DictReader(io.StringIO(blob.decode('utf-8-sig'))))
summary_ref=json.loads((base/'done.json').read_bytes())
verify_ref=json.loads((base/'verify_receipt.json').read_bytes())
v=readref(verify_ref)
audit=json.loads(v)
assert audit['status']=='verified' and audit['results_summary_receipt']==summary_ref
summary=json.loads(readref(summary_ref))
refs={a[0].split('/')[-1]:a for a in summary['artifacts']}
z=zipfile.ZipFile(io.BytesIO(readref(refs['results.zip'])))
assert z.testzip() is None
files={name:z.read(name) for name in ('metrics.csv','contrasts.csv','by_seed.csv','cohorts.csv','artifact_receipts.csv','design.md','factor_provenance.json','source_release.json')}
for k,d in files.items():
    assert sha(d)==refs[k][2]
files['verification.json']=v
allrefs=[refs['results.zip'],refs['artifact_receipts.csv'],summary_ref,verify_ref]
files['S3_receipts.csv']=csv_bytes(['S3','bytes','sha256','etag','put_request','get_request'],[[f's3://{bucket}/{prefix}'+ref[0],*ref[1:]] for ref in allrefs])
names={'Fusion_route':'改进方案','FSG_111':'旧完整方案','DualSup_mask':'统一掩膜 DualSup','A_raw':'原始 A','DualSup_raw':'原始 DualSup','CACstar_raw':'原始 CAC*','Fusion_raw':'直接融合','FSG_100':'简单分区加融合'}
cohorts={'all_1045':'全量1045','four_paired_seasons_560':'四季配对560'}
slices={'clear':'晴空','cloudy':'有云全图','covered':'云遮挡区'}
metrics={(r['cohort'],r['slice'],r['method']):float(r['forest_F1_pct']) for r in rows(files['metrics.csv'])}
byseed={(r['cohort'],r['slice'],r['method'],r['seed']):float(r['F1_pct']) for r in rows(files['by_seed.csv'])}
comp={(r['cohort'],r['slice'],r['contrast']):[float(r[f]) for f in ['delta_pp','low95_pp','high95_pp']] for r in rows(files['contrasts.csv'])}
old_sha='7dd5557fc958677a66bb557cf96ab24d1ec896438ad41714c111a82d14558a1a'
old=json.loads(download('idea_factor_v1/summary.json',old_sha))
old_metrics={(r['cohort'],r['slice'],r['method']):float(r['forest_F1_pct']) for r in old['metrics']}
maxdiff=max(abs(metrics[k]-p) for k,p in old_metrics.items())
print('OLD MAX DIFF',maxdiff)
table=[];changes=[];seed_rows=[]
for c,cohort in cohorts.items():
    for m,label in names.items():
        table.append([cohort,label]+[f'{metrics[c,q,m]:.4f}' for q in slices])
    for q,scope in slices.items():
        new=metrics[c,q,'Fusion_route']
        assert new==metrics[c,q,'Fusion_raw' if q=='clear' else 'FSG_111']
        for m in ('A_raw','DualSup_mask','FSG_111','FSG_100'):
            diff=comp[c,q,'Fusion_route_minus_'+m]
            assert abs(diff[0]-new+metrics[c,q,m])<1.e-9
            changes.append([cohort,scope,names[m],round(new,4),round(metrics[c,q,m],4)]+[round(a,4) for a in diff])
            inc=[byseed[c,q,'Fusion_route',s]-byseed[c,q,m,s] for s in ('13','14','15')]
            assert abs(statistics.mean(inc)-diff[0])<1.e-9
            seed_rows.append([cohort,scope,names[m]]+[round(x,4) for x in inc])
            if m!='FSG_100': print('DELTA',changes[-1],seed_rows[-1][-3:])
files['01_森林F1.csv']=csv_bytes(['地块范围','方法','晴空 F1 (%)','有云全图 F1 (%)','云遮挡区 F1 (%)'],table)
files['02_配对比较.csv']=csv_bytes(['地块范围','评价区域','对照','改进方案 F1 (%)','对照 F1 (%)','差值 (百分点)','95% 下界 (百分点)','95% 上界 (百分点)'],changes)
files['03_分种子增量.csv']=csv_bytes(['地块范围','评价区域','对照','种子13 (百分点)','种子14 (百分点)','种子15 (百分点)'],seed_rows)
files['说明.txt']=("""美国 2021 年真实云森林分割 | 晴空三模型融合复测
使用 ForTy 原有 9 份冻结权重，种子 13、14、15 分开推理。每个种子先汇总正类 TP、FP、FN 计算森林 F1，再对三个种子等权平均。
Fusion_route 为本轮方案。SCL 无云时，三模型的森林与非森林最大分类分数之差减半后取 tanh，按 A、CAC*、DualSup 为 1:1:2 加权。SCL 有云时保留 FSG_111 的分区融合和光谱保护，包括蓝光证据不足时整幅退回 A。
全量 1045 个地块含 8373 组晴云配对。560 个地块是四季均有配对的子集，含 5172 组配对。每次仅替换一季。云区以 SCL 8/9/10 定义。严格晴空和有云均为筛选后的观测。
01 为绝对分数，02 与 03 为改进方案减对应对照。95% 区间来自 5000 次 1 度空间块配对重抽样。false_cloud 为模拟误报诊断，区别于真实云。与旧完整方案相比只改变无云路径，有云预测保持相同是预期结果。
本轮复测在已观察过的同批数据上进行，不能替代新地区独立验证。逐地块记录和正式结果包保存在 S3，见 S3_receipts.csv。
""").encode('utf-8-sig')
buf=io.BytesIO()
with zipfile.ZipFile(buf,'w',zipfile.ZIP_DEFLATED) as out:
    for name,blob in sorted(files.items()):
        out.writestr(name,blob)
proof=put(KEY+'review.zip',buf.getvalue())
atomic(base/'review_receipt.json',dump(proof))
print('REVIEW',proof)

