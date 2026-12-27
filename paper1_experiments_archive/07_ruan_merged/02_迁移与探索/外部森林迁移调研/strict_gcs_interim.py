import csv, hashlib, io, json, zipfile
from pathlib import Path
import boto3

root=Path("strict_main_rescreen")
counts=json.loads((root/"summary.json").read_bytes())
plans=json.loads((root/"plan.json").read_bytes())
assert len(plans)==counts["sites"]
scored={sid:json.loads((root/(sid+".json")).read_bytes()) for sid in plans if (root/(sid+".json")).exists()}
gcs=Path("strict_main_gcs/progress.jsonl")
archive_eval=Path("strict_main_with_gcs")
new_archive={}
if gcs.exists():
    for line in gcs.read_text().splitlines():
        if not line.endswith("]"):
            continue
        site,status,row,*_=json.loads(line)
        if status=="ok" and site not in plans:
            new_archive[site]=row
for site, row in new_archive.items():
    path=archive_eval/(site+".json")
    if path.is_file():
        scored[site]=json.loads(path.read_bytes())
plans.update(new_archive)
counts.update(gcs_new_eligible=len(new_archive), gcs_new_scored=sum(s in scored for s in new_archive),
              all_confirmed_sites=len(plans), all_confirmed_pairs=sum(len(x["rows"]) for x in plans.values()),
              all_confirmed_images=sum(len(x["inputs"]) for x in plans.values()))
assert scored
names=("A13","CACstar13","DualSup13","A14","CACstar14","DualSup14","A15","CACstar15","DualSup15")
weights=json.loads((root/"weights.json").read_bytes())
assert set(weights)==set(names)
results=[]
by_site=[]
for metric in ("clear","cloudy","covered"):
    values=[[] for _ in names]
    for site,result in scored.items():
        for i,(tp,fp,fn,pixel_count) in enumerate(result["metrics"][metric]):
            score=200*tp/(2*tp+fp+fn)
            values[i].append(score)
            by_site.append((site,metric,names[i],tp,fp,fn,pixel_count,score))
    means=[]
    for method in ("A","DualSup","CACstar"):
        data=[s for name,x in zip(names,values) if name[:-2]==method for s in x]
        means.append(sum(data)/len(data))
    for method,val in zip(("A","DualSup","CACstar"),means):
        results.append([metric,method,val,val-means[0]])
def table(head,data):
    s=io.StringIO()
    w=csv.writer(s)
    w.writerow(head)
    w.writerows(data)
    return s.getvalue()
report=io.BytesIO()
with zipfile.ZipFile(report,'w',zipfile.ZIP_DEFLATED) as z:
    z.writestr('results.csv',table(['slice','method','forest_F1_pct','vs_A_pp'],results))
    z.writestr('by_site_seed.csv',table(['site','slice','model','TP','FP','FN','pixels','forest_F1_pct'],by_site))
    z.writestr('summary.json',json.dumps(dict(screening=counts,scored_sites=len(scored),scored_pairs=sum(len(plans[s]['rows']) for s in scored),scored_images=sum(len(plans[s]['inputs']) for s in scored),provisional=True)))
    z.writestr('plan.json',json.dumps({s:plans[s] for s in scored}))
    z.writestr('weights.json',json.dumps(weights))
    z.writestr('README.txt','Interim snapshot of available zero-training results. Forest F1 computed per site and per seed, then averaged equally across sites and 3 seeds. Previously verified per-site GPU results reused.')
b='paper1-forty-20261125-7a4c'
prefix='external-forest/ssl4eo-eu-forest-2018-v1/strict_main_rescreen/'
stamp=f'gcs_interim_{len(scored)}_sites_{sum(counts["dispositions"].values())}_checked'
s3=boto3.client('s3',region_name='us-west-2')
payload=report.getvalue()
digest=hashlib.sha256(payload).hexdigest()
key=prefix+stamp+'.zip'
resp=s3.put_object(Bucket=b,Key=key,Body=payload,Metadata={'sha256':digest})
assert s3.get_object(Bucket=b,Key=key)['Body'].read()==payload
rec=dict(key=key,sha256=digest,bytes=len(payload),request_id=resp['ResponseMetadata']['RequestId'])
receipt=prefix+stamp+'.receipt.json'
s3.put_object(Bucket=b,Key=receipt,Body=json.dumps(rec).encode())
assert json.loads(s3.get_object(Bucket=b,Key=receipt)['Body'].read())==rec
print('SCREEN',counts,'SCORED',len(scored))
print(table(['slice','method','forest_F1_pct','vs_A_pp'],results))
print('S3',rec,receipt)

