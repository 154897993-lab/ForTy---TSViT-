import hashlib,json,collections,io
from pathlib import Path
import numpy as np,boto3
root=Path('four_season_expansion')
s3=boto3.client('s3',region_name='us-west-2')
bucket='paper1-forty-20261125-7a4c'
prefix='external-forest/ssl4eo-eu-forest-2018-v1/four_season_expansion/'
def score(a):
    tp,fp,fn=a[:,:3].T
    return 200*tp/(2*tp+fp+fn)
metrics=['clear','cloudy','covered','reference']
checks={}
for cohort in ('held_out','combined'):
    p=root/cohort/'zero_v1'
    package=s3.get_object(Bucket=bucket,Key=prefix+cohort+'/results.zip')['Body'].read()
    assert package==(p/'results.zip').read_bytes()
    plan=json.loads((p/'plan.json').read_bytes())
    weights=json.loads((p/'weights.json').read_bytes())
    cols=list(weights)
    aid=[cols.index('A'+str(seed)) for seed in (13,14,15)]
    did=[cols.index('DualSup'+str(seed)) for seed in (13,14,15)]
    groups=collections.defaultdict(lambda:np.zeros((4,9,4),dtype=np.int64))
    for sid,record in plan.items():
        r=json.loads((p/(sid+'.json')).read_bytes())
        groups[record['group']]+=np.array([r['metrics'][k] for k in metrics])
    blocks=np.stack(list(groups.values()))
    total=blocks.sum(axis=0)
    def delta(array):
        f1=np.stack([score(x) for x in array])
        return f1[:,did]-f1[:,aid]
    overall=delta(total)
    leave_one=np.array([delta(total-b).mean(axis=1) for b in blocks])
    scenarios={}
    for i,k in enumerate(metrics):
        scenarios[k]={'seed_delta_pp':overall[i].tolist(),'mean_delta_pp':float(overall[i].mean()),
            'omit_one_block_range_pp':[float(leave_one[:,i].min()),float(leave_one[:,i].max())]}
    checks[cohort]={'sites':len(plan),'blocks':len(blocks),'archive_sha256':hashlib.sha256(package).hexdigest(),'metrics':scenarios}
blob=json.dumps(checks,indent=2).encode()
key=prefix+'DualSup_stability_check.json'
receipt=s3.put_object(Bucket=bucket,Key=key,Body=blob)
assert s3.get_object(Bucket=bucket,Key=key)['Body'].read()==blob
print(blob.decode())
print('RECEIPT',receipt['ResponseMetadata']['RequestId'])
