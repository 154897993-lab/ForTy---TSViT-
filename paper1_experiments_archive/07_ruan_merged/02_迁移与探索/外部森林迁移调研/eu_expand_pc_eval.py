import collections,hashlib,json,time
from pathlib import Path
home=Path.home()/'eu18'
scan=home/'four_season_pc'
for iteration in range(180):
    if (scan/'plan.ready').is_file():
        break
    if (scan/'plan.json').is_file():
        import boto3
        from botocore.exceptions import ClientError
        s3=boto3.client('s3',region_name='us-west-2')
        try:
            b=s3.get_object(Bucket='paper1-forty-20261125-7a4c',Key='external-forest/ssl4eo-eu-forest-2018-v1/four_season_pc/plan.json')['Body'].read()
            if b==(scan/'plan.json').read_bytes():
                (scan/'plan.ready').write_bytes(b)
                break
        except ClientError as err:
            if err.response['Error']['Code'] not in ('404','NoSuchKey'):raise
    time.sleep(30)
else:
    raise RuntimeError('No finalized expansion cohort')
new=json.loads((scan/'plan.ready').read_bytes())
for iteration in range(180):
    standard=home/'four_season_expansion'/'plan.ready'
    if standard.exists():
        same_archive=set(json.loads(standard.read_bytes()))
        new={site:record for site,record in new.items() if site not in same_archive}
        break
    time.sleep(15)
else:
    raise RuntimeError('AWS archive cohort reconciliation pending')
if not new:
    print('NO_NEW_SITES',flush=True)
    raise SystemExit(0)
import eu_eval as experiment
offsets={url:shift for row in new.values() for url,shift in row['pc_offsets'].items()}
original_offset=experiment.offset
experiment.offset=lambda url:offsets[url] if url in offsets else original_offset(url)
baseline=json.loads((home/'zero_v1/plan.json').read_bytes())
assert not (baseline.keys() & new.keys())
weights=(home/'zero_v1/weights.json').read_bytes()
for model,metadata in json.loads(weights).items():
    assert experiment.sha(Path(metadata[0]).read_bytes())==metadata[1],model
s3=experiment.s3
def upload(name,data):
    key=experiment.P+'four_season_pc/'+experiment.out.parent.name+'/'+name
    digest=experiment.sha(data)
    response=s3.put_object(Bucket=experiment.B,Key=key,Body=data,Metadata={'sha256':digest})
    if name.endswith('.zip'):
        assert s3.get_object(Bucket=experiment.B,Key=key)['Body'].read()==data
    return [key,len(data),digest,response['ETag'],response['ResponseMetadata']['RequestId']]
experiment.put=upload
for name,plan in [('held_out',new)]:
    experiment.out=scan/name/'zero_v1'
    experiment.out.mkdir(parents=True,exist_ok=True)
    if name=='combined':
        for site in plan:
            parent=scan/'held_out'/'zero_v1' if site in new else home/'zero_v1'
            (experiment.out/(site+'.json')).write_bytes((parent/(site+'.json')).read_bytes())
    experiment.plan=lambda:plan
    (experiment.out/'plan.json').write_text(json.dumps(plan,sort_keys=True))
    (experiment.out/'weights.json').write_bytes(weights)
    print('COHORT',name,len(plan),len({r['group'] for r in plan.values()}),flush=True)
    import eu_summary
    original_finish=eu_summary.finish
    def finish(out, plans, names, put):
        (out/'archive_note.txt').write_text(
            'Additional 2018 all-clear dates from Microsoft Planetary Computer Sentinel-2 L2A. '
            'Original AWS cloudy/clear pairs are retained. The same strict SCL, band, and spatial '
            'criteria apply. Reflectance offsets come from each product XML. Original thirteen '
            'and new same-archive sites are excluded from this cohort.')
        original_finish(out,plans,names,put)
    eu_summary.finish=finish
    experiment.run()
