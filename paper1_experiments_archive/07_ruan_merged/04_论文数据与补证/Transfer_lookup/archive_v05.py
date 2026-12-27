from pathlib import Path
import hashlib,io,zipfile,csv,json,boto3,datetime
s=boto3.client('s3',region_name='us-west-2')
bucket='paper1-forty-20261125-7a4c'
stamp=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')
prefix='external-forest/transfer-figures-v05/'+stamp+'/'
h=lambda b:hashlib.sha256(b).hexdigest()
rows=[]
def backup(key,data):
 k=prefix+key
 put=s.put_object(Bucket=bucket,Key=k,Body=data,IfNoneMatch='*',Metadata={'sha256':h(data)})
 r=s.get_object(Bucket=bucket,Key=k)
 assert h(r['Body'].read())==h(data)
 rows.append([k,len(data),h(data),put['ResponseMetadata']['RequestId'],r['ResponseMetadata']['RequestId']])
 print('OK',key,flush=True)
for line in Path('art.sha256').read_text().splitlines():
 digest,n=line.split();assert h(Path(n).read_bytes())==digest
for f in ['FR_inputs','FR_matched','US_inputs','US_clear','US_cloudy','US_DualSup']:
 path=Path('work/'+f+'.npz')
 backup(path.as_posix(),path.read_bytes())
buf=io.BytesIO()
with zipfile.ZipFile(buf,'w',zipfile.ZIP_DEFLATED) as z:
 for f in [*Path('art').glob('*'),Path('art.sha256'),Path('work/s3_reads.csv'),Path('work/FR_audit.csv'),Path('work/fr_read.json'),Path('fr_run.log'),Path('fr_download.log'),*Path('.').glob('*.py'),*Path('.').glob('*.json')]:
  z.write(f)
 z.writestr('scope.txt','Eight qualitative examples. Frozen seed 13. France is a replay, not an exact historical count match. See work/FR_audit.csv. US cloudy scene totals and archived DualSup pixels checked. Not an independent evaluation.')
backup('figures_and_provenance.zip',buf.getvalue())
def manifest():
 f=io.StringIO();w=csv.writer(f);w.writerow(['key','bytes','sha256','put_request','get_request']);w.writerows(rows);return f.getvalue().encode()
backup('receipts.csv',manifest())
Path('new_receipts.csv').write_bytes(manifest())
print(prefix)

