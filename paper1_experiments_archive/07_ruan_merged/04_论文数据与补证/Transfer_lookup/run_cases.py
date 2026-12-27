import recover as r
from pathlib import Path
import json,boto3,numpy as np,sys,subprocess,csv,os,traceback
assert __debug__
assert not subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader']).strip()
r.out=Path('work');r.out.mkdir(exist_ok=True)
r.s3=boto3.client('s3',region_name='us-west-2')
r.matplotlib.rcParams.update({'pdf.fonttype':42,'font.family':'DejaVu Sans'})
root=Path.home()/'flair-direct-seed13'
for k,(fn,h,seed,nh) in r.W.items():
 assert r.H((root/fn).read_bytes())==h,k
print("Verified all nine checkpoint hashes. Inference limited to seed 13.",flush=True)
run=r.make_infer(root)
original=r.savepanel
def stage(rows,head,note,filename,labels):
 print('VALIDATED',filename,len(rows),flush=True)
 payload={}
 for i,(text,layers) in enumerate(rows):
  payload[f'row{i}']=text
  for j,z in enumerate(layers):payload[f'p{i}_{j}']=np.asarray(z)
 np.savez_compressed(r.out/(filename+'.npz'),**payload)
 original(rows,head,note,filename,labels)
r.savepanel=stage
failed=[]
for domain in sys.argv[1:]:
 try:
  if domain=='us':r.usa(run)
  else:r.france(Path('/opt/dlami/nvme/p1_qual_v05'),run)
 except Exception:
  failed.append(domain);traceback.print_exc()
 finally:
  if domain=='us':
   with (r.out/'s3_reads.csv').open('w',newline='')as f:
    w=csv.writer(f);w.writerow(['key','sha256','bytes','request_id']);w.writerows(r.audit)
assert not failed,failed
print('OK',flush=True)

