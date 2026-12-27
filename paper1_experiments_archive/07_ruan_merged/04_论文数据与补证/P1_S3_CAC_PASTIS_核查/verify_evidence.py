"""Recheck the exported files locally with Python 3.9+ and the standard library. No network, no training."""
from pathlib import Path
import json,hashlib,csv,ast
root=Path(__file__).resolve().parent
if not __debug__:raise RuntimeError('Run without -O')
def sha(x):return hashlib.sha256((root/x).read_bytes()).hexdigest()
def obj(x):return json.loads((root/x).read_text('utf-8-sig'))
def csvrows(x):return list(csv.DictReader((root/x).read_text('utf-8-sig').splitlines()))
for item in (root/'SHA256SUMS.txt').read_text('utf-8').splitlines():
 h,n=item.split('  ',1);assert sha(n)==h,n
audit=csvrows('PASTIS/source_audit.csv')
entries={r['key']:r for r in obj('PASTIS/s3_receipt_fields.json')}
assert len(entries)==len(audit)==15
assert {(r['method'],int(r['fold']))for r in audit}=={(m,i) for m in ['A','CAC','DualSup'] for i in range(1,6)}
for r in audit:
 k=r['receipt_uri'].split('/',3)[3]; j=entries[k]
 assert j['fold']==int(r['fold']) and j['group'].replace('CACstar','CAC')==r['method']
 assert j['sha256']==r['receipt_sha256'] and j['checkpoint_sha256']==r['checkpoint_sha256_in_receipt']
 assert sha('PASTIS/'+r['trainer'])==r['train_code_sha256']==j['training_code_sha256']
 assert sha('PASTIS/'+r['helper'])==r['loss_code_sha256']==j['loss_code_sha256']
 assert j['lr']==1e-4 and j['batch_size']==2
 src=(root/'PASTIS'/r['trainer']).read_bytes()
 assert any(isinstance(n,ast.Call) and n.lineno==int(r['optimizer_line']) and ast.unparse(n.func)=='torch.optim.AdamW' for n in ast.walk(ast.parse(src)))
a1=obj('PASTIS/Fold1_A/receipt.json')
files=obj('PASTIS/Fold1_A/s3_objects.json')['files']
assert sha('PASTIS/Fold1_A/receipt.json')==files['receipt.json']['sha256']==entries['pastis/fold1-supplement-20261215/A/receipt.json']['sha256']
assert a1['checkpoint_sha256']==files['best.pt']['sha256']
assert a1['selected_epoch']==files['history.json']['max_clean_mIoU_epoch']==75
assert a1['epochs_completed']==files['history.json']['epochs']==95
for file in ['best.pt','last.pt']:
 assert files[file]['training_code_sha_matches'] and files[file]['loss_code_sha_matches']
 arr=files[file]['optimizer_excerpt']
 assert arr[arr.index(['BINUNICODE','decoupled_weight_decay'])+1][0]=='NEWTRUE'
print('PASS PASTIS: 15/15 matching trainer and helper SHA-256 values. AdamW in every trainer.')
e=obj('CAC/evidence.json')['seeds']
assert {s['seed']for s in e}=={20261113,20261114,20261115}
for s in e:
 a=s['summary']['fields'];z=s['s3_stage1_eval']['fields'];w=s['s3_stage2_checkpoint']['fields']
 assert a['seed']==int(z['train_seed'])==int(w['seed'])==s['seed']
 assert a['best_pt_sha256']==z['checkpoint_sha256']==w['init_ckpt_sha256']
 assert a['cloud_ce_weight']==float(w['cloud_ce_weight'])==0.2 and a['kl_weight']==float(w['kl_weight'])==1
 assert a['clean_bn'] and a['kl_warmup_epochs']==2
print('PASS CAC: 3/3 linked stage-1 checkpoint IDs. Original CAC source code hashes remain unverified.')

