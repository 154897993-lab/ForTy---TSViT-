"""Post-recovery acceptance. Never starts training or edits the source pilot."""
from pathlib import Path
import csv, hashlib, io, json, os, shutil, struct, subprocess, sys, time
import numpy as np
import google_crc32c

ROOT=Path('/root/autodl-tmp/paper1_forty_unet/ruan_delivery_20261117')
JOB=Path('/root/autodl-tmp/paper1_forty_unet/data_preparation/ruan_p2_candidate_20261116')
OLD=Path('/root/autodl-tmp/paper1_forty_unet/data/forty_train500_val500_v1_0_20261115/prepared')
PREP=JOB/'02_candidate_data/prepared'
TASK=ROOT/'task05_data_acceptance'
TRAIN=ROOT/'training_494ebd3'

def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(4194304),b''):h.update(b)
 return h.hexdigest()
def rows(p):
 with open(p,encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def save(p,obj):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
 temp=p.with_suffix(p.suffix+'.tmp');temp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8');os.replace(temp,p)
def write_csv(p,data):
 b=io.StringIO(newline='');w=csv.DictWriter(b,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
 p.write_text(b.getvalue(),encoding='utf-8-sig')
def crc(payload):
 n=google_crc32c.value(payload)
 return (((n>>15)|(n<<17))+0xA282EAD8)&0xffffffff
def progress(stage,**kw):
 out={'stage':stage,**kw,'time':time.time()};save(TASK/'progress.json',out);print(json.dumps(out),flush=True)

def main():
 start=time.time();TASK.mkdir(parents=True,exist_ok=True)
 if (TASK/'completion.json').exists():print((TASK/'completion.json').read_text());return
 comp=json.loads((JOB/'03_audit/completion.json').read_text())
 if comp['status']!='CANDIDATE_3000_TRAIN_500_VALIDATION_PREPARED_AND_AUDITED':raise ValueError('Recovery not accepted')
 selected=rows(JOB/'02_candidate_data/candidate_manifest_3500.csv')
 index=rows(PREP/'index.csv');idx={(r['split'],r['sample_id']):r for r in index}
 if len(idx)!=3500 or len(selected)!=3500:raise ValueError('Wrong exact count')
 pilot={(r['split'],r['sample_id']):r for r in rows(OLD/'index.csv')}
 if len(pilot)!=1000 or not set(pilot).issubset(idx):raise ValueError('Pilot subset mismatch')
 links=[];receipts=[];generations={};new=[]
 sys.path.insert(0,str(TRAIN))
 from record_io import example_type
 for i,r in enumerate(selected):
  key=(r['split'],r['sample_id']);p=PREP/r['split']/(r['sample_id']+'.npz')
  if p.is_symlink():
   target=p.resolve()
   if not target.is_relative_to(OLD.resolve()) or key not in pilot:raise ValueError('Unexpected symlink source')
   if sha(target)!=idx[key]['sha256']:raise ValueError('Pilot bytes changed')
   temp=p.with_name(p.name+'.internalize')
   if temp.exists():raise ValueError('Unexpected conversion temp, inspect before retry')
   try:os.link(target,temp);method='hardlink'
   except OSError:shutil.copy2(target,temp);method='copy'
   os.replace(temp,p);links.append({'sample_id':r['sample_id'],'source':str(target),'path':str(p),'method':method})
  if not p.resolve().is_relative_to(PREP.resolve()) or p.is_symlink():raise ValueError('Prepared path escapes root')
  digest=sha(p)
  if digest!=idx[key]['sha256']:raise ValueError('Prepared index hash mismatch')
  recpath=JOB/'01_source_records/receipts'/r['split']/(r['sample_id']+'.json')
  rec=json.loads(recpath.read_text())
  if key in pilot:
   if digest!=pilot[key]['sha256'] or digest!=sha(OLD/r['split']/(r['sample_id']+'.npz')):raise ValueError('Old pilot changed')
   if rec.get('source_sha256')!=digest or rec.get('action')!='reuse_existing_immutable_pilot':raise ValueError('Wrong pilot provenance')
   receipts.append({'sample_id':r['sample_id'],'split':r['split'],'kind':'reused_pilot_sha256','prepared_sha256':digest,'source_shard':r['shard'],'source_generation':'','raw_sha256':'','raw_crc_rechecked':False})
  else:
   if r['split']!='train':raise ValueError('New validation download forbidden here')
   rawpath=JOB/'01_source_records/train'/(r['sample_id']+'.tfrecord');raw=rawpath.read_bytes()
   n=struct.unpack('<Q',raw[:8])[0]
   if n+16!=len(raw) or crc(raw[:8])!=struct.unpack('<I',raw[8:12])[0] or crc(raw[12:-4])!=struct.unpack('<I',raw[-4:])[0]:raise ValueError('Independent CRC failure')
   if hashlib.sha256(raw).hexdigest()!=rec['record_sha256'] or digest!=rec['prepared_sha256'] or len(raw)!=rec['record_bytes']:raise ValueError('Receipt hash mismatch')
   if not rec['crc32c_verified'] or not rec['reference_statistics_verified']:raise ValueError('Missing source verification')
   if rec['source_shard']!=r['shard'] or rec['source_byte_offset']!=int(r['byte_offset']):raise ValueError('Source locator mismatch')
   expected=f"bytes {int(r['byte_offset'])}-{int(r['byte_offset'])+len(raw)-1}/"
   if not rec['http']['content_range'].startswith(expected):raise ValueError('Range evidence mismatch')
   gen=rec['http']['generation']
   if not gen:raise ValueError('Missing immutable source generation')
   if r['shard'] in generations and generations[r['shard']]!=gen:raise ValueError('Source shard changed generation')
   generations[r['shard']]=gen;new.append(r)
   receipts.append({'sample_id':r['sample_id'],'split':r['split'],'kind':'new_raw_crc32c_and_sha256','prepared_sha256':digest,'source_shard':r['shard'],'source_generation':gen,'raw_sha256':rec['record_sha256'],'raw_crc_rechecked':True})
  if (i+1)%100==0:progress('source_and_file_checks',completed=i+1,expected=3500)
 if len(new)!=2500:raise ValueError('Expected exactly 2500 new records')
 save(TASK/'internalized_pilot_paths.json',{'files':links,'old_pilot_immutable':True,'prepared_root_no_external_symlinks':True})
 write_csv(TASK/'source_receipt_checks.csv',receipts)
 save(TASK/'source_generations.json',generations)
 # Deterministic, shard-spanning subset for independent full numerical decoding.
 new.sort(key=lambda r:(r['shard'],int(r['sample_id'])))
 picks=[new[int(i)] for i in np.linspace(0,len(new)-1,32,dtype=np.int64)]
 decoded=[]
 for r in picks:
  sid=r['sample_id'];raw=(JOB/'01_source_records/train'/(sid+'.tfrecord')).read_bytes()
  ex=example_type()();ex.ParseFromString(raw[12:-4]);f=ex.features.feature
  if int(f['id'].int64_list.value[0])!=int(sid):raise ValueError('Independent raw ID mismatch')
  x=np.asarray(f['s2'].float_list.value,dtype=np.float32).reshape(4,128,128,10)/np.float32(10000)
  y=np.asarray(f['segmentation_labels'].int64_list.value,dtype=np.uint8).reshape(128,128)
  m=np.asarray(f['s2_mask'].int64_list.value,dtype=np.uint8).reshape(4,128,128,10)
  for c in ['lat','lon']:
   if abs(float(f[c].float_list.value[0])-float(r[c]))>1e-5:raise ValueError('Independent raw coordinate mismatch')
  with np.load(PREP/'train'/(sid+'.npz'),allow_pickle=False) as z:
   if not all(np.array_equal(a,z[k]) for a,k in [(x,'s2'),(y,'labels'),(m,'valid_mask')]):raise ValueError('Independent raw/prepared numerical mismatch')
  decoded.append({'sample_id':sid,'shard':r['shard'],'S2_labels_valid_mask_exact':True})
 save(TASK/'independent_raw_decode32.json',{'status':'PASS','selection':'32 evenly spaced positions of shard/sample_id sorted 2500 new records; no metric-based selection','samples':decoded})
 stats={(r['split'],r['sample_id']):r for r in rows(JOB/'03_audit/sample_statistics.csv')}
 duplicates={}
 for r in stats.values():duplicates.setdefault(r['optical_sha256'],[]).append(r)
 groups=[v for v in duplicates.values() if len(v)>1]
 cross=[v for v in groups if len({r['split'] for r in v})>1]
 duplicate_report={'duplicate_optical_groups':len(groups),'cross_split_duplicate_groups':len(cross),'cross_split_with_any_valid_optical':sum(any(float(r['s2_valid_fraction'])>0 for r in v) for v in cross),'groups':[[{k:r[k] for k in ['sample_id','split','s2_valid_fraction','optical_sha256']} for r in v] for v in groups],'interpretation':'identical full S2 arrays are flagged, not silently removed; data freeze remains conditional'}
 save(TASK/'optical_duplicate_audit.json',duplicate_report)
 enhanced=[]
 for r in selected:
  s=stats[(r['split'],r['sample_id'])]
  enhanced.append({**r,**{k:s[k] for k in ['npz_path','sha256','optical_sha256','label_sha256']}})
 write_csv(TASK/'candidate_manifest_3500_with_hashes.csv',enhanced)
 cfg=json.loads((TRAIN/'configs/protocol.s1_interface.example.json').read_text())
 cfg.update(version='CANDIDATE3500_DATA_PRECHECK_ONLY_20261117',frozen=True,purpose='synthetic')
 cfg['data'].update(root=str(PREP),manifest=str(JOB/'02_candidate_data/candidate_manifest_3500.csv'),manifest_sha256=sha(JOB/'02_candidate_data/candidate_manifest_3500.csv'),index_sha256=sha(PREP/'index.csv'),expected_counts={'train':3000,'validation':500,'test':None},cache_samples=False,divisor=1.0,limits={})
 cfg['data_precheck_only']={'real_satellite_data':True,'purpose_enum_synthetic_means_nonresearch_interface_only':True,'formal_p2_frozen':False,'training_execution_forbidden':True}
 cfg['delivery']=None
 config=TASK/'data_precheck_only.json';save(config,cfg)
 output=TASK/'gaohui_preflight'
 progress('gaohui_CPU_data_preflight',samples=3500)
 command=[sys.executable,str(TRAIN/'check_data.py'),'--config',str(config),'--output',str(output)]
 if not (output/'data_check.json').exists():
  if output.exists():raise ValueError('Incomplete preflight output exists; preserve and inspect')
  env={**os.environ,'OMP_NUM_THREADS':'2','MKL_NUM_THREADS':'2'}
  with (TASK/'gaohui_preflight.log').open('w') as log:r=subprocess.run(command,cwd=TRAIN,env=env,stdout=log,stderr=subprocess.STDOUT)
  if r.returncode:raise RuntimeError('Gaohui CPU data precheck failed; see log')
 check=json.loads((output/'data_check.json').read_text())
 for split,count in [('train',3000),('validation',500)]:
  expected=[sum(int(r['px_c'+str(c)]) for r in stats.values() if r['split']==split) for c in range(9)]
  if check['splits'][split]['samples']!=count or check['splits'][split]['class_pixels_raw_0_to_8']!=expected:raise ValueError('Independent loader support mismatch')
 result={'status':'CANDIDATE3500_DATA_AND_GAOHUI_LOADER_ACCEPTED','actual_counts':{'train':3000,'validation':500},'new_records_crc32c_rechecked':2500,'old_pilot_records_sha256_verified':1000,'new_raw_full_array_decode_exact':32,'unique_ids':3500,'train_validation_overlap':comp['train_validation_id_overlap'],'pilot_exact_subset':True,'source_shards_verified':len(generations),'cross_split_duplicate_optical_groups':len(cross),'prepared_root_no_external_symlinks':True,'gaohui_all3500_loaded_on_CPU':True,'data_root':str(PREP),'manifest':str(JOB/'02_candidate_data/candidate_manifest_3500.csv'),'index_sha256':sha(PREP/'index.csv'),'manifest_sha256':sha(JOB/'02_candidate_data/candidate_manifest_3500.csv'),'enhanced_manifest_sha256':sha(TASK/'candidate_manifest_3500_with_hashes.csv'),'config_sha256':sha(config),'elapsed_seconds':round(time.time()-start,2),'official_test_accessed':False,'training_started':False,'formal_p2_frozen':False,'limitations':['candidate3500 is not official split full-pool distribution','numerical support/protection thresholds and shared formal protocol not approved','data precheck config is not executable training authorization','raw CRC recheck is new2500 only; old1000 verified by immutable original hashes']}
 save(TASK/'completion.json',result);progress('complete',status=result['status']);print(json.dumps(result),flush=True)

if __name__=='__main__':
 try:main()
 except Exception as e:
  save(TASK/'failure.json',{'error':repr(e),'time':time.time()});raise
