"""Prepare and audit the existing 3500-ID candidate. No training or test access.

This is NOT the final P2 freeze: population support thresholds and any prescribed
replacement must be resolved separately. Existing pilot files are immutable.
"""
import argparse, concurrent.futures as cf, csv, hashlib, io, json, math, os
import pathlib, struct, sys, time, urllib.request
import numpy as np

ROOT=pathlib.Path(__file__).resolve().parent.parent
INPUT=ROOT/'00_inputs'
PREP=ROOT/'02_candidate_data'/'prepared'
REPORT=ROOT/'03_audit'
RAW=ROOT/'01_source_records'
EXISTING=pathlib.Path('/root/autodl-tmp/paper1_forty_unet/data/forty_train500_val500_v1_0_20261115')
NAMES=['unknown','natural','planted','tree_crops','other_vegetation','built','water','ice','bare']
OFFSETS={}
sys.path.insert(0,str(ROOT/'code'))
from record_io import example_type, masked_crc

def sha(data): return hashlib.sha256(data).hexdigest()
def file_sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''): h.update(b)
    return h.hexdigest()
def rows(p):
    with open(p,encoding='utf-8-sig',newline='') as f: return list(csv.DictReader(f))
def atomic(p,b):
    p=pathlib.Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    temp=p.with_name(p.name+'.part')
    with temp.open('wb') as f: f.write(b)
    os.replace(temp,p)
def jsave(p,v): atomic(p,json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False).encode())
def csvsave(p,data,fields=None):
    b=io.StringIO(newline=''); w=csv.DictWriter(b,fieldnames=fields or list(data[0]))
    w.writeheader();w.writerows(data);atomic(p,b.getvalue().encode('utf-8-sig'))

def get_range(url,start,end):
    for attempt in range(4):
        try:
            req=urllib.request.Request(url,headers={'Range':f'bytes={start}-{end}','Accept-Encoding':'identity'})
            with urllib.request.urlopen(req,timeout=40) as r:
                if r.status!=206 or not r.headers.get('Content-Range','').startswith(f'bytes {start}-{end}/'):
                    raise ValueError('Server did not honor exact byte Range; refuse whole-shard download')
                b=r.read(end-start+2)
                if len(b)!=end-start+1: raise ValueError('Range size mismatch')
                return b,{'content_range':r.headers.get('Content-Range'),
                          'generation':r.headers.get('x-goog-generation'),'etag':r.headers.get('ETag')}
        except Exception:
            if attempt==3: raise
            time.sleep(1+attempt*2)

def decode(raw,row):
    if len(raw)<16: raise ValueError('Short TFRecord')
    n=struct.unpack('<Q',raw[:8])[0]
    if n+16!=len(raw): raise ValueError('TFRecord length mismatch')
    if masked_crc(raw[:8])!=struct.unpack('<I',raw[8:12])[0]: raise ValueError('Header CRC32C mismatch')
    payload=raw[12:-4]
    if masked_crc(payload)!=struct.unpack('<I',raw[-4:])[0]: raise ValueError('Payload CRC32C mismatch')
    ex=example_type()();ex.ParseFromString(payload);f=ex.features.feature
    if int(f['id'].int64_list.value[0])!=int(row['sample_id']): raise ValueError('Source ID mismatch')
    for k in ['lat','lon']:
        if abs(float(f[k].float_list.value[0])-float(row[k]))>1e-5: raise ValueError('Source coordinate mismatch '+k)
    x=np.asarray(f['s2'].float_list.value,dtype=np.float32).reshape(4,128,128,10)/np.float32(10000)
    y=np.asarray(f['segmentation_labels'].int64_list.value,dtype=np.int64).reshape(128,128)
    m=np.asarray(f['s2_mask'].int64_list.value,dtype=np.int64).reshape(4,128,128,10)
    if np.any((m!=0)&(m!=1)): raise ValueError('Non-binary source validity mask')
    if np.any((y<0)|(y>8)): raise ValueError('Source label out of range')
    return x,y.astype(np.uint8),m.astype(np.uint8)

def validate_arrays(p,row,ref):
    with np.load(p,allow_pickle=False) as z:
        x=z['s2'];y=z['labels'];m=z['valid_mask']
        if int(z['sample_id'])!=int(row['sample_id']) or str(z['split'])!=row['split']: raise ValueError('Prepared ID/split mismatch')
        if str(z['unit'])!='reflectance' or int(z['scale_applied'])!=10000: raise ValueError('Normalization metadata mismatch')
        if x.shape!=(4,128,128,10) or x.dtype!=np.float32: raise ValueError('S2 shape/type mismatch')
        if y.shape!=(128,128) or m.shape!=x.shape: raise ValueError('Label/mask shape mismatch')
        if not np.isfinite(x).all() or np.max(np.abs(x))>20: raise ValueError('Nonfinite/invalid reflectance')
        if np.any((y<0)|(y>8)) or np.any((m!=0)&(m!=1)): raise ValueError('Prepared labels/mask invalid')
        counts=np.bincount(y.ravel(),minlength=9)
        if ref is not None:
            if counts.tolist()!=[int(ref['px_c'+str(c)]) for c in range(9)]: raise ValueError('Labels differ from historical source statistics')
            for q,v in enumerate(m.reshape(4,-1).mean(1)):
                if abs(round(float(v),4)-float(ref['s2_valid_q'+str(q)]))>1e-8: raise ValueError('Source optical mask statistics mismatch')
        return x,y,m,counts

def recover_one(row,ref):
    sid=row['sample_id']; split=row['split']; dest=PREP/split/(sid+'.npz')
    receipt=RAW/'receipts'/split/(sid+'.json')
    original=EXISTING/'prepared'/split/(sid+'.npz')
    if dest.exists():
        validate_arrays(dest,row,ref)
        return {'sample_id':sid,'split':split,'action':'already_prepared'}
    if original.exists():
        validate_arrays(original,row,ref)
        dest.parent.mkdir(parents=True,exist_ok=True)
        dest.symlink_to(original)
        jsave(receipt,{'sample_id':sid,'split':split,'action':'reuse_existing_immutable_pilot',
                      'source_path':str(original),'source_sha256':file_sha(original)})
        return {'sample_id':sid,'split':split,'action':'reused_pilot'}
    if split!='train': raise ValueError('Only missing selected TRAIN records may be downloaded')
    source=RAW/'train'/(sid+'.tfrecord')
    url='https://storage.googleapis.com/forest_typology/forty_v1/1.0.0/'+row['shard']
    offset=int(row['byte_offset'])
    if source.exists() and receipt.exists():
        raw=source.read_bytes();meta=json.loads(receipt.read_text())
        if sha(raw)!=meta['record_sha256']: raise ValueError('Cached source hash mismatch')
    else:
        next_offset=OFFSETS.get((row['shard'],int(row['index_in_shard'])+1))
        if next_offset is not None:
            if not 16<next_offset-offset<64*1024*1024:raise ValueError('Unexpected adjacent record offsets')
            raw,h2=get_range(url,offset,next_offset-1)
        else:
            header,h1=get_range(url,offset,offset+11)
            n=struct.unpack('<Q',header[:8])[0]
            if not 0<n<64*1024*1024: raise ValueError('Unexpected source record size')
            raw,h2=get_range(url,offset,offset+n+15)
            if raw[:12]!=header or h1['generation']!=h2['generation']: raise ValueError('Source changed during range retrieval')
        meta={'sample_id':sid,'split':split,'source_url':url,'source_shard':row['shard'],
              'source_byte_offset':offset,'record_bytes':len(raw),'record_sha256':sha(raw),'http':h2}
        atomic(source,raw)
    x,y,m=decode(raw,row)
    b=io.BytesIO();np.savez_compressed(b,s2=x,labels=y,valid_mask=m,sample_id=np.int64(sid),
                                     split=split,unit='reflectance',scale_applied=np.int64(10000))
    # Verify before publishing the completed file.
    tmp=dest.with_name(dest.name+'.verify.npz');atomic(tmp,b.getvalue())
    validate_arrays(tmp,row,ref);os.replace(tmp,dest)
    meta.update({'crc32c_verified':True,'reference_statistics_verified':ref is not None,
                 'prepared_sha256':file_sha(dest),'decoder':'protobuf schema + google-crc32c',
                 'normalization':'source float32 / 10000 exactly once'})
    jsave(receipt,meta)
    return {'sample_id':sid,'split':split,'action':'downloaded_selected_record','bytes':len(raw)}

def inventory(chosen):
    out=[]
    for row in chosen:
        p=PREP/row['split']/(row['sample_id']+'.npz')
        existing=EXISTING/'prepared'/row['split']/(row['sample_id']+'.npz')
        out.append({**row,'available':p.exists() or existing.exists()})
    csvsave(REPORT/'initial_inventory.csv',out)
    missing=[r for r in out if not r['available']]
    csvsave(REPORT/'initial_missing.csv',missing,list(out[0]))
    jsave(REPORT/'initial_inventory.json',{'expected':len(chosen),'available':len(out)-len(missing),'missing':len(missing),
                                          'by_split':{s:{'expected':sum(r['split']==s for r in out),
                                                       'missing':sum(r['split']==s for r in missing)} for s in ['train','validation']},
                                          'official_test_accessed':False})

def audit(chosen,reference):
    per=[];idx=[]; grids={}; sums=np.zeros(10,np.float64);nums=np.zeros(10,np.int64)
    for i,row in enumerate(chosen):
        sid=row['sample_id'];split=row['split'];p=PREP/split/(sid+'.npz')
        x,y,m,counts=validate_arrays(p,row,reference.get((split,sid)))
        lat=float(row['lat']);lon=float(row['lon'])
        if not math.isfinite(lat) or not math.isfinite(lon) or not -90<=lat<=90 or not -180<=lon<=180: raise ValueError('Invalid coordinates '+sid)
        glat=min(math.floor(lat),89);glon=min(math.floor(lon),179);grid=f'{glat}:{glon}'
        valid_counts=m.reshape(-1,10).sum(0,dtype=np.int64)
        record={**row,'grid_id':grid,'npz_path':f'{split}/{sid}.npz','sha256':file_sha(p),
                'optical_sha256':sha(x.tobytes()),'label_sha256':sha(y.tobytes()),
                's2_valid_fraction':float(m.mean()),'reflectance_min':float(x.min()),'reflectance_max':float(x.max())}
        for c in range(9): record['px_c'+str(c)]=int(counts[c])
        for q,v in enumerate(m.reshape(4,-1).mean(1)): record['s2_valid_q'+str(q)]=float(v)
        per.append(record)
        idx.append({k:record[k] for k in ['sample_id','split','npz_path','sha256']})
        for c in range(1,9):
            key=(split,grid,c)
            v=grids.setdefault(key,{'split':split,'grid_id':grid,'class_id':c,'class_name':NAMES[c],'containing_samples':0,'valid_label_pixels':0})
            v['containing_samples']+=int(counts[c]>0);v['valid_label_pixels']+=int(counts[c])
        if split=='train':
            sums+=np.where(m.astype(bool),x,0).reshape(-1,10).sum(0,dtype=np.float64)
            nums+=valid_counts
        if (i+1)%100==0: print(json.dumps({'stage':'audit','completed':i+1,'expected':len(chosen)}),flush=True)
    csvsave(REPORT/'sample_statistics.csv',per)
    csvsave(REPORT/'grid_class_distribution.csv',[v for _,v in sorted(grids.items()) if v['containing_samples']>0])
    csvsave(PREP/'index.csv',idx)
    manifest=[{**r,'grid_id':p['grid_id']} for r,p in zip(chosen,per)]
    csvsave(ROOT/'02_candidate_data'/'candidate_manifest_3500.csv',manifest)
    class_rows=[]
    for split in ['train','validation']:
        subset=[r for r in per if r['split']==split]
        for c in range(1,9):
            contain=sum(r['px_c'+str(c)]>0 for r in subset)
            gs=[v for (s,g,k),v in grids.items() if s==split and k==c and v['containing_samples']>0]
            class_rows.append({'split':split,'class_id':c,'class_name':NAMES[c],
                               'containing_samples':contain,'valid_label_pixels':sum(r['px_c'+str(c)] for r in subset),
                               'covered_grids':len(gs),'max_single_grid_sample_share':max(v['containing_samples'] for v in gs)/contain if contain else None,
                               'containing_sample_share':contain/len(subset)})
    csvsave(REPORT/'class_support_and_geography.csv',class_rows)
    if np.any(nums==0): raise ValueError('Some optical bands have no valid TRAIN pixels')
    jsave(REPORT/'train_band_means_reflectance.json',{'source_split':'train','source_samples':3000,
          'band_order':['B2','B3','B4','B5','B6','B7','B8','B8A','B11','B12'],
          'unit':'reflectance','scale_already_applied':10000,'invalid_pixels_excluded':True,
          'valid_count':nums.tolist(),'mean':(sums/nums).tolist(),
          'scope':'candidate 3000 train only, recompute if manifest changes; NOT full-population statistics'})
    hashes={str(p.relative_to(ROOT)):file_sha(p) for p in [INPUT/'frozen_split_manifest_3500.csv',INPUT/'sample_stats_small_v0.1.csv',
            ROOT/'02_candidate_data'/'candidate_manifest_3500.csv',PREP/'index.csv',ROOT/'code'/'data_job.py',ROOT/'code'/'record_io.py']}
    jsave(REPORT/'CHECKSUMS.json',hashes)
    report={'status':'CANDIDATE_3000_TRAIN_500_VALIDATION_PREPARED_AND_AUDITED',
            'formal_p2_frozen':False,'actual_counts':{s:sum(r['split']==s for r in per) for s in ['train','validation']},
            'unique_ids':len({r['sample_id'] for r in per}),'train_validation_id_overlap':len({r['sample_id'] for r in per if r['split']=='train'}&{r['sample_id'] for r in per if r['split']=='validation'}),
            'all_reference_label_counts_and_optical_masks_verified':True,
            'full_optical_duplicate_count':len(per)-len({r['optical_sha256'] for r in per}),
            'forest_zero_support':{s:[r['class_name'] for r in class_rows if r['split']==s and r['class_id']<=3 and r['valid_label_pixels']==0] for s in ['train','validation']},
            'planted':[r for r in class_rows if r['class_name']=='planted'],
            'reference_population_scope':'historical candidate 3500 only; official split full-pool distribution is NOT available here',
            'remaining_before_formal_p2':['official split population distribution and numerical support/protection thresholds',
                 'apply prescribed within-split replacement if needed and re-audit',
                 'new paired evaluation manifests and IoU audits','G/B_mul acceptance and shared protocol freeze'],
            'official_test_accessed':False,'training_started':False,'source_manifest_sha256':hashes[str((INPUT/'frozen_split_manifest_3500.csv').relative_to(ROOT))]}
    jsave(REPORT/'completion.json',report)
    lines=['# 3000训练＋500验证候选数据处理结果','',
           '已按原3500样本清单恢复并检查实际数据；本目录是候选数据准备结果，尚未冻结为最新版P2正式清单。',
           '','## 已完成','',
           '- 实际数据：3000训练＋500验证；不读取官方test。',
           '- 原始新下载记录通过CRC32C、ID、经纬度核验；所有样本标签与光学有效性统计匹配历史来源。',
           '- 八类support、人工林覆盖网格和集中度、逐样本哈希已归档。',
           '- 训练集逐波段均值仅统计有效光学像素，基于已归一化反射率；不得再除10000。',
           '','## 正式开跑前仍需完成','',
           '- 当前来源统计只有3500候选，不是官方train/validation全池；不可据此声称已完成全池门槛制定。',
           '- 按最新方案提出数值门槛、必要时等数替换，并重算与旧500样本包的子集关系。',
           '- 新S2/S3配对清单审计、G/B_mul验收、batch与共同协议冻结。',
           '- 服务器为计算端，本地G盘为交付存档端；原始记录保留在服务器01_source_records。']
    atomic(ROOT/'README_候选数据状态.md','\n'.join(lines).encode())
    return report

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--workers',type=int,default=4);ap.add_argument('--limit',type=int);ap.add_argument('--audit-only',action='store_true');a=ap.parse_args()
    REPORT.mkdir(parents=True,exist_ok=True)
    chosen=rows(INPUT/'frozen_split_manifest_3500.csv')
    OFFSETS.update({(r['shard'],int(r['index_in_shard'])):int(r['byte_offset']) for r in chosen})
    if len(chosen)!=3500 or len({r['sample_id'] for r in chosen})!=3500: raise ValueError('Wrong candidate manifest')
    if {s:sum(r['split']==s for r in chosen) for s in ['train','validation']}!={'train':3000,'validation':500}: raise ValueError('Wrong split counts')
    if any(r['split'] not in ['train','validation'] or not r['shard'].startswith('forty_v1-'+r['split']+'.') for r in chosen): raise ValueError('Split/shard leakage')
    reference={(r['split'],r['sample_id']):r for r in rows(INPUT/'sample_stats_small_v0.1.csv')}
    if set(reference)!={(r['split'],r['sample_id']) for r in chosen}: raise ValueError('Source reference does not cover the exact candidate')
    inventory(chosen)
    if a.limit: chosen=chosen[:a.limit]
    start=time.time();done=[];failed=[]
    if not a.audit_only:
        with cf.ThreadPoolExecutor(max_workers=a.workers) as pool:
            pending={pool.submit(recover_one,r,reference[(r['split'],r['sample_id'])]):r for r in chosen}
            for f in cf.as_completed(pending):
                r=pending[f]
                try: done.append(f.result())
                except Exception as e:
                    failed.append({'sample_id':r['sample_id'],'split':r['split'],'error':repr(e)})
                    print(json.dumps(failed[-1]),flush=True)
                if (len(done)+len(failed))%20==0 or len(done)+len(failed)==len(chosen):
                    state={'stage':'recover','completed':len(done),'expected':len(chosen),'failed':len(failed),
                           'elapsed_seconds':round(time.time()-start,1),'downloaded_records':sum(r['action']=='downloaded_selected_record' for r in done),
                           'downloaded_bytes':sum(r.get('bytes',0) for r in done)}
                    jsave(REPORT/'progress.json',state);print(json.dumps(state),flush=True)
        jsave(REPORT/'recovery_outcomes.json',{'completed':done,'failed':failed})
        if failed: raise RuntimeError(f'{len(failed)} samples failed; retain successful files for resume')
    if not a.limit:
        report=audit(chosen,reference)
        jsave(REPORT/'progress.json',{'stage':'complete','completed':3500,'failed':0,'elapsed_seconds':round(time.time()-start,1)})
        print(json.dumps(report,ensure_ascii=False),flush=True)
    else: print(json.dumps({'smoke_completed':len(done),'failed':len(failed)}),flush=True)

if __name__=='__main__':
    try:main()
    except Exception as e:
        jsave(REPORT/'failure.json',{'error':repr(e),'time':time.time(),'formal_p2_frozen':False})
        raise
