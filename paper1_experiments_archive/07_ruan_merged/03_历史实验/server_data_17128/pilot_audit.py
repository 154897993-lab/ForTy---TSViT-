"""Audit all 1000 actual pilot samples without changing them or running a model."""
import csv,hashlib,io,json,math,pathlib,time
import numpy as np
ROOT=pathlib.Path(__file__).resolve().parent.parent
BASE=pathlib.Path('/root/autodl-tmp/paper1_forty_unet/data/forty_train500_val500_v1_0_20261115')
OUT=ROOT/'03_audit'/'pilot1000_existing_data'
OUT.mkdir(parents=True,exist_ok=True)
def read(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def write(name,data):
    with (OUT/name).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
manifest=read(BASE/'02_固定清单/manifest_train500_v0.2.csv')+read(BASE/'02_固定清单/manifest_validation500_v0.1.csv')
source={(r['split'],r['sample_id']):r for r in read(ROOT/'00_inputs/sample_stats_small_v0.1.csv')}
index={(r['split'],r['sample_id']):r for f in ['index.csv','index_validation500.csv'] for r in read(BASE/'prepared'/f)}
names=['unknown','natural','planted','tree_crops','other_vegetation','built','water','ice','bare']
samples=[];grids={};sums=np.zeros(10,np.float64);nums=np.zeros(10,np.int64);errors=[];arrays=[]
for row in manifest:
    sid=row['sample_id'];split=row['split'];p=BASE/'prepared'/split/(sid+'.npz')
    try:
        digest=hashlib.sha256(p.read_bytes()).hexdigest()
        if digest!=index[(split,sid)]['sha256']:raise ValueError('Archived NPZ hash differs')
        with np.load(p,allow_pickle=False) as z:
            x=z['s2'];m=z['valid_mask'];y=z['labels']
            if int(z['sample_id'])!=int(sid) or str(z['split'])!=split:raise ValueError('ID/split')
            if x.shape!=(4,128,128,10) or y.shape!=(128,128) or m.shape!=x.shape:raise ValueError('shape')
            if not np.isfinite(x).all() or np.any((m!=0)&(m!=1)) or np.any((y<0)|(y>8)):raise ValueError('value domain')
            if str(z['unit'])!='reflectance' or int(z['scale_applied'])!=10000:raise ValueError('scale')
            counts=np.bincount(y.ravel(),minlength=9)
            ref=source[(split,sid)]
            if counts.tolist()!=[int(ref['px_c'+str(c)]) for c in range(9)]:raise ValueError('label source reference')
            valid=m.reshape(4,-1).mean(1)
            if any(abs(round(float(v),4)-float(ref['s2_valid_q'+str(q)]))>1e-8 for q,v in enumerate(valid)):raise ValueError('mask source reference')
            lat=float(row['lat']);lon=float(row['lon'])
            if not math.isfinite(lat) or not math.isfinite(lon) or not -90<=lat<=90 or not -180<=lon<=180:raise ValueError('coordinates')
            grid=f'{min(math.floor(lat),89)}:{min(math.floor(lon),179)}'
            rec={**row,'grid_id':grid,'npz_sha256':digest,'valid_optical_fraction':float(m.mean()),**{'px_c'+str(c):int(counts[c]) for c in range(9)}}
            samples.append(rec);arrays.append(hashlib.sha256(x.tobytes()).hexdigest())
            for c in range(1,9):
                if counts[c]>0:
                    v=grids.setdefault((split,grid,c),{'split':split,'grid_id':grid,'class_id':c,'class_name':names[c],'containing_samples':0,'valid_label_pixels':0})
                    v['containing_samples']+=1;v['valid_label_pixels']+=int(counts[c])
            if split=='train':
                sums+=np.where(m.astype(bool),x,0).reshape(-1,10).sum(0,dtype=np.float64)
                nums+=m.reshape(-1,10).sum(0,dtype=np.int64)
    except Exception as e:errors.append({'sample_id':sid,'split':split,'error':repr(e)})
write('per_sample.csv',samples)
write('grid_class_distribution.csv',[v for _,v in sorted(grids.items())])
summary=[]
for split in ['train','validation']:
    sub=[r for r in samples if r['split']==split]
    for c in range(1,9):
        contain=sum(r['px_c'+str(c)]>0 for r in sub)
        gs=[v for (s,g,k),v in grids.items() if s==split and k==c]
        summary.append({'split':split,'class_id':c,'class_name':names[c],'containing_samples':contain,
                        'valid_label_pixels':sum(r['px_c'+str(c)] for r in sub),'covered_grids':len(gs),
                        'max_grid_sample_share':max(v['containing_samples'] for v in gs)/contain if contain else None})
write('class_support_and_geography.csv',summary)
result={'status':'PASS' if len(samples)==1000 and not errors else 'FAIL','scope':'existing 500 train + 500 validation only',
        'checked_samples':len(samples),'errors':errors,'all_archived_npz_hashes_verified':not errors,
        'label_counts_and_validity_match_source_statistics':not errors,
        'train_validation_overlap':len({r['sample_id'] for r in samples if r['split']=='train'}&{r['sample_id'] for r in samples if r['split']=='validation'}),
        'duplicate_full_optical_arrays':len(arrays)-len(set(arrays)),
        'planted':[r for r in summary if r['class_name']=='planted'],
        'normalization':{'unit':'reflectance','already_divided_by':10000,'repeat_division_allowed':False,
                         'training_valid_pixel_band_means':(sums/nums).tolist(),'training_valid_pixel_counts':nums.tolist()},
        'official_test_accessed':False,'formal_p2_frozen':False,
        'population_warning':'This is a pilot subset, not the official full split population; no numerical support thresholds were frozen.'}
(OUT/'audit_summary.json').write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
print(json.dumps(result,ensure_ascii=False))
