"""Validate complete official train/validation metadata before any freeze decision."""
from pathlib import Path
from collections import defaultdict
import csv,hashlib,json,math,os

NAMES=['unknown','natural','planted','tree_crops','other_vegetation','built','water','ice','bare']

def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def write_json(path,value):
    temporary=path.with_suffix(path.suffix+'.part')
    temporary.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8')
    temporary.replace(path)

def aggregate(root):
    root=Path(root);out=root/'population_audit';out.mkdir(exist_ok=True)
    completion=json.loads((root/'full_scan_complete.json').read_text(encoding='utf-8'))
    if completion.get('status')!='SELECTED_METADATA_SCAN_COMPLETE':raise ValueError('Scan incomplete')
    info=json.loads((root/'dataset_info.json').read_bytes())
    splits={s['name']:s for s in info['splits'] if s['name'] in ('train','validation')}
    expected_counts={'train':160191,'validation':19661}
    reference=root/'candidate_reference/sample_statistics.csv'
    with reference.open(encoding='utf-8-sig',newline='') as f:refs=list(csv.DictReader(f))
    if len(refs)!=3500:raise ValueError('Expected all 3500 candidate references')
    ref_by_id={int(r['sample_id']):r for r in refs}
    if len(ref_by_id)!=3500:raise ValueError('Duplicate candidate ID')
    matched=set();seen=set();sources=[];summaries=[];grid_summaries=[]
    fields=['sample_id','split','shard','index_in_shard','byte_offset','lat','lon','grid_id',
            'label_feature_sha256']+['px_c'+str(c) for c in range(9)]
    table=out/'official_train_validation_metadata.csv';partial=table.with_suffix('.csv.part')
    with partial.open('w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader()
        for split in ('train','validation'):
            meta=splits[split];lengths=list(map(int,meta['shardLengths']))
            if len(lengths)!=1024 or sum(lengths)!=expected_counts[split]:raise ValueError('Official split counts changed')
            count=0;pixels=[0]*9;patches=[0]*9
            grids=defaultdict(lambda:{'patches':[0]*9,'pixels':[0]*9,'samples':0})
            for k,n in enumerate(lengths):
                path=root/'full'/split/f'{k:05d}.json'
                receipt=json.loads(path.read_text(encoding='utf-8'))
                shard=f'forty_v1-{split}.tfrecord-{k:05d}-of-01024'
                if (receipt['split']!=split or receipt['shard']!=shard or len(receipt['rows'])!=n
                    or not receipt.get('generation') or receipt.get('test_accessed') is not False
                    or receipt.get('header_crc_checked') is not True):raise ValueError('Shard receipt mismatch: '+shard)
                previous=-1
                for index,row in enumerate(receipt['rows']):
                    sid=int(row['sample_id']);lat=float(row['lat']);lon=float(row['lon'])
                    y=[int(row['px_c'+str(c)]) for c in range(9)]
                    if sid in seen:raise ValueError(f'Duplicate ID across official splits: {sid}')
                    if (row['split']!=split or row['shard']!=shard or row['index_in_shard']!=index
                        or row['byte_offset']<=previous or (index==0 and row['byte_offset']!=0)
                        or not all(v>=0 for v in y) or sum(y)!=16384
                        or not math.isfinite(lat) or not math.isfinite(lon)
                        or not -90<=lat<=90 or not -180<=lon<=180
                        or row['grid_id']!=f'{min(math.floor(lat),89)}:{min(math.floor(lon),179)}'
                        or len(row['label_feature_sha256'])!=64):raise ValueError(f'Invalid metadata: {sid}')
                    previous=row['byte_offset'];seen.add(sid);count+=1
                    grid=grids[row['grid_id']];grid['samples']+=1
                    for c,v in enumerate(y):
                        pixels[c]+=v;patches[c]+=int(v>0)
                        grid['pixels'][c]+=v;grid['patches'][c]+=int(v>0)
                    ref=ref_by_id.get(sid)
                    if ref is not None:
                        for key in ('split','shard','grid_id'):
                            if str(row[key])!=ref[key]:raise ValueError(f'Candidate {sid} {key} mismatch')
                        for key in ('index_in_shard','byte_offset',*['px_c'+str(c) for c in range(9)]):
                            if int(row[key])!=int(ref[key]):raise ValueError(f'Candidate {sid} {key} mismatch')
                        for key in ('lat','lon'):
                            if float(row[key])!=float(ref[key]):raise ValueError(f'Candidate {sid} {key} mismatch')
                        matched.add(sid)
                    writer.writerow({key:row[key] for key in fields})
                sources.append({'split':split,'shard':shard,'generation':receipt['generation'],
                                'records':n,'receipt_sha256':digest(path)})
            if count!=expected_counts[split]:raise ValueError('Incomplete split '+split)
            for c in range(9):
                class_grids=[v['patches'][c] for v in grids.values() if v['patches'][c]>0]
                summaries.append({'split':split,'class_id':c,'class_name':NAMES[c],'pool_samples':count,
                    'samples_with_class':patches[c],'pixels':pixels[c],
                    'sample_fraction':patches[c]/count,'pixel_fraction':pixels[c]/(count*16384),
                    'covered_grids':len(class_grids),
                    'max_grid_sample_share':max(class_grids)/patches[c] if patches[c] else None})
            for name,g in sorted(grids.items()):
                for c in range(9):
                    if g['patches'][c]:grid_summaries.append({'split':split,'grid_id':name,'class_id':c,
                        'class_name':NAMES[c],'samples_with_class':g['patches'][c],'pixels':g['pixels'][c]})
    if len(matched)!=3500:raise ValueError(f'Only {len(matched)}/3500 candidate IDs matched full pool')
    if completion['samples']!=len(seen) or completion['shards']!=len(sources):raise ValueError('Completion scope mismatch')
    partial.replace(table)
    for name,rows in [('class_support_and_geography.csv',summaries),('grid_class_distribution.csv',grid_summaries),('source_shards.csv',sources)]:
        with (out/name).open('w',encoding='utf-8-sig',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    result={'status':'OFFICIAL_TRAIN_VALIDATION_SELECTED_METADATA_AUDIT_PASS',
        'samples':len(seen),'shards':len(sources),'split_counts':expected_counts,
        'candidate_rows_verified':len(matched),'candidate_counts_coordinates_provenance_exact':True,
        'grid_definition':'1-degree floor lat/lon, +90/+180 in final grid; not official split blocks or equal area',
        'integrity_scope':'Selected metadata and TFRecord headers. Full payload CRC only pilot records; not every full-pool record.',
        'official_test_accessed':False,'thresholds_frozen':False,'P2_allowed':False,
        'dataset_info_sha256':digest(root/'dataset_info.json'),
        'candidate_reference_sha256':digest(reference),
        'outputs':{p.name:digest(p) for p in out.iterdir() if p.is_file() and p.suffix=='.csv'}}
    write_json(out/'completion.json',result)
    return result

if __name__=='__main__':
    print(json.dumps(aggregate(Path(os.environ['RUAN_POPULATION_ROOT'])),ensure_ascii=False))
