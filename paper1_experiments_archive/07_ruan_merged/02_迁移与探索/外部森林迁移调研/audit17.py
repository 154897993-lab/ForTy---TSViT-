from collect_adaptive10 import *
import sys,ast
name=sys.argv[1]
root=Path(name)
modes=ast.literal_eval(Path('flair_'+name+'.py').read_text().split('MODES=')[1].splitlines()[0])
if not (root/'15/log.json').exists():
    b=subprocess.check_output(SSH+[f"cd ~/flair-direct-seed13 && grep -q ALL_DONE {name}.log && tar czf - {name}.log {name}/*.txt {name}/{{13,14,15}}/*.csv {name}/{{13,14,15}}/log.json"],timeout=120)
    with tarfile.open(fileobj=io.BytesIO(b)) as tar:tar.extractall(filter='data')
log=Path(name+'.log').read_text()
result=[]
ref={}
for seed in SEEDS:
    d=root/str(seed)
    h=json.loads((d/'log.json').read_text())
    assert len(h)==11
    for stage in (0,*STAGES):
        if stage:
            assert f"S3_OK {seed} {stage}\n" in log
            sha,url=(root/f's{seed}_e{stage}.tar.txt').read_text().split()
            assert len(sha)==64 and url.endswith(f'/s{seed}_e{stage}.tar.gz')
        for mode in modes if stage else ['before']:
            rows=list(csv.DictReader(open(d/(f'{mode}_{stage}.csv' if stage else 'before.csv'))))
            assert len(rows)==1500
            vals=[]
            for scene,region in [('clear','full'),('cloud','cloud'),('cloud','full')]:
                data={(x['roi'],x['date']):tuple(int(x[k]) for k in ('tn','fp','fn','tp')) for x in rows if x['region']==region and x['scene']==scene}
                assert len(data)==500
                labels={k:(sum(v[:2]),sum(v[2:])) for k,v in data.items()}
                assert ref.setdefault((scene,region),labels)==labels
                vals.extend(metrics(np.sum(list(data.values()),axis=0)))
            assert np.allclose([vals[0],vals[4]],h[stage]['scores'][mode],atol=.00001)
            result.append([stage,mode,seed,*vals])
with (root/'summary.csv').open('w',newline='') as f:
    w=csv.writer(f)
    w.writerow(['epoch','mode','seed']+[a+'_'+b for a in ['clear','cloud_pixels','cloud_full'] for b in ['forest_iou','miou','precision','recall']])
    w.writerows(result)
    for stage in (0,*STAGES):
        for mode in modes if stage else ['before']:
            avg=np.mean([x[3:] for x in result if x[:2]==[stage,mode]],0)
            w.writerow([stage,mode,'mean',*avg])
            if stage in (0,1,10):print(stage,mode,avg[[0,4,7]].round(3))
with zipfile.ZipFile(name+'.zip','w',zipfile.ZIP_DEFLATED) as z:
    for p in [*root.rglob('*.csv'),*root.rglob('*.txt'),*root.rglob('*.json'),Path(name+'.log'),Path('flair_'+name+'.py')]:z.write(p)
with zipfile.ZipFile(name+'.zip') as z:assert z.testzip() is None
