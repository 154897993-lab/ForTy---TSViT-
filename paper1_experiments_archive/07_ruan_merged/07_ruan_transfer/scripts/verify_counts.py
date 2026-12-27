"""Check transfer scores and PASTIS receipts offline. No PDF or test samples required."""
import re, csv, gzip, statistics, sys, io
from pathlib import Path
from collections import defaultdict

R=Path(__file__).resolve().parents[1]
D=R/'data'
def table(name):
    with (D/(name+'.csv')).open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))
def index(rr,*fields):
    pairs={tuple(str(t[k]) for k in fields):t for t in rr}
    assert len(pairs)==len(rr)
    return pairs
def close(a,b):
    assert abs(float(a)-float(b))<1e-9,(a,b)
def counts(row):
    q=[int(row[k]) for k in ('tp','fp','fn','pixels')]
    assert min(q)>=0 and sum(q[:3])<=q[-1]
    return q
def F(v):
    tp,fp,fn,n=v
    return 200*tp/(2*tp+fp+fn)
def shown(x,k=3):
    return format(x,'+.'+str(k)+'f').replace('-','−')
M=['A','DualSup','CACstar']
G=['FR520','US1045','US560']
V=['clear','cloudy','covered']
seeds=['13','14','15']
u={'all_1045':'US1045','four_paired_seasons_560':'US560'}
counts4={}
for row in table('us_counts'):
    name=row['method'].removesuffix('_raw')
    if name not in M:continue
    key=u[row['cohort']],row['slice'],name,row['seed']
    assert key not in counts4
    counts4[key]=counts(row)
    close(F(counts4[key]),row['F1_pct'])
assert len(counts4)==54
raw=defaultdict(list)
frmap={('sunny','clear'):'clear',('cloudy','all'):'cloudy',('cloudy','cloud'):'covered'}
with gzip.open(D/'FR_grouped_counts.csv.gz','rt',encoding='utf-8-sig') as f:
    for row in csv.DictReader(f):
        kind=row['variant'],row['region']
        if row['experiment']!='overall' or kind not in frmap:continue
        key='FR520',frmap[kind],row['method'],row['seed']
        raw[key].append((row['roi'],counts(row)))
for key,grouped in raw.items():
    assert len(set(i for i,v in grouped))==len(grouped)==520
    counts4[key]=[sum(v[k] for i,v in grouped)for k in range(4)]
assert len(counts4)==81
# Compare the two nested cohorts with independent source counts and denominators.
for m in M:
    for s in seeds:
        a,b=[counts4[g,'clear',m,s]for g in G[1:]]
        assert a[3]==1045*264**2 and b[3]==560*264**2
        assert all(y<=x for x,y in zip(a,b))
main=index(table('T1_scores'),'cohort','view','method')
single=index(table('T1_seeds'),'cohort','view','method','seed')
usci=index(table('S9_US_means_intervals'),'cohort','slice','method')
labels=[]
output=[]
means={}
for v in V:
    for g in G:
        for m in M:
            scores=[];deltas=[]
            for seed in seeds:
                q=counts4[g,v,m,seed]
                baseline=counts4[g,v,'A',seed]
                assert q[-1]==baseline[-1] and q[0]+q[2]==baseline[0]+baseline[2]
                observed=F(q)
                delta=observed-F(baseline)
                original=single[g,v,m,seed]
                for k,n in [('F1',observed),('delta_A',delta),('precision',100*q[0]/(q[0]+q[1])),('recall',100*q[0]/(q[0]+q[2]))]:
                    close(n,original[k])
                scores.append(observed);deltas.append(delta)
                if m=='A':continue
                labels.append(shown(delta))
                output.append(dict(panel='abc'[V.index(v)],cohort=g,view=v,method=m.replace('CACstar','CAC'),seed=seed,
                                   pixels=q[-1],A_TP=baseline[0],A_FP=baseline[1],A_FN=baseline[2],
                                   method_TP=q[0],method_FP=q[1],method_FN=q[2],
                                   A_F1_pct=F(baseline),method_F1_pct=observed,delta_pp=delta,
                                   shown_v11_pp=shown(delta,2),shown_v12_pp=shown(delta)))
            row=main[g,v,m]
            means[g,v,m]=statistics.mean(scores)
            close(means[g,v,m],row['F1'])
            close(statistics.mean(deltas),row['delta_A'])
            close(statistics.stdev(scores),row['seed_SD'])
            if g!='FR520':
                orig=usci[next(k for k in u if u[k]==g),v,m+'_raw']
                for k,h in [('delta_A','vs_A_pp'),('lo95','vs_A_low95_pp'),('hi95','vs_A_high95_pp'),('F1','forest_F1_pct'),('seed_SD','seed_sd_pp')]:
                    close(row[k],orig[h])
assert len(labels)==54
a,b=[[x for x in output if x['cohort']==g and x['panel']=='a' and x['method']=='CAC'] for g in G[1:]]
assert all(p['shown_v11_pp']==q['shown_v11_pp'] and p['shown_v12_pp']!=q['shown_v12_pp'] for p,q in zip(a,b))
difs=[means[g,'covered','CACstar']-means[g,'covered','DualSup']for g in G]
assert [f'{x:.2f}' for x in difs]==['2.06','1.77','1.63']
target=D/'S9_count_check.csv'
buf=io.StringIO()
writer=csv.DictWriter(buf,list(output[0]),lineterminator='\n')
writer.writeheader();writer.writerows(output)

assert target.read_text('utf-8-sig')==buf.getvalue()
print('Fig. S9: 81 F1 values from counts, 54 paired differences verified against the archived results. US intervals cross-checked against 18 archived entries, not re-estimated.')
print('CAC minus DualSup on flagged pixels (France / US all / US subset), pp:',*[round(x,7)for x in difs])
pr=table('PASTIS_receipts')
assert len(pr)==15 and len(index(pr,'fold','method'))==15
for m in ['A','DualSup','CAC']:
    assert {int(q['fold']) for q in pr if q['method']==m}==set(range(1,6))
for q in pr:
    assert [float(q[h])for h in ('lr','batch_size','max_epochs','patience')]==[1e-4,2,100,20]
    assert 1<=int(q['selected_epoch'])<=int(q['epochs_completed'])<=100
    assert q['selection']==('clean validation crop mIoU only' if q['method']=='A' else 'mean of clean and cloud validation crop mIoU')
    if q['method']=='CAC':
        assert float(q['cloud_weight'])==0.2 and float(q['kl_weight'])==1.0
    assert q['optimizer_from_exact_source']=='AdamW' and q['trainer_match']==q['loss_match']=='True'
    for k in ['train_code_sha256','loss_code_sha256','checkpoint_sha256']:
        assert re.fullmatch('[a-f0-9]{64}',q[k])
assert index(pr,'fold','method')[('1','A')]['train_code_sha256']=='8f178e571a2cf0622e13f3f9862b912562ccb144e2afce6ab463956fe4f01666'
print('PASTIS: 15 of 15 entries have matching flags and valid digest fields in the archived receipts. AdamW for all 3 methods x 5 folds, including A fold 1.')
