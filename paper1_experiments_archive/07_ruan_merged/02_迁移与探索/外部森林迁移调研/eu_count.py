from pathlib import Path
import collections,json,csv
def read(p):return list(csv.DictReader(open(p,encoding='utf-8-sig')))
aux={a[0]:a[1] for a in map(json.loads,open('aux.jsonl'))}
print('support',collections.Counter(aux.values()))
print('legacy',collections.Counter(r['status'] for r in read('legacy/progress.csv')))
print('legacy error',collections.Counter(r['tried'][:80] for r in read('legacy/progress.csv') if r['status']=='error').most_common(3))
print('eligible',len({r['id'] for r in read('s3_paired.csv') if aux.get(r['id'])=='ok'}))
print('SCLs',[(m,sum(len(p.read_text().splitlines()) for p in Path('eu_run').glob('T*_'+str(m)+'.txt'))) for m in range(1,13)])
print('season',collections.Counter(r['season'] for r in read('s3_paired.csv')))
print('labels',collections.Counter(r['status'][:32] for r in read('eu_run/labels.csv')))
print('errors',collections.Counter(r[3][:24] for r in csv.reader(open('errors.csv'))).most_common(6))
