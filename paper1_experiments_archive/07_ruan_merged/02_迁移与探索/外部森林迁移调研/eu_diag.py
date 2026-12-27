exec(open('eu_support.py',encoding='utf-8-sig').read().split("dest=Path")[0])
labels={r['id']:dict(lookup[r['id']],**r) for r in read('labels.csv') if r.get('status')=='ok'};cl.labels=labels
known=collections.defaultdict(set)
for r in both():known[r['id']].add(r['season'])
print(ec.host,em.host,cl.host,known['0000336'])
origin=ec.get
def dbg(url,span=None):
 print(url,span,flush=True)
 try:return origin(url,span)
 except:
  r=ec.http.request('GET',url,headers={'Range':'bytes=%d-%d'%span} if span else {})
  print(r.status,r.headers.get('Content-Range'),len(r.data),r.data[:80]);raise
ec.get=em.get=dbg
print(scan('0000336'))
