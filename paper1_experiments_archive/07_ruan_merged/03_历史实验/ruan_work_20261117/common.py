import csv,hashlib,io,json,os
from pathlib import Path

def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
    return h.hexdigest()

def atomic(path,data):
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True);q=p.with_name(p.name+'.part')
    q.write_bytes(data);os.replace(q,p)

def save_json(path,value):atomic(path,(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n').encode('utf-8'))
def read_csv(path):
    with open(path,encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def write_csv(path,rows,fields=None):
    out=io.StringIO(newline='');w=csv.DictWriter(out,fieldnames=fields or list(rows[0]))
    w.writeheader();w.writerows(rows);atomic(path,out.getvalue().encode('utf-8-sig'))

def checked_file(path,expected):
    if not isinstance(expected,str) or len(expected)!=64 or any(c not in '0123456789abcdef' for c in expected):raise ValueError('Missing/invalid SHA256')
    if sha(path)!=expected:raise ValueError('SHA256 mismatch: '+str(path))
    return Path(path)

def manifest(path):
    rows=read_csv(path);ids=set();locations=set()
    for r in rows:
        sid=int(r['sample_id']);split=r['split'];shard=r['shard'];loc=(shard,int(r['byte_offset']))
        if split not in ('train','validation') or not shard.startswith('forty_v1-'+split+'.tfrecord-'):raise ValueError('Test or wrong split prohibited')
        if sid in ids or loc in locations:raise ValueError('Duplicate ID or source location')
        if '/' in shard or '\\' in shard or loc[1]<0:raise ValueError('Invalid source')
        ids.add(sid);locations.add(loc)
    return rows
