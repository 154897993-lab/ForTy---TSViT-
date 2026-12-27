"""Search unused 2018 observations without changing the evaluation gates."""
import csv, collections, concurrent.futures, functools, json, time
from pathlib import Path
from urllib.parse import urlparse
import eu_legacy as legacy
import eu_match as match
import eu_catalog as catalog
import eu_cloud as cloud

ROOT=Path.cwd()
OUT=ROOT/'four_season_expansion'
OUT.mkdir(exist_ok=True)
C1='https://e84-earth-search-sentinel-data.s3.us-west-2.amazonaws.com/'
OLD=legacy.oldhost
SEASONS=('winter','spring','summer','fall')
def rows(path):
    with open(path) as file:
        return list(csv.DictReader(file))
def scene_url(path):
    return (C1 if path.startswith('sentinel-2-c1') else OLD)+path
match.get=lambda url,span=None:catalog.get(scene_url(url[len(OLD):]),span)
cloud.host=''
cloud.window=lambda label,url:match.window(label,urlparse(url).path.lstrip('/'))
cloud.prefix+='four_season_expansion/'
cloud.labels={r['id']:r for r in rows('eu_run/labels.csv') if r['status']=='ok'}
geo={r['id']:r for r in rows('eu_geo.csv.ready')}
original=json.loads(Path('zero_v1/plan.json').read_text())
pairs=collections.defaultdict(list)
for row in rows('s3_paired.csv'):
    if float(geo[row['id']]['nearest_km_capped_10'])>=4 and row['id'] not in original:
        pairs[row['id']].append(row)
with open('receipts.csv') as file:
    receipts={r[0]:r[2] for r in csv.reader(file) if len(r)==5}
known_tiles=collections.defaultdict(set)
for r in legacy.lookup.values():
    for season in SEASONS:
        tile=legacy.key(r,season)
        known_tiles[tile[1:3],tile[4:]].add(tile)

def overlapping_tiles(tile,label):
    zone=int(tile[1:3])
    if zone+32600!=int(label['epsg']):
        return [tile]
    col=int(float(label['x']))//100000
    north=float(label['y'])
    row=int(north-1320)//100000
    eastern='ABCDEFGH' if zone%3==1 else 'JKLMNPQR' if zone%3==2 else 'STUVWXYZ'
    northern='ABCDEFGHJKLMNPQRSTUV'
    tiles={tile}
    for e in range(max(1,col-1),min(8,col+1)+1):
        if not (e*100000-11000<=float(label['x']) and float(label['x'])+2640<=e*100000+111000):
            continue
        for n in range(row-1,row+2):
            if not (n*100000-11000<=north-2640 and north<=n*100000+111000):
                continue
            cell=eastern[e-1]+northern[(n+(5 if zone%2==0 else 0))%20]
            tiles.update(known_tiles[tile[1:3],cell])
    return sorted(tiles,key=lambda t:t!=tile)

@functools.lru_cache(None)
def month_paths(tile,month):
    paths=set()
    for host,collection in ((OLD,'sentinel-s2-l2a-cogs'),(C1,'sentinel-2-c1-l2a')):
        prefix=f'{collection}/{int(tile[1:3])}/{tile[3]}/{tile[4:]}/2018/{month}/'
        xml=catalog.get(host+'?list-type=2&prefix='+prefix).decode()
        if '<IsTruncated>true</IsTruncated>' in xml:
            from xml.etree import ElementTree as ET
            from urllib.parse import quote
            while True:
                tree=ET.fromstring(xml)
                paths.update(n.text for n in tree.iter() if n.tag.endswith('}Key') and n.text.endswith('/SCL.tif'))
                token=next((n.text for n in tree.iter() if n.tag.endswith('}NextContinuationToken')),None)
                if not token:
                    break
                xml=catalog.get(host+'?list-type=2&prefix='+prefix+'&continuation-token='+quote(token,safe='')).decode()
        else:
            paths.update(catalog.re.findall(r'<Key>([^<]+/SCL.tif)</Key>',xml))
    return sorted(paths)

def available(site,season):
    label=cloud.labels[site]
    source=legacy.lookup[site]
    tile=legacy.key(source,season)
    reference=catalog.dt.date.fromisoformat(source[season].split('/')[2][:8])
    paths={p for t in overlapping_tiles(tile,label) for m in match.months[season] for p in month_paths(t,m)}
    ordered=sorted(paths,key=lambda p:(abs((match.date(p)-reference).days),not p.startswith('sentinel-2-c1'),p))
    local_errors=0
    for candidate in ordered:
        try:
            x,y,_,=match.header(candidate)
            col=round((float(label['x'])-x[0])/10)
            row=round((x[1]-float(label['y']))/10)
            if min(row,col)<0 or max(row,col)+264>10980:
                continue
            scl=match.window(label,candidate)
        except Exception:
            local_errors+=1
            continue
        if not match.np.isin(scl,[4,5,6]).all():
            continue
        url=scene_url(candidate)
        date=str(match.date(candidate))
        record=cloud.obs(dict(id=site,date=date,kind='clear',scl=url))
        if record[0]!='error':
            return (date,['four_season_expansion/'+record[0],record[2],url]),len(ordered),local_errors
        local_errors+=1
    return None,len(ordered),local_errors

def scan(site):
    try:
        group=sorted(pairs[site],key=lambda q:(int(q['gap']),q['cloud'],q['clear']))
        picks={}
        inputs={}
        for r in group:
            picks.setdefault(r['season'],r['clear'])
            for side in ('clear','cloud'):
                key=f'chips/{site}/{r[side]}.npz'
                ref=[key,receipts[key],r[side+'_scl']]
                assert r[side] not in inputs or inputs[r[side]]==ref
                inputs[r[side]]=ref
        diagnostics={}
        for season in SEASONS:
            if season in picks:
                continue
            result,n,errors=available(site,season)
            diagnostics[season]=[n,errors]
            if not result:
                return [site,'no_'+season,diagnostics]
            date,ref=result
            assert date not in inputs
            picks[season]=date
            inputs[date]=ref
        return [site,'ok',dict(group=geo[site]['geo_group'],clear=picks,inputs=inputs,rows=group),diagnostics]
    except Exception as err:
        return [site,'error',repr(err)[:300]]

progress=OUT/'progress.jsonl'
progress.touch()
done={json.loads(line)[0]:json.loads(line) for line in progress.read_text().splitlines()}
sites=sorted(set(pairs)-set(done),key=lambda x:(-len({r['season'] for r in pairs[x]}),x))
print('SEARCH',len(sites),'prior done',len(done),flush=True)
with progress.open('a') as file,concurrent.futures.ThreadPoolExecutor(28) as pool:
    for start in range(0,len(sites),84):
        tasks=[pool.submit(scan,site) for site in sites[start:start+84]]
        for task in concurrent.futures.as_completed(tasks):
            result=task.result()
            done[result[0]]=result
            file.write(json.dumps(result)+'\n')
            file.flush()
        print(time.ctime(),len(done),collections.Counter(r[1] for r in done.values()),flush=True)
        cloud.put('progress.jsonl',progress.read_bytes())
plan={site:res[2] for site,res in done.items() if res[1]=='ok'}
plan_data=json.dumps(plan,sort_keys=True).encode()
(OUT/'plan.json').write_bytes(plan_data)
print('PLAN',len(plan),cloud.put('plan.json',plan_data,True),flush=True)
