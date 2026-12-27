"""Additional 2018 L2A coverage from Planetary Computer, kept as a separate cohort."""
import io, math, xml.etree.ElementTree as ET
from urllib.parse import urlencode, urlsplit
from urllib.request import urlopen
from datetime import date
from pathlib import Path
exec(Path('eu_expand_four.py').read_text().split("progress=OUT/")[0])
import numpy as np
import rasterio
from rasterio.enums import Resampling
OUT=ROOT/'four_season_pc'
OUT.mkdir(exist_ok=True)
cloud.prefix=cloud.prefix.replace('four_season_expansion/','four_season_pc/')
SCALE=10000
API='https://planetarycomputer.microsoft.com/api/stac/v1/search'
SAS='https://planetarycomputer.microsoft.com/api/sas/v1/token/'
TIMES=dict(winter=((1,2),(12,12)),spring=((3,5),),summer=((6,8),),fall=((9,11),))
END={2:28,5:31,8:31,11:30,12:31}
def fetch(url):
    for attempt in range(3):
        try:
            with urlopen(url,timeout=20) as r:
                return r.read()
        except OSError:
            if attempt==2:raise
            time.sleep(2**attempt)
@functools.lru_cache(8)
def token(host,container,hour):
    return json.loads(fetch(SAS+host.split('.')[0]+'/'+container))['token']
def signed(url):
    parts=urlsplit(url)
    assert parts.hostname.endswith('.blob.core.windows.net')
    return url+'?'+token(parts.hostname,parts.path.split('/')[1],int(time.time()/1800))
@functools.lru_cache(8000)
def scenes(tile,season):
    output=[]
    for start,end in TIMES[season]:
        query=json.dumps({'s2:mgrs_tile':{'eq':tile[1:]}})
        url=API+'?'+urlencode(dict(collections='sentinel-2-l2a',query=query,limit=100,
                                  datetime=f'2018-{start:02d}-01T00:00:00Z/2018-{end:02d}-{END[end]}T23:59:59Z'))
        while url:
            page=json.loads(fetch(url))
            output.extend(page['features'])
            url=next((link['href'] for link in page['links'] if link['rel']=='next'),None)
    return output
def crop(dataset,label,resampling):
    if dataset.crs.to_epsg()!=int(label['epsg']) or dataset.res[0] not in (10,20):
        raise ValueError('incompatible grid')
    x,y=float(label['x']),float(label['y'])
    w=dataset.window(x,y-2640,x+2640,y)
    if w.col_off<0 or w.row_off<0 or w.col_off+w.width>dataset.width or w.row_off+w.height>dataset.height:
        raise ValueError('outside scene')
    return dataset.read(1,window=w,out_shape=(264,264),resampling=resampling)
@functools.lru_cache(1024)
def offset(url):
    xml=ET.fromstring(fetch(signed(url)))
    def vals(field):
        return {float(e.text) for e in xml.iter() if e.tag.rsplit('}',1)[-1]==field}
    assert vals('BOA_QUANTIFICATION_VALUE')=={SCALE}
    shifts=vals('BOA_ADD_OFFSET')
    assert shifts in (set(),{0.},{-1000.}),shifts
    return -int(next(iter(shifts or {0.})))
def options(site,season):
    label=cloud.labels[site]
    tile=legacy.key(legacy.lookup[site],season)
    x,y=float(label['x']),float(label['y'])
    ref=date.fromisoformat(legacy.lookup[site][season].split('/')[2][:8])
    hits=[]
    for t in overlapping_tiles(tile,label):
        for f in scenes(t,season):
            if f['properties'].get('proj:epsg')!=int(label['epsg']) or 'SCL' not in f['assets']:
                continue
            west,south,east,north=f['assets']['SCL']['proj:bbox']
            if west<=x and x+2640<=east and south<=y-2640 and y<=north:
                hits.append(f)
    return sorted(hits,key=lambda f:(abs((date.fromisoformat(f['properties']['datetime'][:10])-ref).days),f['id']))
def supplemental(site,season):
    label=cloud.labels[site]
    choices=options(site,season)
    errors=[]
    for item in choices:
        datestr=item['properties']['datetime'][:10]
        assets=item['assets']
        scl_url=assets['SCL']['href']
        try:
            with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN='EMPTY_DIR',GDAL_HTTP_TIMEOUT=30,GDAL_HTTP_MAX_RETRY=1):
                with rasterio.open('/vsicurl/'+signed(scl_url)) as ds:
                    mask=crop(ds,label,Resampling.nearest)
                if not np.isin(mask,[4,5,6]).all():
                    continue
                shift=offset(assets['product-metadata']['href'])
                bands=[]
                for name in cloud.bands:
                    with rasterio.open('/vsicurl/'+signed(assets[name]['href'])) as ds:
                        a=crop(ds,label,Resampling.bilinear)
                    if a.shape!=(264,264) or a.min()<=0:
                        raise ValueError('invalid DN window')
                    bands.append(a)
            buffer=io.BytesIO()
            np.savez_compressed(buffer,dn=np.stack(bands),bands=cloud.bands,scl=mask,
               forest_type=np.asarray(cloud.Image.open(cloud.mask(label))),epsg=int(label['epsg']),
               transform=[10,0,float(label['x']),0,-10,float(label['y'])],source=scl_url,date=datestr,kind='clear')
            receipt=cloud.put(f'chips/{site}/{datestr}.npz',buffer.getvalue())
            return (datestr,['four_season_pc/'+receipt[0],receipt[2],scl_url],shift),len(choices),errors
        except Exception as err:
            if len(errors)<3:errors.append(type(err).__name__+':'+str(err).split('?')[0][:130])
    return None,len(choices),errors

def pc_scan(site):
    try:
        group=sorted(pairs[site],key=lambda q:(int(q['gap']),q['cloud'],q['clear']))
        picks,inputs,offsets,diagnostics={},{},{},{}
        for r in group:
            picks.setdefault(r['season'],r['clear'])
            for side in ('clear','cloud'):
                key=f'chips/{site}/{r[side]}.npz'
                candidate=[key,receipts[key],r[side+'_scl']]
                assert r[side] not in inputs or candidate==inputs[r[side]]
                inputs[r[side]]=candidate
        for season in SEASONS:
            if season in picks:continue
            result,n,errors=supplemental(site,season)
            diagnostics[season]=[n,errors]
            if not result:return [site,'no_'+season,diagnostics]
            datestr,reference,shift=result
            picks[season]=datestr
            inputs[datestr]=reference
            offsets[reference[2]]=shift
        return [site,'ok',dict(group=geo[site]['geo_group'],clear=picks,inputs=inputs,rows=group,pc_offsets=offsets),diagnostics]
    except Exception as err:
        return [site,'error',type(err).__name__+':'+str(err).split('?')[0][:180]]

progress=OUT/'progress.jsonl'
progress.touch()
done={json.loads(line)[0]:json.loads(line) for line in progress.read_text().splitlines()}
original_scan=ROOT/'four_season_expansion'
with progress.open('a') as log,concurrent.futures.ThreadPoolExecutor(24) as pool:
    while True:
        started=[json.loads(line) for line in (original_scan/'progress.jsonl').read_text().splitlines() if line.endswith(']')]
        left=[r[0] for r in started if r[1].startswith('no_') and r[0] not in done]
        if not left:
            if (original_scan/'plan.json').exists():break
            time.sleep(20)
            continue
        print('BATCH',len(left),flush=True)
        for task in concurrent.futures.as_completed([pool.submit(pc_scan,site) for site in left[:72]]):
            result=task.result()
            done[result[0]]=result
            log.write(json.dumps(result)+'\n');log.flush()
        print(time.ctime(),len(done),collections.Counter(r[1] for r in done.values()),flush=True)
        cloud.put('progress.jsonl',progress.read_bytes())
plan={site:res[2] for site,res in done.items() if res[1]=='ok'}
data=json.dumps(plan,sort_keys=True).encode()
print('PLAN',len(plan),cloud.put('plan.json',data,True),flush=True)
(OUT/'plan.json').write_bytes(data)
