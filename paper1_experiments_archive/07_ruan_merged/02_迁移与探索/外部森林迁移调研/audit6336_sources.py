from pathlib import Path
exec(Path('eu_expand_pc.py').read_text().rsplit("progress=OUT/",1)[0])
site='0006336'
plan=json.loads(Path('four_season_pc/plan.json').read_text())[site]
label=cloud.labels[site]
folder=Path('audit6336')
folder.mkdir(exist_ok=True)
cloud.prefix=cloud.prefix.replace('four_season_pc/','audit6336/')
def retrieve(k):
    day=plan['clear'][k]
    y,m,d=map(int,day.split('-'))
    files=[]
    matches=[f for f in options(site,k) if f['properties']['datetime'][:10]==day]
    for f in matches:
        a=f['assets']
        files.append(('PC',a['SCL']['href'],[a[b]['href'] for b in cloud.bands],offset(a['product-metadata']['href'])))
    for p in month_paths('T30TUN',m):
        if str(match.date(p))==day:
            url=scene_url(p)
            files.append(('AWS',url,[url.replace('SCL.tif',b+'.tif') for b in cloud.bands],-1))
    print(k,day,[x[1] for x in files],flush=True)
    for j,(src,url,urls,shift) in enumerate(files):
        try:
            with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN='EMPTY_DIR',GDAL_HTTP_TIMEOUT=35,GDAL_HTTP_MAX_RETRY=1):
                bands=[]
                for i,href in enumerate([url]+urls):
                    with rasterio.open('/vsicurl/'+(signed(href) if src=='PC' else href)) as ds:
                        data=crop(ds,label,Resampling.nearest if i==0 else Resampling.bilinear)
                    if i==0:scl=data
                    else:bands.append(data)
            fn=f'{k}_{src}_{j}.npz'
            np.savez_compressed(folder/fn,dn=np.stack(bands),scl=scl,url=url,shift=shift,day=day)
            print('READ',fn,np.min(bands),np.unique(scl,return_counts=True),cloud.put(fn,(folder/fn).read_bytes()),flush=True)
        except Exception as err:
            print('FAILED',k,src,type(err).__name__,str(err).split('?')[0][:120],flush=True)
with concurrent.futures.ThreadPoolExecutor(4) as pool:
    list(pool.map(retrieve,SEASONS))
print('DONE')
