import rasterio,numpy as np,urllib.request as u,hashlib,json
from pathlib import Path
folder=Path('audit6336')
meta={}
for season,stamp in zip(['winter','spring','summer','fall'],['20180226T111011_20180226T111426','20180417T110651_20180417T110822','20180820T110609_20180820T111459','20181004T110911_20181004T111920']):
 url=f'https://huggingface.co/datasets/dm4eo/ssl4eo_eu_forest/resolve/d14e85e3f381f9795ca6caa298c594004e85d335/images/0006336/{stamp}_T30TUN/all_bands.tif'
 a=u.urlopen(url,timeout=30).read()
 day=stamp[:4]+'-'+stamp[4:6]+'-'+stamp[6:8]
 with rasterio.io.MemoryFile(a).open() as d:
  assert d.crs.to_epsg()==32630 and tuple(d.transform)[:6]==(10,0,327190,0,-10,4719600) and d.shape==(264,264) and d.count==12
  dn=d.read([2,3,4,5,6,7,8,9,11,12])
  print(season,dn.min(),dn.mean((1,2)))
  meta[season]=[url,hashlib.sha256(a).hexdigest()]
  np.savez_compressed(folder/f'{season}_SSL_0.npz',day=day,url=url,dn=dn,shift=0)
(folder/'ssl.json').write_text(json.dumps(meta))
