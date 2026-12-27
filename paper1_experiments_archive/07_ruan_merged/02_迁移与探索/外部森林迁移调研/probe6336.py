from pathlib import Path
import urllib.request as u,rasterio
url="https://huggingface.co/datasets/dm4eo/ssl4eo_eu_forest/resolve/d14e85e3f381f9795ca6caa298c594004e85d335/images/0006336/20180226T111011_20180226T111426_T30TUN/all_bands.tif"
a=u.urlopen(url,timeout=18).read()
with rasterio.io.MemoryFile(a).open() as d:print(d.descriptions,d.profile,d.tags(),d.read().mean((1,2)))
