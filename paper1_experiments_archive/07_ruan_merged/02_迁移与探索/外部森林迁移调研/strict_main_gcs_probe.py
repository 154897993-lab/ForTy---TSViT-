import strict_main_gcs as g
import numpy as np,rasterio
p=next(p for p in g.winter_products("T30TUN") if "20180226T111011" in p)
a=g.product_assets(p)
with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",GDAL_HTTP_TIMEOUT=20):
    with rasterio.open("/vsicurl/"+a[0]) as ds:
        scl=g.main.crop(ds,g.main.labels["0006336"],rasterio.enums.Resampling.nearest)
    with rasterio.open("/vsicurl/"+a[1]) as ds:
        dn=g.main.crop(ds,g.main.labels["0006336"],rasterio.enums.Resampling.bilinear)
print("GCS_PIXEL_PROBE",np.unique(scl,return_counts=True),dn.shape,dn.min(),g.scale(a[-1]))
