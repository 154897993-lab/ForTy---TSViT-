"""Search the public GCS L2A archive for strict winter references."""
import concurrent.futures
import functools
import io
import json
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from urllib.parse import urlencode, quote
from urllib.request import urlopen

import eu_strict_main_rescreen as main
import numpy as np
import rasterio

root = main.ROOT
out = root / "strict_main_gcs"
out.mkdir(exist_ok=True)
main.cloud.prefix = main.cloud.prefix.replace("strict_main_rescreen/", "strict_main_gcs/")
archive = "gcp-public-data-sentinel-2"
gcs_host = "https://storage.googleapis.com/" + archive + "/"
catalog = "https://storage.googleapis.com/storage/v1/b/" + archive + "/o"
pc_supplemental = main.supplemental
bands = main.cloud.bands
names = {"B8A": "B8A"}

def listing(prefix, delimiter=None):
    query = dict(prefix=prefix, fields="nextPageToken,prefixes,items(name)", maxResults=1000)
    if delimiter:
        query["delimiter"] = delimiter
    while True:
        page = json.loads(main.fetch(catalog + "?" + urlencode(query)))
        yield from page.get("prefixes", [])
        yield from (row["name"] for row in page.get("items", []))
        if "nextPageToken" not in page:
            break
        query["pageToken"] = page["nextPageToken"]

@functools.lru_cache(maxsize=2048)
def winter_products(tile):
    prefix = f"L2/tiles/{int(tile[1:3])}/{tile[3]}/{tile[4:]}/"
    products = set()
    for platform in ("S2A", "S2B"):
        for month in ("01", "02", "12"):
            products.update(x for x in listing(prefix + platform + "_MSIL2A_2018" + month, "/")
                            if x.endswith(".SAFE/"))
    return sorted(products)

@functools.lru_cache(maxsize=4096)
def product_assets(product):
    files = list(listing(product))
    scl = next(x for x in files if "/R20m/" in x and x.endswith("_SCL_20m.jp2"))
    links = []
    for band in bands:
        res = "10m" if band in {"B02","B03","B04","B08"} else "20m"
        links.append(next(x for x in files if f"/R{res}/" in x and x.endswith(f"_{band}_{res}.jp2")))
    meta = next(x for x in files if x.endswith("/MTD_MSIL2A.xml"))
    return [gcs_host + quote(x, safe="/") for x in [scl, *links, meta]]

def scale(url):
    xml = ET.fromstring(main.fetch(url))
    def values(name):
        return {int(x.text) for x in xml.iter() if x.tag.rsplit("}", 1)[-1] == name}
    if (values("BOA_QUANTIFICATION_VALUE") | values("L2A_BOA_QUANTIFICATION_VALUE")) != {10000}:
        raise ValueError("Unexpected reflectance quantification")
    shifts = values("BOA_ADD_OFFSET")
    if shifts not in (set(), {0}, {-1000}):
        raise ValueError("Unexpected per-band reflectance offsets")
    return -next(iter(shifts or {0}))

def gcs_winter(site):
    label=main.labels[site]
    tile=main.legacy.key(main.legacy.lookup[site],"winter")
    products={p for t in main.overlapping_tiles(tile,label) for p in winter_products(t)}
    errors=[]
    for product in sorted(products):
        stamp=product.rstrip("/").split("/")[-1].split("_")[2]
        day=stamp[:4]+"-"+stamp[4:6]+"-"+stamp[6:8]
        try:
            urls=product_assets(product)
            with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",GDAL_HTTP_TIMEOUT=25,
                              GDAL_HTTP_MAX_RETRY=1):
                with rasterio.open("/vsicurl/"+urls[0]) as ds:
                    try:
                        scl=main.crop(ds,label,rasterio.enums.Resampling.nearest)
                    except ValueError:
                        continue
                if not np.isin(scl,[4,5,6]).all():
                    continue
                shift=scale(urls[-1])
                dn=[]
                for url in urls[1:-1]:
                    with rasterio.open("/vsicurl/"+url) as ds:
                        data=main.crop(ds,label,rasterio.enums.Resampling.bilinear)
                        assert data.shape==(264,264) and data.min()>0
                        dn.append(data)
            buffer=io.BytesIO()
            np.savez_compressed(buffer,dn=np.stack(dn),bands=bands,scl=scl,
                forest_type=np.asarray(main.cloud.Image.open(main.cloud.mask(label))),
                epsg=int(label["epsg"]),transform=[10,0,float(label["x"]),0,-10,float(label["y"])],
                source=urls[0],date=day,kind="clear")
            key=f"gcs/{site}/{day}.npz"
            receipt=main.cloud.put(key,buffer.getvalue(),True)
            ref=["strict_main_gcs/"+key,receipt[2],urls[0]]
            return (day,ref,shift),len(products),errors
        except Exception as exc:
            if len(errors)<4:
                errors.append(type(exc).__name__+":"+str(exc)[:140])
    return None,len(products),errors

def supplement(site,season):
    if season=="winter":
        return gcs_winter(site)
    result,count,errors=pc_supplemental(site,season)
    if result:
        day,ref,offset=result
        ref[0]=ref[0].replace("four_season_pc/","strict_main_gcs/",1)
    return result,count,errors
main.supplemental=supplement
original_aws=main.available
def archive_aws(site,season):
    if season=="winter":
        return None,0,0
    result,count,errors=original_aws(site,season)
    if result:
        day,ref=result
        ref[0]=ref[0].replace("four_season_expansion/","strict_main_gcs/",1)
    return result,count,errors
main.available=archive_aws
original_add=main.add_aws
def archive_add(*args):
    ref=original_add(*args)
    ref[0]=ref[0].replace("strict_main_rescreen/","strict_main_gcs/",1)
    return ref
main.add_aws=archive_add

def scan():
    progress=out/"progress.jsonl"
    progress.touch()
    completed={row[0]:row for row in (json.loads(line) for line in progress.read_text().splitlines() if line.endswith("]"))}
    completed = {site: row for site, row in completed.items()
                 if "Unexpected reflectance quantification" not in json.dumps(row)}
    while True:
        audit=json.loads((main.OUT/"audit.json").read_bytes())
        summary=json.loads((main.OUT/"summary.json").read_bytes())
        pending=[s for s,r in audit.items() if r[1] in ("no_winter","unresolved_winter") and s not in completed]
        pending.sort(key=lambda s:(-len({r["season"] for r in main.pairs.get(s,[])}),s))
        if not pending and summary["scan_finished"]:
            (out/"scan_complete.json").write_text(json.dumps({"checked":len(completed)}))
            break
        if not pending:
            time.sleep(45)
            continue
        with concurrent.futures.ThreadPoolExecutor(max_workers=12) as pool,progress.open("a") as fp:
            jobs={pool.submit(main.rescreen,site):site for site in pending[:48]}
            for job in concurrent.futures.as_completed(jobs):
                row=job.result()
                completed[row[0]]=row
                fp.write(json.dumps(row)+"\n")
                fp.flush()
                if row[1]=="ok":
                    print("NEW_SITE",row[0],flush=True)
        plan={s:r[2] for s,r in completed.items() if r[1]=="ok"}
        (out/"plan.json").write_text(json.dumps(plan))
        main.cloud.put("progress.jsonl",progress.read_bytes())
        main.cloud.put("plan.json",json.dumps(plan).encode())
        statuses=main.collections.Counter(row[1] for row in completed.values())
        print("GCS_CHECKED",len(completed),dict(statuses),flush=True)

if __name__=="__main__":
    if sys.argv[-1]=="probe":
        print("JP2",len(winter_products("T30TUN")),flush=True)
        print("CANDIDATE",gcs_winter("0006336"),flush=True)
    else:
        scan()

