from package_flair_review import RemoteZip, BASE
from pathlib import Path
from zipfile import ZipFile
from concurrent.futures import ThreadPoolExecutor

def fetch(name):
    target = Path("metadata")/name
    if target.exists():
        return
    target.parent.mkdir(exist_ok=True)
    with ZipFile(RemoteZip(BASE+"data/GLOBAL_ALL_MTD.zip",2112951058)) as archive:
        temporary=target.with_suffix(".part")
        temporary.write_bytes(archive.read("GLOBAL_ALL_MTD/"+name))
        temporary.replace(target)
    print("METADATA_READY",name,flush=True)

with ThreadPoolExecutor(3) as pool:
    list(pool.map(fetch,("GLOBAL_SENTINEL2_MTD_DATES.gpkg","GLOBAL_ALL_MTD_SPLIT.gpkg","GLOBAL_ALL_MTD_GEOM.gpkg")))
