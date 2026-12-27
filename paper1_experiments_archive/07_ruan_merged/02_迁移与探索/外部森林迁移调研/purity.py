import numpy as np,io,hashlib,json,subprocess,zipfile,concurrent.futures
from pathlib import Path
from PIL import Image
def annotation(data):
    with Image.open(io.BytesIO(data)) as image:
        src=np.asarray(image)
    assert src.shape==(512,512)
    steps=np.rint(np.linspace(0,512,11)).astype(int)[:-1]
    def reduce(mask):
        return np.add.reduceat(np.add.reduceat(mask.astype(np.int32),steps,0),steps,1)
    tree=reduce(np.isin(src,[12,13]))
    other=reduce((src>=0)&(src<=11))
    all_pixels=reduce(np.ones_like(src))
    output=np.full((10,10),-100,dtype=np.int8)
    output[(tree>=.90*all_pixels)]=1
    output[(other>=.90*all_pixels)]=0
    return output


rows,geo=json.loads(Path('purity_meta.json').read_text())
out=Path("pure90")
out.mkdir(exist_ok=True)
def build(r):
    rois=[k for k in geo if k.startswith(r["domain_year"]+"_")]
    if not rois:return
    b=subprocess.check_output(["curl","-fsSL","--max-time","120","--retry","2",r["download_url"]])
    assert hashlib.sha256(b).hexdigest()==r["sha256"]
    with zipfile.ZipFile(io.BytesIO(b)) as z:
        ix={Path(x).stem.replace("_AERIAL_LABEL-COSIA",""):x for x in z.namelist() if x.endswith(".tif")}
        for roi in rois:
            orig=np.load("formal_data/development/"+roi+".npz")["labels"]
            a=np.full_like(orig,-100)
            for k,i,j,h,w in geo[roi]:
                a[10*i-10:10*i,10*j-10:10*j]=annotation(z.read(ix[k]))
            assert (a[a>=0]==orig[a>=0]).all()
            np.save(out/(roi+".npy"),a)
    print("OK",r["domain_year"],flush=True)
with concurrent.futures.ThreadPoolExecutor(4) as ex:list(ex.map(build,rows))
assert len(list(out.glob("*.npy")))==922
print("PURITY_DONE")
