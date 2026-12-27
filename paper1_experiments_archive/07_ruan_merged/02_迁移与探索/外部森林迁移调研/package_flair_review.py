"""Build the FLAIR-HUB data review package from the pinned public release."""
import csv
import hashlib
import io
import json
import re
import struct
import time
import zipfile
from pathlib import Path
from urllib.request import Request, urlopen

HERE=Path(__file__).resolve().parent
AUDIT=HERE/"flair_hub_首域核查"
PIN="c2f8ae2ee1e24aed0280fa59875aab9b7c04125f"
BASE=f"https://huggingface.co/datasets/IGNF/FLAIR-HUB/resolve/{PIN}/"
MODES=("AERIAL_LABEL-COSIA","SENTINEL2_MSK-SC","SENTINEL2_TS")
DOMAIN="D004-2021"

def get(url, byte_range=None):
    headers={} if byte_range is None else {"Range":f"bytes={byte_range[0]}-{byte_range[1]}"}
    for attempt in range(4):
        try:
            with urlopen(Request(url,headers=headers),timeout=20) as resp:
                if byte_range is not None:
                    a,b=byte_range
                    if resp.status!=206 or not resp.headers.get("Content-Range","").startswith(f"bytes {a}-{b}/"):
                        raise ValueError("Unexpected archive range response")
                body=resp.read()
                if byte_range is not None and len(body)!=b-a+1:
                    raise ValueError("Short archive range response")
                return body
        except (OSError,ValueError):
            if attempt==3: raise
            time.sleep(1+attempt)

class RemoteZip(io.RawIOBase):
    """Seek within a ZIP archive without downloading every member."""
    def __init__(self,url,size):
        self.url,self.size,self.offset=url,size,0
    def seekable(self):
        return True
    def readable(self):
        return True
    def seek(self,offset,whence=0):
        self.offset=max(0,offset+(0,self.offset,self.size)[whence])
        return self.offset
    def tell(self):
        return self.offset
    def read(self,size=-1):
        size=min(self.size-self.offset,self.size if size<0 else size)
        if size<=0: return b""
        start=self.offset
        self.offset+=size
        return get(self.url,(start,self.offset-1))

def metadata():
    d=json.loads(get(f"https://huggingface.co/api/datasets/IGNF/FLAIR-HUB/revision/{PIN}?blobs=true"))
    assert d["sha"]==PIN
    files={}
    for row in d["siblings"]:
        for mode in MODES:
            match=re.fullmatch(r"data/(D\d+-\d+)_"+mode+r"\.zip",row["rfilename"])
            if match:
                files.setdefault(match[1],{})[mode]=row
    return {d:files[d] for d in sorted(files) if set(files[d])==set(MODES)}

def csv_bytes(head,rows):
    buf=io.StringIO()
    writer=csv.writer(buf)
    writer.writerow(head)
    writer.writerows(rows)
    return buf.getvalue().encode("utf-8-sig")

def tiff_header(data):
    endian={b"II":"<",b"MM":">"}[data[:2]]
    assert struct.unpack_from(endian+"H",data,2)[0]==42
    start=struct.unpack_from(endian+"I",data,4)[0]
    count=struct.unpack_from(endian+"H",data,start)[0]
    out={}
    for n in range(count):
        start_tag=start+2+12*n
        tag,kind,num=struct.unpack_from(endian+"HHI",data,start_tag)
        if tag in (256,257,277) and num==1:
            out[tag]=struct.unpack_from(endian+{3:"H",4:"I"}[kind],data,start_tag+8)[0]
        if tag in (33550,33922) and kind==12:
            offset=struct.unpack_from(endian+"I",data,start_tag+8)[0]
            out[tag]=struct.unpack_from(endian+f"{num}d",data,offset)
    return out

def example_rows(audited):
    candidates=(
        [r for r in audited if 0.3<float(r["tree_fraction"])<0.7 and int(r["deciduous_px"])>int(r["coniferous_px"])],
        [r for r in audited if 0.3<float(r["tree_fraction"])<0.7 and int(r["coniferous_px"])>int(r["deciduous_px"])],
        [r for r in audited if float(r["tree_fraction"])>=0.9],
        [r for r in audited if float(r["tree_fraction"])==0],
    )
    seen=set()
    for group in candidates:
        chosen=next(r for r in group if r["roi"] not in seen)
        seen.add(chosen["roi"])
        yield chosen

def samples(files,audited):
    sat=files[DOMAIN]["SENTINEL2_TS"]
    paths={m:AUDIT/f"{DOMAIN}_{m}.zip" for m in MODES[:2]}
    source=RemoteZip(BASE+sat["rfilename"],sat["size"])
    blocks={}
    details=[]
    with zipfile.ZipFile(paths[MODES[0]]) as label, zipfile.ZipFile(paths[MODES[1]]) as mask, zipfile.ZipFile(source) as reflectance:
        for i,row in enumerate(example_rows(audited),1):
            prefix=f"04_同位置样例/{i:02d}_{row['roi']}/"
            member=row["mask_member"]
            raw=(label.read(member.replace(MODES[1],MODES[0])), mask.read(member),
                 reflectance.read(member.replace(MODES[1],MODES[2])))
            info=[tiff_header(b) for b in raw]
            assert [(x[256],x[257]) for x in info]==[(512,512),(10,10),(10,10)]
            assert info[1][33922][3:5]==info[2][33922][3:5],info
            origin_shift=max(abs(a-b) for a,b in zip(info[0][33922][3:5],info[2][33922][3:5]))
            assert origin_shift<=5.12,info
            assert info[1][277]*5==info[2][277]
            for mode,data in zip(MODES,raw):
                path=prefix+mode+".tif"
                blocks[path]=data
                details.append([i,row["patch_id"],row["roi"],row["tree_fraction"],mode,path,
                                len(data),hashlib.sha256(data).hexdigest(),info[1][277]//2,origin_shift])
    return blocks,csv_bytes(["sample","patch_id","roi","forest_fraction","modality","file","bytes","sha256","s2_dates","aerial_vs_s2_origin_max_shift_m"],details)

def main():
    files=metadata()
    print("匹配的地区—年份",len(files),flush=True)
    inventory=csv_bytes(["domain_year","modality","archive","bytes","sha256","download_url"],
                        ([d,m,r["rfilename"],r["size"],r.get("lfs",{}).get("sha256",""),BASE+r["rfilename"]]
                         for d,record in files.items() for m,r in record.items()))
    source=AUDIT/"D004-2021_森林标注筛查.csv"
    with source.open(encoding="utf-8-sig",newline="") as f: audited=list(csv.DictReader(f))
    blocks,selection=samples(files,audited)
    print("三模态配准样例",len(blocks)//3,flush=True)
    brief=HERE/"FLAIR-HUB_给组长的数据说明.md"
    bundle=HERE/"给组长_FLAIR-HUB主实验数据资料.zip"
    with zipfile.ZipFile(bundle,"w",zipfile.ZIP_DEFLATED) as z:
        z.write(brief,"00_给组长的数据说明.md")
        z.write(HERE/"FLAIR-HUB_万条主实验采样方案.md","01_万条主实验采样方案.md")
        z.writestr("02_官方三模态下载索引.csv",inventory)
        z.write(source,"03_D004-2021_森林标签核查.csv")
        z.writestr("04_同位置样例/样例清单及SHA256.csv",selection)
        for n,b in blocks.items(): z.writestr(n,b)
        z.write(Path(__file__),"05_整理脚本.py")
    with zipfile.ZipFile(bundle) as z:
        assert z.testzip() is None
        for n,b in blocks.items(): assert z.read(n)==b
    print(bundle, bundle.stat().st_size,flush=True)

if __name__=="__main__":
    main()
