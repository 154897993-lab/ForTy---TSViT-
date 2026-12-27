"""Deploy frozen A-only clear_single inference on the two existing Oregon GPUs."""
import argparse
import hashlib
import json
from pathlib import Path
import zipfile

import launch_g4 as l
from monitor_g4 import DELIVERY

ROOT = "~/pastis-a-clear-single-20261215"
PREFIX = "s3://paper1-forty-20261125-7a4c/pastis"
SEALED = "~/pastis-g4-early-20261215/sealed"

def sources():
    src = Path("fold1_supplement.py").read_text(encoding="utf-8-sig")
    src = src.replace('    ap.add_argument("mode", choices=("single", "a"))','    ap.add_argument("--fold", type=int, choices=range(1,6), required=True)')
    src = src.replace('    ap.add_argument("--official", type=Path, required=True)\n','')
    src = src.replace('["fold1_test.csv"]','[f"fold{args.fold}_test.csv"]').replace('TestPatches(args, 1, seal)','TestPatches(args, args.fold, seal)')
    start=src.index('    model = build(')
    end=src.index('    from compute_cloud_cover_proxy', start)
    src=src[:start]+src[end:]
    start=src.index('    roster =')
    end=src.index('    acc =',start)
    src=src[:start]+'''    result = read(Path("baseline.json"))
    receipt = result["training"]
    assert receipt["fold"] == args.fold and receipt["group"] == "A"
    assert receipt["selection_metric"] == "clean validation crop mIoU only"
    assert result["test_manifest_sha256"] == seal["sha256"] and result["patches"] == len(data)
    for field, key in (("train.csv","train_manifest_sha256"),("val.csv","val_manifest_sha256"),("norm_stats.json","normalization_sha256")):
        assert sha(args.metadata / f"fold{args.fold}_{field}") == receipt[key]
    w = Path("best.pt")
    assert sha(w) == receipt["checkpoint_sha256"]
    loaded = torch.load(w, map_location="cpu", weights_only=True)
    assert loaded["epoch"] == receipt["selected_epoch"]
    model = build(SimpleNamespace(seed=20261113, device=device), UTAE)
    model.load_state_dict(loaded["model"])
    roster = {"A": receipt}
    models = {"A": model.eval()}
    previous = {"A": result}
'''+src[end:]
    src=src.replace('t[3] == 5','t[3] == ((args.fold+3)%5)+1').replace('int(cache["fold"]) == 5','int(cache["fold"]) == ((args.fold+3)%5)+1')
    src=src.replace('dict(patches=len(ids),','dict(fold=args.fold, patches=len(ids),')
    compile(src,"infer.py","exec")
    stage=l.HERE.parent/"pastis-stage0"
    files={"infer.py":src.encode()}
    for name in ("pastis_g4_official.py","train_fold1_smoke.py"):
        files[name]=Path(name).read_bytes()
    for name in ("prepare_pastis_stage0.py","compute_cloud_cover_proxy.py"):
        files[name]=(stage/name).read_bytes()
    for name in ("cloud_cover_proxy.csv","cloud_cover_proxy_audit.json"):
        files[name]=(stage/"proxy"/name).read_bytes()
    return files

def deploy(index,folds):
    files=sources()
    with zipfile.ZipFile(next(DELIVERY.glob("*纯晴空A组_五折结果与回执.zip"))) as z:
        for f in folds:
            raw=z.read(f"fold{f}/A_test.json")
            assert hashlib.sha256(raw).hexdigest()==z.read(f"fold{f}/A_test.sha256.txt").decode().split()[0]
            files[f"fold{f}/baseline.json"]=raw
            name=f"fold{f}_test.csv"
            raw=l.checked(l.ssh(0,f"cat {SEALED}/{name}"),name)
            assert hashlib.sha256(raw).hexdigest()==json.loads(files[f"fold{f}/baseline.json"])["test_manifest_sha256"]
            files[f"sealed/{name}"]=raw
    py=l.PYTHONS[index]
    utae= "$HOME/pastis-g4-folds2-5-20261215-fold2/utae" if index==0 else l.UTAE[index]
    files["run.sh"]=f"""set -Eeuo pipefail
umask 077
cd {ROOT}
export AWS_PAGER="" PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
exec 9>"$HOME/.pastis-gpu.lock"
flock -n 9
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
py="{py}"
utae="{utae}"
"$py" -c 'import torch,boto3; assert torch.cuda.is_available()'
stage="$HOME/pastis/stage0"
base="$PWD"
install -d "$base/view-inputs"
for name in cloud_cover_proxy.csv cloud_cover_proxy_audit.json; do cp "$name" "$base/view-inputs/$name"; done
chmod a-w sealed/*.csv
for f in {' '.join(map(str,folds))}; do
 cd "$base/fold$f"
 test ! -s single_day_result.sha256.txt || continue
 suffix=""
 if [ "$f" != 1 ]; then suffix="/fold$f"; fi
 aws s3 cp "{PREFIX}/fold1-supplement-20261215$suffix/A/best.pt" best.pt --only-show-errors
 for name in cloud_cover_proxy.csv cloud_cover_proxy_audit.json; do ln -sf "$base/view-inputs/$name" "$name"; done
 echo "FOLD $f CLEAR_SINGLE START"
 "$py" "$base/infer.py" --fold "$f" --stage "$stage" --sealed "$base/sealed" --utae "$utae"
 uri="{PREFIX}/a-clear-single-20261215/fold$f/single_day_result.json"
 aws s3 cp single_day_result.json "$uri" --only-show-errors
 sha=$(sha256sum single_day_result.json | cut -d ' ' -f1)
 test "$sha" = "$(aws s3 cp "$uri" - --only-show-errors | sha256sum | cut -d ' ' -f1)"
 echo "$sha  $uri" > single_day_result.sha256.txt
 aws s3 cp single_day_result.sha256.txt "$uri.sha256.txt" --only-show-errors
 echo "FOLD $f S3 VERIFIED $sha"
done
""".encode()
    cmd=f'umask 077; mkdir -p {ROOT} && cd {ROOT} && tar xzf - && bash -n run.sh && {{ tmux has-session -t =pastis-a-clear-single 2>/dev/null || tmux new-session -d -s pastis-a-clear-single "cd {ROOT}; bash run.sh >>run.log 2>&1"; }}; tmux ls'
    print(index,l.checked(l.ssh(index,cmd,l.archive(files)),"launch").decode())

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("ip1",nargs="?")
    p.add_argument("ip2",nargs="?")
    a=p.parse_args()
    if not a.ip1:
        sources()
        print("Inference source compiled")
    else:
        assert a.ip2
        for i,(ip,alias) in enumerate(((a.ip1,"18.237.94.123"),(a.ip2,"34.219.34.96"))):
            l.HOSTS[i][:0]=["-o","ProxyJump=none","-o",f"HostName={ip}","-o",f"HostKeyAlias={alias}"]
        deploy(0,(1,4,5))
        deploy(1,(2,3))
