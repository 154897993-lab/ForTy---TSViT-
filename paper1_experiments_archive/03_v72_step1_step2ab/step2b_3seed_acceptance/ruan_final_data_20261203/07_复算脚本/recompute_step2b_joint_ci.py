import csv,json,sys
from pathlib import Path
import numpy as np

base=Path("/home/ubuntu/paper1-v72")
sys.path.insert(0,str(base/"step2a_seed20261113/repo"))
from eval_v72 import read_block_eval,f1_components,reduce_f1

train_seeds=(20261113,20261114,20261115)
val_hash="9e9f41aa8b3777654bf44f20ea3abecd3e509706541ea4ed33e8caef7ed24ac3"
def load_scg(folder):
    summary=json.loads((folder/"scg_interface_check.json").read_text())
    assert summary["split"]=="validation" and summary["official_test_accessed"] is False
    assert summary["val_manifest_sha256"]==val_hash and summary["reference_scg_metrics_match"] is True
    clouds=tuple(summary["eval_cloud_seeds"])
    with (folder/"scg_block_summary.csv").open(newline="") as f:
        by_block={}
        for row in csv.DictReader(f):
            key=(row["block_id"],int(row["cloud_seed"]))
            cm=np.asarray(json.loads(row["confusion"]))
            assert key not in by_block and cm.shape==(9,9) and np.issubdtype(cm.dtype,np.integer)
            assert np.all(cm>=0) and not cm[0].any() and not cm[:,0].any()
            by_block[key]=cm
    blocks=sorted({k[0] for k in by_block})
    assert len(by_block)==len(blocks)*len(clouds)
    matrix=np.array([[by_block[b,c] for c in clouds] for b in blocks])
    for i,c in enumerate(clouds):
        assert np.array_equal(matrix[:,i].sum(0),summary["metrics"][str(c)]["confusion"])
    return summary,blocks,matrix

main,scg,main_points,scg_points,reference_intervals=[],[],[],[],[]
common_blocks=None
common_support=None
for seed in train_seeds:
    ev=base/(("step2a_seed" if seed==20261113 else "step2b_seed")+str(seed))/"eval"
    a,blocks,am=read_block_eval(ev/"CAC")
    b,blocks_b,bm=read_block_eval(ev/"DualSup")
    c,blocks_c,cm=load_scg(ev/"SCG_blocks/CAC")
    d,blocks_d,dm=load_scg(ev/"SCG_blocks/DualSup")
    for summ in (a,b,c,d):
        assert summ["train_seed"]==seed and summ["val_manifest_sha256"]==val_hash
    for summ,g in ((a,"CAC"),(b,"DualSup"),(c,"CAC"),(d,"DualSup")):
        assert summ["group"]==g
    assert c["cloud_options"]==d["cloud_options"] and c["scg_commit"]==d["scg_commit"] and c["eval_cloud_seeds"]==d["eval_cloud_seeds"]
    assert blocks==blocks_b==blocks_c==blocks_d
    support=am.sum(-1)[:,0]
    for m in (am,bm,cm,dm):
        assert np.all(m.sum(-1)==support[:,None,:])
    if common_blocks is None:
        common_blocks,common_support=blocks,support
    assert blocks==common_blocks and np.array_equal(common_support,support)
    main.append(np.stack([f1_components(am),f1_components(bm)],axis=1))
    scg.append(np.stack([f1_components(cm),f1_components(dm)],axis=1))
    main_points.append(100*(a["F_cloud"]-b["F_cloud"]))
    scg_points.append(100*(c["mean_forest_macro_f1_across_cloud_seeds"]-d["mean_forest_macro_f1_across_cloud_seeds"]))
    reference_intervals.append(json.loads((ev/"paired_CAC_vs_DualSup/paired_bootstrap.json").read_text())["results"]["F_cloud"]["ci95_pp"])

def reduce_scg(x):
    tp,t,p=(x[...,i] for i in range(3))
    assert np.all(t>0)
    return np.mean(2*tp/(t+p),axis=(-1,-2))

def deltas(main_x,scg_x):
    m=reduce_f1(main_x)[...,-1]
    s=reduce_scg(scg_x)
    return 100*(m[...,0]-m[...,1]),100*(s[...,0]-s[...,1])

n=len(common_blocks)
mat_main=np.stack(main,axis=1).astype(np.float64)
mat_scg=np.stack(scg,axis=1).astype(np.float64)
main_shape,scg_shape=mat_main.shape[1:],mat_scg.shape[1:]
flat_main,flat_scg=mat_main.reshape(n,-1),mat_scg.reshape(n,-1)
f,s=deltas(mat_main.sum(0),mat_scg.sum(0))
np.testing.assert_allclose(f,main_points,atol=1e-10,rtol=0)
np.testing.assert_allclose(s,scg_points,atol=1e-10,rtol=0)
rng=np.random.default_rng(20261113)
probs=np.full(n,1/n)
allf,alls=[],[]
for start in range(0,2000,32):
    w=rng.multinomial(n,probs,size=min(32,2000-start))
    v,t=deltas((w@flat_main).reshape(-1,*main_shape),(w@flat_scg).reshape(-1,*scg_shape))
    allf.append(v)
    alls.append(t)
allf=np.concatenate(allf)
alls=np.concatenate(alls)
assert allf.shape==alls.shape==(2000,3) and np.isfinite(allf).all() and np.isfinite(alls).all()
q=[.025,.975]
np.testing.assert_allclose(np.quantile(allf,q,axis=0).T,reference_intervals,atol=1e-10,rtol=0)
print(json.dumps({"blocks":n,"draws":2000,"seed":20261113,"train_seeds":train_seeds,"same_draw_across_models_clouds_and_train_seeds":True,"F_cloud":{"delta_pp":float(f.mean()),"ci95_pp":np.quantile(allf.mean(1),q).tolist()},"SCG":{"delta_pp":float(s.mean()),"ci95_pp":np.quantile(alls.mean(1),q).tolist(),"per_train_seed_ci95_pp":np.quantile(alls,q,axis=0).T.tolist()},"existing_F_cloud_intervals_reproduced":True},indent=2))
