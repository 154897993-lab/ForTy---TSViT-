"""Frozen F/S/G factorial and legacy adaptive selection, US 2021 cohort."""
import collections
import csv
import gzip
import io
import json
import sys
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as functional

import us_eval as baseline
from us_full import R, atomic, dump, put

RESULT_DIR = R / "fusion_route_v2"
KEY = "fusion_route_v2/"
LEGACY_FACTOR_SHA = "3be0218056d32e38a74a1225d974aa09620f0e6591867ae2b1ffd40047f16a30"
VARIANTS = ("A_raw", "DualSup_raw", "CACstar_raw", "Fusion_raw", "DualSup_mask",
            "DualSup_drop", "DualSup_stability") + tuple(f"FSG_{n:03b}" for n in range(8)) + ('Fusion_route',)
SCOPES = ("clear", "false_cloud", "cloudy", "covered")
CONTROL = "DualSup_mask"

DESIGN = """# 晴空三模型融合与真实云分区推理复测

本次新增 Fusion_route。从原始影像重新推理，不读取旧预测。由 SCL 云掩膜决定分支，无云采用同种子 A、CAC*、DualSup 按 1:1:2 融合，有云保留 FSG_111（含原有光谱回退）。对照 A_raw、DualSup_mask 和 FSG_111。在前次已查看的同批数据上复测流程，不能视作独立验证。统计全量和四季子集的森林正类 F1。下文中的无云直接走 A 仅指旧 FSG 对照。

# 美国真实云外部数据的冻结权重消融

固定 1045 个地块、12553 张地块日期影像和 8373 组真实晴云配对。560 个地块在四季分别有晴云对照，是全量子集。每次有云推理仅替换一个季节，另外三季沿用固定晴空图。使用 A、DualSup、CAC* 各三个原始 ForTy 种子。只推理。模型权重、归一化、SCL 掩膜和森林标签从既有冻结清单继承。

## 输入与对照

M 为将当前季云像素设为训练均值的预测。DualSup_mask 对整图使用 DualSup 的 M，为统一云掩膜主对照。D 为屏蔽该季全部输入的预测。简单分区 FSG_000 在云内用 D，在云外用 M。所有评价区域使用同一份 SCL 8、9、10 掩膜。云遮挡区 F1 仅统计这些像素。

## 三因素全析因开关

- F 模型融合。对同一个种子的 A、CAC*、DualSup 分类间隔取 tanh(margin/2)，按 1:1:2 加权后判别森林。
- S 自适应季节选择。沿用旧方案，在云外按 21×21 邻域云比例对当前季输入衰减。云内仍使用 D，因此在每个配平的 F、G 条件下，S 的云内分数应恒等。
- G 光谱保护。标云区域中，蓝光反射率大于 0.14 且比其余季节中位数高 0.06 的像素比例若不足 15%，全图走同种子的原始 A。阈值来自旧方案。
- 000 简单分区，010 仅选择，100 仅融合，110 选择加融合，111 旧完整版。全部八种开关均出结果。另列旧版稳定性选择作为对照，云内局部云比例至少 50%，且对剩余三季逐个遮掉后至少两次分类与 D 一致，对这些像素用 D，其他像素用 M。稳定性选择只使用 DualSup。

## 晴空与统计

严格晴空采用旧业务分支，FSG 和稳定性方案直接走 A。分别另报原始 A、DualSup、CAC* 和裸融合的晴空分数，并在每个地块随机固定一个季节及 26×26 晴空小块进行误报压力测试。随机位置来自地块 ID 哈希，压力测试不改变影像本身。晴空非劣界为 −0.50 个百分点。假云压力测试是规则诊断，真实晴空由 SCL 定义。G 的启用频次单列。

先按种子分别汇总森林 TP/FP/FN 并计算 F1，再对三个种子等权。差值同时相对统一掩膜 DualSup、简单分区 DualSup、原始 A。5000 次配对 1° 空间块 bootstrap 保持方法、因素与种子的关联。全量与子集分别报告。预设主对比包括 111 与统一掩膜、111 与简单分区、010/100/110 与 000、111 与 011/101/110。因素主效应是在其他两个因素等权条件下的平均差，额外报告 F×S 交互。区间逐项报告。
"""

def set_output():
    RESULT_DIR.mkdir(exist_ok=True)
    baseline.OUTPUT = RESULT_DIR
    baseline.OUT_KEY = KEY

def save(name, data):
    return baseline.publish(name, data)

def neighborhood(cloud):
    padded = functional.avg_pool2d(cloud[None,None].float(),21,stride=1,padding=10,count_include_pad=False)
    return padded[0,0]

def inputs_for_cloud(observation, season, cloud):
    batch=observation.expand(4,-1,-1,-1,-1).clone()
    batch[1,season]*=~cloud
    batch[2,season].zero_()
    batch[3,season]=batch[1,season]*(1-neighborhood(cloud))
    return batch

def fused(margins):
    bounded=torch.tanh(margins*.5)
    return bounded[:,0]+bounded[:,1]+2*bounded[:,2]>=0

class Run:
    def __init__(self, engine):
        self.engine=engine
        self.models=list(engine.M.values())
        assert list(engine.M)==[f"{name}{seed}" for seed in (13,14,15) for name in ("A","CACstar","DualSup")]
        for model in self.models:
            model.requires_grad_(False)
        self.mu=torch.as_tensor(engine.mu[:,0],device="cuda")[:,None,None]
        self.sd=torch.as_tensor(engine.sd[:,0],device="cuda")[:,None,None]

    @torch.inference_mode()
    def margins(self, observations, dual=False):
        batch=functional.pad(observations.reshape(-1,40,264,264),(0,8,0,8),mode="reflect")
        nets=self.models[2::3] if dual else self.models
        result=[]
        for model in nets:
            logits=model(batch)[:,:,:264,:264]
            result.append(logits[:,:2].amax(1)-logits[:,2:].amax(1))
        result=torch.stack(result,dim=1)
        if dual:
            return result
        return result.reshape(-1,3,3,264,264)

    def score_cloud(self, observation, season, cloud):
        batch=inputs_for_cloud(observation,season,cloud)
        raw, masked, dropped, attenuated=self.margins(batch)
        source_naive = raw>=0
        hard=torch.where(cloud,dropped,masked)
        adapted=torch.where(cloud,dropped,attenuated)
        blue=observation[:,0]*self.sd+self.mu
        others=[slot for slot in range(4) if slot!=season]
        middle=torch.median(blue[others],dim=0).values
        evidence_count=(((blue[season]>.14)&(blue[season]-middle>.06))&cloud).sum()
        fails=evidence_count<.15*cloud.sum()
        fallback=source_naive[:,0]

        reduced=batch[2].expand(3,-1,-1,-1,-1).clone()
        for index,slot in enumerate(others):
            reduced[index,slot].zero_()
        drop_dual=dropped[:,2]>=0
        stable=((self.margins(reduced,dual=True)>=0)==drop_dual).sum(0)>=2
        choose=cloud & (neighborhood(cloud)>=.5) & stable
        adaptive_dual=torch.where(choose,drop_dual,masked[:,2]>=0)
        scores=[fallback,source_naive[:,2],source_naive[:,1],fused(raw),masked[:,2]>=0,
                drop_dual,adaptive_dual]
        for flag in range(8):
            candidate=adapted if flag & 2 else hard
            prediction=fused(candidate) if flag & 4 else candidate[:,2]>=0
            scores.append(torch.where(fails,fallback,prediction) if flag & 1 else prediction)
        # Common inference path. Only the input cloud mask controls the routing.
        route=torch.where(cloud.any(),torch.where(fails,fallback,fused(adapted)),fused(raw))
        scores.append(route)
        return torch.stack(scores),fails

    @staticmethod
    def count(predictions, truth, where):
        tp=(predictions & truth & where).sum((-1,-2))
        pp=(predictions & where).sum((-1,-2))
        positive=(truth & where).sum()
        pixels=where.sum()
        return torch.stack((tp,pp-tp,positive-tp,pixels.expand_as(tp)),dim=-1)

    @torch.inference_mode()
    def evaluate(self, job, plan):
        site, arrays, target, masks=job
        truth=torch.as_tensor(target,device="cuda")
        full=torch.ones_like(truth)
        sequence=torch.as_tensor(np.stack(arrays),device="cuda").reshape(-1,4,10,264,264)
        clear=sequence[0]
        rng=np.random.default_rng(int.from_bytes(baseline.hashlib.sha256(site.encode()).digest()[:8],"little"))
        y,x,slot=int(rng.integers(239)),int(rng.integers(239)),int(rng.integers(4))
        false_mask=torch.zeros_like(truth)
        false_mask[y:y+26,x:x+26]=True
        false_pred,false_guard=self.score_cloud(clear,slot,false_mask)
        # For this all-clear control, evaluate true clean inputs without any spatial manipulation.
        # load_site checks all four reference SCL arrays are exclusively 4,5,6.
        empty_mask=torch.zeros_like(truth)
        outputs,_=self.score_cloud(clear,0,empty_mask)
        a,d,c=outputs[:3]
        clear_pred=torch.stack([a,d,c,outputs[3],d,d,a]+[a]*8+[outputs[-1]])
        results=[self.count(clear_pred,truth,full),self.count(false_pred,truth,full)]
        cloudy,covered=torch.zeros_like(results[0]),torch.zeros_like(results[0])
        guards=[false_guard]
        order=sorted(plan["rows"],key=lambda row:(row["gap"],row["cloud"]))
        assert len(order)==len(masks)==len(sequence)-1
        for idx,(row,mask) in enumerate(zip(order,masks,strict=True)):
            site_mask=torch.as_tensor(mask,device="cuda")
            pred,guard=self.score_cloud(sequence[idx+1],baseline.SEASONS.index(row["season"]),site_mask)
            cloudy+=self.count(pred,truth,full)
            covered+=self.count(pred,truth,site_mask)
            guards.append(guard)
        values=torch.stack(results+[cloudy,covered]).cpu().numpy()
        assert np.all(values>=0) and np.all(values[...,:3].sum(-1)<=values[...,3])
        for left in (0,1,4,5):
            assert np.array_equal(values[3,7+left],values[3,7+left+2])
        assert np.array_equal(values[0,-1],values[0,3])
        assert np.array_equal(values[1:,-1],values[1:,-2])
        guard=torch.stack(guards).cpu().numpy()
        return dict(counts=values.tolist(),false_guard=int(guard[0]),pairs_guard=int(guard[1:].sum()),
                    pairs=len(order))

def boot_weights(n, rng):
    return rng.multinomial(n,np.full(n,1/n),size=5000)

def f1(sums):
    tp,fp,fn,_=np.moveaxis(sums,-1,0)
    return 200.*tp/(2*tp+fp+fn)

def contrasts():
    d=dict()
    def assign(name, recipe):
        weights=np.zeros(len(VARIANTS))
        for key,value in recipe.items():
            weights[VARIANTS.index(key)]=value
        d[name]=weights
    def subtract(left,right):
        assign(f"{left}_minus_{right}",{left:1,right:-1})
    for left,right in (("FSG_010","FSG_000"),("FSG_100","FSG_000"),("FSG_110","FSG_000"),
                        ("FSG_111","FSG_000"),("FSG_111","DualSup_mask"),("FSG_110","DualSup_mask"),
                        ("FSG_111","FSG_011"),("FSG_111","FSG_101"),("FSG_111","FSG_110"),
                        ("FSG_110","FSG_100"),("FSG_110","FSG_010"),
                        ("DualSup_stability","DualSup_mask"),("DualSup_stability","FSG_000")):
        subtract(left,right)
    for ref in ("A_raw","DualSup_mask","FSG_111","FSG_100","DualSup_raw","CACstar_raw"):
        subtract("Fusion_route",ref)
    for name,bit in (("fusion_F",4),("selection_S",2),("guard_G",1)):
        assign(name,{f"FSG_{j:03b}":(.25 if j&bit else -.25) for j in range(8)})
    assign("fusion_selection_interaction",{f"FSG_{j:03b}":(.5 if bool(j&4)==bool(j&2) else -.5) for j in range(8)})
    return d

def report(plans,source_refs):
    records={key:json.loads((RESULT_DIR/(key+".json")).read_bytes()) for key in plans}
    cohorts={baseline.SUBSETS[0]:list(plans),baseline.SUBSETS[1]:[k for k,r in plans.items() if len({q["season"] for q in r["rows"]})==4]}
    assert list(map(len,cohorts.values()))==[1045,560]
    rng=np.random.default_rng(13)
    metrics=[];by_seed=[];effects=[];sizes=[]
    cols=["cohort","slice","method","forest_F1_pct","vs_DualSup_mask_pp","low95_pp","high95_pp",
          "vs_simple_partition_pp","vs_A_pp","vs_A_low95_pp","vs_A_high95_pp","seed_sd_pp"]
    sizes_cols=["cohort","sites","blocks","cloud_pairs","guard_cloud_pairs","guard_false_sites"]
    for cohort, keys in cohorts.items():
        blocks=sorted({tuple(plans[k]["group"]) for k in keys})
        idx={block:i for i,block in enumerate(blocks)}
        z=np.zeros((len(blocks),len(SCOPES),len(VARIANTS),3,4),np.int64)
        pairs=sum(records[key]["pairs"] for key in keys)
        sizes.append([cohort,len(keys),len(blocks),pairs,
                      sum(records[k]["pairs_guard"] for k in keys),sum(records[k]["false_guard"] for k in keys)])
        for key in keys:
            z[idx[tuple(plans[key]["group"])]]+=np.asarray(records[key]["counts"],np.int64)
        weights=boot_weights(len(blocks),rng)
        for i,scope in enumerate(SCOPES):
            vals=z[:,i];sums=vals.sum(0)
            expected=(len(keys) if scope in ("clear","false_cloud") else pairs)*264**2
            if scope=="covered":
                expected=round(sum(q["cloud_pct"]*264**2/100 for key in keys for q in plans[key]["rows"]))
            assert np.all(sums[...,3]==expected)
            seed=f1(sums)
            point=seed.mean(1)
            sampled=(weights @ vals.reshape(len(blocks),-1)).reshape(-1,len(VARIANTS),3,4)
            boot=f1(sampled).mean(-1)
            assert np.isfinite(boot).all()
            control=VARIANTS.index(CONTROL)
            hard=VARIANTS.index("FSG_000")
            for j,name in enumerate(VARIANTS):
                for k in range(3):
                    by_seed.append([cohort,scope,name,k+13,*sums[j,k],seed[j,k]])
                ci=np.percentile(boot[:,j]-boot[:,control],[2.5,97.5])
                ci_a=np.percentile(boot[:,j]-boot[:,0],[2.5,97.5])
                metrics.append([cohort,scope,name,point[j],point[j]-point[control],*ci,
                                point[j]-point[hard],point[j]-point[0],*ci_a,seed[j].std(ddof=1)])
            for name,c in contrasts().items():
                delta=point@c; low,high=np.percentile(boot@c,[2.5,97.5])
                effects.append([cohort,scope,name,delta,low,high])
    files={
        "metrics.csv":baseline.csv_bytes(cols,metrics),
        "by_seed.csv":baseline.csv_bytes(["cohort","slice","method","seed","tp","fp","fn","pixels","F1_pct"],by_seed),
        "contrasts.csv":baseline.csv_bytes(["cohort","slice","contrast","delta_pp","low95_pp","high95_pp"],effects),
        "cohorts.csv":baseline.csv_bytes(sizes_cols,sizes),
        "site_counts.json.gz":gzip.compress(dump(records),mtime=0),
    }
    refs=source_refs+[save(name,blob) for name,blob in files.items()]
    refs.append(save("artifact_receipts.csv",baseline.csv_bytes(["relative_key","bytes","sha256","etag","put_request","get_request"],refs)))
    members=list(files)+["design.md","evaluate_idea.py","evaluate.py","provenance.json","source_release.json","previous_factor03b.py","factor_provenance.json","artifact_receipts.csv"]
    buf=io.BytesIO()
    with zipfile.ZipFile(buf,"w",zipfile.ZIP_DEFLATED) as archive:
        for name in members:
            data=(RESULT_DIR/name).read_bytes()
            archive.writestr(name,data)
    refs.append(save("results.zip",buf.getvalue()))
    summary=dict(metrics=[dict(zip(cols,row)) for row in metrics],cohorts=[dict(zip(sizes_cols,s)) for s in sizes],artifacts=refs)
    receipt=save("summary.json",dump(summary))
    atomic(RESULT_DIR/"done.json",dump(receipt))
    print("FINAL",receipt,flush=True)

def main():
    source=(baseline.ROOT/"factor03b.py").read_bytes()
    assert baseline.sha(source)==LEGACY_FACTOR_SHA
    set_output()
    engine,plans,metadata=baseline.prepare()
    assert len({w["sha256"] for w in metadata["weights"].values()})==9
    evaluator=Run(engine)
    info=dict(protocol_sha256=baseline.sha(DESIGN.encode()),source_factor_sha256=LEGACY_FACTOR_SHA,
              script_sha256=baseline.sha(Path(__file__).read_bytes()),dataset_sha256=metadata["data_release_sha256"],
              weight_manifest_sha256=metadata["previous_weights_manifest_sha256"],controls=VARIANTS,
              torch=metadata["torch"],gpu=metadata["gpu"])
    lock=RESULT_DIR/"factor_provenance.json"
    assert not lock.exists() or lock.read_bytes()==dump(info)
    refs=[save("design.md",DESIGN.encode()),save("evaluate_idea.py",Path(__file__).read_bytes()),
          save("factor_provenance.json",dump(info)),save("previous_factor03b.py",source)]
    for name in ("evaluate.py","provenance.json","source_release.json"):
        refs.append(put(KEY+name,(RESULT_DIR/name).read_bytes()))
    for model in evaluator.models:
        assert not model.training and all(not x.requires_grad for x in model.parameters())
    todo=[(key,plan,engine.norm) for key,plan in sorted(plans.items()) if not (RESULT_DIR/(key+".json")).exists()]
    started=time.monotonic()
    seen=len(plans)-len(todo)
    with ThreadPoolExecutor(max_workers=10) as pool:
        limit=10
        pending=[pool.submit(baseline.load_site,job) for job in todo[:limit]]
        for start in range(0,len(todo),limit):
            group=pending
            pending=[pool.submit(baseline.load_site,job) for job in todo[start+limit:start+2*limit]]
            for task in group:
                loaded=task.result()
                key=loaded[0]
                result=evaluator.evaluate(loaded,plans[key])
                atomic(RESULT_DIR/(key+".json"),dump(result))
            seen+=len(group)
            print("PROGRESS",seen,len(plans),"elapsed",round(time.monotonic()-started,1),flush=True)
    report(plans,refs)

if __name__=="__main__":
    main()
