"""Render Step 1 visual acceptance plates with the unchanged v7.2 cloud engine."""
from pathlib import Path
import argparse
import hashlib
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import numpy as np
from PIL import Image

V2_SHA = "19b34161d244cd5c29e669d09a9b7f1e434d1cd7355f6edcad882312cccb81da"
INPUT_SHA = {
    98046: "4c9f2ff7d8e8edcda874447570336d1228188edccafffa5a3ad8debd8b6b8897",
    119361: "866218156eec805e09e6e0e857d0970c6225ba16ebbf771b02d0daac2e85e8e1",
    30314: "21c8444e06baf59bb92c2113be85908a4c987c5b1701bb1af1f8aa3e20443e36",
}
HI = 0.85
GAMMA = 0.70
DPI = 300
ALPHA = (0.35, 0.60, 0.85)
RGB, FALSE = (2, 1, 0), (6, 2, 1)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(input_dir, sid):
    p = input_dir / f"{sid}.npz"
    assert sha(p) == INPUT_SHA[sid]
    with np.load(p, allow_pickle=False) as data:
        assert int(data["sample_id"]) == sid
        x, obs, y = (data[k] for k in ("s2", "observation_mask", "labels"))
    assert x.dtype == np.float32 and x.shape == obs.shape == (4, 128, 128, 10)
    assert obs.dtype == bool and y.shape == (128, 128)
    return x, obs, {str(k): int((y == k).sum()) for k in (1, 2, 3)}


def display(frame, channels):
    return np.clip(frame[..., list(channels)] / HI, 0, 1)**GAMMA


def frame_stats(frames, q, covered):
    return [{
        "RGB_mean_within_cloud_core": float(im[q][..., list(RGB)][covered].mean()),
        "RGB_visible_samples_clipped_at_0_85_pct": 100*float((im[q][..., list(RGB)] >= HI).mean()),
    } for im in frames]


def plot_grid(output, filename, title, subtitle, cols, labels, panels, footer):
    fig, axs = plt.subplots(2, 5, figsize=(17.0, 7.7), dpi=DPI)
    fig.subplots_adjust(left=.098, right=.935, top=.79, bottom=.172, wspace=.075, hspace=.105)
    fig.text(.038, .962, title, fontsize=25, weight="bold", va="top", color="#102337")
    fig.text(.038, .904, subtitle, fontsize=14, va="top", color="#304256")
    for ax, name in zip(axs[0], cols):
        ax.set_title(name, fontsize=15.5, weight="bold", pad=10, color="#182D42")
    masked = None
    for i, row in enumerate(panels):
        for j, a in enumerate(row):
            ax = axs[i, j]
            if a.ndim == 2:
                masked = ax.imshow(a, vmin=0, vmax=1, cmap="cividis", interpolation="nearest")
            else:
                ax.imshow(a, interpolation="nearest")
            ax.set_axis_off()
        box = axs[i,0].get_position()
        fig.text(.035, (box.y0+box.y1)/2, labels[i], va="center", ha="center", fontsize=14.5,
                 color="#182D42", weight="bold")
    bar = fig.add_axes([.949, .29, .008, .38])
    cb = fig.colorbar(masked, cax=bar, ticks=[0, .5, 1])
    cb.ax.tick_params(labelsize=13, length=3)
    cb.outline.set_linewidth(.55)
    fig.text(.953, .695, "软掩膜", fontsize=12.5, ha="center", va="bottom")
    for i,line in enumerate(footer):
        fig.text(.038, .106-.043*i, line, fontsize=12, ha="left", va="center", color="#304256")
    path=output/filename
    fig.savefig(path,dpi=DPI,format="png",facecolor="white")
    plt.close(fig)
    with Image.open(path) as png:
        assert png.mode == "RGBA" and all(abs(x-DPI)<.1 for x in png.info["dpi"])
        size=list(png.size)
        png.verify()
    return {"png":filename,"width_px":size[0],"height_px":size[1],"dpi":DPI,"sha256":sha(path)}


def strength_panel(v2, sid, name, filename, args, supplement=False):
    x, obs, label_counts=load(args.inputs,sid)
    seed=v2.EVAL_CLOUD_SEEDS[0]
    results=[v2.apply_eval_scene(x,sid,"S1",seed,alpha_op=a,obs_mask=obs) for a in ALPHA]
    q=results[0].affected_seasons[0]
    mask=results[0].soft_mask[q]
    assert all(r.affected_seasons==(q,) and np.array_equal(r.soft_mask,results[0].soft_mask)
               for r in results)
    frames=[x]+[r.x_cloud for r in results]
    vals=frame_stats(frames,q,v2.binary_mask(mask))
    core_obs=v2.binary_mask(mask)[...,None]&obs[q]
    moves=[float(np.abs(im[q]-x[q])[core_obs].mean()) for im in frames]
    assert all(b>a for a,b in zip(moves,moves[1:]))
    panels=[[display(im[q],channels) for im in frames]+[mask] for channels in [RGB,FALSE]]
    coverage=100*results[0].coverage_actual[q]
    tag="补充样例" if supplement else "图 A"
    p=plot_grid(args.out,filename,
       f"{tag}｜{name} {sid} 的云雾强度对照",
       f"{v2.SEASONS[q]} 季节 · 同一原始影像和软掩膜 · 核心覆盖率 {coverage:.2f}%",
       ["原图（未加合成云）","轻档 0.35","中档 0.60","重档 0.85","共用软掩膜"],
       ["真彩\nRGB","近红外\n假彩"],panels,
       ["真彩 B4 / B3 / B2，假彩 B8 / B4 / B3。所有影像固定显示范围 [0, 0.85]，γ = 0.70。",
        "模拟强度为反射率混合系数。云区覆盖率按离散核心统计，软掩膜表示云混合空间权重。"])
    p.update(sample_id=sid,source_npz_sha256=INPUT_SHA[sid],season=v2.SEASONS[q],
       cloud_seed=int(seed),strengths=list(ALPHA),core_coverage_pct=coverage,
       mask_identical_for_three_strengths=True,display_RGB_stats=vals,
       valid_core_mean_abs_spectral_perturbation=moves,gt_forest_support=label_counts,
       supplement=supplement)
    return p


def pair_panel(v2,args):
    sid=119361
    seed=v2.EVAL_CLOUD_SEEDS[0]
    x,obs,label_counts=load(args.inputs,sid)
    old2,old3=[v2.apply_eval_scene(x,sid,s,seed,alpha_op=.60,obs_mask=obs) for s in ("S2","S3")]
    assert old2.affected_seasons==old3.affected_seasons
    wanted=(1,3)
    masks=[]
    for res in [old2,old3]:
        new=np.zeros_like(res.soft_mask)
        for source,target in zip(res.affected_seasons,wanted,strict=True):
            new[target]=res.soft_mask[source]
        masks.append(new)
    s2,s3=masks
    assert np.array_equal(s2[wanted[0]],s3[wanted[0]])
    variants=[v2.mix_reflectance(x, mask,alpha_op=.60,obs_mask=obs) for mask in masks]
    for im in variants:
        assert np.array_equal(im[[0,2]],x[[0,2]])
        assert all(np.any(im[q] != x[q]) for q in wanted)

    def iou(mask):
        a,b=[v2.binary_mask(mask[q]) for q in wanted]
        return float((a&b).sum()/(a|b).sum())

    iou2,iou3=iou(s2),iou(s3)
    assert abs(iou2-old2.cross_season_iou)<1e-12
    assert abs(iou3-old3.cross_season_iou)<1e-12
    assert iou2<.35 and iou3>.75
    coverage={k:{v2.SEASONS[q]:100*float(v2.binary_mask(m[q]).mean()) for q in wanted}
              for k,m in zip(("S2","S3"),masks)}
    rows=[[display(im[q],RGB) for im in [x,*variants]]+[m[q] for m in masks] for q in wanted]
    p=plot_grid(args.out,"图B_119361_MAM与SON_S2S3_300dpi.png",
       "图 B｜人工林 119361 的跨季低／高重叠对照",
       "固定 MAM / SON 作展示 · 同一瓦片 · 模拟强度 0.60 · 每季云区约 40%",
       ["原图（未加合成云）","S2 低重叠","S3 高重叠","S2 软掩膜","S3 软掩膜"],
       ["MAM\nRGB","SON\nRGB"],rows,
       [f"跨季云区 IoU：S2 = {iou2:.3f}，S3 = {iou3:.3f}。两行共享显示范围 [0, 0.85] 与 γ = 0.70。",
        "保留冻结种子的两组云掩膜，仅为此图把实际扰动放到 MAM 和 SON；正式评估的季节抽样规则不变。"])
    p.update(sample_id=sid,source_npz_sha256=INPUT_SHA[sid],seasons=[v2.SEASONS[q] for q in wanted],
       reference_seed=int(seed),reference_scene_seasons=[v2.SEASONS[q] for q in old2.affected_seasons],
       display_only_season_placement=True,alpha=.6,S2_IoU=iou2,S3_IoU=iou3,
       core_coverage_pct=coverage,gt_forest_support=label_counts)
    return p


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo",type=Path,required=True)
    ap.add_argument("--inputs",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--supplement",action="store_true")
    args=ap.parse_args()
    assert sha(args.repo/"cloud_haze_v2.py")==V2_SHA
    sys.path.insert(0,str(args.repo))
    import cloud_haze_v2 as v2
    assert v2.source_sha256()==V2_SHA
    fm.findfont("Microsoft YaHei",fallback_to_default=False)
    plt.rcParams.update({"font.family":"Microsoft YaHei","axes.unicode_minus":False})
    args.out.mkdir(exist_ok=True,parents=True)
    figures=[strength_panel(v2,98046,"天然林","图A_98046_RGB与近红外假彩_300dpi.png",args),
             pair_panel(v2,args)]
    if args.supplement:
        figures.append(strength_panel(v2,30314,"树作物","附图_30314_树作物验收样例_300dpi.png",args,True))
    report={"cloud_haze_v2_sha256":V2_SHA,"source_data_split":"validation",
        "official_test_accessed":False,"status":"VISUAL_CONFIRMATION_PENDING",
        "display":{"reflectance_range":[0,HI],"gamma":GAMMA,"dpi":DPI,"lossless":"PNG",
                   "RGB":["B4","B3","B2"],"false_color":["B8","B4","B3"]},
        "figures":figures}
    (args.out/"图AB_重绘与质检.json").write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(report,ensure_ascii=True))


if __name__=="__main__":
    main()

