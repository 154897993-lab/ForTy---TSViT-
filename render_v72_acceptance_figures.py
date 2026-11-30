"""Render the v7.2 acceptance figures from validation samples 98046, 119361 and 30314.

Requires NumPy, Matplotlib, Pillow and an installed CJK font.
    python render_v72_acceptance_figures.py --inputs VALIDATION_NPZ_DIR --out OUTPUT_DIR --supplement
"""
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

from render_v72_overlap import overlap_map, plot_overlap

INPUT_SHA = {
    98046: "4c9f2ff7d8e8edcda874447570336d1228188edccafffa5a3ad8debd8b6b8897",
    119361: "866218156eec805e09e6e0e857d0970c6225ba16ebbf771b02d0daac2e85e8e1",
    30314: "21c8444e06baf59bb92c2113be85908a4c987c5b1701bb1af1f8aa3e20443e36",
}
ENGINE_SHA = "19b34161d244cd5c29e669d09a9b7f1e434d1cd7355f6edcad882312cccb81da"
HI = 0.85
GAMMA = 0.65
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
        "RGB_channels_at_or_above_display_ceiling_pct": 100*float((im[q][..., list(RGB)] >= HI).mean()),
        "false_color_channels_at_or_above_display_ceiling_pct": 100*float((im[q][..., list(FALSE)] >= HI).mean()),
    } for im in frames]


def plot_strength_grid(output, filename, title, subtitle, cols, labels, panels, footer, engine_sha):
    fig = plt.figure(figsize=(17, 7.7), dpi=DPI, facecolor="white")
    grid = fig.add_gridspec(2, 5, left=.091, right=.936, top=.791, bottom=.185,
                           wspace=.068, hspace=.085)
    ink, muted = "#152436", "#40536A"
    fig.text(.037, .956, title, fontsize=24, weight="bold", va="top", color=ink)
    fig.text(.037, .894, subtitle, fontsize=14, va="top", color=muted)
    axs = [[fig.add_subplot(grid[i, j]) for j in range(4)] for i in (0, 1)]
    for ax, name in zip(axs[0], cols):
        ax.set_title(name, fontsize=15, weight="bold", pad=10, color=ink)
    for i, row in enumerate(panels):
        for ax, panel in zip(axs[i], row):
            ax.imshow(panel, interpolation="nearest")
            ax.set_axis_off()
        box = axs[i][0].get_position()
        fig.text(.036, (box.y0+box.y1)/2, labels[i], va="center", ha="center",
                 fontsize=14.5, color=ink, weight="bold", linespacing=1.25)

    assert np.array_equal(panels[0][-1], panels[1][-1])
    ax = fig.add_subplot(grid[:, 4])
    masked = ax.imshow(panels[0][-1], vmin=0, vmax=1, cmap="gray", interpolation="nearest")
    ax.set_axis_off()
    ax.add_patch(plt.Rectangle((0, 0), 1, 1, transform=ax.transAxes,
                               fill=False, edgecolor="#96A4B5", linewidth=.8))
    bbox = ax.get_position()
    xmid = (bbox.x0 + bbox.x1) / 2
    fig.text(xmid, bbox.y1 + .032, "两行共用软掩膜", ha="center", va="center",
             fontsize=15, weight="bold", color=ink)
    bar = fig.add_axes([bbox.x0+.013, bbox.y0-.048, bbox.width-.026, .017])
    cb = fig.colorbar(masked, cax=bar, orientation="horizontal", ticks=[0,.5,1])
    cb.ax.set_xlabel("软掩膜权重 M", fontsize=10, labelpad=3)
    cb.ax.tick_params(labelsize=12, length=3)
    cb.outline.set_linewidth(.55)

    for i, line in enumerate(footer):
        fig.text(.037, .131-.028*i, line, fontsize=11.5, ha="left", va="center", color=muted)
    fig.text(.037, .031, "cloud_haze_v2.py  SHA-256  " + engine_sha, fontsize=8.7,
             family="DejaVu Sans Mono", ha="left", va="center", color=muted)
    path = output / filename
    fig.savefig(path, dpi=DPI, format="png", facecolor="white")
    plt.close(fig)
    return png_metadata(path)


def png_metadata(path):
    with Image.open(path) as png:
        assert png.format == "PNG" and all(abs(dpi - DPI) < .1 for dpi in png.info["dpi"])
        width, height = png.size
        png.verify()
    return {"png": path.name, "width_px": width, "height_px": height, "dpi": DPI, "sha256": sha(path)}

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
    tag="附图" if supplement else "图 A"
    p=plot_strength_grid(args.out,filename,
       f"{tag}｜{name} {sid} 的云雾强度对照",
       f"{v2.SEASONS[q]} · 同一样本与云形 · 云区覆盖率 {coverage:.2f}%",
       ["原图","轻档 0.35","中档 0.60","重档 0.85","共用软掩膜"],
       ["真彩\nRGB","近红外\n假彩"],panels,
       ["真彩 B4 / B3 / B2，近红外假彩 B8 / B4 / B3。统一显示 [0, 0.85]，γ = 0.65。覆盖率按 M ≥ 0.5 统计。",
        "α 为反射率混合系数。COT 和 AOD 分别表示云光学厚度与气溶胶光学厚度。"],
       v2.source_sha256())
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

    pairs = [[mask[q] for q in wanted] for mask in masks]
    overlaps = [overlap_map(v2, *pair) for pair in pairs]
    iou2, iou3 = (overlap[1]["iou"] for overlap in overlaps)
    assert abs(iou2 - old2.cross_season_iou) < 1e-12
    assert abs(iou3 - old3.cross_season_iou) < 1e-12
    assert iou2 < v2.S2_MAX_IOU and iou3 > v2.S3_MIN_IOU
    coverage = {
        name: {v2.SEASONS[q]: 100 * float(v2.binary_mask(mask[q]).mean()) for q in wanted}
        for name, mask in zip(("S2", "S3"), masks, strict=True)
    }
    rows = [[display(im[q], RGB) for im in [x, *variants]] for q in wanted]
    path = args.out / "图B_119361_S2S3跨季重叠增强_300dpi.png"
    plot_overlap(path, rows, list(zip(*pairs, strict=True)), overlaps,
                 seed, v2.source_sha256(), [0, HI], GAMMA)
    p = png_metadata(path)
    p.update(sample_id=sid,source_npz_sha256=INPUT_SHA[sid],seasons=[v2.SEASONS[q] for q in wanted],
       reference_seed=int(seed),reference_scene_seasons=[v2.SEASONS[q] for q in old2.affected_seasons],
       display_only_season_placement=True,alpha=.6,S2_IoU=iou2,S3_IoU=iou3,
       core_coverage_pct=coverage,gt_forest_support=label_counts,
       overlap_summary={name: stats for name, (_, stats) in zip(("S2", "S3"), overlaps, strict=True)})
    return p


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo", type=Path, default=Path(__file__).resolve().parent)
    ap.add_argument("--inputs",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--supplement",action="store_true")
    args=ap.parse_args()
    ap_sha = sha(args.repo/"cloud_haze_v2.py")
    sys.path.insert(0,str(args.repo))
    import cloud_haze_v2 as v2
    assert v2.source_sha256() == ap_sha == ENGINE_SHA
    available_fonts = {font.name for font in fm.fontManager.ttflist}
    font = next((name for name in ("Microsoft YaHei", "Noto Sans CJK SC", "WenQuanYi Zen Hei", "SimHei")
                 if name in available_fonts), None)
    if font is None:
        ap.error("A CJK font is required, such as Microsoft YaHei or Noto Sans CJK SC.")
    plt.rcParams.update({"font.family": font, "axes.unicode_minus": False})
    args.out.mkdir(exist_ok=True,parents=True)
    figures=[strength_panel(v2,98046,"天然林","图A_98046_RGB与近红外假彩_300dpi.png",args),
             pair_panel(v2,args)]
    if args.supplement:
        figures.append(strength_panel(v2,30314,"树作物","附图_30314_树作物验收样例_300dpi.png",args,True))
    report={"cloud_haze_v2_sha256":ap_sha,"source_data_split":"validation",
        "official_test_accessed":False,"status":"VISUAL_CONFIRMATION_PENDING",
        "display":{"reflectance_range":[0,HI],"gamma":GAMMA,"dpi":DPI,"lossless":"PNG","cloud_core_rule":"M >= 0.5",
                   "RGB":["B4","B3","B2"],"false_color":["B8","B4","B3"]},
        "mask_display":{"colormap":"gray","range":[0,1],"cloud_reference":0.5},
        "figures":figures}
    (args.out/"图AB_重绘与质检.json").write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(report,ensure_ascii=True))


if __name__=="__main__":
    main()
