
"""Render the S2/S3 visual comparison from the existing validation example."""
import argparse
import importlib.util
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.patches import Patch, Rectangle
import numpy as np

COLORS = ("#ECEFF3", "#E7A23F", "#4E9BC5", "#263B53")
LABELS = ("两季均无云", "仅 MAM 有云", "仅 SON 有云", "两季都有云")
STATES = ("neither", "mam_only", "son_only", "both")
INK, MUTED, BORDER = "#18273A", "#40536A", "#AAB6C4"


def overlap_map(v2, first, second):
    a, b = v2.binary_mask(first), v2.binary_mask(second)
    codes = a.astype(np.uint8) + 2 * b.astype(np.uint8)
    counts = np.bincount(codes.ravel(), minlength=4)
    assert int(counts[1] + counts[3]) == int(a.sum())
    assert int(counts[2] + counts[3]) == int(b.sum())
    union = int(counts[1:].sum())
    return codes, {
        "pixels_by_class": dict(zip(STATES, map(int, counts), strict=True)),
        "tile_pixels": int(codes.size),
        "intersection_px": int(counts[3]),
        "union_px": union,
        "intersection_fraction_of_tile": int(counts[3]) / codes.size,
        "one_season_fraction_of_tile": int(counts[1] + counts[2]) / codes.size,
        "iou": int(counts[3]) / union,
    }


def boxed_image(ax):
    ax.add_patch(Rectangle((0, 0), 1, 1, transform=ax.transAxes,
                           fill=False, edgecolor=BORDER, linewidth=.8))
    ax.set_axis_off()


def plot(path, rendered, masks, overlaps, seed, sha, display_bounds, gamma):
    plt.rcParams.update({"font.family": "Microsoft YaHei", "axes.unicode_minus": False})
    fig = plt.figure(figsize=(17, 11.3), dpi=300, facecolor="white")
    fig.text(.037, .958, "图 B｜S2 与 S3 的跨季云区重叠", fontsize=27,
             weight="bold", va="top", color=INK)
    fig.text(.037, .907, "人工林 119361  ·  MAM 与 SON  ·  模拟强度 α = 0.60  ·  每季云量约 40%",
             fontsize=15, va="top", color=MUTED)

    colors = ListedColormap(COLORS)
    norm = BoundaryNorm(np.arange(-.5, 4.5, 1), len(COLORS))
    for x0, name, (codes, stats) in zip((.064, .526), ("S2 低重叠", "S3 高重叠"), overlaps, strict=True):
        ax = fig.add_axes([x0, .593, .166, .2497])
        ax.imshow(codes, cmap=colors, norm=norm, interpolation="nearest")
        boxed_image(ax)
        xtext = x0 + .188
        fig.text(xtext, .832, name, fontsize=21, weight="bold", va="top", color=INK)
        fig.text(xtext, .771, f"IoU  {stats['iou']:.3f}", fontsize=24, weight="bold", va="top", color=INK)
        fig.text(xtext, .700, f"{stats['intersection_fraction_of_tile']:.1%}",
                 fontsize=20, weight="bold", va="top", color=INK)
        fig.text(xtext, .656, "两季重叠区占整块瓦片", fontsize=13, va="top", color=MUTED)
    fig.legend([Patch(facecolor=COLORS[i], edgecolor=BORDER, linewidth=.7) for i in (1, 2, 3, 0)],
               [LABELS[i] for i in (1, 2, 3, 0)], ncol=4, loc="center", bbox_to_anchor=(.492, .552),
               frameon=False, fontsize=13.5, handlelength=1.5, handletextpad=.52, columnspacing=2.4)

    fig.add_artist(plt.Line2D([.037,.962],[.517,.517], transform=fig.transFigure,
                              color="#D8E0E8", linewidth=.8))
    grid = fig.add_gridspec(2, 5, left=.096, right=.937, top=.464, bottom=.121,
                           wspace=.055, hspace=.087)
    axs = [[fig.add_subplot(grid[i, j]) for j in range(5)] for i in range(2)]
    labels = ("原图", "S2 低重叠", "S3 高重叠", "S2 软掩膜", "S3 软掩膜")
    for ax, label in zip(axs[0], labels, strict=True):
        ax.set_title(label, fontsize=15.5, color=INK, weight="bold", pad=7)
    preview = None
    for i, (season, frames) in enumerate(zip(("MAM", "SON"), rendered, strict=True)):
        for ax, frame in zip(axs[i][:3], frames, strict=True):
            ax.imshow(frame, interpolation="nearest")
            ax.set_axis_off()
        for ax, m in zip(axs[i][3:], masks[i], strict=True):
            preview = ax.imshow(m, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
            boxed_image(ax)
        coords = axs[i][0].get_position()
        fig.text(.037, (coords.y0+coords.y1)/2, f"{season}\nRGB", color=INK, fontsize=15,
                 weight="bold", va="center", ha="center", linespacing=1.19)
    bar = fig.add_axes([.943, .205, .008, .195])
    cb = fig.colorbar(preview, cax=bar, ticks=[0,.5,1])
    cb.ax.tick_params(labelsize=11.5, length=3)
    cb.outline.set_linewidth(.55)
    fig.text(.947, .419, "M", color=INK, fontsize=12, weight="bold", ha="center")
    footnotes = [
        "云区按 M ≥ 0.5 判定。IoU = 两季都有云的像素数 ÷ 至少一季有云的像素数。S2 与 S3 共用同一张 MAM 云掩膜。",
        f"真彩 B4 / B3 / B2，统一显示 [{display_bounds[0]}, {display_bounds[1]:.2f}]，γ = {gamma:.2f}。α 为反射率混合系数，COT 和 AOD 分别表示云和气溶胶光学厚度。",
        f"冻结评估云种子 {seed}。此图将配对掩膜用于 MAM 和 SON 展示。",
    ]
    for i, line in enumerate(footnotes):
        fig.text(.037, .089-.021*i, line, color=MUTED, fontsize=11.5, va="center")
    fig.text(.037, .022, "cloud_haze_v2.py  SHA-256  " + sha, color=MUTED,
             fontsize=8.5, family="DejaVu Sans Mono", va="center")
    fig.savefig(path, dpi=300, format="png", facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    spec = importlib.util.spec_from_file_location("step1_figures", args.base / "render_step1_figures_v72.py")
    base = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(base)
    sys.path.insert(0, str(args.repo))
    import cloud_haze_v2 as v2

    previous = json.loads((args.base / "图AB_重绘与质检.json").read_text(encoding="utf8"))
    previous_b = next(row for row in previous["figures"] if row["sample_id"] == 119361)
    sha = v2.source_sha256()
    assert sha == base.ENGINE_SHA == previous["cloud_haze_v2_sha256"]
    assert previous["display"]["reflectance_range"] == [0, base.HI] and previous["display"]["gamma"] == base.GAMMA
    assert previous["source_data_split"] == "validation" and previous["official_test_accessed"] is False

    sid, seed = 119361, v2.EVAL_CLOUD_SEEDS[0]
    x, observed, classes = base.load(args.inputs, sid)
    wanted = (v2.SEASONS.index("MAM"), v2.SEASONS.index("SON"))
    assert [v2.SEASONS[q] for q in wanted] == previous_b["seasons"]
    assert int(seed) == previous_b["reference_seed"]
    regenerated = []
    overlays = []
    displayed_masks = []
    for name in ("S2", "S3"):
        result = v2.apply_eval_scene(x, sid, name, seed, alpha_op=.60, obs_mask=observed)
        assert [v2.SEASONS[q] for q in result.affected_seasons] == previous_b["reference_scene_seasons"]
        aligned = np.zeros_like(result.soft_mask)
        aligned[list(wanted)] = result.soft_mask[list(result.affected_seasons)]
        pair = [aligned[q] for q in wanted]
        overlay, stats = overlap_map(v2, *pair)
        assert abs(stats["iou"] - previous_b[f"{name}_IoU"]) < 1e-12
        for i, q in enumerate(wanted):
            actual = v2.binary_mask(pair[i]).mean()
            assert abs(actual * 100 - previous_b["core_coverage_pct"][name][v2.SEASONS[q]]) < 1e-12
        displayed_masks.append(pair)
        overlays.append((overlay, stats))
        regenerated.append(v2.mix_reflectance(x, aligned, alpha_op=.60, obs_mask=observed))
    assert np.array_equal(displayed_masks[0][0], displayed_masks[1][0])
    assert np.array_equal(regenerated[0][wanted[0]], regenerated[1][wanted[0]])
    combined = [[base.display(image[q], base.RGB) for image in [x, *regenerated]] for q in wanted]
    per_season_masks = list(zip(*displayed_masks, strict=True))

    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / "图B_119361_S2S3跨季重叠增强_300dpi.png"
    plot(path, combined, per_season_masks, overlays, seed, sha, [0, base.HI], base.GAMMA)
    payload = {
        "figure": path.name, "figure_sha256": base.sha(path),
        "source_split": "validation", "test_accessed": False, "sample_id": sid,
        "source_npz_sha256": base.INPUT_SHA[sid], "forest_class_pixels": classes,
        "engine_sha256": sha, "cloud_seed": int(seed), "alpha": 0.60,
        "display_seasons": ["MAM", "SON"], "source_scene_seasons": previous_b["reference_scene_seasons"],
        "same_mam_mask_for_both": True, "cloud_definition": "M >= 0.5",
        "display": {"rgb_reflectance_range": [0, base.HI], "gamma": base.GAMMA, "dpi": 300},
        "overlap_color_map": dict(zip(STATES, COLORS, strict=True)),
        "coverage_pct_by_season_and_scene": previous_b["core_coverage_pct"],
        "S2": overlays[0][1], "S3": overlays[1][1],
    }
    (args.out / "图B_重叠增强_质检.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False)+"\n", encoding="utf8")
    print(json.dumps({"S2": payload["S2"], "S3": payload["S3"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()

