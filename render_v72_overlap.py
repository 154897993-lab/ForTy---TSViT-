
"""Render the S2/S3 visual comparison from the existing validation example."""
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


def plot_overlap(path, rendered, masks, overlaps, seed, sha, display_bounds, gamma):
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
