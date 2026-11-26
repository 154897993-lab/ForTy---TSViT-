"""Rebuild the two validation review panels from local v2.2 scene assets."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .paired_scene_v2_2 import apply_scene, load_masks, sha_file

SEASONS = ("DJF", "MAM", "JJA", "SON")
SAMPLES = (
    ("98046", "天然林", "01_天然林98046_强度与羽化.png"),
    ("119361", "人工林", "02_人工林119361_跨季去接缝.png"),
)


def read_rows(manifest, sid):
    with manifest.open(encoding="utf-8-sig", newline="") as f:
        return {(row["setting"], row["scene"]): row for row in csv.DictReader(f)
                if row["sample_id"] == sid}


def optical_tile(frame, channels):
    # Same fixed stretch that was used in the frozen comparison previews.
    stretch = np.arcsinh(np.maximum(frame[:, :, channels], 0) / .075) / np.arcsinh(.85 / .075)
    return np.rint(np.clip(stretch, 0, 1) * 255).astype(np.uint8)


def soft_tile(soft):
    return np.rint(255 * np.clip(soft, 0, 1)).astype(np.uint8)


def draw_panel(path, font_path, title, columns, rows, footer):
    tile, gutter, label = 256, 12, 137
    width = label + len(columns) * (tile + gutter) + 10
    height = 102 + len(rows) * (tile + gutter) + 77
    canvas = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(canvas)

    def font(size):
        return ImageFont.truetype(str(font_path), size)

    draw.text((20, 14), title, fill="#12202F", font=font(28))
    for n, name in enumerate(columns):
        draw.text((label + n * (tile + gutter), 65), name, fill="#12202F", font=font(21))
    for j, (label_text, panels) in enumerate(rows):
        y = 102 + j * (tile + gutter)
        draw.text((18, y + 97), label_text, fill="#12202F", font=font(19))
        for i, panel in enumerate(panels):
            canvas.paste(Image.fromarray(panel).resize((tile, tile), Image.Resampling.NEAREST),
                         (label + i * (tile + gutter), y))
    for i, line in enumerate(footer):
        draw.text((20, height - 65 + 26 * i), line, fill="#425264", font=font(18))
    canvas.save(path)


def seam_stats(soft, axis, cut):
    """Measure mean jump at the former wrap line versus nearby and global lines."""
    jumps = np.abs(np.diff(soft, axis=axis)).mean(axis=1-axis)
    index = cut - 1
    near = [i for i in range(max(0, index-5), min(len(jumps), index+6)) if i != index]
    value = float(jumps[index])
    local = float(np.median(jumps[near]))
    global_median = float(np.median(np.delete(jumps, index)))
    return {
        "mean_jump": value,
        "nearby_ratio": value/local if local else None,
        "whole_axis_ratio": value/global_median if global_median else None,
    }


def component_count(mask):
    """Count four-connected reporting-core components in a validation tile."""
    unseen = mask.copy()
    count = 0
    h, w = mask.shape
    for r, c in np.argwhere(unseen):
        if not unseen[r, c]:
            continue
        count += 1
        queue = [(r, c)]
        unseen[r, c] = False
        while queue:
            rr, cc = queue.pop()
            for a, b in ((rr-1, cc), (rr+1, cc), (rr, cc-1), (rr, cc+1)):
                if 0 <= a < h and 0 <= b < w and unseen[a, b]:
                    unseen[a, b] = False
                    queue.append((a, b))
    return count


def render(original, scenes, output, font):
    output.mkdir(parents=True, exist_ok=True)
    source_meta = json.loads((original / "样例来源与校验.json").read_text(encoding="utf-8"))
    by_id = {str(e["sample_id"]): e for e in source_meta["examples"]}
    result = []
    for sid, title, filename in SAMPLES:
        record = by_id[sid]
        source_path = original / record["arrays_file"]
        if record["split"] != "validation" or sha_file(source_path) != record["arrays_sha256"]:
            raise ValueError("Original verified validation sample mismatch")
        is_strength = sid == "98046"
        manifest = scenes / ("derived_manifest.csv" if is_strength else "eval_manifest.csv")
        rows = read_rows(manifest, sid)
        keys = [(f"intensity_{level}", "S2") for level in ("light", "medium", "heavy")] \
            if is_strength else [("main", "S2"), ("main", "S3")]
        source_rows = [rows[key] for key in keys]
        masks = [load_masks(row, manifest) for row in source_rows]
        seasons = [SEASONS.index(name) for name in record["display_seasons"]]
        with np.load(source_path, allow_pickle=False) as saved:
            x = saved["original_reflectance"]
            if int(saved["sample_id"]) != int(sid):
                raise ValueError("Original sample ID mismatch")
            variants = [apply_scene(x, r, *m) for r, m in zip(source_rows, masks)]
            first_season = seasons[0]
            axis, cut = (0, 47) if is_strength else (1, 35)
            old_soft_name, old_binary_name = ("light_soft", "light_binary") if is_strength else ("S2_soft", "S2_binary")
            before, after = saved[old_soft_name][first_season], masks[0][1][first_season]
            old_core, new_core = saved[old_binary_name][first_season], masks[0][0][first_season]
            note = {
                "sample_id": int(sid),
                "validation": True,
                "former_seam_axis": "row" if axis==0 else "column",
                "former_seam_position_zero_based": cut,
                "before": seam_stats(before, axis, cut),
                "after": seam_stats(after, axis, cut),
                "components_before": component_count(old_core),
                "components_after": component_count(new_core),
                "core_coverage_pct": 100 * float(new_core.mean()),
                "new_core_halo_pixels": int(((after > 0) & ~new_core).sum()),
                "scene_IoU": {row["scene"]: float(row["actual_iou"]) for row in source_rows},
                "source_sha256": record["arrays_sha256"],
                "frozen_mask_version": "field-roll-v1",
                "new_mask_version": "paired-continuous-feather-v2.2",
                "image": filename,
            }

            if is_strength:
                # The three strength levels must share identical geometry.
                if len({r["binary_sha256"] for r in source_rows}) != 1 or len({r["soft_sha256"] for r in source_rows}) != 1:
                    raise ValueError("Strength levels have different geometry")
                k = first_season
                figure_rows = [
                    (label, [optical_tile(frame[k], channels) for frame in [x, *variants]]
                     + [soft_tile(masks[0][1][k])])
                    for label, channels in (("RGB",(2,1,0)),("近红外假彩",(6,2,1)))
                ]
                draw_panel(output / filename, font, f"{title} {sid}  |  {SEASONS[k]} 同云量强度对照",
                           ["原始输入", "轻档", "中档", "重档", "共用羽化软掩膜"], figure_rows,
                           ["报告云区固定 40%。同一连续云场裁窗，边缘留薄雾过渡带。",
                            "来源 ForTy v1 验证样例。模拟强度与光学厚度不是同一量。"])
            else:
                figure_rows = [(f"{SEASONS[k]} RGB",
                               [optical_tile(frame[k],(2,1,0)) for frame in [x,*variants]]
                               + [soft_tile(m[1][k]) for m in masks]) for k in seasons]
                s2,s3=source_rows
                draw_panel(output / filename, font, f"{title} {sid}  |  跨季独立与重叠云",
                           ["原始输入", "S2 独立双季云", "S3 重叠双季云", "S2 羽化软掩膜", "S3 羽化软掩膜"],
                           figure_rows,
                           ["同一连续云场裁窗。受扰季节、云区覆盖率与模拟强度对齐。",
                            f"报告云区 IoU   S2 {float(s2['actual_iou']):.3f}   S3 {float(s3['actual_iou']):.3f}    来源 ForTy v1 验证样例。"])
        note["image_sha256"] = sha_file(output / filename)
        result.append(note)
    (output / "修订前后样图核查.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--original-examples", type=Path, required=True)
    p.add_argument("--scenes", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--font", type=Path, required=True)
    args = p.parse_args()
    print(json.dumps(render(args.original_examples, args.scenes, args.out, args.font), ensure_ascii=True))


if __name__ == "__main__":
    main()
