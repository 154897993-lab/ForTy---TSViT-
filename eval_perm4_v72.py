"""Fig. 3 validation-only experiment with four paired cloud permutations."""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn.functional as F

import cloud_haze_v2 as cloud
from metrics_reference import summarize
from v72_data import file_sha256
from v72_eval_common import (
    add_validation_args, evaluation_loader, infer, load_checkpoint, require_frozen_cloud,
    validation_data, write_csv, write_json,
)
from v72_metrics import pixel_confusion


GROUPS = ("A", "DualSup", "CAC")
VIEWS = ("high_aa", "high_bb", "low_ab", "low_ba")
REMAINING = (4, 3, 2)


def paired_pixel_nll(view_nll, mask_a, mask_b, observed, valid):
    """Select the correct high-overlap view per pixel, and average both low views."""
    ma, mb = cloud.binary_mask(mask_a), cloud.binary_mask(mask_b)
    pairs = valid & observed.all(axis=(0, 3)) & (ma ^ mb)
    aa, bb, ab, ba = view_nll
    k4 = np.where(ma, bb, aa)[pairs]
    k2 = np.where(ma, aa, bb)[pairs]
    k3 = (ab[pairs].astype(np.float64) + ba[pairs]) * .5
    sums = [values.sum(dtype=np.float64) for values in (k4, k3, k2)]
    return int(pairs.sum()), np.array(sums)


def spatial_ci(nll_by_block, count_by_block, rng, repeats):
    nblocks = len(count_by_block)
    if nblocks < 2 or repeats < 2:
        raise ValueError("Paired intervals require at least two occupied blocks and bootstrap draws")
    draws = []
    flat = nll_by_block.reshape(nblocks, -1)
    for start in range(0, repeats, 32):
        weights = rng.multinomial(nblocks, np.full(nblocks, 1/nblocks), size=min(32, repeats-start))
        denominator = weights @ count_by_block
        valid = denominator > 0
        sums = (weights @ flat)[valid].reshape(-1, len(GROUPS), len(REMAINING))
        draws.append(sums / denominator[valid, None, None])
    result = np.concatenate(draws)
    if not len(result):
        raise ValueError("No supported bootstrap replicate")
    return result


def plot_fig3(path, points, lo, hi, lang):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.font_manager as fm

    if lang == "zh":
        names = {entry.name for entry in fm.fontManager.ttflist}
        font = next((font for font in ("Microsoft YaHei", "Noto Sans CJK SC", "WenQuanYi Zen Hei", "SimHei")
                     if font in names), None)
        if font is None:
            raise RuntimeError("Chinese figures require an installed CJK font")
        plt.rcParams["font.family"] = font
    matplotlib.rcParams.update({"svg.fonttype": "none", "pdf.fonttype": 42, "axes.unicode_minus": False})
    fig, ax = plt.subplots(figsize=(5.85, 3.50), layout="constrained")
    x = np.arange(3)
    for i, (group, color, marker) in enumerate(zip(GROUPS, ("#000000", "#0072B2", "#D55E00"),
                                                   ("o", "s", "^"), strict=True)):
        ax.fill_between(x, lo[i], hi[i], color=color, alpha=.12, linewidth=0)
        ax.plot(x, points[i], color=color, marker=marker, linewidth=1.35, markersize=4, label=group)
    ax.set_xticks(x, REMAINING)
    ax.set_xlabel("未受扰季节数" if lang == "zh" else "Unaffected seasons")
    ax.set_ylabel("真类负对数概率" if lang == "zh" else "True-class negative log probability")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", linewidth=.45, alpha=.30)
    ax.legend(frameon=False, fontsize=8)
    for ext in ("pdf", "svg", "png"):
        fig.savefig(path.with_suffix(f".{ext}"), dpi=300)
    plt.close(fig)


@torch.inference_mode()
def evaluate(args):
    norm, dataset, blocks = validation_data(args)
    val_sha = file_sha256(args.val_manifest)
    device = torch.device(args.device)
    models, checkpoints = [], {}
    reference = None
    for group, weight in zip(GROUPS, args.checkpoints, strict=True):
        model, checkpoint = load_checkpoint(weight, norm.sha256, group=group)
        prov = checkpoint["provenance"]
        comparable = (checkpoint["seed"], checkpoint["model_config"], prov["purpose"],
                      prov.get("git_commit"), prov.get("training_config"), prov.get("select_val_manifest_sha256"),
                      prov.get("train_manifest_sha256"), prov.get("initial_trunk_sha256"),
                      prov.get("initial_head_sha256"))
        if reference is not None and comparable != reference:
            raise ValueError("Fig. 3 requires same-seed checkpoints with shared training and initialization")
        reference = comparable
        models.append(model.to(device))
        checkpoints[group] = {"sha256": file_sha256(weight), "provenance": prov}
    counts = defaultdict(int)
    nll = defaultdict(lambda: np.zeros((len(GROUPS), len(REMAINING)), dtype=np.float64))
    whole = np.zeros((len(GROUPS), len(cloud.EVAL_CLOUD_SEEDS), 2, 9, 9), dtype=np.int64)
    tile_rows = []
    start = time.perf_counter()
    for batch in evaluation_loader(dataset, args):
        ids = batch["id"].tolist()
        clean, obs = batch["s2_clean_ref"].numpy(), batch["obs_mask"].numpy()
        valid, labels = batch["valid_mask"].numpy(), batch["label_raw"].numpy()
        target = batch["target"].clamp_min(0).to(device)
        for seed_index, seed in enumerate(cloud.EVAL_CLOUD_SEEDS):
            tiles = [cloud.build_four_permutation_views(x, sid, seed, alpha_op=cloud.MAIN_ALPHA,
                                                       target_coverage=cloud.DEFAULT_EVAL_COVERAGE, obs_mask=o)
                     for x, o, sid in zip(clean, obs, ids, strict=True)]
            standardized = [
                np.stack([norm.standardize_with_obs_mask(tile["views"][view][0], o)
                          for tile, o in zip(tiles, obs, strict=True)])
                for view in VIEWS
            ]
            for i, model in enumerate(models):
                true_nll = []
                for j, values in enumerate(standardized):
                    logits = infer(model, values, device)
                    truth = -F.log_softmax(logits.float(), dim=1).gather(1, target[:, None]).squeeze(1)
                    true_nll.append(truth.cpu().numpy())
                    pred = logits.argmax(dim=1).cpu().numpy() + 1
                    for t in range(len(ids)):
                        whole[i, seed_index, j // 2] += pixel_confusion(pred[t], labels[t], valid[t])

                for t, (sid, tile) in enumerate(zip(ids, tiles, strict=True)):
                    count, sums = paired_pixel_nll([view[t] for view in true_nll], tile["ma"], tile["mb"],
                                                  obs[t], valid[t])
                    slot = (seed, blocks[sid])
                    nll[slot][i] += sums
                    if i == 0:
                        counts[slot] += count
                        tile_rows.append({
                            "sample_id": sid, "block_id": blocks[sid], "cloud_seed": seed,
                            "season_1": cloud.SEASONS[tile["seasons"][0]],
                            "season_2": cloud.SEASONS[tile["seasons"][1]],
                            "ma_coverage": tile["ma_coverage"], "mb_coverage": tile["mb_coverage"],
                            "ma_mb_iou": tile["ab_iou"], "pair_pixels": count,
                        })
    supported = sorted({block for (_, block), n in counts.items() if n > 0})
    if not supported:
        raise ValueError("No paired pixels with fully valid observations")
    nll_matrix = np.array([sum(nll[seed, b] for seed in cloud.EVAL_CLOUD_SEEDS) for b in supported])
    count_vector = np.array([sum(counts[seed, b] for seed in cloud.EVAL_CLOUD_SEEDS) for b in supported])
    center = nll_matrix.sum(axis=0) / count_vector.sum()
    rng = np.random.default_rng(args.bootstrap_seed)
    sampled = spatial_ci(nll_matrix, count_vector, rng, args.bootstrap_repeats)
    lo, hi = np.quantile(sampled, [.025, .975], axis=0)
    effect = np.quantile(sampled[:, 2] - sampled[:, 1], [.025, .975], axis=0)
    args.output.mkdir(parents=True, exist_ok=True)
    point_rows = [
        {"group": group, "unaffected_seasons": k, "mean_nll": float(center[i, j]),
         "ci95_low": float(lo[i, j]), "ci95_high": float(hi[i, j])}
        for i, group in enumerate(GROUPS) for j, k in enumerate(REMAINING)
    ]
    group_rows = [
        {"group": group, "cloud_seed": seed, "overlap": overlap, **summarize(whole[i, j, k]),
         "confusion": whole[i, j, k].tolist()}
        for i, group in enumerate(GROUPS) for j, seed in enumerate(cloud.EVAL_CLOUD_SEEDS)
        for k, overlap in enumerate(("high_AA_BB", "low_AB_BA"))
    ]
    high_low = [
        {"group": group, "overlap": overlap,
         "mean_forest_macro_f1": (float(np.mean(scores)) if None not in scores else None)}
        for group in GROUPS for overlap in ("high_AA_BB", "low_AB_BA")
        for scores in [[row["forest_macro_f1"] for row in group_rows
                        if row["group"] == group and row["overlap"] == overlap]]
    ]
    if file_sha256(args.val_manifest) != val_sha:
        raise ValueError("Validation manifest changed during Fig. 3 evaluation")
    summary = {
        "experiment": "same_tile_four_permutations", "split": "validation", "official_test_accessed": False,
        "val_manifest_sha256": val_sha, "norm_stats_sha256": norm.sha256,
        "cloud_haze_v2_sha256": require_frozen_cloud(), "checkpoints": checkpoints,
        "eval_cloud_seeds": list(cloud.EVAL_CLOUD_SEEDS), "alpha_op": cloud.MAIN_ALPHA,
        "target_coverage": cloud.DEFAULT_EVAL_COVERAGE, "tiles": len(dataset),
        "pair_pixels_across_cloud_seeds": int(count_vector.sum()),
        "nll_pooling": "V & O.all(seasons,bands) & (Ma XOR Mb); k3 mean of AB and BA; pool pixel-seed pairs",
        "figure_points": point_rows, "whole_tile_f1_per_seed": group_rows, "whole_tile_f1": high_low,
        "bootstrap": {"unit": "paired 1-degree block", "blocks": len(supported),
                      "repeats": args.bootstrap_repeats, "valid_repeats": len(sampled), "seed": args.bootstrap_seed,
                      "cac_minus_dualsup_nll": (center[2] - center[1]).tolist(),
                      "cac_minus_dualsup_ci95": effect.T.tolist()},
        "elapsed_seconds": time.perf_counter() - start,
    }
    write_csv(args.output / "perm4_tiles.csv", tile_rows, tuple(tile_rows[0]))
    block_rows = [
        {"cloud_seed": seed, "block_id": block, "group": group, "pair_pixels": counts[seed, block],
         **{f"sum_nll_k{k}": nll[seed, block][i, j] for j, k in enumerate(REMAINING)}}
        for seed, block in sorted(counts) for i, group in enumerate(GROUPS)
    ]
    write_csv(args.output / "perm4_blocks.csv", block_rows, tuple(block_rows[0]))
    write_csv(args.output / "fig3_points.csv", point_rows, tuple(point_rows[0]))
    write_csv(args.output / "perm4_whole_tile_f1.csv", high_low, tuple(high_low[0]))
    plot_fig3(args.output / f"Fig3_{args.lang}", center, lo, hi, args.lang)
    write_json(args.output / "perm4_summary.json", summary)
    print(json.dumps({"samples": len(dataset), "blocks": len(supported),
                      "pair_pixels": int(count_vector.sum()), "fig3_points": point_rows}))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    add_validation_args(p)
    p.add_argument("--checkpoints", type=Path, nargs=3, metavar=("A", "DUALSUP", "CAC"), required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--lang", choices=("zh", "en"), default="en")
    p.add_argument("--bootstrap-repeats", type=int, default=2000)
    p.add_argument("--bootstrap-seed", type=int, default=20261113)
    evaluate(p.parse_args())


if __name__ == "__main__":
    main()
