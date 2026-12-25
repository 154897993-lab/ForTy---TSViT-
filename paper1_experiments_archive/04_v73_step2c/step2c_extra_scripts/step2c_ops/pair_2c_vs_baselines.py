"""Step 2C post-run pairing: three new groups vs DualSup / CAC (U-CAC) baselines.

Validation-only. Computes, for each new group and each baseline:
  - S0-S3 / F_cloud paired spatial-block percentile bootstrap on forest macro F1
    (identical resampling scheme to eval_v72.py's paired_bootstrap, 1663 blocks)
  - SCG 1-degree block paired bootstrap on forest macro F1 over the three
    evaluation cloud seeds, resampling blocks jointly per seed
  - point estimates of the SCG mean forest macro F1

Every input is checked for split=validation, official_test_accessed=false and the
frozen cloud hash before any arithmetic runs.

Usage:
  python pair_2c_vs_baselines.py \
      --root /home/ubuntu/paper1-v72/step2c_seed20261113 \
      --groups M-CAC P-CAC VF-CAC \
      --baseline-root /home/ubuntu/paper1-v72/step2a_seed20261113 \
      --baselines DualSup CAC \
      --output /home/ubuntu/paper1-v72/step2c_seed20261113/pairing \
      --repeats 2000 --seed 20261113
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

CLOUD_SHA = "19b34161d244cd5c29e669d09a9b7f1e434d1cd7355f6edcad882312cccb81da"
VAL_SHA = "9e9f41aa8b3777654bf44f20ea3abecd3e509706541ea4ed33e8caef7ed24ac3"
SCG_SEEDS = (20261201, 20261202, 20261203)
SCENARIOS = (("S0", None),) + tuple(
    (scene, seed) for scene in ("S1", "S2", "S3") for seed in SCG_SEEDS)
SCENARIO_KEYS = [s if seed is None else f"{s}:{seed}" for s, seed in SCENARIOS]


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf8"))


def check_provenance(summary, path):
    if summary.get("split") != "validation":
        raise ValueError(f"{path}: not a validation summary")
    if summary.get("official_test_accessed") is not False:
        raise ValueError(f"{path}: official test access flag is not False")
    if summary.get("cloud_haze_v2_sha256") != CLOUD_SHA:
        raise ValueError(f"{path}: cloud engine hash mismatch")
    if summary.get("val_manifest_sha256") != VAL_SHA:
        raise ValueError(f"{path}: validation manifest hash mismatch")


def read_block_confusions(folder):
    """{(block_id, scenario_key): 9x9 int matrix} from block_confusions.csv."""
    path = Path(folder) / "block_confusions.csv"
    out = {}
    with path.open(encoding="utf8", newline="") as fh:
        for row in csv.DictReader(fh):
            seed = int(row["cloud_seed"]) if row["cloud_seed"] else None
            key = (row["block_id"], row["scene"] if seed is None else f"{row['scene']}:{seed}")
            matrix = np.asarray(json.loads(row["confusion"]), dtype=np.int64)
            if matrix.shape != (9, 9) or (key in out):
                raise ValueError(f"{path}: bad or duplicate row {key}")
            out[key] = matrix
    return out


def f1_components(matrices):
    """matrices: [B, T, 9, 9] -> [B, T, 3] of (tp, support, predicted) for forest classes."""
    diag = np.diagonal(matrices, axis1=-2, axis2=-1)[..., 1:4]
    support = matrices.sum(-1)[..., 1:4]
    predicted = matrices.sum(-2)[..., 1:4]
    return np.stack((diag, support, predicted), axis=-1).astype(np.float64)


def reduce_f1(components):
    """components: [B, T, 3, 3] -> [B, T] forest macro F1 with the same NA policy."""
    tp, true, predicted = (components[..., i] for i in range(3))
    scores = np.divide(2 * tp, true + predicted, out=np.zeros_like(tp), where=true + predicted > 0)
    ok = (true > 0).all(-1)
    return np.where(ok, scores.mean(axis=-1), np.nan)


def across_seeds(values):
    """[..., T] with T = 1 + 3 + 3 + 3 + 3 -> [..., 5] (S0, S1, S2, S3, F_cloud).

    Reduces along the LAST axis only, so leading model/block axes are preserved.
    """
    values = np.asarray(values, dtype=np.float64)
    return np.stack([values[..., 0],
                     *[np.mean(values[..., i:i + 3], axis=-1) for i in (1, 4, 7)],
                     np.mean(values[..., 1:], axis=-1)], axis=-1)


def block_matrix(folder):
    data = read_block_confusions(folder)
    blocks = sorted({key[0] for key in data})
    missing = [(b, s) for b in blocks for s in SCENARIO_KEYS if (b, s) not in data]
    if missing:
        raise ValueError(f"{folder}: {len(missing)} missing (block, scenario) rows")
    return blocks, np.array([[data[(b, s)] for s in SCENARIO_KEYS] for b in blocks], dtype=np.int64)


def paired_bootstrap_s0s3(a_folder, b_folder, *, repeats, seed):
    blocks_a, a, = block_matrix(a_folder)
    blocks_b, b, = block_matrix(b_folder)
    if blocks_a != blocks_b or not np.array_equal(a.sum(-1), b.sum(-1)):
        raise ValueError("Models must cover identical blocks and target supports")
    n = len(blocks_a)
    totals = np.stack((f1_components(a), f1_components(b)), axis=1)  # [B,2,T,3]
    flat = totals.reshape(n, -1)
    rng = np.random.default_rng(seed)
    values = []
    for start in range(0, repeats, 32):
        weights = rng.multinomial(n, np.full(n, 1 / n), size=min(32, repeats - start))
        grouped = (weights @ flat).reshape(-1, *totals.shape[1:])
        reduced = across_seeds(reduce_f1(grouped))
        values.append(100 * (reduced[:, 0] - reduced[:, 1]))
    delta = np.concatenate(values)
    point = np.diff(across_seeds(reduce_f1(totals.sum(axis=0))), axis=0)[0] * -100
    results = {}
    for i, name in enumerate(("S0", "S1", "S2", "S3", "F_cloud")):
        good = delta[:, i][np.isfinite(delta[:, i])]
        if not len(good) or not np.isfinite(point[i]):
            raise ValueError(f"No supported bootstrap estimate for {name}")
        results[name] = {"delta_pp": float(point[i]),
                         "ci95_pp": np.quantile(good, [.025, .975]).tolist(),
                         "valid_repeats": int(len(good))}
    return {"blocks": n, "results": results}


def read_scg_blocks(folder):
    """{(cloud_seed, block_id): 9x9 matrix} from scg_block_summary.csv."""
    path = Path(folder) / "scg_block_summary.csv"
    out = {}
    with path.open(encoding="utf8", newline="") as fh:
        for row in csv.DictReader(fh):
            key = (int(row["cloud_seed"]), row["block_id"])
            matrix = np.asarray(json.loads(row["confusion"]), dtype=np.int64)
            if matrix.shape != (9, 9) or key in out:
                raise ValueError(f"{path}: bad or duplicate row {key}")
            out[key] = matrix
    return out


def paired_bootstrap_scg(a_folder, b_folder, *, repeats, seed):
    a, b = read_scg_blocks(a_folder), read_scg_blocks(b_folder)
    if set(a) != set(b):
        raise ValueError("SCG block sets differ between the two models")
    blocks = sorted({key[1] for key in a})
    n = len(blocks)
    # [B, 3 seeds, 9, 9] for each model
    a_mat = np.array([[a[(s, blk)] for s in SCG_SEEDS] for blk in blocks], dtype=np.int64)
    b_mat = np.array([[b[(s, blk)] for s in SCG_SEEDS] for blk in blocks], dtype=np.int64)
    if not np.array_equal(a_mat.sum(-1), b_mat.sum(-1)):
        raise ValueError("SCG block supports differ between the two models")
    totals = np.stack((f1_components(a_mat), f1_components(b_mat)), axis=1)  # [B,2,3,3]
    flat = totals.reshape(n, -1)
    rng = np.random.default_rng(seed)

    def reduce_pair(grouped):
        # grouped: [K,2,3seeds,3] -> [K,2] mean over the three cloud seeds.
        # A block is only scored when all three seeds have forest-class support,
        # mirroring the forest_ok NA policy instead of silently partial-averaging.
        scores = reduce_f1(grouped)          # [K,2,3]
        ok = np.isfinite(scores).all(axis=-1)
        return np.where(ok, scores.mean(axis=-1), np.nan)

    point = float(100 * (reduce_pair(totals.sum(axis=0))[0] - reduce_pair(totals.sum(axis=0))[1]))
    values = []
    for start in range(0, repeats, 32):
        weights = rng.multinomial(n, np.full(n, 1 / n), size=min(32, repeats - start))
        grouped = (weights @ flat).reshape(-1, *totals.shape[1:])
        reduced = reduce_pair(grouped)
        values.append(100 * (reduced[:, 0] - reduced[:, 1]))
    delta = np.concatenate(values)
    delta = delta[np.isfinite(delta)]
    if not len(delta):
        raise ValueError("No supported SCG bootstrap estimate")
    return {"blocks": n, "results": {"SCG_block_F1": {
        "delta_pp": point, "ci95_pp": np.quantile(delta, [.025, .975]).tolist(),
        "valid_repeats": int(len(delta))}}}


def scg_mean(folder):
    summary = load_json(Path(folder) / "scg_interface_check.json")
    return summary["mean_forest_macro_f1_across_cloud_seeds"]


def scg_block_dir(root, group):
    """Locate the folder holding scg_block_summary.csv.

    Step 2C writes it natively next to the SCG interface receipt
    (``eval/SCG/<group>``); Step 2A/2B wrote it post hoc into
    ``eval/SCG_blocks/<group>``. Prefer the native location, else fall back.
    """
    native = Path(root) / "eval" / "SCG" / group
    if (native / "scg_block_summary.csv").is_file():
        return native
    legacy = Path(root) / "eval" / "SCG_blocks" / group
    if (legacy / "scg_block_summary.csv").is_file():
        return legacy
    raise FileNotFoundError(f"No scg_block_summary.csv under {native} or {legacy}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True, help="New seed root (step2c_seed<seed>)")
    p.add_argument("--groups", nargs="+", required=True)
    p.add_argument("--baseline-root", type=Path, required=True)
    p.add_argument("--baselines", nargs="+", required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--repeats", type=int, default=2000)
    p.add_argument("--seed", type=int, default=20261113)
    args = p.parse_args()

    base_summaries = {}
    for baseline in args.baselines:
        for name, rel in (("eval", "eval_summary.json"),):
            summary = load_json(args.baseline_root / "eval" / baseline / rel)
            check_provenance(summary, args.baseline_root / "eval" / baseline / rel)
            base_summaries[baseline] = summary

    report = {"split": "validation", "official_test_accessed": False,
              "unit": "1-degree block", "resampling": "paired percentile bootstrap",
              "repeats": args.repeats, "bootstrap_seed": args.seed,
              "baseline_root": str(args.baseline_root), "new_root": str(args.root),
              "val_manifest_sha256": VAL_SHA, "cloud_haze_v2_sha256": CLOUD_SHA,
              "comparisons": {}}
    for group in args.groups:
        new_summary_path = args.root / "eval" / group / "eval_summary.json"
        new_summary = load_json(new_summary_path)
        check_provenance(new_summary, new_summary_path)
        scg_folder = args.root / "eval" / "SCG" / group
        scg_path = scg_folder / "scg_interface_check.json"
        check_provenance(load_json(scg_path), scg_path)
        entry = {"group": group, "train_seed": new_summary["train_seed"],
                 "checkpoint_sha256": new_summary["checkpoint_sha256"],
                 "F_cloud": new_summary["F_cloud"],
                 "forest_macro_f1_by_scene": new_summary["forest_macro_f1_by_scene"],
                 "scg_mean_forest_macro_f1": scg_mean(scg_folder),
                 "vs": {}}
        for baseline in args.baselines:
            s0s3 = paired_bootstrap_s0s3(args.root / "eval" / group,
                                         args.baseline_root / "eval" / baseline,
                                         repeats=args.repeats, seed=args.seed)
            scg = paired_bootstrap_scg(scg_folder,
                                       scg_block_dir(args.baseline_root, baseline),
                                       repeats=args.repeats, seed=args.seed)
            entry["vs"][baseline] = {
                "contrast": f"{group}-{baseline}",
                "s0_s3_f_cloud": s0s3,
                "scg_block": scg,
                "baseline_F_cloud": base_summaries[baseline]["F_cloud"],
                "baseline_scg_mean": scg_mean(scg_block_dir(args.baseline_root, baseline)),
            }
        report["comparisons"][group] = entry

    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "pairing_2c_vs_baselines.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf8")

    rows = [("group", "baseline", "metric", "delta_pp", "ci_low_pp", "ci_high_pp")]
    for group, entry in report["comparisons"].items():
        for baseline, comp in entry["vs"].items():
            for metric, value in comp["s0_s3_f_cloud"]["results"].items():
                rows.append((group, baseline, metric, value["delta_pp"],
                             value["ci95_pp"][0], value["ci95_pp"][1]))
            for metric, value in comp["scg_block"]["results"].items():
                rows.append((group, baseline, metric, value["delta_pp"],
                             value["ci95_pp"][0], value["ci95_pp"][1]))
    with (args.output / "pairing_2c_vs_baselines.csv").open("w", encoding="utf8", newline="") as fh:
        writer = csv.writer(fh)
        for row in rows:
            writer.writerow([round(v, 6) if isinstance(v, float) else v for v in row])
    print(json.dumps({"groups": args.groups, "baselines": args.baselines,
                      "rows": len(rows) - 1, "output": str(args.output)}))


if __name__ == "__main__":
    main()
