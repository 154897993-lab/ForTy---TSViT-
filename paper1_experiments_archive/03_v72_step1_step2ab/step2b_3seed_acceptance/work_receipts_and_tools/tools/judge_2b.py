"""Frozen Step 2B decision-rule judge.

Reads native validation artifacts only (no inference). Applies the pre-registered
four rules to the three training seeds (20261113/14/15):

R1  mean CAC-DualSup F_cloud delta >= +0.75 pp AND joint 3-seed paired
    spatial-block bootstrap 95% CI lower bound > 0
R2  per-seed F_cloud delta > 0 for 3/3 seeds
R3  mean (DualSup S0 - CAC S0) <= +0.50 pp
R4  mean (CAC SCG - DualSup SCG) > 0

Bootstrap: paired percentile, unit = 1-degree block, 2000 repeats,
joint block draws across seeds for the 3-seed mean (frozen seed 20261202).
Per-seed CIs are reported with the official 2A bootstrap seed 20261113.

Usage:
  python judge_2b.py --inputs inputs.json --output OUT_DIR
inputs.json:
  {"seeds": {"20261113": {"cac": ".../eval/CAC", "dualsup": ".../eval/DualSup",
                          "cac_scg": ".../eval/SCG/CAC/scg_interface_check.json",
                          "dualsup_scg": ".../eval/SCG/DualSup/scg_interface_check.json"}, ...}}
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

RULE_VERSION = "1.0"
SEEDS = ("20261113", "20261114", "20261115")
REPEATS = 2000
JOINT_SEED = 20261202
PER_SEED_SEED = 20261113
SCENARIOS = (("S0", None),) + tuple((f"S{i}", seed) for i in (1, 2, 3) for seed in (20261201, 20261202, 20261203))
SCENARIO_KEYS = tuple("S0" if c is None else f"{s}:{c}" for s, c in SCENARIOS)


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf8"))


def across_seeds(values):
    values = np.asarray(values, dtype=np.float64)
    return np.stack([values[..., 0],
                     *[np.mean(values[..., i:i + 3], axis=-1) for i in (1, 4, 7)],
                     np.mean(values[..., 1:], axis=-1)], axis=-1)


def f1_components(matrices):
    diag = np.diagonal(matrices, axis1=-2, axis2=-1)[..., 1:4]
    support = matrices.sum(-1)[..., 1:4]
    predictions = matrices.sum(-2)[..., 1:4]
    return np.stack((diag, support, predictions), axis=-1)


def reduce_f1(components):
    tp, true, predicted = (components[..., i] for i in range(3))
    scores = np.divide(2 * tp, true + predicted, out=np.zeros_like(tp, dtype=float), where=true + predicted > 0)
    return across_seeds(np.where((true > 0).all(-1), scores.mean(axis=-1), np.nan))


def check_summary(summary, where):
    if summary.get("split") != "validation" or summary.get("official_test_accessed") is not False:
        raise SystemExit(f"{where}: not a sealed validation summary")
    if summary.get("generator") != "cloud_haze_v2":
        raise SystemExit(f"{where}: wrong generator")
    if list(summary.get("eval_cloud_seeds", [])) != [20261201, 20261202, 20261203]:
        raise SystemExit(f"{where}: unexpected eval cloud seeds")
    if summary.get("val_manifest_sha256") != "9e9f41aa8b3777654bf44f20ea3abecd3e509706541ea4ed33e8caef7ed24ac3":
        raise SystemExit(f"{where}: unexpected validation manifest")
    if len(summary.get("scenarios", {})) != 10:
        raise SystemExit(f"{where}: expected 10 scenarios")


def read_block_eval(folder):
    folder = Path(folder)
    summary = load_json(folder / "eval_summary.json")
    check_summary(summary, str(folder))
    by_block, block_ids = {}, set()
    with (folder / "block_confusions.csv").open(encoding="utf8", newline="") as fh:
        for row in csv.DictReader(fh):
            seed = int(row["cloud_seed"]) if row["cloud_seed"] else None
            key = (row["block_id"], (row["scene"], seed))
            matrix = np.asarray(json.loads(row["confusion"]))
            if (key[1] not in SCENARIOS or matrix.shape != (9, 9) or np.any(matrix < 0)
                    or matrix[0].sum() != 0 or matrix[:, 0].sum() != 0 or key in by_block):
                raise SystemExit(f"{folder}: invalid confusion row {key}")
            by_block[key] = matrix
            block_ids.add(row["block_id"])
    blocks = sorted(block_ids)
    if len(blocks) < 2 or len(by_block) != len(blocks) * len(SCENARIOS):
        raise SystemExit(f"{folder}: incomplete block grid")
    matrices = np.array([[by_block[block, scene] for scene in SCENARIOS] for block in blocks])
    for idx, scene in enumerate(SCENARIOS):
        if not np.array_equal(matrices[:, idx].sum(0), summary["scenarios"][SCENARIO_KEYS[idx]]["confusion"]):
            raise SystemExit(f"{folder}: block totals differ for {scene}")
    return summary, blocks, matrices


def check_pair(cac_summary, dual_summary, where):
    for field in ("generator", "train_seed", "val_manifest_sha256", "norm_stats_sha256",
                  "cloud_haze_v2_sha256", "eval_cloud_seeds", "alpha_op", "target_coverage"):
        if cac_summary[field] != dual_summary[field]:
            raise SystemExit(f"{where}: pairing field {field} differs")
    for field in ("git_commit", "train_manifest_sha256", "monitor_val_manifest_sha256",
                  "select_val_manifest_sha256", "initial_trunk_sha256", "initial_head_sha256", "training_config"):
        if cac_summary["training_provenance"].get(field) != dual_summary["training_provenance"].get(field):
            raise SystemExit(f"{where}: training provenance {field} differs")


def bootstrap_seed_metrics(cac_blocks, dual_blocks, *, seed, repeats):
    if not np.array_equal(cac_blocks.sum(-1), dual_blocks.sum(-1)):
        raise SystemExit("target supports differ")
    nblocks = len(cac_blocks)
    totals = np.stack((f1_components(cac_blocks), f1_components(dual_blocks)), axis=1).astype(np.float64)
    flat = totals.reshape(nblocks, -1)
    rng = np.random.default_rng(seed)
    values = []
    for start in range(0, repeats, 32):
        weights = rng.multinomial(nblocks, np.full(nblocks, 1 / nblocks), size=min(32, repeats - start))
        grouped = (weights @ flat).reshape(-1, *totals.shape[1:])
        reduced = reduce_f1(grouped)
        values.append(100 * (reduced[:, 0] - reduced[:, 1]))
    delta = np.concatenate(values)
    point = np.diff(reduce_f1(totals.sum(axis=0)), axis=0)[0] * -100
    out = {}
    for i, name in enumerate(("S0", "S1", "S2", "S3", "F_cloud")):
        good = delta[:, i][np.isfinite(delta[:, i])]
        if not len(good) or not np.isfinite(point[i]):
            raise SystemExit(f"No supported bootstrap estimate for {name}")
        out[name] = {"delta_pp": float(point[i]),
                     "ci95_pp": np.quantile(good, [.025, .975]).tolist(),
                     "valid_repeats": len(good)}
    return out


def joint_mean_ci(cac_by_seed, dual_by_seed, *, seed, repeats):
    """Joint block bootstrap for the 3-seed mean F_cloud delta (pp)."""
    block_ids = sorted(next(iter(cac_by_seed.values()))[0])
    for seed_key in SEEDS:
        if sorted(cac_by_seed[seed_key][0]) != block_ids or sorted(dual_by_seed[seed_key][0]) != block_ids:
            raise SystemExit("block ids differ across seeds")
    nblocks = len(block_ids)
    per_seed_totals = []
    for seed_key in SEEDS:
        cac_blocks, dual_blocks = cac_by_seed[seed_key][1], dual_by_seed[seed_key][1]
        if not np.array_equal(cac_blocks.sum(-1), dual_blocks.sum(-1)):
            raise SystemExit("target supports differ")
        per_seed_totals.append(np.stack((f1_components(cac_blocks), f1_components(dual_blocks)), axis=1).astype(np.float64))
    rng = np.random.default_rng(seed)
    mean_values = []
    for start in range(0, repeats, 32):
        size = min(32, repeats - start)
        weights = rng.multinomial(nblocks, np.full(nblocks, 1 / nblocks), size=size)
        deltas = []
        for totals in per_seed_totals:
            flat = totals.reshape(nblocks, -1)
            grouped = (weights @ flat).reshape(size, *totals.shape[1:])
            reduced = reduce_f1(grouped)
            deltas.append(100 * (reduced[:, 0, 4] - reduced[:, 1, 4]))
        mean_values.append(np.mean(np.stack(deltas, axis=0), axis=0))
    values = np.concatenate(mean_values)
    good = values[np.isfinite(values)]
    if not len(good):
        raise SystemExit("No joint bootstrap estimate")
    return np.quantile(good, [.025, .975]).tolist(), len(good)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=REPEATS)
    parser.add_argument("--joint-seed", type=int, default=JOINT_SEED)
    args = parser.parse_args()
    config = load_json(args.inputs)
    seeds_cfg = config.get("seeds", {})
    if tuple(seeds_cfg) != SEEDS:
        raise SystemExit(f"inputs must contain exactly seeds {SEEDS}; got {tuple(seeds_cfg)}")
    per_seed, cac_by_seed, dual_by_seed, inputs = {}, {}, {}, {}
    reference = None
    for seed_key in SEEDS:
        cfg = seeds_cfg[seed_key]
        cac_summary, cac_blocks_ids, cac_blocks = read_block_eval(cfg["cac"])
        dual_summary, dual_blocks_ids, dual_blocks = read_block_eval(cfg["dualsup"])
        if cac_blocks_ids != dual_blocks_ids:
            raise SystemExit(f"{seed_key}: block ids differ between CAC and DualSup")
        if str(cac_summary["train_seed"]) != seed_key:
            raise SystemExit(f"{seed_key}: CAC summary train_seed={cac_summary['train_seed']}")
        if str(dual_summary["train_seed"]) != seed_key:
            raise SystemExit(f"{seed_key}: DualSup summary train_seed={dual_summary['train_seed']}")
        check_pair(cac_summary, dual_summary, seed_key)
        if reference is None:
            reference = {
                "git_commit": cac_summary["training_provenance"]["git_commit"],
                "train_manifest_sha256": cac_summary["training_provenance"]["train_manifest_sha256"],
                "monitor_val_manifest_sha256": cac_summary["training_provenance"]["monitor_val_manifest_sha256"],
                "select_val_manifest_sha256": cac_summary["training_provenance"]["select_val_manifest_sha256"],
                "training_config": cac_summary["training_provenance"]["training_config"],
                "val_manifest_sha256": cac_summary["val_manifest_sha256"],
                "norm_stats_sha256": cac_summary["norm_stats_sha256"],
                "cloud_haze_v2_sha256": cac_summary["cloud_haze_v2_sha256"],
                "generator": cac_summary["generator"],
                "eval_cloud_seeds": cac_summary["eval_cloud_seeds"],
                "alpha_op": cac_summary["alpha_op"],
                "target_coverage": cac_summary["target_coverage"],
            }
        else:
            for field, expected in reference.items():
                got = (cac_summary["training_provenance"].get(field) if field in
                       ("git_commit", "train_manifest_sha256", "monitor_val_manifest_sha256",
                        "select_val_manifest_sha256", "training_config") else cac_summary.get(field))
                if got != expected:
                    raise SystemExit(f"{seed_key}: cross-seed provenance {field} differs")
        boot = bootstrap_seed_metrics(cac_blocks, dual_blocks, seed=PER_SEED_SEED, repeats=args.repeats)
        point = np.diff(reduce_f1(np.stack((f1_components(cac_blocks), f1_components(dual_blocks)), axis=1).sum(axis=0)), axis=0)[0] * -100
        f_cloud_summary = 100 * (cac_summary["F_cloud"] - dual_summary["F_cloud"])
        s0_summary = 100 * (cac_summary["scenarios"]["S0"]["forest_macro_f1"]
                            - dual_summary["scenarios"]["S0"]["forest_macro_f1"])
        if abs(f_cloud_summary - boot["F_cloud"]["delta_pp"]) > 1e-6 or abs(f_cloud_summary - point[4]) > 1e-6:
            raise SystemExit(f"{seed_key}: bootstrap F_cloud point does not match summary")
        if abs(s0_summary - boot["S0"]["delta_pp"]) > 1e-6 or abs(s0_summary - point[0]) > 1e-6:
            raise SystemExit(f"{seed_key}: bootstrap S0 point does not match summary")
        cac_scg = load_json(cfg["cac_scg"])
        dual_scg = load_json(cfg["dualsup_scg"])
        for field in ("generator", "train_seed", "val_manifest_sha256", "norm_stats_sha256",
                      "cloud_haze_v2_sha256", "zero_finetuning", "passed"):
            if cac_scg[field] != dual_scg[field]:
                raise SystemExit(f"{seed_key}: SCG pairing field {field} differs")
        if str(cac_scg["train_seed"]) != seed_key:
            raise SystemExit(f"{seed_key}: SCG train_seed mismatch")
        scg_delta = 100 * (cac_scg["mean_forest_macro_f1_across_cloud_seeds"]
                          - dual_scg["mean_forest_macro_f1_across_cloud_seeds"])
        per_seed[seed_key] = {
            "F_cloud": {"cac": cac_summary["F_cloud"], "dualsup": dual_summary["F_cloud"],
                        "delta_pp": f_cloud_summary, "paired_bootstrap": boot["F_cloud"]},
            "S0": {"cac": cac_summary["scenarios"]["S0"]["forest_macro_f1"],
                   "dualsup": dual_summary["scenarios"]["S0"]["forest_macro_f1"],
                   "delta_pp": s0_summary, "paired_bootstrap": boot["S0"]},
            "S1": boot["S1"], "S2": boot["S2"], "S3": boot["S3"],
            "SCG": {"cac": cac_scg["mean_forest_macro_f1_across_cloud_seeds"],
                    "dualsup": dual_scg["mean_forest_macro_f1_across_cloud_seeds"],
                    "delta_pp": scg_delta},
        }
        cac_by_seed[seed_key] = (cac_blocks_ids, cac_blocks)
        dual_by_seed[seed_key] = (dual_blocks_ids, dual_blocks)
        inputs[seed_key] = {
            "cac_eval_summary": {"path": str(cfg["cac"] / "eval_summary.json"),
                                 "sha256": sha256(Path(cfg["cac"]) / "eval_summary.json")},
            "cac_block_confusions": {"path": str(cfg["cac"] / "block_confusions.csv"),
                                     "sha256": sha256(Path(cfg["cac"]) / "block_confusions.csv")},
            "dualsup_eval_summary": {"path": str(cfg["dualsup"] / "eval_summary.json"),
                                     "sha256": sha256(Path(cfg["dualsup"]) / "eval_summary.json")},
            "dualsup_block_confusions": {"path": str(cfg["dualsup"] / "block_confusions.csv"),
                                         "sha256": sha256(Path(cfg["dualsup"]) / "block_confusions.csv")},
            "cac_scg": {"path": str(cfg["cac_scg"]), "sha256": sha256(cfg["cac_scg"])},
            "dualsup_scg": {"path": str(cfg["dualsup_scg"]), "sha256": sha256(cfg["dualsup_scg"])},
        }
    mean_f = float(np.mean([per_seed[s]["F_cloud"]["delta_pp"] for s in SEEDS]))
    joint_ci, joint_valid = joint_mean_ci(cac_by_seed, dual_by_seed, seed=args.joint_seed, repeats=args.repeats)
    mean_drop = float(np.mean([-per_seed[s]["S0"]["delta_pp"] for s in SEEDS]))
    mean_scg = float(np.mean([per_seed[s]["SCG"]["delta_pp"] for s in SEEDS]))
    checks = {
        "R1_effect_and_ci": {
            "pass": bool(mean_f >= 0.75 and joint_ci[0] > 0.0),
            "mean_f_cloud_delta_pp": mean_f,
            "threshold_pp": 0.75,
            "joint_ci95_pp": joint_ci,
            "joint_ci_valid_repeats": joint_valid,
            "ci_lower_gt_zero": bool(joint_ci[0] > 0.0),
        },
        "R2_three_of_three": {
            "pass": bool(all(per_seed[s]["F_cloud"]["delta_pp"] > 0.0 for s in SEEDS)),
            "per_seed_delta_pp": {s: per_seed[s]["F_cloud"]["delta_pp"] for s in SEEDS},
        },
        "R3_s0_tradeoff": {
            "pass": bool(mean_drop <= 0.50),
            "mean_s0_drop_pp": mean_drop,
            "threshold_pp": 0.50,
        },
        "R4_second_generator": {
            "pass": bool(mean_scg > 0.0),
            "mean_scg_delta_pp": mean_scg,
        },
    }
    verdict = "PASS" if all(v["pass"] for v in checks.values()) else "FAIL"
    result = {
        "rule_version": RULE_VERSION,
        "decision": verdict,
        "seeds": list(SEEDS),
        "bootstrap": {"unit": "1-degree block", "resampling": "paired percentile",
                      "repeats": args.repeats, "joint_seed": args.joint_seed,
                      "per_seed_seed": PER_SEED_SEED},
        "per_seed": per_seed,
        "mean": {"f_cloud_delta_pp": mean_f, "joint_ci95_pp": joint_ci,
                 "s0_drop_pp": mean_drop, "scg_delta_pp": mean_scg},
        "checks": checks,
        "inputs": inputs,
        "official_test_accessed": False,
        "note": "Frozen rules: all four checks must pass. No post-hoc changes.",
    }
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "step2b_decision.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=1) + "\n", encoding="utf8")
    lines = [f"# Step 2B 判定结果（规则 v{RULE_VERSION}）", "",
             f"**结论：{verdict}**", "",
             "| 规则 | 数值 | 通过 |", "| --- | ---: | :---: |",
             f"| R1 平均 F_cloud ≥ +0.75 且联合 CI 下界 > 0 | {mean_f:+.3f} pp, CI [{joint_ci[0]:+.3f}, {joint_ci[1]:+.3f}] | {'✅' if checks['R1_effect_and_ci']['pass'] else '❌'} |",
             f"| R2 3/3 种子同向 | {', '.join(f'{s}:{per_seed[s]['F_cloud']['delta_pp']:+.3f}' for s in SEEDS)} pp | {'✅' if checks['R2_three_of_three']['pass'] else '❌'} |",
             f"| R3 平均 S0 降幅 ≤ 0.50 | {mean_drop:+.3f} pp | {'✅' if checks['R3_s0_tradeoff']['pass'] else '❌'} |",
             f"| R4 平均 SCG 增益 > 0 | {mean_scg:+.3f} pp | {'✅' if checks['R4_second_generator']['pass'] else '❌'} |",
             "", "官方 test 全程封存。规则在 2B 结果前冻结；本文件由 `judge_2b.py` 自动生成。"]
    (args.output / "step2b_decision.md").write_text("\n".join(lines) + "\n", encoding="utf8")
    print(json.dumps({"decision": verdict, "mean": result["mean"], "checks": {k: v["pass"] for k, v in checks.items()}}))


if __name__ == "__main__":
    main()
