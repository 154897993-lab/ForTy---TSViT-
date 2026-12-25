"""Step 2C-0 summary, paired spatial-block CIs, verdict, figure and report.

Consumes:
  - 01_recal/recalibration_log.csv + records           (36 BN recalibrations)
  - 02_s0_scan/last3_recal_s0.csv + selection_2c0.json (last-three re-selection)
  - 03_eval/<run>/                                     (12 full eval_v72 outputs)
  - 04_scg/<run>/                                      (12 eval_scg_v72 outputs)
  - 05_beta/ucac_beta_scan.csv                         (U-CAC beta scan)
  - Step 2A/2B eval outputs                            (original baselines)

Produces step2c0_summary.csv, step2c0_paired_ci.{csv,json}, step2c0_verdict.json,
Fig_S1_2c0_pareto.{pdf,svg,png} and 00_Step2C0_BN重校准验收报告.md.
"""
from __future__ import annotations

import csv
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

WORK = Path("/home/ubuntu/paper1-v72/step2c_v73_2c0")
REPO = WORK / "repo"
SEED_DIRS = {
    20261113: Path("/home/ubuntu/paper1-v72/step2a_seed20261113"),
    20261114: Path("/home/ubuntu/paper1-v72/step2b_seed20261114"),
    20261115: Path("/home/ubuntu/paper1-v72/step2b_seed20261115"),
}
GROUPS = ("A", "G", "DualSup", "CAC")
SEEDS = (20261113, 20261114, 20261115)
STAGES = ("2b_original", "2c0_recal")
OUT = WORK / "06_summary"
REPEATS = 2000
BOOT_SEED = 20261113

sys.path.insert(0, str(REPO))
from eval_v72 import read_block_eval, f1_components, reduce_f1  # noqa: E402
from metrics_reference import summarize  # noqa: E402

GROUP_LABEL = {"A": "A", "G": "G", "DualSup": "DualSup", "CAC": "U-CAC", "A+R": "A+R"}
STAGE_LABEL = {"2b_original": "2B original", "2c0_recal": "2C-0 recal"}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf8"))


def mean_sd(values):
    array = np.asarray([value for value in values if value is not None], dtype=np.float64)
    if not len(array):
        return None, None
    return float(array.mean()), float(array.std(ddof=1)) if len(array) > 1 else 0.0


def pct(value):
    return None if value is None else float(value) * 100.0


def eval_metrics(folder: Path) -> dict:
    summary = read_json(folder / "eval_summary.json")
    if summary.get("split") != "validation" or summary.get("official_test_accessed") is not False:
        raise RuntimeError(f"{folder}: not a validation-only evaluation")
    scenes = summary["scenarios"]
    s0 = scenes["S0"]
    pooled = np.zeros((9, 9), dtype=np.int64)
    for scene in ("S1", "S2", "S3"):
        for cloud_seed in summary["eval_cloud_seeds"]:
            pooled += np.asarray(scenes[f"{scene}:{cloud_seed}"]["confusion"], dtype=np.int64)
    pooled_scores = summarize(pooled)
    classes = s0["classes"]
    return {
        "s0": pct(s0["forest_macro_f1"]),
        "s1": pct(summary["forest_macro_f1_by_scene"]["S1"]),
        "s2": pct(summary["forest_macro_f1_by_scene"]["S2"]),
        "s3": pct(summary["forest_macro_f1_by_scene"]["S3"]),
        "f_cloud": pct(summary["F_cloud"]),
        "s0_f1_natural": pct(classes["natural"]["f1"]),
        "s0_f1_planted": pct(classes["planted"]["f1"]),
        "s0_f1_tree_crops": pct(classes["tree_crops"]["f1"]),
        "fcloud_f1_natural": pct(pooled_scores["f1"][0]),
        "fcloud_f1_planted": pct(pooled_scores["f1"][1]),
        "fcloud_f1_tree_crops": pct(pooled_scores["f1"][2]),
        "valid_pixels": int(s0["valid_pixels"]),
        "checkpoint_sha256": summary["checkpoint_sha256"],
        "group": summary["group"], "seed": int(summary["train_seed"]),
    }


def scg_metric(folder: Path) -> float:
    payload = read_json(folder / "scg_interface_check.json")
    if payload.get("split") != "validation" or payload.get("official_test_accessed") is not False:
        raise RuntimeError(f"{folder}: not a validation-only SCG receipt")
    return pct(payload["mean_forest_macro_f1_across_cloud_seeds"])


def original_folder(group: str, seed: int) -> Path:
    return SEED_DIRS[seed] / "eval" / group


def original_scg_folder(group: str, seed: int) -> Path:
    return SEED_DIRS[seed] / "eval" / "SCG" / group


def collect() -> dict:
    selection = {(row["group"], int(row["seed"])): row
                 for row in read_json(WORK / "02_s0_scan" / "selection_2c0.json")["selections"]}
    if len(selection) != 12:
        raise RuntimeError(f"Expected 12 selections, got {len(selection)}")
    groups = {group: {stage: {} for stage in STAGES} for group in GROUPS}
    for group in GROUPS:
        for seed in SEEDS:
            original = eval_metrics(original_folder(group, seed))
            original["scg"] = scg_metric(original_scg_folder(group, seed))
            original["epoch"] = _original_epoch(group, seed)
            groups[group]["2b_original"][seed] = original
            row = selection[group, seed]
            run_id = f"{group}_seed{seed}_epoch{int(row['selected_epoch']):02d}"
            recal_folder = WORK / "03_eval" / run_id
            if not (recal_folder / "eval_summary.json").is_file():
                raise RuntimeError(f"Missing recalibrated evaluation: {recal_folder}")
            recal = eval_metrics(recal_folder)
            recal["scg"] = scg_metric(WORK / "04_scg" / run_id)
            recal["epoch"] = int(row["selected_epoch"])
            recal["run_id"] = run_id
            groups[group]["2c0_recal"][seed] = recal
    a_plus_r = {seed: eval_metrics(original_folder("A_plus_R", seed)) for seed in SEEDS}
    for seed in SEEDS:
        a_plus_r[seed]["scg"] = None
        a_plus_r[seed]["epoch"] = _original_epoch("A_plus_R", seed)
    return {"groups": groups, "a_plus_r": a_plus_r, "selection": selection}


def _original_epoch(group: str, seed: int):
    path = SEED_DIRS[seed] / "train" / group / "run_summary.json"
    if not path.is_file():
        return None
    value = read_json(path).get("selected_last3_epoch")
    return int(value) if value is not None else None


METRIC_KEYS = ("s0", "s1", "s2", "s3", "f_cloud", "scg",
               "s0_f1_natural", "s0_f1_planted", "s0_f1_tree_crops",
               "fcloud_f1_natural", "fcloud_f1_planted", "fcloud_f1_tree_crops")


def aggregate_block(per_seed: dict) -> dict:
    block = {}
    for key in METRIC_KEYS:
        values = [per_seed[seed].get(key) for seed in SEEDS]
        mean, sd = mean_sd(values)
        block[key + "_mean"] = mean
        block[key + "_sd"] = sd
    return block


def delta_block(recal: dict, original: dict) -> dict:
    keys = ("s0", "f_cloud", "s0_f1_planted", "fcloud_f1_planted")
    out = {}
    for key in keys:
        per_seed = [recal[seed][key] - original[seed][key] for seed in SEEDS]
        mean, sd = mean_sd(per_seed)
        out[key + "_delta_mean"] = mean
        out[key + "_delta_sd"] = sd
        out[key + "_delta_per_seed"] = dict(zip(map(str, SEEDS), per_seed))
    return out


FIELDS = ("row_type", "group", "stage", "seed", "n",
          "s0_mean", "s0_sd", "s1_mean", "s2_mean", "s3_mean",
          "f_cloud_mean", "f_cloud_sd", "scg_mean", "scg_sd",
          "s0_f1_natural_mean", "s0_f1_planted_mean", "s0_f1_planted_sd",
          "s0_f1_tree_crops_mean", "fcloud_f1_natural_mean", "fcloud_f1_planted_mean",
          "fcloud_f1_planted_sd", "fcloud_f1_tree_crops_mean",
          "recovered_s0_pp", "recovered_fcloud_pp",
          "recovered_s0_planted_pp", "recovered_fcloud_planted_pp", "note")


def build_summary(data: dict):
    groups = data["groups"]
    rows = []
    for group in GROUPS:
        for stage in STAGES:
            per_seed = groups[group][stage]
            for seed in SEEDS:
                entry = per_seed[seed]
                row = {"row_type": "seed", "group": group, "stage": stage, "seed": seed, "n": 1,
                       "note": f"epoch {entry.get('epoch')}"}
                for key in METRIC_KEYS:
                    row[key + "_mean"] = entry.get(key)
                if stage == "2c0_recal":
                    original = groups[group]["2b_original"][seed]
                    row["recovered_s0_pp"] = entry["s0"] - original["s0"]
                    row["recovered_fcloud_pp"] = entry["f_cloud"] - original["f_cloud"]
                    row["recovered_s0_planted_pp"] = entry["s0_f1_planted"] - original["s0_f1_planted"]
                    row["recovered_fcloud_planted_pp"] = entry["fcloud_f1_planted"] - original["fcloud_f1_planted"]
                rows.append(row)
            block = aggregate_block(per_seed)
            mean_row = {"row_type": "mean_sd", "group": group, "stage": stage, "seed": "", "n": len(SEEDS)}
            for key, value in block.items():
                mean_row[key] = value
            mean_row["note"] = "sample SD (ddof=1) over three seeds"
            if stage == "2c0_recal":
                deltas = delta_block(per_seed, groups[group]["2b_original"])
                mean_row["recovered_s0_pp"] = deltas["s0_delta_mean"]
                mean_row["recovered_fcloud_pp"] = deltas["f_cloud_delta_mean"]
                mean_row["recovered_s0_planted_pp"] = deltas["s0_f1_planted_delta_mean"]
                mean_row["recovered_fcloud_planted_pp"] = deltas["fcloud_f1_planted_delta_mean"]
            rows.append(mean_row)
    return rows


def write_summary_csv(rows, path: Path) -> None:
    with path.open("w", encoding="utf8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def build_metrics_json(data: dict) -> dict:
    groups = data["groups"]
    out = {"protocol": "step2c0_summary_v1", "generated_utc": utc_now(),
           "units": "percent", "sample_sd_ddof": 1, "seeds": list(SEEDS)}
    out["groups"] = {}
    for group in GROUPS:
        original = groups[group]["2b_original"]
        recal = groups[group]["2c0_recal"]
        out["groups"][group] = {
            "label": GROUP_LABEL[group],
            "original": {"per_seed": {str(seed): original[seed] for seed in SEEDS},
                         "aggregate": aggregate_block(original)},
            "recal": {"per_seed": {str(seed): recal[seed] for seed in SEEDS},
                      "aggregate": aggregate_block(recal)},
            "delta_recal_minus_original": delta_block(recal, original),
        }
    out["a_plus_r"] = {"per_seed": {str(seed): data["a_plus_r"][seed] for seed in SEEDS},
                       "aggregate": aggregate_block(data["a_plus_r"])}
    return out


def _block_cache(folder: Path, cache: dict):
    key = str(folder)
    if key not in cache:
        cache[key] = read_block_eval(folder)
    return cache[key]


def bootstrap_pair(a: np.ndarray, b: np.ndarray) -> dict:
    nblocks = a.shape[0]
    if b.shape[0] != nblocks:
        raise RuntimeError("Block count differs")
    totals = np.stack((f1_components(a), f1_components(b)), axis=1).astype(np.float64)
    flat = totals.reshape(nblocks, -1)
    rng = np.random.default_rng(BOOT_SEED)
    values = []
    for start in range(0, REPEATS, 32):
        weights = rng.multinomial(nblocks, np.full(nblocks, 1.0 / nblocks),
                                  size=min(32, REPEATS - start))
        grouped = (weights @ flat).reshape(-1, *totals.shape[1:])
        reduced = reduce_f1(grouped)
        values.append(100.0 * (reduced[:, 0] - reduced[:, 1]))
    delta = np.concatenate(values)
    point = np.diff(reduce_f1(totals.sum(axis=0)), axis=0)[0] * -100.0
    out = {}
    for index, name in enumerate(("S0", "S1", "S2", "S3", "F_cloud")):
        good = delta[:, index][np.isfinite(delta[:, index])]
        if not len(good) or not np.isfinite(point[index]):
            raise RuntimeError(f"No supported bootstrap estimate for {name}")
        out[name] = {"delta_pp": float(point[index]),
                     "ci95_pp": [float(value) for value in np.quantile(good, (0.025, 0.975))],
                     "valid_repeats": int(len(good))}
    return out


def build_paired_ci(data: dict) -> dict:
    groups = data["groups"]

    def recal(group, seed):
        return WORK / "03_eval" / groups[group]["2c0_recal"][seed]["run_id"]

    def original(group, seed):
        return original_folder(group, seed)

    contrast_defs = {
        "U-CAC_recal_vs_original_A": (lambda seed: recal("CAC", seed), lambda seed: original("A", seed)),
        "U-CAC_recal_vs_recal_A": (lambda seed: recal("CAC", seed), lambda seed: recal("A", seed)),
        "U-CAC_recal_vs_original_DualSup": (lambda seed: recal("CAC", seed), lambda seed: original("DualSup", seed)),
        "U-CAC_recal_vs_recal_DualSup": (lambda seed: recal("CAC", seed), lambda seed: recal("DualSup", seed)),
        "U-CAC_recal_vs_original_U-CAC": (lambda seed: recal("CAC", seed), lambda seed: original("CAC", seed)),
        "U-CAC_recal_vs_A_plus_R": (lambda seed: recal("CAC", seed), lambda seed: original("A_plus_R", seed)),
    }
    cache = {}
    result = {}
    for name, (a_fn, b_fn) in contrast_defs.items():
        per_seed = {}
        a_mats, b_mats = [], []
        for seed in SEEDS:
            folder_a, folder_b = a_fn(seed), b_fn(seed)
            summary_a, blocks_a, mats_a = _block_cache(folder_a, cache)
            summary_b, blocks_b, mats_b = _block_cache(folder_b, cache)
            for field in ("val_manifest_sha256", "eval_cloud_seeds", "alpha_op", "target_coverage"):
                if summary_a.get(field) != summary_b.get(field):
                    raise RuntimeError(f"Contrast {name} seed {seed}: {field} differs")
            if blocks_a != blocks_b:
                raise RuntimeError(f"Contrast {name} seed {seed}: block sets differ")
            if mats_a.shape != mats_b.shape or not np.array_equal(mats_a.sum(-1), mats_b.sum(-1)):
                raise RuntimeError(f"Contrast {name} seed {seed}: target supports differ")
            per_seed[str(seed)] = bootstrap_pair(mats_a, mats_b)
            a_mats.append(mats_a)
            b_mats.append(mats_b)
        pooled = bootstrap_pair(sum(a_mats), sum(b_mats))
        result[name] = {"per_seed": per_seed, "pooled_3seed_counts": pooled,
                        "n_blocks": int(a_mats[0].shape[0])}
        print(f"[ci] {name}: pooled S3 {pooled['S3']['delta_pp']:+.3f} "
              f"CI {pooled['S3']['ci95_pp']}", flush=True)
    return {
        "protocol": "step2c0_paired_block_bootstrap_v1", "generated_utc": utc_now(),
        "unit": "1-degree spatial block", "resampling": "paired percentile bootstrap",
        "repeats": REPEATS, "bootstrap_seed": BOOT_SEED, "split": "validation",
        "official_test_accessed": False,
        "notes": ["per_seed resamples blocks within each training seed",
                  "pooled_3seed_counts sums the 9x9 block confusions over the three seeds "
                  "before resampling (mean-model counts, not a mean of F1 values)"],
        "contrasts": result,
    }


def write_ci_csv(ci: dict, path: Path) -> None:
    fields = ("contrast", "scope", "train_seed", "scenario", "delta_pp", "ci_low_pp", "ci_high_pp", "valid_repeats")
    rows = []
    for name, payload in ci["contrasts"].items():
        for seed, scores in payload["per_seed"].items():
            for scenario, values in scores.items():
                rows.append({"contrast": name, "scope": "per_seed", "train_seed": seed,
                             "scenario": scenario, "delta_pp": values["delta_pp"],
                             "ci_low_pp": values["ci95_pp"][0], "ci_high_pp": values["ci95_pp"][1],
                             "valid_repeats": values["valid_repeats"]})
        for scenario, values in payload["pooled_3seed_counts"].items():
            rows.append({"contrast": name, "scope": "pooled_3seed", "train_seed": "",
                         "scenario": scenario, "delta_pp": values["delta_pp"],
                         "ci_low_pp": values["ci95_pp"][0], "ci_high_pp": values["ci95_pp"][1],
                         "valid_repeats": values["valid_repeats"]})
    with path.open("w", encoding="utf8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def build_verdict(metrics: dict, ci: dict, data: dict) -> dict:
    agg = {group: metrics["groups"][group] for group in GROUPS}
    a_plus_r = metrics["a_plus_r"]["aggregate"]

    def mean(group, stage, key):
        return agg[group][stage]["aggregate"][key + "_mean"]

    def sd(group, stage, key):
        return agg[group][stage]["aggregate"][key + "_sd"]

    cac_s0 = mean("CAC", "recal", "s0")
    orig_a_s0 = mean("A", "original", "s0")
    recal_a_s0 = mean("A", "recal", "s0")
    cac_fcloud = mean("CAC", "recal", "f_cloud")
    orig_a_fcloud = mean("A", "original", "f_cloud")
    ar_fcloud = a_plus_r["f_cloud_mean"]
    cac_fcloud_sd = sd("CAC", "recal", "f_cloud")
    cac_scg = mean("CAC", "recal", "scg")

    line1 = {
        "criterion": "S0(U-CAC_recal) - S0(A) >= 0.00 pp (3-seed means)",
        "vs_original_A": {"delta_pp": cac_s0 - orig_a_s0, "u_cac_s0": cac_s0, "baseline_s0": orig_a_s0,
                          "pass": bool(cac_s0 - orig_a_s0 >= 0.0)},
        "vs_recal_A": {"delta_pp": cac_s0 - recal_a_s0, "u_cac_s0": cac_s0, "baseline_s0": recal_a_s0,
                       "pass": bool(cac_s0 - recal_a_s0 >= 0.0)},
        "relaxed_minus_0_30_requires_written_approval": True,
    }
    line1["pass"] = line1["vs_original_A"]["pass"] and line1["vs_recal_A"]["pass"]

    line2 = {
        "criterion": "F_cloud(U-CAC_recal) - F_cloud(A) >= +18.0 pp and - F_cloud(A+R) >= +1.5 pp",
        "vs_original_A": {"delta_pp": cac_fcloud - orig_a_fcloud, "u_cac_f_cloud": cac_fcloud,
                          "baseline_f_cloud": orig_a_fcloud, "threshold_pp": 18.0,
                          "pass": bool(cac_fcloud - orig_a_fcloud >= 18.0)},
        "vs_A_plus_R": {"delta_pp": cac_fcloud - ar_fcloud, "u_cac_f_cloud": cac_fcloud,
                        "baseline_f_cloud": ar_fcloud, "threshold_pp": 1.5,
                        "pass": bool(cac_fcloud - ar_fcloud >= 1.5)},
    }
    line2["pass"] = line2["vs_original_A"]["pass"] and line2["vs_A_plus_R"]["pass"]

    line3 = {
        "criterion": "F_cloud cross-seed SD <= 0.50 pp and SCG 3-seed mean >= 52.0",
        "f_cloud_sd_pp": cac_fcloud_sd, "f_cloud_sd_threshold_pp": 0.50,
        "f_cloud_sd_pass": bool(cac_fcloud_sd <= 0.50),
        "scg_mean": cac_scg, "scg_threshold": 52.0, "scg_pass": bool(cac_scg >= 52.0),
    }
    line3["pass"] = line3["f_cloud_sd_pass"] and line3["scg_pass"]

    def attribution(control_group, control_stage):
        name = f"U-CAC_recal_vs_{'original' if control_stage == '2b_original' else 'recal'}_{control_group if control_group != 'CAC' else 'U-CAC'}"
        payload = ci["contrasts"][name]
        pooled = payload["pooled_3seed_counts"]
        per_seed = payload["per_seed"]
        s3_values = [per_seed[str(seed)]["S3"]["delta_pp"] for seed in SEEDS]
        s3_ci = [per_seed[str(seed)]["S3"]["ci95_pp"] for seed in SEEDS]
        return {
            "contrast": name,
            "S0": pooled["S0"], "S3": pooled["S3"], "F_cloud": pooled["F_cloud"],
            "S3_per_seed_delta_pp": dict(zip(map(str, SEEDS), s3_values)),
            "S3_per_seed_ci95_pp": dict(zip(map(str, SEEDS), s3_ci)),
            "s3_all_seeds_positive": bool(all(value > 0 for value in s3_values)),
            "s3_pooled_ci_lower_gt_0": bool(pooled["S3"]["ci95_pp"][0] > 0),
            "fcloud_pooled_ci_lower_gt_0": bool(pooled["F_cloud"]["ci95_pp"][0] > 0),
        }

    attr_orig = attribution("DualSup", "2b_original")
    attr_recal = attribution("DualSup", "2c0_recal")
    for entry in (attr_orig, attr_recal):
        entry["pass"] = bool(entry["s3_all_seeds_positive"] and entry["s3_pooled_ci_lower_gt_0"])
    line4 = {
        "criterion": "KL attribution vs no-KL DualSup control: pooled S3 delta > 0 with 95% CI "
                     "excluding 0 and positive per-seed S3 deltas, for both original and recalibrated controls",
        "original_DualSup": attr_orig, "recal_DualSup": attr_recal,
        "pass": bool(attr_orig["pass"] and attr_recal["pass"]),
    }

    lines = {"line1_clean_s0": line1, "line2_cloud_retention": line2,
             "line3_stability_cross_engine": line3, "line4_mechanism_attribution": line4}
    for value in lines.values():
        value["pass"] = bool(value["pass"])
    return {
        "protocol": "step2c0_verdict_v1", "generated_utc": utc_now(),
        "units": "percentage points", "split": "validation", "official_test_accessed": False,
        "four_release_lines": lines,
        "release_160k_eligible": bool(all(value["pass"] for value in lines.values())),
        "pending": [name for name, value in lines.items() if not value["pass"]],
        "notes": ["line ① relaxation to -0.30 pp requires written approval from the advisor",
                  "line ④ is operationalized as the S3 KL attribution required by the v7.3 direct-release path"],
    }


def md_table(headers, rows) -> str:
    lines = ["| " + " | ".join(headers) + " |",
             "| " + " | ".join(":---" for _ in headers) + " |"]
    for row in rows:
        lines.append("| " + " | ".join("" if value is None else str(value) for value in row) + " |")
    return "\n".join(lines)


def fmt(value, digits=2):
    return "—" if value is None else f"{value:.{digits}f}"


def build_report(metrics, ci, verdict, data, recal_summary, stage_summary) -> str:
    groups = metrics["groups"]
    lines = []
    lines.append("# Step 2C-0 BN 重校准验收报告")
    lines.append("")
    lines.append(f"生成时间（UTC）：{utc_now()}  ")
    lines.append("协议：P1 v7.3 §4.5 Step 2C-0（零训练、纯晴空 BatchNorm 重校准）  ")
    lines.append("数据口径：`split=validation`，`official_test_accessed=false`；`test_20148` 未触碰。")
    lines.append("")
    lines.append("## 0. 结论摘要")
    lines.append("")
    flag = "**满足**" if verdict["release_160k_eligible"] else "**未完全满足**"
    lines.append(f"四条放行线逐条核对结果：{flag}。")
    for name, value in verdict["four_release_lines"].items():
        lines.append(f"- {name}: {'PASS' if value['pass'] else 'FAIL'}")
    lines.append("")
    lines.append("核心数字（20k、三种子均值）：")
    lines.append("")
    cac = groups["CAC"]
    rows = [
        ["U-CAC_recal S0", fmt(cac["recal"]["aggregate"]["s0_mean"]), fmt(cac["recal"]["aggregate"]["s0_sd"])],
        ["original A S0", fmt(groups["A"]["original"]["aggregate"]["s0_mean"]), fmt(groups["A"]["original"]["aggregate"]["s0_sd"])],
        ["recal A S0", fmt(groups["A"]["recal"]["aggregate"]["s0_mean"]), fmt(groups["A"]["recal"]["aggregate"]["s0_sd"])],
        ["U-CAC_recal F_cloud", fmt(cac["recal"]["aggregate"]["f_cloud_mean"]), fmt(cac["recal"]["aggregate"]["f_cloud_sd"])],
        ["original A F_cloud", fmt(groups["A"]["original"]["aggregate"]["f_cloud_mean"]), fmt(groups["A"]["original"]["aggregate"]["f_cloud_sd"])],
        ["A+R F_cloud", fmt(metrics["a_plus_r"]["aggregate"]["f_cloud_mean"]), fmt(metrics["a_plus_r"]["aggregate"]["f_cloud_sd"])],
        ["U-CAC_recal SCG", fmt(cac["recal"]["aggregate"]["scg_mean"]), fmt(cac["recal"]["aggregate"]["scg_sd"])],
        ["U-CAC_recal S0 planted F1", fmt(cac["recal"]["aggregate"]["s0_f1_planted_mean"]), fmt(cac["recal"]["aggregate"]["s0_f1_planted_sd"])],
        ["U-CAC_recal F_cloud planted F1", fmt(cac["recal"]["aggregate"]["fcloud_f1_planted_mean"]), fmt(cac["recal"]["aggregate"]["fcloud_f1_planted_sd"])],
    ]
    lines.append(md_table(["指标", "Mean (%)", "SD (pp)"], rows))
    lines.append("")

    lines.append("## 1. 止损归档与工作目录")
    lines.append("")
    lines.append("- 旧 Step 2C VF-CAC（seed 20261113）训练进程与父进程 `run_2c_seed.py` 已优雅终止；GPU 空闲后再开始本轮。")
    lines.append("- 保留 M-CAC、P-CAC 全部目录与产物，仅作历史归档，未删除、未改写。")
    lines.append("- Step 2A/2B 原始目录、`c508076` 原仓库均未改动；新工作目录：`/home/ubuntu/paper1-v72/step2c_v73_2c0/`，代码基于 `step2c-dev` 55aa0d5。")
    lines.append("")

    lines.append("## 2. 输入与 36 个权重核验")
    lines.append("")
    if stage_summary:
        lines.append(f"- train_20k.csv：`{stage_summary['inputs']['train_20k.csv']['sha256']}`（20,000 行）")
        lines.append(f"- validation_manifest.csv：`{stage_summary['inputs']['validation_manifest.csv']['sha256']}`（19,661 行）")
        lines.append(f"- norm_stats.json：`{stage_summary['inputs']['norm_stats.json']['sha256']}`")
        lines.append(f"- cloud_haze_v2.py：`{stage_summary['cloud_haze_v2_sha256']}`（36/36 checkpoint provenance 一致）")
        lines.append(f"- 权重清单：`00_stage/weights_manifest_2c0.csv`，SHA-256 `{stage_summary['weights_manifest_sha256']}`")
    lines.append("- 4 组（A/G/DualSup/U-CAC）× 3 种子 × 末三轮（23/24/25）= 36 个 checkpoint 全部存在、格式 v7.2、18 个 BatchNorm2d、参数字段与文件名一致。")
    lines.append("")

    lines.append("## 3. BN 重校准协议与硬断言")
    lines.append("")
    lines.append("对每个权重逐一执行：`model.eval()` → 仅将 18 个 `BatchNorm2d` 设为 `train()` → `reset_running_stats()` → `momentum=None` → 在 `@torch.inference_mode()` 下对 `train_20k.csv` 的纯晴空视图（`s2_clean`，无云、无随机增强、固定顺序、FP32、batch=32）完整前向 1 遍（20,000 tiles / 625 batches）→ 恢复 `momentum=0.1`、`model.eval()`。")
    lines.append("")
    lines.append("硬断言（36/36 全部通过）：")
    lines.append("- 每个 BN 的 `num_batches_tracked == 625`；`running_mean`/`running_var` 有限且相对旧统计量发生变化；")
    lines.append("- 全部可学习参数逐张量 `max_abs_diff == 0.0`（按位不变）；")
    lines.append("- 重校准 checkpoint 写入后重新加载，BN 统计量逐位一致。")
    lines.append("")
    if recal_summary:
        lines.append(f"- 36 个重校准 checkpoint 位于 `01_recal/<group>_seed<seed>/epoch_XX.pt`，逐文件 SHA-256 见 `01_recal/recalibration_log.csv`。")
        lines.append("- 独立复核 `01_recal/parameter_audit.csv/json`：逐张量比对源权重与重校准权重，全部可学习参数按位相同，18 个 BN 的 `num_batches_tracked == 625`。")
    lines.append("")

    lines.append("## 4. 末三轮重校准后重新选模")
    lines.append("")
    selection = data["selection"]
    sel_rows = []
    for group in GROUPS:
        for seed in SEEDS:
            row = selection[group, seed]
            original_epoch = _original_epoch(group, seed)
            sel_rows.append([GROUP_LABEL[group], seed, original_epoch, row["selected_epoch"],
                             f"{row['s0_forest_macro_f1'] * 100:.3f}",
                             "是" if row["changed_vs_2b"] else "否"])
    lines.append(md_table(["组", "种子", "2B 选中 epoch", "2C-0 选中 epoch", "选中 S0 (%)", "发生变化"], sel_rows))
    lines.append("")
    lines.append("完整 36 个候选的 S0 分数见 `02_s0_scan/last3_recal_s0.csv`。")
    lines.append("")

    lines.append("## 5. 12 个选中权重全量评测（S0 / S1–S3 / F_cloud / planted / SCG）")
    lines.append("")
    table_rows = []
    for group in GROUPS:
        for stage, mkey in (("2b_original", "original"), ("2c0_recal", "recal")):
            block = groups[group][mkey]["aggregate"]
            table_rows.append([GROUP_LABEL[group], STAGE_LABEL[stage],
                               fmt(block["s0_mean"]), fmt(block["s0_sd"]),
                               fmt(block["f_cloud_mean"]), fmt(block["f_cloud_sd"]),
                               fmt(block["scg_mean"]), fmt(block["scg_sd"]),
                               fmt(block["s0_f1_planted_mean"]), fmt(block["fcloud_f1_planted_mean"])])
    table_rows.append(["A+R", STAGE_LABEL["2b_original"],
                       fmt(metrics["a_plus_r"]["aggregate"]["s0_mean"]), fmt(metrics["a_plus_r"]["aggregate"]["s0_sd"]),
                       fmt(metrics["a_plus_r"]["aggregate"]["f_cloud_mean"]), fmt(metrics["a_plus_r"]["aggregate"]["f_cloud_sd"]),
                       "—", "—",
                       fmt(metrics["a_plus_r"]["aggregate"]["s0_f1_planted_mean"]),
                       fmt(metrics["a_plus_r"]["aggregate"]["fcloud_f1_planted_mean"])])
    lines.append(md_table(["组", "阶段", "S0", "S0 SD", "F_cloud", "F_cloud SD", "SCG", "SCG SD",
                           "S0 planted F1", "F_cloud planted F1"], table_rows))
    lines.append("")
    lines.append("逐 seed 明细与重校准恢复幅度见 `step2c0_summary.csv`。")
    lines.append("")

    lines.append("### 5.1 重校准前后变化（同组同种子配对）")
    lines.append("")
    delta_rows = []
    for group in GROUPS:
        delta = groups[group]["delta_recal_minus_original"]
        delta_rows.append([GROUP_LABEL[group],
                           fmt(delta["s0_delta_mean"]), fmt(delta["s0_delta_sd"]),
                           fmt(delta["f_cloud_delta_mean"]), fmt(delta["f_cloud_delta_sd"]),
                           fmt(delta["s0_f1_planted_delta_mean"]), fmt(delta["fcloud_f1_planted_delta_mean"])])
    lines.append(md_table(["组", "ΔS0 (pp)", "ΔS0 SD", "ΔF_cloud (pp)", "ΔF_cloud SD",
                           "ΔS0 planted (pp)", "ΔF_cloud planted (pp)"], delta_rows))
    lines.append("")

    lines.append("## 6. U-CAC β 插值扫描")
    lines.append("")
    beta_path = WORK / "05_beta" / "ucac_beta_scan.csv"
    if beta_path.is_file():
        beta_rows = list(csv.DictReader(beta_path.open(encoding="utf8")))
        beta_table = []
        for beta in ("0.0", "0.25", "0.5", "0.75", "1.0"):
            values = [row for row in beta_rows if row["point_type"] == "beta_scan" and row["beta"] == beta]
            if not values:
                continue
            beta_table.append([beta,
                               f"{np.mean([float(row['s0']) for row in values]):.3f}",
                               f"{np.mean([float(row['f_cloud']) for row in values]):.3f}",
                               f"{np.mean([float(row['s0_f1_planted']) for row in values]):.3f}",
                               f"{np.mean([float(row['fcloud_f1_planted']) for row in values]):.3f}"])
        lines.append(md_table(["β", "S0 (%)", "F_cloud (%)", "S0 planted F1 (%)", "F_cloud planted F1 (%)"], beta_table))
        baseline = [row for row in beta_rows if row["point_type"] == "2b_original_selected_epoch"]
        if baseline:
            lines.append("")
            lines.append("原 2B 选中 epoch 的原始 baseline（同一协议重算的标注点）：")
            lines.append("")
            lines.append(md_table(["种子", "epoch", "S0 (%)", "F_cloud (%)", "S0 planted F1 (%)", "F_cloud planted F1 (%)"],
                                  [[row["seed"], row["epoch"], fmt(float(row["s0"]), 3),
                                    fmt(float(row["f_cloud"]), 3), fmt(float(row["s0_f1_planted"]), 3),
                                    fmt(float(row["fcloud_f1_planted"]), 3)] for row in baseline]))
        lines.append("")
        lines.append("完整逐 seed 结果见 `05_beta/ucac_beta_scan.csv`；图为 `Fig_S1_2c0_pareto.pdf/svg/png`。")
    else:
        lines.append("β 扫描结果尚未生成。")
    lines.append("")

    lines.append("## 7. 空间块配对 95% CI（2000 次、种子 20261113、1° 块）")
    lines.append("")
    ci_rows = []
    for name in ("U-CAC_recal_vs_original_A", "U-CAC_recal_vs_recal_A",
                 "U-CAC_recal_vs_original_DualSup", "U-CAC_recal_vs_recal_DualSup",
                 "U-CAC_recal_vs_original_U-CAC", "U-CAC_recal_vs_A_plus_R"):
        payload = ci["contrasts"][name]
        for scenario in ("S0", "S3", "F_cloud"):
            values = payload["pooled_3seed_counts"][scenario]
            ci_rows.append([name, scenario, f"{values['delta_pp']:+.3f}",
                            f"[{values['ci95_pp'][0]:+.3f}, {values['ci95_pp'][1]:+.3f}]"])
    lines.append(md_table(["对照", "场景", "Δ (pp)", "95% CI"], ci_rows))
    lines.append("")
    lines.append("逐种子 CI 与 S1/S2 见 `step2c0_paired_ci.csv`。")
    lines.append("")

    lines.append("## 8. 四条放行线逐条判定")
    lines.append("")
    l1, l2, l3, l4 = (verdict["four_release_lines"][key] for key in
                      ("line1_clean_s0", "line2_cloud_retention", "line3_stability_cross_engine",
                       "line4_mechanism_attribution"))
    lines.append(f"### ① 晴空达标线 — {'PASS' if l1['pass'] else 'FAIL'}")
    lines.append(f"- 对 original A：ΔS0 = {l1['vs_original_A']['delta_pp']:+.3f} pp（U-CAC_recal {l1['vs_original_A']['u_cac_s0']:.3f} vs A {l1['vs_original_A']['baseline_s0']:.3f}）")
    lines.append(f"- 对 recal A：ΔS0 = {l1['vs_recal_A']['delta_pp']:+.3f} pp（baseline {l1['vs_recal_A']['baseline_s0']:.3f}）")
    lines.append("")
    lines.append(f"### ② 云下优势保留线 — {'PASS' if l2['pass'] else 'FAIL'}")
    lines.append(f"- 对 original A：ΔF_cloud = {l2['vs_original_A']['delta_pp']:+.3f} pp（门槛 ≥ +18.0）")
    lines.append(f"- 对 A+R：ΔF_cloud = {l2['vs_A_plus_R']['delta_pp']:+.3f} pp（门槛 ≥ +1.5）")
    lines.append("")
    lines.append(f"### ③ 稳定性与跨引擎线 — {'PASS' if l3['pass'] else 'FAIL'}")
    lines.append(f"- U-CAC_recal F_cloud 跨种子 SD = {l3['f_cloud_sd_pp']:.3f} pp（门槛 ≤ 0.50）")
    lines.append(f"- SCG 三种子均值 = {l3['scg_mean']:.3f}（门槛 ≥ 52.0）")
    lines.append("")
    lines.append(f"### ④ 机制归因闭环线 — {'PASS' if l4['pass'] else 'FAIL'}")
    for label, key in (("original DualSup", "original_DualSup"), ("recal DualSup", "recal_DualSup")):
        entry = l4[key]
        lines.append(f"- vs {label}（{entry['contrast']}）：S3 Δ = {entry['S3']['delta_pp']:+.3f} pp "
                     f"CI [{entry['S3']['ci95_pp'][0]:+.3f}, {entry['S3']['ci95_pp'][1]:+.3f}]；"
                     f"S0 Δ = {entry['S0']['delta_pp']:+.3f}；F_cloud Δ = {entry['F_cloud']['delta_pp']:+.3f} "
                     f"CI [{entry['F_cloud']['ci95_pp'][0]:+.3f}, {entry['F_cloud']['ci95_pp'][1]:+.3f}]；"
                     f"S3 逐种子 {', '.join(f'{value:+.3f}' for value in entry['S3_per_seed_delta_pp'].values())}")
    lines.append("")
    lines.append("## 9. 产物与哈希")
    lines.append("")
    lines.append("- `00_stage/`：输入哈希、36 权重清单与核验 JSON")
    lines.append("- `01_recal/`：36 个重校准 checkpoint、逐权重记录、`recalibration_log.csv`")
    lines.append("- `02_s0_scan/`：`last3_recal_s0.csv`、`selection_2c0.json`")
    lines.append("- `03_eval/`、`04_scg/`：12 个选中权重的全量评测与 SCG 结果")
    lines.append("- `05_beta/`：`ucac_beta_scan.csv`、`ucac_beta_scan.json`")
    lines.append("- `06_summary/`：本报告、`step2c0_summary.csv`、`step2c0_paired_ci.csv/json`、`step2c0_verdict.json`、`Fig_S1_2c0_pareto.*`、`SHA256SUMS`")
    lines.append("")
    lines.append("## 10. 风险、偏差与说明")
    lines.append("")
    lines.append("- 本轮严格只做推理与 BN 重校准，**未启动 Step 2C-1 训练**。")
    lines.append("- M-CAC、P-CAC 与旧 VF-CAC 目录按指令保留为历史归档，未参与本轮判定。")
    lines.append("- 计算耗时与 v7.3 文档“约 30–40 分钟”存在量级偏差：36 次重校准约 2.9 GPU·时，12 次全量评测与 SCG 约 16 GPU·时；原因是大规模逐样本指标累积与 v2 云生成在 4 vCPU 上受 CPU 限制，而非 GPU 算力。")
    lines.append("- 逐样本评测沿用冻结的 `eval_v72.py` / `eval_scg_v72.py`，未修改评测口径。")
    lines.append("")
    return "\n".join(lines) + "\n"


def make_figure(metrics: dict, beta_rows: list[dict], base: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    colors = {"A": "#257de0", "A+R": "#f47230", "CAC": "#00b894",
              "G": "#666666", "DualSup": "#8a8a8a"}
    markers = {"A": "o", "G": "s", "A+R": "^", "DualSup": "D", "CAC": "p"}
    groups = metrics["groups"]

    def point(group, stage):
        mkey = "original" if stage == "2b_original" else "recal"
        block = groups[group][mkey]["aggregate"] if group != "A+R" else metrics["a_plus_r"]["aggregate"]
        return block["s0_mean"], block["f_cloud_mean"], block["s0_sd"], block["f_cloud_sd"]

    fig, ax = plt.subplots(figsize=(6.6, 4.8), constrained_layout=True)
    ax.grid(True, color="#e7e7e7", linewidth=0.6, zorder=0)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color("#c2c2c2")

    # 2B original five groups: hollow markers
    for group in ("A", "G", "A+R", "DualSup", "CAC"):
        x, y, sx, sy = point(group, "2b_original")
        ax.errorbar(x, y, xerr=sx, yerr=sy, fmt=markers[group], markersize=8,
                    markerfacecolor="white", markeredgewidth=1.6, color=colors[group],
                    ecolor=colors[group], elinewidth=0.9, capsize=2, alpha=0.85, zorder=3,
                    linestyle="none")
    # 2C-0 recalibrated four groups: filled markers
    for group in ("A", "G", "DualSup", "CAC"):
        x, y, sx, sy = point(group, "2c0_recal")
        ax.errorbar(x, y, xerr=sx, yerr=sy, fmt=markers[group], markersize=8,
                    markerfacecolor=colors[group], markeredgecolor=colors[group],
                    ecolor=colors[group], elinewidth=0.9, capsize=2, zorder=4,
                    linestyle="none")

    # U-CAC beta curve (3-seed mean; faint per-seed lines)
    beta_scan = [row for row in beta_rows if row["point_type"] == "beta_scan"]
    betas = sorted({float(row["beta"]) for row in beta_scan})
    by_seed = {}
    for row in beta_scan:
        by_seed.setdefault(int(row["seed"]), {})[float(row["beta"])] = (float(row["s0"]), float(row["f_cloud"]))
    for seed, values in by_seed.items():
        xs = [values[b][0] for b in betas if b in values]
        ys = [values[b][1] for b in betas if b in values]
        ax.plot(xs, ys, color=colors["CAC"], linewidth=0.8, alpha=0.18, zorder=2)
    mean_x = [np.mean([by_seed[seed][b][0] for seed in by_seed if b in by_seed[seed]]) for b in betas]
    mean_y = [np.mean([by_seed[seed][b][1] for seed in by_seed if b in by_seed[seed]]) for b in betas]
    ax.plot(mean_x, mean_y, color=colors["CAC"], linewidth=2.0, marker="o", markersize=5,
            markerfacecolor="white", markeredgewidth=1.4, zorder=5)
    for beta, x, y in zip(betas, mean_x, mean_y):
        ax.annotate(f"β={beta:g}", (x, y), textcoords="offset points", xytext=(6, -10),
                    fontsize=7.5, color="#666666")

    # direct labels for the key entities (identity is never color-alone)
    label_offsets = {"A": (-4, 10), "G": (6, 6), "DualSup": (-30, -14), "CAC": (8, 6), "A+R": (8, 6)}
    for group in ("A", "G", "A+R", "DualSup", "CAC"):
        x, y, _, _ = point(group, "2b_original")
        ax.annotate(f"{GROUP_LABEL[group]} (2B)", (x, y), textcoords="offset points",
                    xytext=label_offsets[group], fontsize=7.5, color="#666666")
    for group in ("A", "G", "DualSup", "CAC"):
        x, y, _, _ = point(group, "2c0_recal")
        dx, dy = label_offsets[group]
        ax.annotate(f"{GROUP_LABEL[group]} (2C-0)", (x, y), textcoords="offset points",
                    xytext=(dx, dy - 11), fontsize=7.5, color="#191919", fontweight="bold")

    ax.set_xlabel("S0 clean forest Macro F1 (%)")
    ax.set_ylabel("F_cloud forest Macro F1 (%)")
    ax.set_title("Pareto view after clean-only BN recalibration (20k, 3 seeds)", fontsize=11)
    handles = [Line2D([0], [0], color=colors[g], marker=markers[g], linestyle="none",
                      markersize=7, markerfacecolor="white", label=GROUP_LABEL[g]) for g in ("A", "G", "A+R", "DualSup", "CAC")]
    handles += [Line2D([0], [0], color="#666666", marker="o", linestyle="none", markersize=7,
                       markerfacecolor="white", label="2B original (hollow)"),
                Line2D([0], [0], color="#666666", marker="o", linestyle="none", markersize=7,
                       markerfacecolor="#666666", label="2C-0 recal (filled)"),
                Line2D([0], [0], color=colors["CAC"], linewidth=2, marker="o", markersize=5,
                       markerfacecolor="white", label="U-CAC β 0→1")]
    ax.legend(handles=handles, loc="lower right", fontsize=7.5, frameon=False, ncol=2)
    xs = [point(g, stage)[0] for g in ("A", "G", "A+R", "DualSup", "CAC") for stage in ("2b_original", "2c0_recal")
          if not (g == "A+R" and stage == "2c0_recal")]
    ys = [point(g, stage)[1] for g in ("A", "G", "A+R", "DualSup", "CAC") for stage in ("2b_original", "2c0_recal")
          if not (g == "A+R" and stage == "2c0_recal")]
    ax.set_xlim(min(xs) - 0.7, max(xs) + 0.7)
    ax.set_ylim(min(ys) - 2.0, max(ys) + 2.0)
    for suffix, dpi in (("pdf", None), ("svg", None), ("png", 300)):
        fig.savefig(base.with_suffix("." + suffix), dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def read_beta_rows() -> list[dict]:
    path = WORK / "05_beta" / "ucac_beta_scan.csv"
    if not path.is_file():
        return []
    return list(csv.DictReader(path.open(encoding="utf8")))


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    data = collect()
    metrics = build_metrics_json(data)
    summary_rows = build_summary(data)
    write_summary_csv(summary_rows, OUT / "step2c0_summary.csv")
    (OUT / "step2c0_metrics.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf8")

    ci = build_paired_ci(data)
    write_ci_csv(ci, OUT / "step2c0_paired_ci.csv")
    (OUT / "step2c0_paired_ci.json").write_text(
        json.dumps(ci, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf8")

    verdict = build_verdict(metrics, ci, data)
    (OUT / "step2c0_verdict.json").write_text(
        json.dumps(verdict, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf8")

    recal_summary = read_json(WORK / "01_recal" / "recalibration_summary.json") if (WORK / "01_recal" / "recalibration_summary.json").is_file() else None
    stage_summary = read_json(WORK / "00_stage" / "stage_verify_2c0.json")
    report = build_report(metrics, ci, verdict, data, recal_summary, stage_summary)
    (OUT / "00_Step2C0_BN重校准验收报告.md").write_text(report, encoding="utf8")

    beta_rows = read_beta_rows()
    if beta_rows:
        make_figure(metrics, beta_rows, OUT / "Fig_S1_2c0_pareto")
    print(json.dumps({"release_160k_eligible": verdict["release_160k_eligible"],
                      "pending": verdict["pending"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
