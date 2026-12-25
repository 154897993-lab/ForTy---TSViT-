"""Step 2C-0 U-CAC beta interpolation scan on full val_19661.

For each seed, the recalibration-selected U-CAC weights are evaluated with
BatchNorm statistics interpolated between the original (cloud-polluted)
statistics and the clean recalibrated statistics:

    mu(beta)  = (1 - beta) * mu_old  + beta * mu_clean
    var(beta) = (1 - beta) * var_old + beta * var_clean

for beta in {0.0, 0.25, 0.5, 0.75, 1.0}. All scenes (S0 + 9 cloudy) are
generated once per batch and shared by all seeds and betas. Metrics are the
dataset-level confusion sums, so the forest Macro F1 is identical to
eval_v72.py. Also records the original 2B-selected epoch as a baseline point.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

WORK = Path("/home/ubuntu/paper1-v72/step2c_v73_2c0")
REPO = WORK / "repo"
INPUTS = Path("/home/ubuntu/paper1-v72/step2a_seed20261113/inputs")
SEED_DIRS = {
    20261113: Path("/home/ubuntu/paper1-v72/step2a_seed20261113"),
    20261114: Path("/home/ubuntu/paper1-v72/step2b_seed20261114"),
    20261115: Path("/home/ubuntu/paper1-v72/step2b_seed20261115"),
}
VAL_SHA256 = "9e9f41aa8b3777654bf44f20ea3abecd3e509706541ea4ed33e8caef7ed24ac3"
BETAS = (0.0, 0.25, 0.5, 0.75, 1.0)

sys.path.insert(0, str(REPO))
import cloud_haze_v2 as cloud  # noqa: E402
from forty_adapter import flatten_s2  # noqa: E402
from metrics_reference import summarize  # noqa: E402
from v72_data import NormStats, file_sha256  # noqa: E402
from v72_eval_common import load_checkpoint, require_frozen_cloud, validation_data, write_csv, write_json  # noqa: E402

SCENARIOS = (("S0", None),) + tuple(
    (scene, seed) for scene in ("S1", "S2", "S3") for seed in cloud.EVAL_CLOUD_SEEDS
)


def scenario_key(scene, seed):
    return scene if seed is None else f"{scene}:{seed}"


def cloud_batch(batch, norm, scene, seed):
    images = []
    for x, o, sid in zip(batch["s2_clean_ref"].numpy(), batch["obs_mask"].numpy(),
                         batch["id"].tolist(), strict=True):
        cloudy = cloud.apply_eval_scene(x, sid, scene, seed, alpha_op=cloud.MAIN_ALPHA,
                                        target_coverage=cloud.DEFAULT_EVAL_COVERAGE, obs_mask=o)
        images.append(norm.standardize_with_obs_mask(cloudy.x_cloud, o))
    return np.stack(images)


class Args:
    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf8"))


def original_epoch(seed: int) -> int | None:
    path = SEED_DIRS[seed] / "train" / "CAC" / "run_summary.json"
    data = read_json(path)
    value = data.get("selected_last3_epoch")
    return int(value) if value is not None else None


def baseline_rows(seed: int) -> list[dict]:
    """Original 2B CAC evaluation at the 2B-selected epoch, for figure annotation."""
    epoch = original_epoch(seed)
    summary = read_json(SEED_DIRS[seed] / "eval" / "CAC" / "eval_summary.json")
    if summary.get("split") != "validation" or summary.get("official_test_accessed") is not False:
        raise RuntimeError("Original 2B evaluation is not validation-only")
    scenes = summary["scenarios"]
    s0 = scenes["S0"]
    pooled = np.zeros((9, 9), dtype=np.int64)
    for scene in ("S1", "S2", "S3"):
        for cloud_seed in cloud.EVAL_CLOUD_SEEDS:
            pooled += np.asarray(scenes[f"{scene}:{cloud_seed}"]["confusion"], dtype=np.int64)
    pooled_scores = summarize(pooled)
    s0_f1 = [s0["classes"][name]["f1"] for name in ("natural", "planted", "tree_crops")]
    cloud_f1 = pooled_scores["f1"][:3]
    return [{
        "point_type": "2b_original_selected_epoch", "seed": seed, "epoch": epoch,
        "beta": "", "s0": s0["forest_macro_f1"] * 100.0,
        "s1": summary["forest_macro_f1_by_scene"]["S1"] * 100.0,
        "s2": summary["forest_macro_f1_by_scene"]["S2"] * 100.0,
        "s3": summary["forest_macro_f1_by_scene"]["S3"] * 100.0,
        "f_cloud": summary["F_cloud"] * 100.0,
        "s0_f1_natural": _pct(s0_f1[0]), "s0_f1_planted": _pct(s0_f1[1]), "s0_f1_tree_crops": _pct(s0_f1[2]),
        "fcloud_f1_natural": _pct(cloud_f1[0]), "fcloud_f1_planted": _pct(cloud_f1[1]),
        "fcloud_f1_tree_crops": _pct(cloud_f1[2]),
        "valid_pixels": int(s0["valid_pixels"]),
        "checkpoint_sha256": summary["checkpoint_sha256"],
        "source_eval_summary": str(SEED_DIRS[seed] / "eval" / "CAC" / "eval_summary.json"),
    }]


def _pct(value):
    return None if value is None else float(value) * 100.0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selection", type=Path, default=WORK / "02_s0_scan" / "selection_2c0.json")
    parser.add_argument("--recal-log", type=Path, default=WORK / "01_recal" / "recalibration_log.csv")
    parser.add_argument("--val-manifest", type=Path, default=INPUTS / "validation_manifest.csv")
    parser.add_argument("--norm-stats", type=Path, default=INPUTS / "norm_stats.json")
    parser.add_argument("--data-root", type=Path, default=Path("/opt/dlami/nvme/paper1-v72-step2a/data_npz"))
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", type=Path, default=WORK / "05_beta")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    require_frozen_cloud()
    if file_sha256(args.val_manifest) != VAL_SHA256:
        raise RuntimeError("validation_manifest.csv hash changed")
    norm = NormStats.from_json(args.norm_stats)
    selection = read_json(args.selection)["selections"]
    selected_cac = {row["seed"]: row for row in selection if row["group"] == "CAC"}
    recal_log = {row["run_id"]: row for row in csv.DictReader(args.recal_log.open(encoding="utf8"))}
    weights_manifest = list(csv.DictReader((WORK / "00_stage" / "weights_manifest_2c0.csv").open(encoding="utf8")))
    if sorted(selected_cac) != [20261113, 20261114, 20261115]:
        raise RuntimeError(f"Missing U-CAC selections: {sorted(selected_cac)}")
    seeds = sorted(selected_cac)

    models = {}
    stats = {}
    for seed in seeds:
        selection_row = selected_cac[seed]
        recal_row = recal_log[f"CAC_seed{seed}"]
        recal_path = Path(recal_row["recalibrated_checkpoint"])
        if int(recal_row["epoch"]) != int(selection_row["selected_epoch"]):
            raise RuntimeError(f"Recalibration log and selection disagree for seed {seed}")
        model, checkpoint = load_checkpoint(recal_path, norm.sha256, group="CAC")
        model.to(args.device).eval()
        # Original (polluted) statistics from the same epoch's untouched checkpoint.
        matches = [row for row in weights_manifest if row["group"] == "CAC"
                   and int(row["seed"]) == seed and int(row["epoch"]) == int(selection_row["selected_epoch"])]
        if len(matches) != 1:
            raise RuntimeError(f"Expected one original checkpoint for CAC/{seed}, got {len(matches)}")
        original_path = matches[0]["checkpoint"]
        original_state = torch.load(original_path, map_location="cpu", weights_only=True)["state_dict"]
        clean_state = checkpoint["state_dict"]
        bns = [(name, module) for name, module in model.named_modules() if isinstance(module, torch.nn.BatchNorm2d)]
        if len(bns) != 18:
            raise RuntimeError(f"Found {len(bns)} BatchNorm2d modules for seed {seed}")
        entry = {}
        for name, _ in bns:
            old_mean = original_state[f"{name}.running_mean"].to(args.device)
            old_var = original_state[f"{name}.running_var"].to(args.device)
            clean_mean = clean_state[f"{name}.running_mean"].to(args.device)
            clean_var = clean_state[f"{name}.running_var"].to(args.device)
            entry[name] = (old_mean, old_var, clean_mean, clean_var)
        models[seed] = model
        stats[seed] = entry
        print(f"[beta] seed {seed}: weights {recal_path} epoch {selection_row['selected_epoch']} "
              f"(2B epoch {original_epoch(seed)})", flush=True)

    data_args = Args(val_manifest=args.val_manifest, norm_stats=args.norm_stats,
                     data_root=args.data_root, storage="tar_npz", scale_mode="reflectance",
                     skip_sha256_check=True, batch_size=args.batch_size, workers=args.workers,
                     device=args.device)
    _, dataset, _ = validation_data(data_args, need_blocks=False)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.workers, pin_memory=True)
    expected = len(dataset)
    confusions = {(seed, beta, key): np.zeros((9, 9), dtype=np.int64)
                  for seed in seeds for beta in BETAS for key in
                  [scenario_key(scene, cloud_seed) for scene, cloud_seed in SCENARIOS]}

    def set_beta(seed: int, beta: float) -> None:
        for name, module in models[seed].named_modules():
            if not isinstance(module, torch.nn.BatchNorm2d):
                continue
            old_mean, old_var, clean_mean, clean_var = stats[seed][name]
            module.running_mean.copy_((1.0 - beta) * old_mean + beta * clean_mean)
            module.running_var.copy_((1.0 - beta) * old_var + beta * clean_var)

    seen = 0
    with torch.inference_mode():
        for batch_index, batch in enumerate(loader):
            label = batch["label_raw"].to(args.device, non_blocking=True)
            valid = batch["valid_mask"].to(args.device, non_blocking=True)
            inputs = {}
            for scene, cloud_seed in SCENARIOS:
                key = scenario_key(scene, cloud_seed)
                if scene == "S0":
                    array = batch["s2_clean"].numpy()
                else:
                    array = cloud_batch(batch, norm, scene, cloud_seed)
                inputs[key] = flatten_s2(torch.as_tensor(array)).to(args.device, non_blocking=True)
            for seed in seeds:
                for beta in BETAS:
                    set_beta(seed, beta)
                    for key, optical in inputs.items():
                        pred = models[seed](optical).argmax(dim=1) + 1
                        bins = 9 * label[valid] + pred[valid]
                        confusions[(seed, beta, key)] += torch.bincount(
                            bins, minlength=81).reshape(9, 9).cpu().numpy()
            seen += int(label.shape[0])
            if (batch_index + 1) % 100 == 0:
                print(f"[beta] {seen}/{expected}", flush=True)
    if seen != expected:
        raise RuntimeError(f"Scanned {seen} samples, expected {expected}")

    per_seed = {}
    rows = []
    for seed in seeds:
        for beta in BETAS:
            scene_scores = {}
            for scene, cloud_seed in SCENARIOS:
                key = scenario_key(scene, cloud_seed)
                scene_scores[key] = summarize(confusions[(seed, beta, key)])
            across = {}
            for scene in ("S1", "S2", "S3"):
                across[scene] = float(np.mean([scene_scores[f"{scene}:{s}"]["forest_macro_f1"]
                                               for s in cloud.EVAL_CLOUD_SEEDS]))
            f_cloud = float(np.mean([scene_scores[f"{scene}:{s}"]["forest_macro_f1"]
                                     for scene in ("S1", "S2", "S3") for s in cloud.EVAL_CLOUD_SEEDS]))
            s0 = scene_scores["S0"]
            pooled = np.zeros((9, 9), dtype=np.int64)
            for scene, cloud_seed in SCENARIOS:
                if scene != "S0":
                    pooled += confusions[(seed, beta, scenario_key(scene, cloud_seed))]
            pooled_scores = summarize(pooled)
            row = {
                "point_type": "beta_scan", "seed": seed,
                "epoch": int(selected_cac[seed]["selected_epoch"]), "beta": beta,
                "s0": s0["forest_macro_f1"] * 100.0,
                "s1": across["S1"] * 100.0, "s2": across["S2"] * 100.0, "s3": across["S3"] * 100.0,
                "f_cloud": f_cloud * 100.0,
                "s0_f1_natural": _pct(s0["f1"][0]), "s0_f1_planted": _pct(s0["f1"][1]),
                "s0_f1_tree_crops": _pct(s0["f1"][2]),
                "fcloud_f1_natural": _pct(pooled_scores["f1"][0]),
                "fcloud_f1_planted": _pct(pooled_scores["f1"][1]),
                "fcloud_f1_tree_crops": _pct(pooled_scores["f1"][2]),
                "valid_pixels": int(s0["valid_pixels"]),
                "checkpoint_sha256": selected_cac[seed]["checkpoint_sha256"],
                "source_eval_summary": "",
            }
            rows.append(row)
        per_seed[seed] = rows[-len(BETAS):]
    rows.extend(row for seed in seeds for row in baseline_rows(seed))

    fields = ("point_type", "seed", "epoch", "beta", "s0", "s1", "s2", "s3", "f_cloud",
              "s0_f1_natural", "s0_f1_planted", "s0_f1_tree_crops",
              "fcloud_f1_natural", "fcloud_f1_planted", "fcloud_f1_tree_crops",
              "valid_pixels", "checkpoint_sha256", "source_eval_summary")
    write_csv(args.output / "ucac_beta_scan.csv", rows, fields)

    aggregate = {}
    for beta in BETAS:
        beta_rows = [row for row in per_seed_rows(rows, seeds) if row["beta"] == beta]
        aggregate[str(beta)] = {
            "s0_mean": float(np.mean([row["s0"] for row in beta_rows])),
            "s0_sd": float(np.std([row["s0"] for row in beta_rows], ddof=1)),
            "f_cloud_mean": float(np.mean([row["f_cloud"] for row in beta_rows])),
            "f_cloud_sd": float(np.std([row["f_cloud"] for row in beta_rows], ddof=1)),
            "s0_f1_planted_mean": float(np.mean([row["s0_f1_planted"] for row in beta_rows])),
            "fcloud_f1_planted_mean": float(np.mean([row["fcloud_f1_planted"] for row in beta_rows])),
        }
    write_json(args.output / "ucac_beta_scan.json", {
        "protocol": "step2c0_ucac_beta_scan_v1", "betas": list(BETAS),
        "val_manifest_sha256": VAL_SHA256, "samples": expected,
        "metric_units": "percent", "f_cloud": "mean of nine cloudy scenario forest macro F1",
        "per_seed": {str(seed): per_seed[seed] for seed in seeds},
        "aggregate": aggregate,
    })
    print(json.dumps({"aggregate": aggregate}))


def per_seed_rows(rows, seeds):
    return [row for row in rows if row["point_type"] == "beta_scan"]


if __name__ == "__main__":
    main()
