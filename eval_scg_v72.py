"""Independent SatelliteCloudGenerator validation interface, inference only.

Step 2C merges the Step 2B post-hoc 1-degree block statistics into this entry so a
single inference pass natively emits both ``scg_interface_check.json`` and
``scg_block_summary.csv`` (column layout identical to the 2B joint-interval script).
"""
from __future__ import annotations

import argparse
import importlib.metadata
import json
from pathlib import Path

import numpy as np
import torch

import cloud_haze_v2 as cloud
from v72_eval_common import (
    RUN_GROUPS, add_validation_args, eval_metadata, evaluation_loader, infer,
    load_checkpoint, validation_data, write_csv, write_json,
)
from v72_data import file_sha256
from v72_metrics import Metrics, metric_definitions
from metrics_reference import summarize


SCG_COMMIT = "d0787cbdc1b39a7976f89aa085f1430f3207eda6"
SCG_OPTIONS = {
    "noise_type": "perlin", "min_lvl": 0.0, "max_lvl": 0.60, "cloud_color": False,
    "channel_offset": 0, "channel_magnitude_shift": 0, "blur_scaling": 0.0,
    "clear_threshold": 0.0, "return_cloud": True,
}
BLOCK_FILE = "scg_block_summary.csv"


def load_scg():
    dist = importlib.metadata.distribution("satellite-cloud-generator")
    detail = json.loads(dist.read_text("direct_url.json") or "{}")
    if detail.get("vcs_info", {}).get("commit_id") != SCG_COMMIT:
        raise ValueError(f"Install SatelliteCloudGenerator from the pinned Git commit {SCG_COMMIT}")
    from satellite_cloud_generator import add_cloud
    return add_cloud, dist.version


def scg_view(add_cloud, x, obs, sample_id, seed):
    """Generate one independent cloudy season on CPU before normalization."""
    rng = np.random.default_rng(cloud.derived_seed("scg_season", seed, sample_id))
    season = int(rng.integers(4))
    seed_cloud = cloud.derived_seed("scg_perlin", seed, sample_id, season)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed_cloud)
        frame = torch.from_numpy(np.moveaxis(x[season], -1, 0).copy())[None]
        out, mask = add_cloud(frame, **SCG_OPTIONS)
    if out.shape != frame.shape or mask.shape != frame.shape:
        raise ValueError("Unexpected external generator output")
    if not bool(torch.isfinite(out).all() and torch.isfinite(mask).all()):
        raise ValueError("Non-finite external generator output")
    result = x.copy()
    degraded = np.moveaxis(out[0].numpy(), 0, -1)
    result[season] = np.where(obs[season], np.clip(degraded, 0, 1), x[season])
    return result, season, mask[0].numpy()


def maybe_float(value):
    return None if value is None else float(value)


def block_rows(metrics):
    """Per-cloud-seed 1-degree block rows; column order matches the 2B script."""
    rows = []
    for seed, metric in metrics.items():
        for block, matrix in sorted(metric.blocks.items()):
            scores = summarize(matrix)
            row = {
                "cloud_seed": seed, "block_id": block,
                "forest_macro_f1": maybe_float(scores["forest_macro_f1"]),
                "macro_f1": maybe_float(scores["macro_f1"]), "miou": maybe_float(scores["miou"]),
                "valid_pixels": int(matrix.sum()),
                "confusion": json.dumps(matrix.tolist()),
            }
            for i, name in enumerate(("natural", "planted", "tree_crops", "other_veg", "built", "water", "ice", "bare"), 1):
                row[f"f1_{name}"] = maybe_float(scores["f1"][i - 1])
                row[f"support_{name}"] = int(scores["support"][i - 1])
            rows.append(row)
    return rows


@torch.inference_mode()
def evaluate(args):
    add_cloud, version = load_scg()
    norm, dataset, blocks = validation_data(args, need_blocks=True)
    model, checkpoint = load_checkpoint(args.checkpoint, norm.sha256)
    if checkpoint["group"] not in RUN_GROUPS:
        raise ValueError(f"Expected a trainable ForestUNet checkpoint, got {checkpoint['group']!r}")
    reference = None
    if args.reference is not None:
        reference = json.loads(Path(args.reference).read_text(encoding="utf8"))
        if reference["checkpoint_sha256"] != file_sha256(args.checkpoint):
            raise ValueError("Reference SCG checkpoint SHA-256 differs")
        if reference["group"] != checkpoint["group"] or reference["train_seed"] != checkpoint["seed"]:
            raise ValueError("Reference SCG group/seed differs")
    device = torch.device(args.device)
    model.to(device)
    meta = eval_metadata(args, checkpoint, "SatelliteCloudGenerator")
    checked = []
    metrics = {seed: Metrics() for seed in cloud.EVAL_CLOUD_SEEDS}
    num_samples = 0
    for batch in evaluation_loader(dataset, args):
        clean, observed = batch["s2_clean_ref"].numpy(), batch["obs_mask"].numpy()
        ids = batch["id"].tolist()
        for seed in cloud.EVAL_CLOUD_SEEDS:
            standardized = []
            for i, sid in enumerate(ids):
                x, o = clean[i], observed[i]
                y, season, mask = scg_view(add_cloud, x, o, sid, seed)
                z = norm.standardize_with_obs_mask(y, o)
                if (not np.array_equal(y[~o], x[~o]) or np.any(z[~o]) or not np.isfinite(z).all()
                    or not np.array_equal(np.delete(y, season, axis=0), np.delete(x, season, axis=0))):
                    raise ValueError("External generator violated the observation guard")
                if num_samples + i < args.check_samples:
                    again, same_season, second_mask = scg_view(add_cloud, x, o, sid, seed)
                    delta = float(np.max(np.abs(y - again)))
                    mask_delta = float(np.max(np.abs(mask - second_mask)))
                    if same_season != season or delta != 0 or mask_delta != 0:
                        raise ValueError("SatelliteCloudGenerator replay is not deterministic")
                    checked.append({"sample_id": sid, "seed": seed, "season": cloud.SEASONS[season],
                                    "cloud_max_abs_delta": delta, "mask_max_abs_delta": mask_delta,
                                    "changed_observed_values": int(np.count_nonzero(y[o] != x[o])),
                                    "mask_max": float(mask.max())})
                standardized.append(z)
            scores = infer(model, np.stack(standardized), device).softmax(dim=1).max(dim=1)
            confidence, pred = scores.values.cpu().numpy(), scores.indices.cpu().numpy() + 1
            for i, sid in enumerate(ids):
                metrics[seed].add(pred[i], batch["label_raw"][i].numpy(),
                                  batch["valid_mask"][i].numpy(), confidence[i], blocks[sid])
        num_samples += len(ids)
    try:
        model(torch.zeros((1, 44, 128, 128), device=device))
    except ValueError:
        rejects_mask = True
    else:
        rejects_mask = False
    if not rejects_mask or not checked or any(not row["changed_observed_values"] for row in checked):
        raise ValueError("No-mask or nontrivial cloud interface check failed")
    results = {str(seed): m.report() for seed, m in metrics.items()}
    if reference is not None and reference["metrics"] != results:
        raise ValueError("Block re-evaluation metrics differ from the original SCG receipt")
    f1 = [row["forest_macro_f1"] for row in results.values()]
    if file_sha256(args.val_manifest) != meta["val_manifest_sha256"]:
        raise ValueError("Validation manifest changed during external generator evaluation")
    rows = block_rows(metrics)
    args.output.mkdir(parents=True, exist_ok=True)
    fields = tuple(rows[0].keys()) if rows else ("cloud_seed", "block_id")
    write_csv(args.output / BLOCK_FILE, rows, fields)
    payload = {
        **meta,
        "scg_commit": SCG_COMMIT, "scg_version": version,
        "scenario": "one independent cloudy season; not an S1/S2/S3 replica",
        "cloud_options": SCG_OPTIONS, "eval_cloud_seeds": list(cloud.EVAL_CLOUD_SEEDS),
        "zero_finetuning": True, "passed": True, "finite_logits": True, "obs_zeroing_verified": True,
        "optical_input_channels": 40, "rejects_44_channel_input": rejects_mask,
        "samples": num_samples, "reproducibility": checked, "metrics": results,
        "metric_definitions": metric_definitions(),
        "mean_forest_macro_f1_across_cloud_seeds": float(np.mean(f1)) if None not in f1 else None,
        "block_unit": "1-degree block", "block_definition": "V==1 pixels grouped by manifest block_id",
        "block_summary": BLOCK_FILE, "block_count": len(rows),
        "reference_scg_metrics_match": reference is not None,
    }
    write_json(args.output / "scg_interface_check.json", payload)
    print(json.dumps({"group": checkpoint["group"], "seed": checkpoint["seed"], "samples": num_samples,
                      "blocks": len(rows), "replays": len(checked),
                      "metrics_match_reference": reference is not None}))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    add_validation_args(p)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--reference", type=Path, help="Original scg_interface_check.json to match")
    p.add_argument("--check-samples", type=int, default=3)
    args = p.parse_args()
    if args.check_samples < 1:
        p.error("--check-samples must be positive")
    evaluate(args)


if __name__ == "__main__":
    main()
