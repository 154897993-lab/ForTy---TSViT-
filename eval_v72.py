"""P1 v7.2 S0–S3 validation and paired spatial-block bootstrap."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import time

import numpy as np
import torch

import cloud_haze_v2 as cloud
from v72_data import file_sha256
from v72_eval_common import (
    RUN_GROUPS, add_validation_args, eval_metadata, evaluation_loader, infer,
    load_checkpoint, validation_data, write_csv, write_json,
)
from v72_metrics import Metrics, metric_definitions


SCENARIOS = (("S0", None),) + tuple(
    (scene, seed) for scene in ("S1", "S2", "S3") for seed in cloud.EVAL_CLOUD_SEEDS
)
BLOCK_FILE = "block_confusions.csv"
SUMMARY_FILE = "eval_summary.json"


def scenario_key(scene, seed):
    return scene if seed is None else f"{scene}:{seed}"


def across_seeds(values):
    values = np.asarray(values, dtype=np.float64)
    return np.stack([values[..., 0],
                     *[np.mean(values[..., i:i+3], axis=-1) for i in (1, 4, 7)],
                     np.mean(values[..., 1:], axis=-1)], axis=-1)


def safe_values(values):
    return [float(v) if np.isfinite(v) else None for v in values]


def cloud_batch(batch, norm, scene, seed):
    if scene == "S0":
        return batch["s2_clean"]
    images = []
    for x, o, sid in zip(batch["s2_clean_ref"].numpy(), batch["obs_mask"].numpy(),
                         batch["id"].tolist(), strict=True):
        cloudy = cloud.apply_eval_scene(x, sid, scene, seed, alpha_op=cloud.MAIN_ALPHA,
                                        target_coverage=cloud.DEFAULT_EVAL_COVERAGE, obs_mask=o)
        images.append(norm.standardize_with_obs_mask(cloudy.x_cloud, o))
    return np.stack(images)


def metrics_rows(scene, seed, metrics):
    for name, row in metrics["classes"].items():
        yield {"scene": scene, "cloud_seed": seed, "class": name, **row,
               **{k: metrics[k] for k in ("forest_macro_f1", "miou", "ece", "valid_pixels")}}


def prediction_arrays(logits):
    confidence, indices = logits.softmax(dim=1).max(dim=1)
    return indices.cpu().numpy() + 1, confidence.cpu().numpy()


def scene_scores(results):
    scores = {scenario_key(*key): metric.report() for key, metric in results.items()}
    means = dict(zip(("S0", "S1", "S2", "S3", "F_cloud"),
                     safe_values(across_seeds([row["forest_macro_f1"] for row in scores.values()])), strict=True))
    return scores, means


def write_evaluation(output, meta, results, *, samples, elapsed):
    scores, means = scene_scores(results)
    output.mkdir(parents=True, exist_ok=True)
    payload = {
        **meta, "samples": samples, "eval_cloud_seeds": list(cloud.EVAL_CLOUD_SEEDS),
        "alpha_op": cloud.MAIN_ALPHA, "target_coverage": cloud.DEFAULT_EVAL_COVERAGE,
        "metric_definitions": metric_definitions(), "scenarios": scores,
        "forest_macro_f1_by_scene": {scene: means[scene] for scene in cloud.EVAL_SCENES},
        "F_cloud": means["F_cloud"], "block_confusion_table": BLOCK_FILE, "elapsed_seconds": elapsed,
    }
    block_rows = ({"scene": scene, "cloud_seed": seed, "block_id": block, "confusion": json.dumps(cm.tolist())}
                  for (scene, seed), metric in results.items() for block, cm in sorted(metric.blocks.items()))
    write_csv(output / BLOCK_FILE, block_rows, ("scene", "cloud_seed", "block_id", "confusion"))
    rows = (row for scene, seed in SCENARIOS
            for row in metrics_rows(scene, seed, scores[scenario_key(scene, seed)]))
    write_csv(output / "metrics.csv", rows,
              ("scene", "cloud_seed", "class", "f1", "iou", "pa", "ua", "support", "bf1",
               "forest_macro_f1", "miou", "ece", "valid_pixels"))
    write_csv(output / "scene_summary.csv",
              ({"scene": name, "forest_macro_f1": value} for name, value in means.items()),
              ("scene", "forest_macro_f1"))
    write_json(output / SUMMARY_FILE, payload)
    return means


@torch.inference_mode()
def evaluate(args):
    norm, dataset, blocks = validation_data(args)
    net, checkpoint = load_checkpoint(args.checkpoint, norm.sha256)
    if checkpoint["group"] not in RUN_GROUPS:
        raise ValueError("This entry evaluates trainable main-table groups A, G, DualSup, CAC")
    if args.export_s0_preds is not None and checkpoint["group"] != "A":
        raise ValueError("--export-s0-preds expects an A checkpoint")
    device = torch.device(args.device)
    net.to(device)
    meta = eval_metadata(args, checkpoint, "cloud_haze_v2")
    results = {key: Metrics() for key in SCENARIOS}
    index_rows = []
    if args.export_s0_preds is not None:
        args.export_s0_preds.mkdir(parents=True, exist_ok=True)
        if any(args.export_s0_preds.iterdir()):
            raise ValueError("Use an empty S0 prediction directory")
        (args.export_s0_preds / "tiles").mkdir()
    start = time.perf_counter()
    for batch in evaluation_loader(dataset, args):
        ids = batch["id"].tolist()
        label, valid = batch["label_raw"].numpy(), batch["valid_mask"].numpy()
        for scene, seed in SCENARIOS:
            logits = infer(net, cloud_batch(batch, norm, scene, seed), device)
            predictions, confidence = prediction_arrays(logits)
            for i, sid in enumerate(ids):
                results[scene, seed].add(predictions[i], label[i], valid[i], confidence[i], blocks[sid])
                if args.export_s0_preds is not None and scene == "S0":
                    relative = f"tiles/{sid}.npz"
                    path = args.export_s0_preds / relative
                    np.savez_compressed(path, sample_id=np.int64(sid),
                                        prediction_raw=np.where(valid[i], predictions[i], 0).astype(np.uint8),
                                        confidence=np.where(valid[i], confidence[i], 0).astype(np.float32),
                                        valid_mask=valid[i])
                    index_rows.append({"sample_id": sid, "block_id": blocks[sid],
                                       "prediction": relative, "sha256": file_sha256(path)})
    if file_sha256(args.val_manifest) != meta["val_manifest_sha256"]:
        raise ValueError("Validation manifest changed during evaluation")
    if args.export_s0_preds is not None:
        write_csv(args.export_s0_preds / "index.csv", index_rows, ("sample_id", "block_id", "prediction", "sha256"))
        write_json(args.export_s0_preds / "provenance.json", {
            **meta, "scene": "S0", "samples": len(index_rows), "index": "index.csv",
            "prediction_ids": "1..8 raw, 0 outside V", "weight_path": str(args.checkpoint.resolve()),
            "confidence": "float32 top-1 softmax; zero outside V",
        })
    means = write_evaluation(args.output, meta, results, samples=len(dataset),
                             elapsed=time.perf_counter() - start)
    print(json.dumps({"group": checkpoint["group"], "samples": len(dataset), "metrics": means}))


def read_block_eval(folder):
    summary = json.loads((folder / SUMMARY_FILE).read_text(encoding="utf8"))
    if summary.get("split") != "validation" or summary.get("official_test_accessed") is not False:
        raise ValueError("Paired bootstrap requires validation-only summaries")
    by_block = {}
    with (folder / BLOCK_FILE).open(encoding="utf8", newline="") as file:
        for row in csv.DictReader(file):
            seed = int(row["cloud_seed"]) if row["cloud_seed"] else None
            key = (row["block_id"], (row["scene"], seed))
            matrix = np.asarray(json.loads(row["confusion"]))
            if (key in by_block or key[1] not in SCENARIOS or matrix.shape != (9, 9)
                or not np.issubdtype(matrix.dtype, np.integer) or np.any(matrix < 0)
                or matrix[0].sum() != 0 or matrix[:, 0].sum() != 0):
                raise ValueError(f"Invalid or duplicate confusion row: {key}")
            by_block[key] = matrix
    blocks = sorted({key[0] for key in by_block})
    if len(blocks) < 2 or len(by_block) != len(blocks) * len(SCENARIOS):
        raise ValueError("Need at least two paired blocks and complete scenario rows")
    matrices = np.array([[by_block[block, scene] for scene in SCENARIOS] for block in blocks])
    for idx, scene in enumerate(SCENARIOS):
        if not np.array_equal(matrices[:, idx].sum(0), summary["scenarios"][scenario_key(*scene)]["confusion"]):
            raise ValueError(f"Block totals differ from summary for {scene}")
    return summary, blocks, matrices


def f1_components(matrices):
    diag = np.diagonal(matrices, axis1=-2, axis2=-1)[..., 1:4]
    support = matrices.sum(-1)[..., 1:4]
    predictions = matrices.sum(-2)[..., 1:4]
    return np.stack((diag, support, predictions), axis=-1)


def reduce_f1(components):
    tp, true, predicted = (components[..., i] for i in range(3))
    scores = np.divide(2 * tp, true + predicted, out=np.zeros_like(tp, dtype=float), where=true+predicted > 0)
    return across_seeds(np.where((true > 0).all(-1), scores.mean(axis=-1), np.nan))


def paired_bootstrap(cac_path, dual_path, *, repeats=2000, seed=20261113):
    if repeats < 2:
        raise ValueError("Bootstrap requires at least two repeats")
    cac, block_ids, a = read_block_eval(cac_path)
    dual, dual_blocks, b = read_block_eval(dual_path)
    if (cac["group"], dual["group"]) != ("CAC", "DualSup"):
        raise ValueError("Pass CAC then DualSup")
    for field in ("generator", "train_seed", "val_manifest_sha256", "norm_stats_sha256",
                  "cloud_haze_v2_sha256", "eval_cloud_seeds", "alpha_op", "target_coverage"):
        if cac[field] != dual[field]:
            raise ValueError(f"Cannot pair results with different {field}")
    for field in ("git_commit", "train_manifest_sha256", "monitor_val_manifest_sha256",
                  "select_val_manifest_sha256", "initial_trunk_sha256", "initial_head_sha256", "training_config"):
        if cac["training_provenance"].get(field) != dual["training_provenance"].get(field):
            raise ValueError(f"Cannot pair checkpoints with different {field}")
    if block_ids != dual_blocks or not np.array_equal(a.sum(-1), b.sum(-1)):
        raise ValueError("Models must evaluate identical geographic blocks and target supports")
    nblocks = len(block_ids)
    totals = np.stack((f1_components(a), f1_components(b)), axis=1).astype(np.float64)
    flat = totals.reshape(nblocks, -1)
    rng = np.random.default_rng(seed)
    values = []
    for start in range(0, repeats, 32):
        weights = rng.multinomial(nblocks, np.full(nblocks, 1/nblocks), size=min(32, repeats-start))
        grouped = (weights @ flat).reshape(-1, *totals.shape[1:])
        reduced = reduce_f1(grouped)
        values.append(100 * (reduced[:, 0] - reduced[:, 1]))
    delta = np.concatenate(values)
    point = np.diff(reduce_f1(totals.sum(axis=0)), axis=0)[0] * -100
    results = {}
    for i, name in enumerate(("S0", "S1", "S2", "S3", "F_cloud")):
        good = delta[:, i][np.isfinite(delta[:, i])]
        if not len(good) or not np.isfinite(point[i]):
            raise ValueError(f"No supported bootstrap estimate for {name}")
        results[name] = {"delta_pp": float(point[i]), "ci95_pp": np.quantile(good, [.025, .975]).tolist(),
                         "valid_repeats": len(good)}
    return {"contrast": "CAC-DualSup", "split": "validation", "blocks": nblocks, "unit": "1-degree block",
            "resampling": "paired percentile bootstrap", "repeats": repeats, "seed": seed,
            "train_seed": cac["train_seed"], "val_manifest_sha256": cac["val_manifest_sha256"], "results": results}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    add_validation_args(p, required=False)
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--export-s0-preds", type=Path, metavar="DIR")
    p.add_argument("--paired-bootstrap", type=Path, nargs=2, metavar=("CAC_DIR", "DUALSUP_DIR"))
    p.add_argument("--bootstrap-repeats", type=int, default=2000)
    p.add_argument("--bootstrap-seed", type=int, default=20261113)
    args = p.parse_args()
    if args.paired_bootstrap:
        result = paired_bootstrap(*args.paired_bootstrap, repeats=args.bootstrap_repeats, seed=args.bootstrap_seed)
        write_json(args.output / "paired_bootstrap.json", result)
        print(json.dumps(result))
    elif all((args.checkpoint, args.val_manifest, args.data_root, args.norm_stats)):
        evaluate(args)
    else:
        p.error("Provide checkpoint, validation manifest, data root and norm stats, or paired bootstrap input")


if __name__ == "__main__":
    main()
