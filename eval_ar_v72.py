"""Validation-only A+R oracle recovery and observation/metric isolation checks."""
from __future__ import annotations

import argparse
import csv
import inspect
import json
from pathlib import Path
import time
import warnings

import numpy as np
import torch

import cloud_haze_v2 as cloud
from eval_v72 import SCENARIOS, prediction_arrays, scene_scores, write_evaluation
from train_v72 import git_head_commit
from v72_data import file_sha256
from v72_eval_common import (
    add_validation_args, eval_metadata, evaluation_loader, infer,
    load_checkpoint, validation_data, write_json,
)
from v72_metrics import Metrics


def restore_cloudy_ref(x_cloudy_ref, cloud_binary_mask, obs_mask):
    """Replace observed cloudy bands by the median of observed clear seasons."""
    if (x_cloudy_ref.ndim != 4 or obs_mask.shape != x_cloudy_ref.shape
        or cloud_binary_mask.shape != x_cloudy_ref.shape[:-1]
        or obs_mask.dtype != np.bool_ or cloud_binary_mask.dtype != np.bool_):
        raise ValueError("Expected reflectance/O [T,H,W,B] and a binary cloud mask [T,H,W]")
    cloudy = cloud_binary_mask[..., None]
    use_donor = (~cloudy) & obs_mask
    count = use_donor.sum(axis=0, keepdims=True)
    ordered = np.sort(np.where(use_donor, x_cloudy_ref, np.inf), axis=0)
    lo = np.take_along_axis(ordered, np.maximum(count - 1, 0) // 2, axis=0)
    hi = np.take_along_axis(ordered, count // 2, axis=0)
    median = (lo + hi) * 0.5
    return np.where(cloudy & obs_mask & (count > 0), median, x_cloudy_ref)


class CleanPredictions:
    def __init__(self, directory, metadata, blocks):
        self.directory = directory.resolve()
        provenance = json.loads((self.directory / "provenance.json").read_text(encoding="utf8"))
        for key in ("split", "official_test_accessed", "val_manifest_sha256", "norm_stats_sha256",
                    "checkpoint_sha256", "cloud_haze_v2_sha256", "train_seed"):
            if provenance.get(key) != metadata[key]:
                raise ValueError(f"S0 prediction provenance mismatch: {key}")
        if provenance.get("scene") != "S0" or provenance.get("group") != "A":
            raise ValueError("Expected cached S0 predictions from the A checkpoint")
        self.rows = {}
        with (self.directory / "index.csv").open(encoding="utf8", newline="") as stream:
            for row in csv.DictReader(stream):
                sid = int(row["sample_id"])
                if sid in self.rows or row["block_id"] != blocks.get(sid) or row["prediction"] != f"tiles/{sid}.npz":
                    raise ValueError(f"Unexpected S0 prediction index row: {sid}")
                self.rows[sid] = row
        if self.rows.keys() != blocks.keys() or provenance.get("samples") != len(self.rows):
            raise ValueError("S0 prediction cache must cover this exact validation manifest")

    def load(self, sid, valid):
        row = self.rows[sid]
        path = (self.directory / row["prediction"]).resolve()
        if not path.is_relative_to(self.directory) or file_sha256(path) != row["sha256"]:
            raise ValueError(f"S0 cached prediction checksum differs: {sid}")
        with np.load(path, allow_pickle=False) as record:
            pred = record["prediction_raw"]
            confidence = record["confidence"] if "confidence" in record else None
            if int(record["sample_id"]) != sid or not np.array_equal(record["valid_mask"], valid):
                raise ValueError(f"S0 cache sample or V mask differs: {sid}")
        if (pred.shape != valid.shape or not np.issubdtype(pred.dtype, np.integer)
            or np.any((pred[valid] < 1) | (pred[valid] > 8)) or np.any(pred[~valid])):
            raise ValueError(f"Invalid cached S0 labels: {sid}")
        if confidence is not None and (confidence.shape != valid.shape or not np.isfinite(confidence).all()
                                      or np.any((confidence < 0) | (confidence > 1))):
            raise ValueError(f"Invalid cached S0 confidences: {sid}")
        return pred, confidence


class IsolationCheck:
    """Audit the real inference path and explicitly probe absent donor observations."""

    def __init__(self):
        parameters = tuple(inspect.signature(restore_cloudy_ref).parameters)
        if parameters != ("x_cloudy_ref", "cloud_binary_mask", "obs_mask"):
            raise ValueError("Recovery accepts only cloudy reflectance, cloud masks and O")
        self.parameters = parameters
        self.counts = dict(restored_observed_bands=0, observed_bands_without_donor=0,
                           missing_observation_bands=0, controlled_no_donor_cases=0, invalid_logits_changed=0)
        self.deltas = dict(donor_median_max_abs_delta=0.0, O0_perturbation_valid_max_abs_delta=0.0,
                           O0_after_standardization_max_abs=0.0, no_donor_max_abs_delta=0.0)

    def check_view(self, x, mask, o, restored, standardized):
        donors = o & ~mask[..., None]
        missing_donor = mask[..., None] & o & ~donors.any(axis=0)
        targets = mask[..., None] & o & donors.any(axis=0)
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", "All-NaN slice encountered", RuntimeWarning)
            expected_median = np.nanmedian(np.where(donors, x, np.nan), axis=0)
        expected = np.broadcast_to(expected_median, x.shape)
        missing_input = np.where(o, x, np.float32(0.987651))
        changed = restore_cloudy_ref(missing_input, mask, o)
        findings = {
            "donor_median_max_abs_delta": np.max(np.abs(restored[targets] - expected[targets]), initial=0),
            "O0_perturbation_valid_max_abs_delta": np.max(np.abs(changed[o] - restored[o]), initial=0),
            "O0_after_standardization_max_abs": np.max(np.abs(standardized[~o]), initial=0),
            "no_donor_max_abs_delta": np.max(np.abs(restored[missing_donor] - x[missing_donor]), initial=0),
        }
        self.counts["restored_observed_bands"] += int(targets.sum())
        self.counts["observed_bands_without_donor"] += int(missing_donor.sum())
        self.counts["missing_observation_bands"] += int((~o).sum())
        if not self.counts["controlled_no_donor_cases"] and np.any(mask[..., None] & o):
            t, h, w, b = np.argwhere(mask[..., None] & o)[0]
            controlled_o = o.copy()
            controlled_o[:, h, w, b] = False
            controlled_o[t, h, w, b] = True
            controlled = restore_cloudy_ref(x, mask, controlled_o)
            findings["no_donor_max_abs_delta"] = max(findings["no_donor_max_abs_delta"],
                                                      abs(controlled[t,h,w,b] - x[t,h,w,b]))
            self.counts["controlled_no_donor_cases"] = 1
        for key, value in findings.items():
            self.deltas[key] = max(self.deltas[key], float(value))
        if not np.isfinite(restored).all() or not np.isfinite(standardized).all() or any(findings.values()):
            raise ValueError(f"A+R restoration isolation failed: {findings}")

    def perturb_logits(self, logits, valid):
        keep = torch.as_tensor(valid, device=logits.device)[:, None]
        alternate = (logits.argmax(dim=1, keepdim=True) + 1) % logits.shape[1]
        replacement = torch.full_like(logits, -80).scatter_(1, alternate, 80.0)
        changed = torch.where(keep, logits, replacement)
        self.counts["invalid_logits_changed"] += int((changed != logits).sum().item())
        return prediction_arrays(changed)

    def report(self, original, perturbed):
        base, means = scene_scores(original)
        altered, altered_means = scene_scores(perturbed)
        if (base != altered or means != altered_means or not all(self.counts[key] for key in
                ("restored_observed_bands", "missing_observation_bands", "controlled_no_donor_cases", "invalid_logits_changed"))):
            raise ValueError("Missing isolation coverage or V=0 logits changed the metrics")
        if any(means[scene] is None for scene in (*cloud.EVAL_SCENES, "F_cloud")):
            raise ValueError("Isolation sample must include all three forest classes")
        return {
            "passed": True, "recovery_parameters": self.parameters,
            "label_and_clean_reference_excluded": True, "finite_output": True,
            "coverage": self.counts, **self.deltas,
            "V0_logits_metric_max_abs_delta": {"forest_macro_f1": 0.0, "miou": 0.0, "F_cloud": 0.0,
                                              "BF1": 0.0, "ECE": 0.0, "PA_UA": 0.0},
            "all_scenario_metrics_and_confusions_equal": True,
        }


def recovered_batch(batch, norm, scene, seed, isolation):
    frames = []
    for x, o, sid in zip(batch["s2_clean_ref"].numpy(), batch["obs_mask"].numpy(),
                         batch["id"].tolist(), strict=True):
        # The clean reference belongs to scenario generation only.
        sample = cloud.apply_eval_scene(x, sid, scene, seed, alpha_op=cloud.MAIN_ALPHA,
                                        target_coverage=cloud.DEFAULT_EVAL_COVERAGE, obs_mask=o)
        mask = cloud.binary_mask(sample.soft_mask)
        restored = restore_cloudy_ref(sample.x_cloud, mask, o)
        z = norm.standardize_with_obs_mask(restored, o)
        if isolation is not None:
            isolation.check_view(sample.x_cloud, mask, o, restored, z)
        frames.append(z)
    return np.stack(frames)


@torch.inference_mode()
def evaluate(args):
    norm, dataset, blocks = validation_data(args)
    net, checkpoint = load_checkpoint(args.checkpoint, norm.sha256, group="A")
    device = torch.device(args.device)
    net.to(device)
    meta = eval_metadata(args, checkpoint, "cloud_haze_v2_A+R")
    cache = CleanPredictions(args.s0_preds_dir, meta, blocks) if args.s0_preds_dir else None
    isolation = IsolationCheck() if args.verify_isolation else None
    base = {key: Metrics() for key in SCENARIOS}
    perturbed = {key: Metrics() for key in SCENARIOS} if isolation else None
    start = time.perf_counter()
    for batch in evaluation_loader(dataset, args):
        ids = batch["id"].tolist()
        label, valid = batch["label_raw"].numpy(), batch["valid_mask"].numpy()
        for scene, seed in SCENARIOS:
            cached = cache is not None and scene == "S0"
            logits = None
            if not cached or args.verify_s0_preds or isolation:
                view = batch["s2_clean"] if scene == "S0" else recovered_batch(batch, norm, scene, seed, isolation)
                logits = infer(net, view, device)
                predictions, confidence = prediction_arrays(logits)
            if cached:
                tiles = [cache.load(sid, mask) for sid, mask in zip(ids, valid, strict=True)]
                cached_pred = np.stack([item[0] for item in tiles])
                if logits is not None and not np.array_equal(cached_pred[valid], predictions[valid]):
                    raise ValueError("S0 cached predictions differ from direct A inference")
                if any(item[1] is None for item in tiles):
                    if logits is None:
                        raise ValueError("Legacy S0 cache lacks ECE confidences; use --verify-s0-preds or re-export")
                    confidence = np.stack([source if source is not None else confidence[i]
                                           for i, (_, source) in enumerate(tiles)])
                else:
                    confidence = np.stack([item[1] for item in tiles])
                predictions = cached_pred
            if isolation:
                mod_pred, mod_conf = isolation.perturb_logits(logits, valid)
                if cached:
                    mod_pred = np.where(valid, predictions, mod_pred)
                    mod_conf = np.where(valid, confidence, mod_conf)
            for i, sid in enumerate(ids):
                base[scene, seed].add(predictions[i], label[i], valid[i], confidence[i], blocks[sid])
                if isolation:
                    perturbed[scene, seed].add(mod_pred[i], label[i], valid[i], mod_conf[i], blocks[sid])
    if file_sha256(args.val_manifest) != meta["val_manifest_sha256"]:
        raise ValueError("Validation manifest changed during A+R evaluation")
    meta.update(group="A+R", source_checkpoint_group="A", git_commit=git_head_commit(full=True),
                device=str(device), s0_source="cache" if cache else "inference",
                s0_cache_predictions_verified=bool(cache and (args.verify_s0_preds or isolation)))
    if isolation:
        evidence = isolation.report(base, perturbed)
    means = write_evaluation(args.output, meta, base, samples=len(dataset), elapsed=time.perf_counter()-start)
    if isolation:
        write_json(args.output / "ar_isolation_check.json", {**meta, **evidence, "sample_ids": sorted(blocks)})
    print(json.dumps({"group": "A+R", "samples": len(dataset), "metrics": means}))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    add_validation_args(p)
    p.add_argument("--checkpoint", type=Path, required=True, help="The same-seed A checkpoint")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--s0-preds-dir", type=Path)
    p.add_argument("--verify-s0-preds", action="store_true")
    p.add_argument("--verify-isolation", action="store_true")
    args = p.parse_args()
    if args.verify_s0_preds and args.s0_preds_dir is None:
        p.error("--verify-s0-preds requires --s0-preds-dir")
    evaluate(args)


if __name__ == "__main__":
    main()
