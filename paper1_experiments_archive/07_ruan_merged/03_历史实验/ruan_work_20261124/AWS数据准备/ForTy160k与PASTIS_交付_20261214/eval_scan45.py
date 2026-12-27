"""Run the frozen ForTy concentration sweep on validation tiles."""
import argparse
import csv
import gzip
import hashlib
import json
import statistics
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Subset

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "repo"))

import cloud_haze_v2 as cloud
from metrics_reference import summarize
from scan_s3_view import s3_view
from v72_eval_common import add_validation_args, load_checkpoint, validation_data

SAMPLES = 19661
VAL_SHA = "9e9f41aa8b3777654bf44f20ea3abecd3e509706541ea4ed33e8caef7ed24ac3"
NORM_SHA = "bbe9370b99efc208be45b0b609eacc99093e1a6d633f2d8caeeb7e158023d6a0"
GRID_SHA = "bfae7f50e8b2cb2fd2856a937e668899e6213b09a74fe9390f1880887d0c52e5"
PREVIOUS_SCAN_SHAS = (
    "21a693dec3838f50fc9bb4413d93d52be56ee75d18268224aa2827def44f91d2",
    "042ce11640105970a2f91e1c4a3df539c9a780fcd9aaeb337e9cb6f95fd72e2b",
)
CHECKPOINTS = {
    "DualSup": (
        "5c8159d9254fba1bff175da18dfde6e4ff02bdb0b32724216040783e67cc50d2",
        "5ce24cfed2bb145b41be72d58cc6c3b70cf8cb63d1046f731682f7718816d3b0",
        "6718816da097b0ef3218b9824154cef691c078d5359e261c5151ebd9f7e5041b",
    ),
    "CACstar": (
        "178b0f9de2708bd98949b9c8153018b4b2278cdcdbdb969220e4c8adeb0d2e85",
        "a9d51b2538601b5b73b4153eebf1d9a39ec491d5f783d1dab3d7e5db4fda4678",
        "cfd4e280d9a08eb750480785df4c4463b6419f1d7b9c2598aa3dc22d9bf360e7",
    ),
}


def digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def read_grid(path):
    if digest(path) != GRID_SHA:
        raise ValueError("Expected the locked 45-job manifest")
    groups = defaultdict(list)
    with path.open(encoding="utf-8", newline="") as source:
        for row in csv.DictReader(source):
            groups[float(row["coverage"]), int(row["cloud_seed"])].append(row)
    return groups


class ScanViews(Dataset):
    def __init__(self, data, norm, coverage, seed, rows):
        self.data = data
        self.norm = norm
        self.coverage = coverage
        self.seed = seed
        self.conditions = [(scene, float(row["alpha_op"])) for row in rows
                           for scene in ("S1", "S2", "S3") if row[scene] == "evaluate"]

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        item = self.data[index]
        reflectance = item["s2_clean_ref"].numpy()
        obs = item["obs_mask"].numpy()
        sid = int(item["id"])
        near = cloud.apply_eval_scene(reflectance, sid, "S1", self.seed,
                                      target_coverage=self.coverage, obs_mask=obs)
        masks = {"S1": near.soft_mask}
        if self.coverage < 0.8:
            height, width = reflectance.shape[1:3]
            seed = cloud.derived_seed("eval_pair", self.seed, sid)
            rng = np.random.default_rng(cloud.derived_seed("eval_seasons", self.seed, sid))
            a, b = sorted(map(int, rng.permutation(4)[:2]))
            geometry = dict(target_coverage=self.coverage, tile_size=height,
                            canvas_size=max(cloud.DEFAULT_CANVAS_SIZE, 2 * height))
            try:
                pair = cloud.sample_paired_s2_s3_masks(seed, **geometry)
            except RuntimeError as error:
                if not str(error).startswith("Failed to sample S2 mask with IoU <"):
                    raise
                pair = cloud.sample_paired_s2_s3_masks(seed, **geometry, max_attempts=4096)
                print(f"SCAN_S2_RETRY sample={sid} coverage={self.coverage:.2f} cloud_seed={self.seed} "
                      f"S2_IoU={pair['S2'][2]:.8f} S3_IoU={pair['S3'][2]:.8f}", flush=True)
            for scene in ("S2", "S3"):
                first, second, _ = pair[scene]
                masks[scene] = np.zeros((4, height, width), dtype=np.float32)
                masks[scene][a], masks[scene][b] = first, second

        images = []
        for scene, alpha in self.conditions:
            if scene == "S3" and self.coverage == 0.8:
                mixed, _, _ = s3_view(reflectance, sid, self.seed, self.coverage, alpha, obs)
            else:
                mixed = cloud.mix_reflectance(reflectance, masks[scene], alpha_op=alpha, obs_mask=obs)
            normalized = self.norm.standardize_with_obs_mask(mixed, obs)
            images.append(np.ascontiguousarray(normalized.transpose(0, 3, 1, 2))
                          .reshape(40, *normalized.shape[1:3]))
        return sid, item["label_raw"], item["valid_mask"], np.stack(images)


@torch.inference_mode()
def scan_group(args, views, stop_count, models, blocks, block_names):
    options = {"prefetch_factor": 1} if args.workers else {}
    loader = DataLoader(views, batch_size=args.batch_size, num_workers=args.workers,
                        shuffle=False, pin_memory=False, **options)
    matrices = np.zeros((len(models), len(views.conditions), len(block_names), 9, 9), dtype=np.int64)
    block_indexes = {name: index for index, name in enumerate(block_names)}
    seen = 0
    started = time.monotonic()
    for ids, raw_label, raw_valid, inputs in loader:
        label = raw_label.to(device=args.device, dtype=torch.int64)
        valid = raw_valid.to(device=args.device, dtype=torch.bool)
        offsets = torch.arange(len(ids), device=args.device).view(-1, 1, 1) * 81
        encoded = (offsets + 9 * label)[valid]
        indexes = [block_indexes[blocks[sid]] for sid in ids.tolist()]
        for condition_id in range(len(views.conditions)):
            images = inputs[:, condition_id].to(args.device)
            for model_id, model in enumerate(models.values()):
                logits = model(images)
                if not bool(torch.isfinite(logits).all()):
                    raise ValueError("Non-finite inference result")
                predicted = logits.argmax(dim=1)[valid] + 1
                cm = torch.bincount(encoded + predicted, minlength=81 * len(ids)).reshape(-1, 9, 9)
                np.add.at(matrices[model_id, condition_id], indexes, cm.cpu().numpy())
        seen += len(ids)
        if seen % 800 == 0 or seen == stop_count:
            elapsed = time.monotonic() - started
            print(f"SCAN_PROGRESS {args.family} coverage={views.coverage:.2f} cloud_seed={views.seed} "
                  f"{seen}/{stop_count} seconds={elapsed:.1f}", flush=True)
    if seen != stop_count:
        raise ValueError(f"Expected {stop_count} samples, got {seen}")
    return matrices


def report_rows(rows, conditions, models, matrices):
    results = []
    for model_id, name in enumerate(models):
        for row in rows:
            alpha = float(row["alpha_op"])
            scores = {}
            for scene in ("S1", "S2", "S3"):
                if row[scene] == "evaluate":
                    idx = conditions.index((scene, alpha))
                    scores[scene] = summarize(matrices[model_id, idx].sum(axis=0))["forest_macro_f1"]
                else:
                    scores[scene] = None
            scores["F_cloud"] = (statistics.mean(scores.values()) if row["F_cloud"] != "N/A"
                                 and all(score is not None for score in scores.values()) else None)
            results.append(dict(model=name, **{k: row[k] for k in ("part", "coverage", "alpha_op", "cloud_seed")},
                                **scores))
    return results


def parity(views, data, norm):
    for index in (0, 1, 2):
        entry = data[index]
        sid, _, _, actual = views[index]
        x = entry["s2_clean_ref"].numpy()
        obs = entry["obs_mask"].numpy()
        for position, (scene, alpha) in enumerate(views.conditions):
            if scene == "S3" and views.coverage == 0.8:
                mixed, _, _ = s3_view(x, sid, views.seed, views.coverage, alpha, obs)
            else:
                mixed = cloud.apply_eval_scene(x, sid, scene, views.seed, alpha_op=alpha,
                                               target_coverage=views.coverage, obs_mask=obs).x_cloud
            reference = norm.standardize_with_obs_mask(mixed, obs)
            reference = np.ascontiguousarray(reference.transpose(0, 3, 1, 2)).reshape(actual[position].shape)
            if not np.array_equal(actual[position], reference):
                raise ValueError(f"View differs from frozen reference for {scene}, coverage {views.coverage}")


def atomic_json(path, payload):
    temporary = path.with_suffix(path.suffix + ".tmp")
    with gzip.open(temporary, "wt", encoding="utf-8") as out:
        json.dump(payload, out, separators=(",", ":"), allow_nan=False)
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_validation_args(parser)
    parser.add_argument("--family", choices=CHECKPOINTS, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--grid", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--partition", type=int, default=0)
    parser.add_argument("--partitions", type=int, default=1)
    parser.add_argument("--s3-output", required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    if digest(args.val_manifest) != VAL_SHA or digest(args.norm_stats) != NORM_SHA:
        raise ValueError("Evaluation manifest or normalization changed")
    groups = read_grid(args.grid)
    norm, data, blocks = validation_data(args)
    if len(data) != SAMPLES or len(blocks) != SAMPLES:
        raise ValueError("Expected 19,661 unique validation samples")
    models = {}
    hashes = {}
    for seed, expected in enumerate(CHECKPOINTS[args.family], start=13):
        name = f"{args.family}{seed}"
        path = args.weights / name / "best.pt"
        if digest(path) != expected:
            raise ValueError(f"{name} checkpoint SHA-256 mismatch")
        group = "DualSup" if args.family == "DualSup" else "CAC"
        model, checkpoint = load_checkpoint(path, norm.sha256, group=group)
        if checkpoint["seed"] != 20261100 + seed:
            raise ValueError(f"{name} checkpoint seed mismatch")
        models[name] = model.to(args.device)
        hashes[name] = expected
    metadata = dict(split="validation", official_test_accessed=False, val_manifest_sha256=VAL_SHA,
                    norm_sha256=NORM_SHA, grid_sha256=GRID_SHA, script_sha256=digest(Path(__file__)),
                    engine_sha256=cloud.source_sha256(), weights=hashes, family=args.family, smoke=args.smoke)
    if args.smoke:
        smoke = Subset(data, list(range(16)))
        for coverage in (0.4, 0.6, 0.8):
            seed = 20261202
            views = ScanViews(smoke, norm, coverage, seed, groups[coverage, seed][:1])
            parity(views, data, norm)
            data.close()
            scan_group(args, views, len(smoke), models, blocks, sorted(set(blocks.values())))
        print(f"SCAN_SMOKE_OK {args.family}", flush=True)
        return
    args.output.mkdir(parents=True, exist_ok=True)
    block_names = sorted(set(blocks.values()))
    selected = sorted(groups.items())[args.partition::args.partitions]
    for (coverage, seed), rows in selected:
        path = args.output / f"coverage{round(coverage * 100):02d}_{seed}.json.gz"
        expected = dict(metadata, coverage=coverage, cloud_seed=seed, samples=SAMPLES)
        if path.is_file():
            with gzip.open(path, "rt", encoding="utf-8") as source:
                existing = json.load(source)
            if (existing["script_sha256"] not in (metadata["script_sha256"], *PREVIOUS_SCAN_SHAS)
                    or any(existing[key] != value for key, value in expected.items() if key != "script_sha256")):
                raise ValueError(f"Incompatible result {path}")
            print(f"SCAN_REUSE {path.name}", flush=True)
        else:
            views = ScanViews(data, norm, coverage, seed, rows)
            matrices = scan_group(args, views, SAMPLES, models, blocks, block_names)
            scores = report_rows(rows, views.conditions, models, matrices)
            if any(row[scene] is None for row in scores for scene in ("S1", "S3")):
                raise ValueError("Missing required scene metric")
            atomic_json(path, dict(expected, conditions=views.conditions, models=list(models), blocks=block_names,
                                   scores=scores, confusion=matrices.tolist()))
        subprocess.run(["aws", "s3", "cp", str(path), args.s3_output.rstrip("/") + "/" + path.name,
                        "--only-show-errors", "--checksum-algorithm", "SHA256"], check=True)
        print(f"SCAN_GROUP_DONE {args.family} {path.name} jobs={len(rows)}", flush=True)
    print(f"SCAN_PARTITION_DONE {args.family} {args.partition}/{args.partitions}", flush=True)


if __name__ == "__main__":
    main()
