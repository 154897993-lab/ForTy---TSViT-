"""Matched S2/S3 opacity and coverage sweeps on frozen validation only."""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

import cloud_haze_v2 as cloud
from metrics_reference import summarize
from v72_data import file_sha256
from v72_eval_common import add_validation_args, infer, load_checkpoint, validation_data, write_json

SEED = 20261113
VAL_SHA = "9e9f41aa8b3777654bf44f20ea3abecd3e509706541ea4ed33e8caef7ed24ac3"
WEIGHT_SHA = {
    "DualSup": "5c8159d9254fba1bff175da18dfde6e4ff02bdb0b32724216040783e67cc50d2",
    "CACstar": "178b0f9de2708bd98949b9c8153018b4b2278cdcdbdb969220e4c8adeb0d2e85",
}
# The (0.40, 0.60) cell already exists in both full-validation receipts.
GRID = {40: (35, 85), 70: (60, 85), 20: (60,)}
SCENES = ("S2", "S3")


class ScanViews(Dataset):
    def __init__(self, data, norm, coverage, alphas, seed):
        self.data, self.norm = data, norm
        self.coverage, self.alphas, self.seed = coverage, alphas, seed

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        item = self.data[index]
        reflectance = item["s2_clean_ref"].numpy()
        obs = item["obs_mask"].numpy()
        sid = int(item["id"])
        views = {}
        geometry = {}
        for scene in SCENES:
            result = cloud.apply_eval_scene(
                reflectance, sid, scene, self.seed, alpha_op=cloud.MAIN_ALPHA,
                target_coverage=self.coverage, obs_mask=obs,
            )
            geometry[scene] = np.array([
                max(abs(x - self.coverage) for x in result.coverage_actual.values()),
                result.cross_season_iou,
            ])
            for alpha in self.alphas:
                mixed = cloud.mix_reflectance(reflectance, result.soft_mask, alpha_op=alpha / 100, obs_mask=obs)
                views[f"{scene}_{alpha}"] = self.norm.standardize_with_obs_mask(mixed, obs)
        return item["id"], item["label_raw"], item["valid_mask"], views, geometry


@torch.inference_mode()
def run_cell(args, dataset, norm, blocks, models, coverage, alphas, seed, output, meta):
    views = ScanViews(dataset, norm, coverage / 100, alphas, seed)
    device = torch.device(args.device)
    loader = DataLoader(views, batch_size=args.batch_size, num_workers=args.workers,
                        shuffle=False, pin_memory=device.type == "cuda")
    matrices = defaultdict(lambda: defaultdict(lambda: np.zeros((9, 9), dtype=np.int64)))
    geometry = {scene: {"coverage_ok": 0, "iou_ok": 0, "iou_sum": 0.0} for scene in SCENES}
    seen = 0
    for ids, raw_label, raw_valid, inputs, batch_geometry in loader:
        label = raw_label.to(device=device, dtype=torch.int64)
        valid = raw_valid.to(device=device, dtype=torch.bool)
        ids = ids.tolist()
        offsets = torch.arange(len(ids), device=device, dtype=torch.int64).view(-1, 1, 1) * 81
        encoded_label = offsets + 9 * label
        for name, model in models.items():
            for condition, images in inputs.items():
                pred = infer(model, images, device).argmax(dim=1) + 1
                bins = (encoded_label + pred)[valid]
                cms = torch.bincount(bins, minlength=81 * len(ids)).reshape(-1, 9, 9).cpu().numpy()
                for sid, cm in zip(ids, cms, strict=True):
                    matrices[name, condition][blocks[sid]] += cm
        for scene, stats in batch_geometry.items():
            stats = stats.numpy()
            geo = geometry[scene]
            geo["coverage_ok"] += int(np.count_nonzero(stats[:, 0] <= 0.03))
            iou_ok = stats[:, 1] >= cloud.S3_MIN_IOU if scene == "S3" else stats[:, 1] <= cloud.S2_MAX_IOU
            geo["iou_ok"] += int(np.count_nonzero(iou_ok))
            geo["iou_sum"] += float(stats[:, 1].sum())
        seen += len(ids)
        if seen % 2048 == 0:
            print(f"coverage={coverage} seed={seed} validation={seen}/{len(dataset)}", flush=True)
    if seen != len(dataset):
        raise RuntimeError(f"Evaluated {seen} of {len(dataset)} rows")
    result = {}
    for (name, condition), per_block in matrices.items():
        total = np.sum(list(per_block.values()), axis=0)
        result.setdefault(name, {})[condition] = {
            "metrics": summarize(total),
            "blocks": {block: cm.tolist() for block, cm in sorted(per_block.items())},
        }
    report = {**meta, "samples": seen, "coverage_pct": coverage, "alpha_pct": list(alphas),
              "cloud_seed": seed, "geometry": geometry, "results": result}
    temp = output.with_suffix(".tmp")
    write_json(temp, report)
    temp.replace(output)
    print(f"COMPLETE coverage={coverage} seed={seed} samples={seen}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_validation_args(parser)
    parser.add_argument("--dualsup", type=Path, required=True)
    parser.add_argument("--cacstar", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if file_sha256(args.val_manifest) != VAL_SHA:
        raise ValueError("Expected the frozen full validation manifest")
    norm, data, blocks = validation_data(args)
    if len(data) != 19661 or len(blocks) != 19661:
        raise ValueError("Expected 19,661 unique validation samples")
    models = {}
    for name, path, group in (("DualSup", args.dualsup, "DualSup"), ("CACstar", args.cacstar, "CAC")):
        if file_sha256(path) != WEIGHT_SHA[name]:
            raise ValueError(f"Unexpected {name} checkpoint SHA-256")
        model, checkpoint = load_checkpoint(path, norm.sha256, group=group)
        if checkpoint["seed"] != SEED:
            raise ValueError(f"Unexpected {name} seed")
        models[name] = model.to(args.device)
    args.output.mkdir(parents=True, exist_ok=True)
    meta = {"split": "validation", "official_test_accessed": False, "train_seed": SEED,
            "weights": WEIGHT_SHA, "validation_sha256": VAL_SHA, "norm_sha256": norm.sha256,
            "cloud_sha256": cloud.source_sha256(), "smoke": args.smoke}
    if args.smoke:
        data = torch.utils.data.Subset(data, list(range(16)))
        run_cell(args, data, norm, blocks, models, 40, GRID[40], cloud.EVAL_CLOUD_SEEDS[0],
                 args.output / "smoke.json", meta)
        return
    for coverage, alphas in GRID.items():
        for seed in cloud.EVAL_CLOUD_SEEDS:
            file = args.output / f"coverage{coverage}_{seed}.json"
            if file.is_file():
                saved = json.loads(file.read_text())
                expected = {**meta, "samples": len(data), "coverage_pct": coverage,
                            "alpha_pct": list(alphas), "cloud_seed": seed}
                if any(saved.get(k) != v for k, v in expected.items()):
                    raise ValueError(f"Existing cell carries different provenance: {file}")
                print(f"REUSE {file.name}", flush=True)
            else:
                run_cell(args, data, norm, blocks, models, coverage, alphas, seed, file, meta)
    temp = args.output / "complete.tmp"
    write_json(temp, {**meta, "samples": len(data), "coverage_pct": list(GRID),
                      "eval_cloud_seeds": list(cloud.EVAL_CLOUD_SEEDS)})
    temp.replace(args.output / "complete.json")


if __name__ == "__main__":
    main()
