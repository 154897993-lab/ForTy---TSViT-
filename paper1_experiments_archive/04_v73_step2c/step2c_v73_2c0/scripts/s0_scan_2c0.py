"""Step 2C-0 last-three-epoch re-selection on full val_19661 (S0 clean only).

Loads all recalibrated checkpoints (4 groups x 3 seeds x epochs 23/24/25),
runs a single deterministic S0 pass over validation_manifest.csv, and computes
the clean three-class forest Macro F1 (natural/planted/tree_crops) per
checkpoint. Selection per (group, seed) is the highest S0; ties go to the
earlier epoch. Writes last3_recal_s0.csv and selection_2c0.json.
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
sys.path.insert(0, str(REPO))

from forty_adapter import flatten_s2  # noqa: E402
from metrics_reference import summarize  # noqa: E402
from v72_data import NormStats, file_sha256  # noqa: E402
from v72_eval_common import load_checkpoint, require_frozen_cloud, validation_data, write_csv, write_json  # noqa: E402
from v72_metrics import pixel_confusion  # noqa: E402

VAL_SHA256 = "9e9f41aa8b3777654bf44f20ea3abecd3e509706541ea4ed33e8caef7ed24ac3"
SEED_DIRS = {
    20261113: Path("/home/ubuntu/paper1-v72/step2a_seed20261113"),
    20261114: Path("/home/ubuntu/paper1-v72/step2b_seed20261114"),
    20261115: Path("/home/ubuntu/paper1-v72/step2b_seed20261115"),
}


def load_log(path: Path) -> list[dict]:
    with path.open(encoding="utf8", newline="") as fh:
        return list(csv.DictReader(fh))


def original_selected_epoch(group: str, seed: int):
    path = SEED_DIRS[seed] / "train" / group / "run_summary.json"
    if not path.is_file():
        return None
    data = json.loads(path.read_text(encoding="utf8"))
    value = data.get("selected_last3_epoch")
    return int(value) if value is not None else None


class Args:
    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recal-log", type=Path, default=WORK / "01_recal" / "recalibration_log.csv")
    parser.add_argument("--val-manifest", type=Path, default=Path("/home/ubuntu/paper1-v72/step2a_seed20261113/inputs/validation_manifest.csv"))
    parser.add_argument("--norm-stats", type=Path, default=Path("/home/ubuntu/paper1-v72/step2a_seed20261113/inputs/norm_stats.json"))
    parser.add_argument("--data-root", type=Path, default=Path("/opt/dlami/nvme/paper1-v72-step2a/data_npz"))
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", type=Path, default=WORK / "02_s0_scan")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    require_frozen_cloud()
    if file_sha256(args.val_manifest) != VAL_SHA256:
        raise RuntimeError("validation_manifest.csv hash changed")
    norm = NormStats.from_json(args.norm_stats)
    data_args = Args(val_manifest=args.val_manifest, norm_stats=args.norm_stats,
                     data_root=args.data_root, storage="tar_npz", scale_mode="reflectance",
                     skip_sha256_check=True, batch_size=args.batch_size, workers=args.workers,
                     device=args.device)
    _, dataset, _ = validation_data(data_args, need_blocks=False)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.workers, pin_memory=True)
    expected = len(dataset)

    records = load_log(args.recal_log)
    if len(records) != 36:
        raise RuntimeError(f"Expected 36 recalibrated checkpoints, got {len(records)}")
    models = []
    for record in sorted(records, key=lambda r: (r["group"], int(r["seed"]), int(r["epoch"]))):
        path = Path(record["recalibrated_checkpoint"])
        if file_sha256(path) != record["recalibrated_sha256"]:
            raise RuntimeError(f"Recalibrated checkpoint hash changed: {path}")
        model, checkpoint = load_checkpoint(path, norm.sha256, group=record["group"])
        model.to(args.device).eval()
        models.append({
            "run_id": record["run_id"], "group": record["group"], "seed": int(record["seed"]),
            "epoch": int(record["epoch"]), "path": str(path),
            "sha256": record["recalibrated_sha256"], "model": model,
        })
    print(f"[s0] {len(models)} recalibrated models on {args.device}, validating {expected} samples", flush=True)

    confusions = [np.zeros((9, 9), dtype=np.int64) for _ in models]
    seen = 0
    with torch.inference_mode():
        for batch in loader:
            x = flatten_s2(batch["s2_clean"]).to(args.device, non_blocking=True)
            label = batch["label_raw"].numpy()
            valid = batch["valid_mask"].numpy()
            for i, entry in enumerate(models):
                pred = entry["model"](x).argmax(dim=1).cpu().numpy().astype(np.int64) + 1
                confusions[i] += pixel_confusion(pred, label, valid)
            seen += int(label.shape[0])
            if seen % 5120 < args.batch_size:
                print(f"[s0] {seen}/{expected}", flush=True)
    if seen != expected:
        raise RuntimeError(f"Scanned {seen} samples, expected {expected}")

    rows = []
    for entry, cm in zip(models, confusions, strict=True):
        scores = summarize(cm)
        rows.append({
            "run_id": entry["run_id"], "group": entry["group"], "seed": entry["seed"],
            "epoch": entry["epoch"], "s0_forest_macro_f1": scores["forest_macro_f1"],
            "s0_valid_pixels": int(cm.sum()), "checkpoint": entry["path"],
            "checkpoint_sha256": entry["sha256"],
        })
    rows.sort(key=lambda r: (r["group"], r["seed"], r["epoch"]))
    write_csv(args.output / "last3_recal_s0.csv", rows,
              ("run_id", "group", "seed", "epoch", "s0_forest_macro_f1", "s0_valid_pixels",
               "checkpoint", "checkpoint_sha256"))

    selections = []
    for group in ("A", "G", "DualSup", "CAC"):
        for seed in (20261113, 20261114, 20261115):
            candidates = [r for r in rows if r["group"] == group and r["seed"] == seed]
            if len(candidates) != 3:
                raise RuntimeError(f"Expected three epochs for {group}/{seed}")
            best = None
            for row in candidates:  # ascending epoch; strict > keeps the earlier epoch on ties
                if best is None or row["s0_forest_macro_f1"] > best["s0_forest_macro_f1"]:
                    best = row
            original_epoch = original_selected_epoch(group, seed)
            selections.append({
                "run_id": best["run_id"], "group": group, "seed": seed,
                "selected_epoch": best["epoch"], "s0_forest_macro_f1": best["s0_forest_macro_f1"],
                "original_2b_selected_epoch": original_epoch,
                "changed_vs_2b": original_epoch is not None and original_epoch != best["epoch"],
                "scores": {str(row["epoch"]): row["s0_forest_macro_f1"] for row in candidates},
                "checkpoint": best["checkpoint"], "checkpoint_sha256": best["checkpoint_sha256"],
            })
            print(f"[select] {group:7s} seed {seed}: epoch {best['epoch']} "
                  f"S0={best['s0_forest_macro_f1']:.6f} (2B epoch {original_epoch})", flush=True)
    write_json(args.output / "selection_2c0.json", {
        "protocol": "step2c0_last3_reselection_v1",
        "criterion": "highest S0 clean three-class forest macro F1 on full val_19661; ties -> earlier epoch",
        "val_manifest_sha256": VAL_SHA256, "samples": expected,
        "selections": selections,
    })
    print(json.dumps({"selected": len(selections), "samples": expected}))


if __name__ == "__main__":
    main()
