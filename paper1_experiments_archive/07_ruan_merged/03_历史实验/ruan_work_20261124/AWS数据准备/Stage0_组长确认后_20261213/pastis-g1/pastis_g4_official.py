"""Freeze the ten PASTIS weights and evaluate the sealed five-fold test once."""

import argparse
import csv
import hashlib
import json
import statistics
import subprocess
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from train_fold1_smoke import Fold1TrainingData, UTAE_COMMIT, build


S3 = "s3://paper1-forty-20261125-7a4c/pastis"
RUN = "g4-official-20261215"
GROUPS = ("DualSup", "CACstar")


def sha(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as source:
        return list(csv.DictReader(source))


def s3_download(uri, path):
    subprocess.run(["aws", "s3", "cp", uri, str(path), "--only-show-errors"], check=True)


def group_uri(fold, group):
    stage = "g3-fold1-20261214-spot-06209e35" if fold == 1 else f"g4-folds2-5-20261215/fold{fold}"
    return f"{S3}/{stage}/{group}"


def freeze(args):
    receipts = []
    for fold in range(1, 6):
        for group in GROUPS:
            if args.early and fold == 5 and group == "CACstar":
                continue
            identifier = f"Fold{fold}_{group}"
            work = args.output / identifier
            work.mkdir(exist_ok=True)
            uri = group_uri(fold, group)
            receipt_path = work / "training_receipt.json"
            history_path = work / "training_history.json"
            s3_download(f"{uri}/receipt.json", receipt_path)
            s3_download(f"{uri}/history.json", history_path)
            receipt, history = read(receipt_path), read(history_path)
            validation = receipt["selected_val"]
            assert receipt["fold"] == fold and receipt["group"] == group
            assert receipt["test_accessed"] is False and receipt["utae_commit"] == UTAE_COMMIT
            assert receipt["max_epochs"] == 100 and receipt["patience"] == 20
            assert len(history) == receipt["epochs_completed"] and history[receipt["selected_epoch"] - 1] == validation
            assert max(history, key=lambda entry: entry["val_selection_miou"]) == validation
            assert len(history) == 100 or len(history) - receipt["selected_epoch"] >= 20
            for suffix, key in (("train.csv", "train_manifest_sha256"), ("val.csv", "val_manifest_sha256"), ("norm_stats.json", "normalization_sha256")):
                assert sha(args.metadata / f"fold{fold}_{suffix}") == receipt[key]
            best, last = work / "best.pt", work / "last.pt"
            s3_download(f"{uri}/best.pt", best)
            s3_download(f"{uri}/last.pt", last)
            assert sha(best) == receipt["checkpoint_sha256"]
            state = torch.load(last, map_location="cpu", weights_only=True)
            assert state["epoch"] == len(history) and state["history"] == history and "optimizer" in state
            selected = torch.load(best, map_location="cpu", weights_only=True)
            assert selected["epoch"] == receipt["selected_epoch"] and selected["config"] == state["config"]
            for key in ("seed", "batch_size", "lr", "max_epochs", "patience", "selection_metric", "cac_cloud_weight", "cac_kl_weight"):
                assert selected["config"][key] == receipt[key]
            receipts.append(dict(fold=fold, group=group, name=identifier, selected_epoch=receipt["selected_epoch"],
                                 epochs=receipt["epochs_completed"], validation_miou=validation["val_selection_miou"],
                                 best_sha256=sha(best), last_sha256=sha(last), receipt_sha256=sha(receipt_path),
                                 history_sha256=sha(history_path), s3=uri))
            print(f"FROZEN {identifier} epoch={receipt['selected_epoch']} sha256={sha(best)}", flush=True)
    return receipts


class TestPatches(Dataset):
    read = Fold1TrainingData.read

    def __init__(self, args, fold, sealed):
        manifest = args.sealed / f"fold{fold}_test.csv"
        assert sha(manifest) == sealed["sha256"]
        self.rows = rows(manifest)
        assert len(self.rows) == sealed["patches"] == len({entry["patch_id"] for entry in self.rows})
        assert len({entry["fold"] for entry in self.rows}) == 1
        test_ids = {entry["patch_id"] for entry in self.rows}
        for split in ("train", "val"):
            assert not test_ids.intersection(entry["patch_id"] for entry in rows(args.metadata / f"fold{fold}_{split}.csv"))
        norm = read(args.metadata / f"fold{fold}_norm_stats.json")
        assert norm["view"] == "clean" and norm["source_sha256"] == sha(args.metadata / f"fold{fold}_train.csv")
        self.cache = args.cache
        self.mean = np.asarray(norm["mean"], dtype=np.float32).reshape(4, 11, 1, 1)
        self.std = np.asarray(norm["std"], dtype=np.float32).reshape(4, 11, 1, 1)
        assert np.isfinite(self.mean).all() and np.isfinite(self.std).all() and np.all(self.std > 0)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        return self.read(index)


def scores(cm):
    cm = cm.astype(np.float64)
    true = cm.sum(axis=1)[1:]
    predicted = cm.sum(axis=0)[1:]
    tp = cm.diagonal()[1:]
    present = true > 0
    denom = true + predicted
    f1 = np.divide(2 * tp, denom, out=np.zeros_like(tp), where=denom > 0)
    iou = np.divide(tp, denom - tp, out=np.zeros_like(tp), where=denom - tp > 0)
    return dict(miou=float(iou[present].mean()), macro_f1=float(f1[present].mean()),
                pixel_accuracy=float(tp.sum() / true.sum()), crop_pixels=int(true.sum()),
                per_class_f1={str(i): float(f1[i - 1]) if present[i - 1] else None for i in range(1, 19)},
                crop_class_support={str(i): int(true[i - 1]) for i in range(1, 19)})


@torch.inference_mode()
def evaluate(model, data):
    device = torch.device("cuda:0")
    counts = torch.zeros((2, 19, 19), dtype=torch.int64, device=device)
    for clean, cloud, labels in data:
        labels = labels.to(device, non_blocking=True)
        positions = torch.arange(4, device=device).expand(len(labels), 4)
        valid = labels != 0
        for index, image in enumerate((clean, cloud)):
            logits = model(image.to(device, non_blocking=True), batch_positions=positions)
            if not torch.isfinite(logits).all():
                raise ValueError("Non-finite test logits")
            predicted = logits.argmax(dim=1)
            counts[index] += torch.bincount((labels * 19 + predicted)[valid], minlength=361).reshape(19, 19)
    matrices = counts.cpu().numpy()
    return {name: dict(scores(matrix), confusion=matrix.tolist()) for name, matrix in zip(("clean", "cloud"), matrices, strict=True)}


def write_csv(path, values):
    with path.open("w", encoding="utf-8", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=list(values[0]))
        writer.writeheader()
        writer.writerows(values)


def summarize(results, output):
    fold_rows, class_rows = [], []
    collected = defaultdict(list)
    classes = defaultdict(list)
    for result in results:
        for view, metrics in result["views"].items():
            fold, group = result["fold"], result["group"]
            metrics_main = {key: metrics[key] for key in ("miou", "macro_f1", "pixel_accuracy")}
            fold_rows.append(dict(fold=fold, group=group, view=view, patches=result["patches"],
                                  crop_pixels=metrics["crop_pixels"], **metrics_main))
            for metric, value in metrics_main.items():
                collected[group, view, metric].append(value)
            for crop, f1 in metrics["per_class_f1"].items():
                class_rows.append(dict(fold=fold, group=group, view=view, crop_class=crop, f1=f1,
                                       crop_pixels=metrics["crop_class_support"][crop]))
                if f1 is not None:
                    classes[group, view, crop].append(f1)
    summary = [dict(group=g, view=v, metric=m, folds=len(values), mean=statistics.mean(values),
                    sample_sd=statistics.stdev(values)) for (g, v, m), values in collected.items()]
    class_summary = [dict(group=g, view=v, crop_class=c, folds_with_support=len(values),
                          mean=statistics.mean(values), sample_sd=statistics.stdev(values) if len(values) > 1 else None)
                     for (g, v, c), values in classes.items()]
    write_csv(output / "Table4_by_fold.csv", fold_rows)
    write_csv(output / "Table4_mean_sd.csv", summary)
    write_csv(output / "Table4_crop_f1_by_fold.csv", class_rows)
    write_csv(output / "Table4_crop_f1_mean_sd.csv", class_summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("metadata", "sealed", "cache", "utae", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--early", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    roster = args.output / "frozen_weights.json"
    if not roster.exists():
        write(roster, freeze(args))
    frozen = read(roster)
    expected = {(f, g) for f in range(1, 6) for g in GROUPS}
    if args.early:
        expected.remove((5, "CACstar"))
    assert {(r["fold"], r["group"]) for r in frozen} == expected
    assert len(frozen) == len(expected)
    for item in frozen:
        assert sha(args.output / item["name"] / "best.pt") == item["best_sha256"]
    assert subprocess.check_output(["git", "-C", str(args.utae), "rev-parse", "HEAD"], text=True).strip() == UTAE_COMMIT
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    sys.path.insert(0, str(args.utae.resolve()))
    from src.backbones.utae import UTAE

    access = args.output / ("early_access_receipt.json" if args.early else "test_access_receipt.json")
    identity = dict(run_id=RUN, frozen_weights_sha256=sha(roster), manifest_lock_sha256=sha(args.metadata / "test_manifest_lock.json"),
                    selection_from_test=False, forty_test_20148_accessed=False)
    if access.exists():
        assert all(read(access).get(key) == value for key, value in identity.items())
    else:
        write(access, dict(**identity, opened_at_utc=datetime.now(timezone.utc).isoformat()))
    seals = read(args.metadata / "test_manifest_lock.json")["files"]
    write(args.output / "evaluation_protocol.json", dict(
        run_id=RUN, approved_sequence="training and S3 verification, frozen validation-selected weights, one PASTIS test run",
        sample_count=2433, folds=5, views=["clean", "cloud"], metrics_scale="0–1",
        evaluated_classes=list(range(1, 19)), ignored_label=0, aggregation="unweighted fold mean and sample standard deviation",
        fold_metric_classes="crop classes with ground-truth support in each fold",
        per_class_mean="computed across folds with ground-truth support for that class",
        test_manifest_locks=seals, normalization="train-only clean statistics for each fold",
    ))
    datasets = {fold: TestPatches(args, fold, seals[f"fold{fold}_test.csv"]) for fold in range(1, 6)}
    all_ids = [row["patch_id"] for dataset in datasets.values() for row in dataset.rows]
    assert len(all_ids) == len(set(all_ids)) == 2433
    with (args.metadata / "cache_sha256.csv").open(encoding="utf-8-sig", newline="") as source:
        cache_hashes = {row["patch_id"]: row["sha256"] for row in csv.DictReader(source)}
    assert all(sha(args.cache / f"{int(i)}.npz") == cache_hashes[i] for i in all_ids)
    early = None
    if not args.early:
        early_path = args.output / "early_inference_receipt.json"
        uri = f"{S3}/{RUN}/early"
        s3_download(f"{uri}/inference_receipt.json", early_path)
        early = read(early_path)
        assert early["access"]["run_id"] == RUN
        assert early["access"]["manifest_lock_sha256"] == identity["manifest_lock_sha256"]
        assert early["access"]["selection_from_test"] is False
        assert set(early["results"]) == {item["name"] for item in frozen if (item["fold"], item["group"]) != (5, "CACstar")}
    results = []
    for item in frozen:
        fold = item["fold"]
        work = args.output / item["name"]
        path = work / "test_result.json"
        provenance = dict(run_id=RUN, fold=fold, group=item["group"], patches=len(datasets[fold]),
                          checkpoint_sha256=item["best_sha256"], test_manifest_sha256=seals[f"fold{fold}_test.csv"]["sha256"])
        if early and item["name"] in early["results"]:
            temp = work / "early_result.tmp"
            s3_download(f"{uri}/{item['name']}/test_result.json", temp)
            assert sha(temp) == early["results"][item["name"]]
            assert all(read(temp).get(key) == value for key, value in provenance.items())
            temp.replace(path)
        if not path.exists():
            model = build(SimpleNamespace(seed=20261113, device=torch.device("cuda:0")), UTAE)
            state = torch.load(work / "best.pt", map_location="cpu", weights_only=True)
            model.load_state_dict(state["model"])
            data = DataLoader(datasets[fold], batch_size=4, num_workers=2, pin_memory=True)
            print(f"TEST_START {item['name']} {len(datasets[fold])} patches", flush=True)
            write(path, dict(**provenance, views=evaluate(model.eval(), data)))
        result = read(path)
        assert all(result.get(key) == value for key, value in provenance.items())
        results.append(result)
        print(f"TEST_VERIFIED {item['name']} {sha(path)}", flush=True)
    if args.early:
        uri = f"{S3}/{RUN}/early"
        result_hashes = {}
        for item in frozen:
            name = item["name"]
            result = args.output / name / "test_result.json"
            subprocess.run(["aws", "s3", "cp", str(result), f"{uri}/{name}/test_result.json", "--only-show-errors"], check=True)
            result_hashes[name] = sha(result)
        receipt = args.output / "inference_receipt.json"
        write(receipt, dict(access=read(access), results=result_hashes))
        subprocess.run(["aws", "s3", "cp", str(receipt), f"{uri}/inference_receipt.json", "--only-show-errors"], check=True)
        print("EARLY_INFERENCE_COMPLETE", flush=True)
        return
    summarize(results, args.output)
    print("TABLE4_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
