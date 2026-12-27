"""Train U-TAE on the frozen PASTIS Fold 1 train and validation splits."""
import argparse
import copy
import csv
import json
import math
import subprocess
import sys
from pathlib import Path

from train_fold1_smoke import Fold1TrainingData, UTAE_COMMIT, build, masked_cross_entropy, sha

import torch
from torch.utils.data import DataLoader, Dataset

VAL_SHA = "ff3c73d339a7a1125ef119ad36603041b9573a67958730d0c9699835d84c86c4"


class Patches(Dataset):
    def __init__(self, data):
        self.data = data

    def __len__(self):
        return len(self.data.rows)

    def __getitem__(self, index):
        return self.data.read(index)


class CleanPatches(Patches):
    def __getitem__(self, index):
        return self.data.read(index, clean_only=True)


def data_splits(args):
    training = Fold1TrainingData(args.stage0, args)
    val_path = args.stage0 / "metadata/fold3_val.csv"
    if sha(val_path) != VAL_SHA:
        raise ValueError("Fold 1 validation manifest SHA changed")
    with val_path.open(encoding="utf-8-sig", newline="") as source:
        rows = list(csv.DictReader(source))
    ids = {row["patch_id"] for row in rows}
    train_ids = {row["patch_id"] for row in training.rows}
    if not rows or len(ids) != len(rows) or ids & train_ids or len({r["fold"] for r in rows}) != 1 or {r["fold"] for r in rows} & {r["fold"] for r in training.rows}:
        raise ValueError("Unexpected Fold 1 validation split")
    validation = copy.copy(training)
    validation.rows = rows
    return training, validation


def to_device(batch, device):
    return tuple(tensor.to(device, non_blocking=True) for tensor in batch)


def class_scores(cm):
    true = cm.sum(dim=1)[1:]
    predicted = cm.sum(dim=0)[1:]
    tp = cm.diag()[1:]
    union = true + predicted - tp
    present = true > 0
    iou = (tp[present] / union[present]).mean().item()
    f1 = (2 * tp[present] / (true + predicted)[present]).mean().item()
    return dict(miou=iou, macro_f1=f1, crop_classes_with_support=int(present.sum()), pixels=int(true.sum()))


@torch.inference_mode()
def evaluate(model, data, args):
    model.eval()
    counts = torch.zeros((2, 19, 19), dtype=torch.int64, device=args.device)
    for batch in data:
        clean, cloud, labels = to_device(batch, args.device)
        positions = torch.arange(4, device=args.device).expand(len(labels), 4)
        valid = labels != 0
        for index, images in enumerate((clean, cloud)):
            logits = model(images, batch_positions=positions)
            if not torch.isfinite(logits).all():
                raise RuntimeError("Non-finite validation logits")
            predicted = logits.argmax(dim=1)
            counts[index] += torch.bincount((labels * 19 + predicted)[valid], minlength=361).reshape(19, 19)
    return {view: class_scores(cm.cpu().double()) for view, cm in zip(("clean", "cloud"), counts, strict=True)}


def atomic_save(data, path):
    temp = path.with_suffix(".pt.tmp")
    torch.save(data, temp)
    temp.replace(path)


def atomic_json(data, path):
    temp = path.with_suffix(".json.tmp")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage0", type=Path, required=True)
    parser.add_argument("--utae", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--group", choices=("A",), required=True)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--backup-plan", type=Path)
    args = parser.parse_args()
    args.steps = 1
    args.batch_size, args.seed = 2, 20261113
    args.device = torch.device("cuda:0")
    args.learning_rate, args.cac_cloud_weight, args.cac_kl_weight = 1e-4, 0.2, 1.0
    if not torch.cuda.is_available():
        raise RuntimeError("GPU unavailable")
    if subprocess.check_output(["git","-C",str(args.utae),"rev-parse","HEAD"], text=True).strip() != UTAE_COMMIT:
        raise ValueError("U-TAE checkout differs from the pinned commit")
    sys.path.insert(0, str(args.utae.resolve()))
    from src.backbones.utae import UTAE

    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    training, validation = data_splits(args)
    config = dict(stage="clean-only-A", fold=3, group=args.group, seed=args.seed, train_patches=len(training.rows),
                  val_patches=len(validation.rows), test_accessed=False, train_manifest_sha256=training.manifest_sha,
                  val_manifest_sha256=VAL_SHA, normalization_sha256=training.norm_sha, utae_commit=UTAE_COMMIT,
                  training_code_sha256=sha(Path(__file__)), loss_code_sha256=sha(Path(__file__).with_name("train_fold1_smoke.py")),
                  batch_size=args.batch_size, lr=args.learning_rate, max_epochs=args.epochs, patience=args.patience,
                  selection_metric="clean validation crop mIoU only",
                  cac_cloud_weight=args.cac_cloud_weight, cac_kl_weight=args.cac_kl_weight)

    args.output.mkdir(parents=True, exist_ok=True)
    atomic_json(config, args.output / "config.json")
    model = build(args, UTAE)
    opt = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    generator = torch.Generator()
    options = dict(batch_size=args.batch_size, num_workers=2, pin_memory=True, persistent_workers=True)
    train = DataLoader(CleanPatches(training), shuffle=True, generator=generator, **options)
    val = DataLoader(Patches(validation), shuffle=False, **options)
    last = args.output / "last.pt"
    best = args.output / "best.pt"
    history = []
    best_score, best_epoch = -1.0, 0
    if last.exists():
        saved = torch.load(last, map_location=args.device, weights_only=True)
        if saved["config"] != config:
            raise ValueError("Checkpoint configuration changed")
        model.load_state_dict(saved["model"])
        opt.load_state_dict(saved["optimizer"])
        history, best_score, best_epoch = saved["history"], saved["best_score"], saved["best_epoch"]
        if best_epoch == len(history):
            chosen = torch.load(best, map_location="cpu", weights_only=True) if best.exists() else None
            if chosen is None or chosen["epoch"] != best_epoch:
                atomic_save(saved, best)

    if args.backup_plan is not None:
        from checkpoint_s3 import backup
        if last.exists():
            backup(args.backup_plan, f"{args.group}/last.pt", last)
            backup(args.backup_plan, f"{args.group}/best.pt", best)

    print(f"A_START {args.group} epoch={len(history) + 1} train={len(training.rows)} val={len(validation.rows)}", flush=True)
    remaining_epochs = range(len(history) + 1, args.epochs + 1)
    if history and len(history) - best_epoch >= args.patience:
        remaining_epochs = ()
    for epoch in remaining_epochs:
        generator.manual_seed(args.seed + epoch)
        model.train()
        loss_sum = 0.0
        updates = 0
        for batch in train:
            paired = to_device(batch, args.device)
            if not (paired[-1] != 0).any():
                continue
            positions = torch.arange(4, device=args.device).expand(len(paired[-1]), 4)
            opt.zero_grad(set_to_none=True)
            loss = masked_cross_entropy(model(paired[0], batch_positions=positions), paired[1], paired[1] != 0)
            loss_value = loss.item()
            if not math.isfinite(loss_value):
                raise ValueError(f"Non-finite loss in epoch {epoch}")
            loss.backward()
            opt.step()
            loss_sum += loss_value
            updates += 1
            if updates == 1 or updates % 100 == 0:
                print(f"A_PROGRESS {args.group} epoch={epoch} update={updates} loss={loss_value:.7f}", flush=True)
        metrics = evaluate(model, val, args)
        score = metrics["clean"]["miou"]
        if not math.isfinite(score):
            raise ValueError("Non-finite selection metric")
        improved = score > best_score
        if improved:
            best_score, best_epoch = score, epoch
        row = dict(epoch=epoch, training_loss=loss_sum/updates, updates=updates, val=metrics, val_selection_miou=score)
        history.append(row)
        saved = dict(epoch=epoch, history=history, best_epoch=best_epoch, best_score=best_score,
                     config=config, model=model.state_dict(), optimizer=opt.state_dict())
        atomic_save(saved, last)
        if improved:
            atomic_save(saved, best)
        atomic_json(history, args.output / "history.json")
        if args.backup_plan is not None:
            backup(args.backup_plan, f"{args.group}/last.pt", last)
            if improved:
                backup(args.backup_plan, f"{args.group}/best.pt", best)
            backup(args.backup_plan, f"{args.group}/history.json", args.output / "history.json")
        print("A_EPOCH " + json.dumps(row), flush=True)
        if epoch - best_epoch >= args.patience:
            break
    receipt = dict(**config, epochs_completed=len(history), selected_epoch=best_epoch,
                   selected_val=history[best_epoch - 1], checkpoint_sha256=sha(best))
    atomic_json(receipt, args.output / "receipt.json")
    if args.backup_plan is not None:
        backup(args.backup_plan, f"{args.group}/receipt.json", args.output / "receipt.json")
    print(f"A_COMPLETE {args.group} selected_epoch={best_epoch} val_miou={best_score:.7f}", flush=True)


if __name__ == "__main__":
    main()
