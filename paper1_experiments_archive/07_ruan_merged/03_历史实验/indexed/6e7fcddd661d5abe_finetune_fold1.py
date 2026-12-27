"""One-epoch CAC* continuation with paired Fold 1 validation."""

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path

from train_fold1_full import Patches, atomic_json, atomic_save, data_splits, evaluate, to_device
from train_fold1_smoke import UTAE_COMMIT, build, losses, sha

import torch
from torch.utils.data import DataLoader


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage0", type=Path, required=True)
    parser.add_argument("--utae", type=Path, required=True)
    parser.add_argument("--initial", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.device = torch.device("cuda:0")
    args.seed = 20261113
    args.batch_size = 2
    args.steps = 1
    args.learning_rate = 1e-5
    args.cac_cloud_weight, args.cac_kl_weight = 0.2, 1.0
    expected = "f98947b218d82a167f529583897ed63af6d03ed330ca35163e0154bb9a8edb4c"
    if sha(args.initial) != expected:
        raise ValueError("Frozen Fold 1 CAC* checkpoint hash differs")
    if subprocess.check_output(["git", "-C", str(args.utae), "rev-parse", "HEAD"], text=True).strip() != UTAE_COMMIT:
        raise ValueError("U-TAE checkout differs from the pinned commit")
    sys.path.insert(0, str(args.utae.resolve()))
    from src.backbones.utae import UTAE

    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    training, validation = data_splits(args)
    generator = torch.Generator().manual_seed(args.seed + 101)
    options = dict(batch_size=args.batch_size, num_workers=2, pin_memory=True, persistent_workers=True)
    train = DataLoader(Patches(training), shuffle=True, generator=generator, **options)
    val = DataLoader(Patches(validation), shuffle=False, **options)
    model = build(args, UTAE)
    checkpoint = torch.load(args.initial, map_location="cpu", weights_only=True)
    if checkpoint["epoch"] != 87:
        raise ValueError("Unexpected initial epoch")
    model.load_state_dict(checkpoint["model"], strict=True)
    del checkpoint
    args.output.mkdir(parents=True, exist_ok=True)
    metadata = dict(
        fold=1, stage="one-epoch continuation", method="CACstar", learning_rate=args.learning_rate,
        optimizer="AdamW with fresh state", batch_size=args.batch_size, seed=args.seed,
        initial_epoch=87, initial_sha256=expected, train_patches=len(training.rows),
        val_patches=len(validation.rows), train_manifest_sha256=training.manifest_sha,
        val_manifest_sha256=sha(args.stage0 / "metadata/fold1_val.csv"),
        normalization_sha256=training.norm_sha, utae_commit=UTAE_COMMIT, torch_version=str(torch.__version__),
        test_accessed=False, training_script_sha256=sha(Path(__file__)),
    )
    print("BASELINE_VALIDATION_START", flush=True)
    before = evaluate(model, val, args)
    print("BASELINE_VALIDATION " + json.dumps(before), flush=True)
    atomic_json(dict(**metadata, before=before), args.output / "baseline.json")
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    model.train()
    loss_sum = 0.0
    updates = 0
    for batch in train:
        paired = to_device(batch, args.device)
        labels = paired[2]
        if not (labels != 0).any():
            continue
        positions = torch.arange(4, device=args.device).expand(len(labels), 4)
        optimizer.zero_grad(set_to_none=True)
        loss = losses(model, positions, "CACstar", paired, args)
        loss_value = loss.item()
        if not math.isfinite(loss_value):
            raise ValueError("Non-finite training loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        loss_sum += loss_value
        updates += 1
        if updates in (1, 8) or updates % 100 == 0:
            print(f"FINETUNE_UPDATE {updates}/{len(train)} loss={loss_value:.7f}", flush=True)

    if not updates:
        raise RuntimeError("No optimizer updates")
    print("FINETUNE_VALIDATION_START", flush=True)
    after = evaluate(model, val, args)
    delta = {view: (after[view]["miou"] - before[view]["miou"]) * 100 for view in before}
    output = args.output / "finetuned.pt"
    atomic_save(dict(**metadata, model=model.state_dict(), updates=updates), output)
    receipt = dict(
        **metadata, updates=updates, mean_train_loss=loss_sum / updates,
        gradient_clip_norm=1.0, before=before, after=after, miou_delta_pp=delta,
        checkpoint_sha256=sha(output),
    )
    atomic_json(receipt, args.output / "result.json")
    print("FINETUNE_COMPLETE " + json.dumps(receipt), flush=True)


if __name__ == "__main__":
    main()
