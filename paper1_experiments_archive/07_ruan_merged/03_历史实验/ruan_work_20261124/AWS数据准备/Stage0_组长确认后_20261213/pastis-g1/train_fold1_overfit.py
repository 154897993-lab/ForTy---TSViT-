"""PASTIS G2 on two fixed training batches from Fold 1."""
import argparse
import json
import subprocess
import sys
from pathlib import Path

from train_fold1_smoke import Fold1TrainingData, UTAE_COMMIT, build, losses, sha

import torch

STEPS = 50
BATCH_SIZE = 2
GROUPS = ("DualSup", "CACstar")


@torch.inference_mode()
def probe(model, positions, group, batches, args):
    model.eval()
    loss = sum(losses(model, positions, group, batch, args).item() for batch in batches) / len(batches)
    classes = set()
    for clean, _, target in batches:
        predicted = model(clean, batch_positions=positions).argmax(dim=1)
        classes.update(predicted[target != 0].unique().tolist())
    return loss, sorted(classes)


def run_group(architecture, group, batches, data, args):
    model = build(args, architecture)
    opt = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    positions = torch.arange(4, device=args.device).expand(args.batch_size, 4)
    initial, _ = probe(model, positions, group, batches, args)
    model.train()
    history = []
    for step in range(STEPS):
        opt.zero_grad(set_to_none=True)
        loss = losses(model, positions, group, batches[step % 2], args)
        if not torch.isfinite(loss):
            raise RuntimeError(f"{group}: non-finite loss at step {step + 1}")
        loss.backward()
        opt.step()
        history.append(loss.item())
        if step == 0 or (step + 1) % 10 == 0:
            print(f"G2_PROGRESS {group} {step + 1}/{STEPS} loss={history[-1]:.7f}", flush=True)
    final, classes = probe(model, positions, group, batches, args)
    passed = final < initial and len([label for label in classes if label != 0]) >= 2
    receipt = dict(group=group, stage="G2", fold=1, split="train", test_accessed=False,
                   samples=[int(data.rows[index]["patch_id"]) for index in data.indices[:2 * args.batch_size]],
                   seed=args.seed, steps=STEPS, batch_size=args.batch_size, lr=args.learning_rate,
                   cac_cloud_weight=args.cac_cloud_weight, cac_kl_weight=args.cac_kl_weight,
                   initial_probe_loss=initial, final_probe_loss=final, predicted_classes=classes,
                   manifest_sha256=data.manifest_sha, normalization_sha256=data.norm_sha, utae_commit=UTAE_COMMIT,
                   code_sha256=sha(Path(__file__)), passed=passed, training_loss=history)
    path = args.output / f"{group}_receipt.json"
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)
    print(f"G2_RESULT {group} passed={passed} initial={initial:.7f} final={final:.7f} classes={classes}", flush=True)
    return passed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage0", type=Path, required=True)
    parser.add_argument("--utae", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.steps, args.batch_size, args.seed = 2, BATCH_SIZE, 20261113
    args.device = torch.device("cuda:0")
    args.learning_rate, args.cac_cloud_weight, args.cac_kl_weight = 1e-4, 0.2, 1.0
    if not torch.cuda.is_available():
        raise RuntimeError("GPU unavailable")
    if subprocess.check_output(["git", "-C", str(args.utae), "rev-parse", "HEAD"], text=True).strip() != UTAE_COMMIT:
        raise ValueError("U-TAE checkout differs from the pinned commit")
    sys.path.insert(0, str(args.utae.resolve()))
    from src.backbones.utae import UTAE
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    data = Fold1TrainingData(args.stage0, args)
    batches = [data.batch(index, args) for index in range(2)]
    args.output.mkdir(parents=True, exist_ok=True)
    results = [run_group(UTAE, group, batches, data, args) for group in GROUPS]
    if not all(results):
        raise RuntimeError("G2 check failed")
    print("PASTIS_G2_ALL_DONE", flush=True)


if __name__ == "__main__":
    main()
