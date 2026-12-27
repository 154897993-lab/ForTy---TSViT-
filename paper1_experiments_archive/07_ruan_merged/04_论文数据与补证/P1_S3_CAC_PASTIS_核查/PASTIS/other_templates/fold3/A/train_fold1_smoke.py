"""PASTIS G1 training-interface check on the frozen Fold 1 training split."""
import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

UTAE_COMMIT = "987874e27a98bb399277f2d55eb010744d26f881"
FOLD1_TRAIN_SHA = "8f295d27a9ebca69b47d6538e69a7342a6c6817add72c152b604e7deaf95d046"


def sha(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


class Fold1TrainingData:
    def __init__(self, root, args):
        self.cache = (root / "cache").resolve()
        manifest = root / "metadata/fold3_train.csv"
        norm_path = root / "metadata/fold3_norm_stats.json"
        norm = json.loads(norm_path.read_text(encoding="utf-8"))
        self.manifest_sha = sha(manifest)
        self.norm_sha = sha(norm_path)
        if (self.manifest_sha != "c5b4bfee5e950c4690af0b0ad6104e394eedf221ff10e0fed218e71e0052d7ff" or self.norm_sha != "41773754aad8587cf78dfa313b40b4c100f94dc126d2580c4d9a68fb6444884e"
                or norm["source_sha256"] != self.manifest_sha or norm["run"] != 3 or norm["view"] != "clean"):
            raise ValueError("Frozen training inputs changed")
        self.mean = np.asarray(norm["mean"], dtype=np.float32).reshape(4, 11, 1, 1)
        self.std = np.asarray(norm["std"], dtype=np.float32).reshape(4, 11, 1, 1)
        if not np.isfinite(self.mean).all() or not np.isfinite(self.std).all() or np.any(self.std <= 0):
            raise ValueError("Invalid normalization")
        with manifest.open(encoding="utf-8-sig", newline="") as source:
            self.rows = list(csv.DictReader(source))
        ids = {row["patch_id"] for row in self.rows}
        if len(ids) != len(self.rows) or len(ids) != norm["train_patches"] or {int(row["fold"]) for row in self.rows} != set(norm["train_folds"]):
            raise ValueError("Unexpected patch IDs or folds in the Fold 1 training split")
        order = torch.Generator().manual_seed(args.seed)
        self.indices = []
        while len(self.indices) < args.steps * args.batch_size:
            self.indices.extend(torch.randperm(len(self.rows), generator=order).tolist())

    def read(self, index, clean_only=False):
        row = self.rows[index]
        path = self.cache / f"{int(row['patch_id'])}.npz"
        if row["cache_path"] != f"cache/{path.name}":
            raise ValueError("Unexpected patch cache path")
        with np.load(path, allow_pickle=False) as data:
            if int(data["patch_id"]) != int(row["patch_id"]) or int(data["fold"]) != int(row["fold"]):
                raise ValueError(f"Cache identity mismatch for {path}")
            present = data["season_present"].astype(bool)
            target = data["label"].astype(np.int64)
            if target.shape != (128, 128) or target.min() < 0 or target.max() > 18:
                raise ValueError(f"Invalid labels in {path}")
            views = []
            for name in (("clean",) if clean_only else ("clean", "cloud")):
                image = data[name].astype(np.float32).reshape(4, 11, 128, 128)
                image = (image - self.mean) / self.std
                image[~present] = 0
                if not np.isfinite(image).all():
                    raise ValueError(f"Invalid {name} cache in {path}")
                views.append(image)
        return *views, target

    def batch(self, step, args):
        start = step * args.batch_size
        examples = [self.read(index) for index in self.indices[start:start + args.batch_size]]
        return tuple(torch.from_numpy(np.stack(items)).to(args.device) for items in zip(*examples, strict=True))


@contextmanager
def freeze_batch_norm(model):
    active = [layer for layer in model.modules() if isinstance(layer, nn.modules.batchnorm._BatchNorm)
              and layer.training]
    for layer in active:
        layer.eval()
    try:
        yield
    finally:
        for layer in active:
            layer.train()


def build(args, architecture):
    torch.manual_seed(args.seed)
    return architecture(input_dim=11, out_conv=[32, 19]).to(args.device)


def masked_cross_entropy(logits, labels, valid):
    log_prob = F.log_softmax(logits, dim=1)
    target_log_prob = log_prob.gather(1, labels.unsqueeze(1)).squeeze(1)
    return -(target_log_prob * valid).sum() / valid.sum()


def losses(model, positions, group, batch, args):
    clean, cloud, labels = batch
    valid = labels != 0
    if not valid.any():
        raise ValueError("Batch has no crop labels")
    logits_clean = model(clean, batch_positions=positions)
    if group == "DualSup":
        logits_cloud = model(cloud, batch_positions=positions)
    else:
        with freeze_batch_norm(model):
            logits_cloud = model(cloud, batch_positions=positions)
    ce_clean = masked_cross_entropy(logits_clean, labels, valid)
    ce_cloud = masked_cross_entropy(logits_cloud, labels, valid)
    if group == "DualSup":
        return ce_clean + ce_cloud
    log_cloud = F.log_softmax(logits_cloud, dim=1).permute(0, 2, 3, 1)[valid]
    p_clean = F.softmax(logits_clean.detach(), dim=1).permute(0, 2, 3, 1)[valid]
    kl = F.kl_div(log_cloud, p_clean, reduction="batchmean")
    return ce_clean + args.cac_cloud_weight * ce_cloud + args.cac_kl_weight * kl


def train(architecture, group, data, args, steps, replay=False):
    model = build(args, architecture)
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    positions = torch.arange(4, device=args.device).expand(args.batch_size, 4)
    history = []
    for step in range(steps):
        opt.zero_grad(set_to_none=True)
        loss = losses(model, positions, group, data.batch(step, args), args)
        if not torch.isfinite(loss):
            raise ValueError(f"{group}: non-finite loss at step {step + 1}")
        loss.backward()
        opt.step()
        history.append(loss.item())
        if not replay and (step == 0 or (step + 1) % 20 == 0 or step + 1 == steps):
            print(f"G1_PROGRESS {group} {step + 1}/{steps} loss={history[-1]:.7f}", flush=True)
    return model, opt, history


def run_group(architecture, group, data, args):
    start = time.monotonic()
    model, opt, history = train(architecture, group, data, args, args.steps)
    replay_steps = min(20, args.steps)
    _, _, replay = train(architecture, group, data, args, replay_steps, replay=True)
    if replay != history[:replay_steps]:
        raise ValueError(f"{group}: initial deterministic replay mismatch")
    group_dir = args.output / group
    group_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = group_dir / "g1_checkpoint.pt"
    tmp = checkpoint.with_suffix(".pt.tmp")
    torch.save({"model": model.state_dict(), "optimizer": opt.state_dict(), "step": args.steps}, tmp)
    tmp.replace(checkpoint)
    reloaded = build(args, architecture)
    saved = torch.load(checkpoint, map_location=args.device, weights_only=True)
    reloaded.load_state_dict(saved["model"], strict=True)
    reload_optim = torch.optim.AdamW(reloaded.parameters(), lr=args.learning_rate)
    reload_optim.load_state_dict(saved["optimizer"])
    sample, _, _ = data.batch(0, args)
    positions = torch.arange(4, device=args.device).expand(args.batch_size, 4)
    with torch.inference_mode():
        logits = model.eval()(sample, batch_positions=positions)
        restored = reloaded.eval()(sample, batch_positions=positions)
    if not torch.equal(logits, restored) or logits.shape[1:] != (19, 128, 128):
        raise ValueError(f"{group}: checkpoint reload mismatch")
    receipt = dict(group=group, check="G1" if args.steps == 200 and args.device.type == "cuda" else "engineering_preflight",
                   split="train", fold=1, steps=args.steps, replay_steps=replay_steps, checkpoint_reload_ok=True,
                   test_accessed=False, seed=args.seed, batch_size=args.batch_size, device=str(args.device),
                   lr=args.learning_rate, cac_cloud_weight=args.cac_cloud_weight, cac_kl_weight=args.cac_kl_weight,
                   manifest_sha256=data.manifest_sha, normalization_sha256=data.norm_sha, utae_commit=UTAE_COMMIT,
                   checkpoint_sha256=sha(checkpoint), elapsed_seconds=round(time.monotonic()-start, 2), loss=history)
    receipt_path = group_dir / "receipt.json"
    part = receipt_path.with_suffix(".json.tmp")
    part.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    part.replace(receipt_path)
    print(f"G1_CHECK_OK {group} {receipt['check']} replay={replay_steps} seconds={receipt['elapsed_seconds']}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage0", type=Path, required=True)
    parser.add_argument("--utae", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--seed", type=int, default=20261113)
    parser.add_argument("--device", type=torch.device, default=torch.device("cuda:0"))
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--cac-cloud-weight", type=float, default=0.2)
    parser.add_argument("--cac-kl-weight", type=float, default=1.0)
    args = parser.parse_args()
    if args.steps < 1 or args.batch_size < 1:
        parser.error("Steps and batch size must be positive")
    if args.device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but GPU is unavailable")
    if subprocess.check_output(["git", "-C", str(args.utae), "rev-parse", "HEAD"], text=True).strip() != UTAE_COMMIT:
        raise ValueError("U-TAE checkout differs from the pinned commit")
    sys.path.insert(0, str(args.utae.resolve()))
    from src.backbones.utae import UTAE
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    data = Fold1TrainingData(args.stage0, args)
    for group in ("DualSup", "CACstar"):
        run_group(UTAE, group, data, args)


if __name__ == "__main__":
    main()
