"""Step 2C-3: train the Frozen-A + image-level gated residual adapter.

Exact per-batch objective (strictly over V == 1 pixels):
    loss_clean = beta * mean(g_clean)                       # clean g -> 0
    logits_cloud, gate_logit_cloud, g_cloud = model(x_cloud, return_gate=True)
    ce_cloud  = masked_ce(logits_cloud, y; V)
    kl_cloud  = masked_kl(sg(p_A(x_clean)) || p_cloud; V)   # A is frozen
    bce_cloud = BCEWithLogits(gate_logit_cloud, 1)
    total     = loss_clean + ce_cloud + lam * kl_cloud + bce_cloud

Fixed recipe: beta=1.0, lam=1.0, Adam(lr=1e-4, wd=0), cosine 1e-4 -> 1e-5,
12 epochs, batch 32, float32, grad clip 10.0.  The final artefact is ALWAYS
epoch_12.pt (no F_cloud-based checkpoint selection).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

WORK = Path("/home/ubuntu/paper1-v72/step2c_v73_2c3")
REPO = WORK / "repo"
INPUTS = Path("/home/ubuntu/paper1-v72/step2a_seed20261113/inputs")
DATA_ROOT = Path("/opt/dlami/nvme/paper1-v72-step2a/data_npz")
sys.path.insert(0, str(REPO))

from forty_adapter import flatten_s2  # noqa: E402
from gated_adapter_unet import FrozenAWithGatedAdapter  # noqa: E402
from train_v72 import (  # noqa: E402
    atomic_torch_save, git_head_commit, make_lr_lambda, seed_everything, training_loader,
)
from v72_data import ForTyV72Dataset, NormStats, file_sha256  # noqa: E402
from v72_eval_common import load_checkpoint, require_frozen_cloud, write_json  # noqa: E402
from v72_losses import masked_ce_loss  # noqa: E402


def masked_kl(logits_teacher: torch.Tensor, logits_student: torch.Tensor,
              valid_mask: torch.Tensor) -> torch.Tensor:
    v = valid_mask.bool()
    if int(v.sum().item()) == 0:
        return logits_student.new_zeros((), dtype=torch.float32)
    t_v = logits_teacher.float().movedim(1, -1)[v]
    s_v = logits_student.float().movedim(1, -1)[v]
    with torch.no_grad():
        log_pt = F.log_softmax(t_v.detach(), dim=-1)
        pt = log_pt.exp()
    log_ps = F.log_softmax(s_v, dim=-1)
    return (pt * (log_pt - log_ps)).sum(dim=-1).mean()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--a-checkpoint", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--mode", choices=("bottleneck", "multiscale", "multiscale_plus"), required=True)
    p.add_argument("--no-head-residual", action="store_true",
                   help="bottleneck mode only: disable the optional head residual adapter")
    p.add_argument("--seed", type=int, default=20261113)
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--lr-min", type=float, default=1e-5)
    p.add_argument("--beta", type=float, default=1.0)
    p.add_argument("--lam", type=float, default=1.0)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--grad-clip", type=float, default=10.0)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--save-epochs", default="10,12")
    p.add_argument("--resume", action="store_true", help="Resume from output/last.pt")
    # Engineering-only knobs (never set for the real run).
    p.add_argument("--limit", type=int, default=0, help="Smoke test: cap training samples")
    p.add_argument("--max-steps-per-epoch", type=int, default=0,
                   help="Smoke test: cap optimizer steps per epoch")
    args = p.parse_args()

    cloud_sha = require_frozen_cloud()
    device = torch.device(args.device)
    seed_everything(args.seed, deterministic=True)

    norm_path = INPUTS / "norm_stats.json"
    train_manifest = INPUTS / "train_20k.csv"
    norm = NormStats.from_json(norm_path)

    # load_checkpoint verifies format, cloud-engine hash, norm-stats hash and group == A.
    _, a_checkpoint = load_checkpoint(args.a_checkpoint, norm.sha256, group="A")
    a_sha = file_sha256(args.a_checkpoint)

    model = FrozenAWithGatedAdapter(
        a_checkpoint,
        mode=args.mode,
        head_residual=(False if args.no_head_residual else None),
    ).to(device)
    for param in model.backbone_a.parameters():
        assert not param.requires_grad
    trainable = model.trainable_parameters()
    if not trainable:
        raise RuntimeError("No trainable parameters (gate/adapter) were created")

    train_ds = ForTyV72Dataset(
        train_manifest, "train", norm, data_root=DATA_ROOT,
        storage="tar_npz", scale_mode="reflectance", mode="dual",
        train_seed=args.seed, epoch=1, augment_geom=True,
        allow_test=False, verify_sha256=False,
        limit=(args.limit if args.limit > 0 else None),
    )

    out_dir = args.output.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    optimizer = torch.optim.Adam(trainable, lr=args.lr, weight_decay=0.0)
    steps_per_epoch = max(1, math.ceil(len(train_ds) / args.batch_size))
    total_steps = args.epochs * steps_per_epoch
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, make_lr_lambda(total_steps, 0, args.lr, args.lr_min)
    )

    provenance = {
        "step2c3_protocol": "frozen_a_gated_adapter_v1",
        "cloud_haze_v2_sha256": cloud_sha,
        "norm_stats_sha256": norm.sha256,
        "norm_stats_path": str(norm_path),
        "train_manifest": str(train_manifest),
        "train_manifest_sha256": file_sha256(train_manifest),
        "a_checkpoint": str(args.a_checkpoint),
        "a_checkpoint_sha256": a_sha,
        "a_checkpoint_seed": a_checkpoint.get("seed"),
        "a_checkpoint_epoch": a_checkpoint.get("epoch"),
        "mode": args.mode,
        "head_residual": model.head_residual,
        "seed": args.seed, "epochs": args.epochs, "batch_size": args.batch_size,
        "lr": args.lr, "lr_min": args.lr_min, "beta": args.beta, "lam": args.lam,
        "precision": "float32", "grad_clip_norm": args.grad_clip,
        "fixed_checkpoint_epoch": args.epochs,
        "git_commit": git_head_commit(),
        "split": "train", "official_test_accessed": False,
    }
    adapter_config = model.adapter_config()
    save_epochs = {int(x) for x in args.save_epochs.split(",") if x.strip()}

    start_epoch = 1
    global_step = 0
    history = []
    last_path = out_dir / "last.pt"
    if args.resume:
        if not last_path.is_file():
            raise FileNotFoundError(f"--resume requested but {last_path} does not exist")
        state = torch.load(last_path, map_location="cpu", weights_only=True)
        if state.get("provenance") != provenance:
            raise ValueError("Resume provenance mismatch")
        model.load_trainables(state["adapter_state_dict"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        start_epoch = int(state["epoch"]) + 1
        global_step = int(state["global_step"])
        history = list(state["history"])
        if start_epoch > args.epochs:
            raise ValueError("last.pt already completed all epochs")
        print(json.dumps({"event": "resume", "from_epoch": start_epoch - 1,
                          "global_step": global_step}), flush=True)

    print(json.dumps({
        "event": "start_gated_adapter",
        "mode": args.mode, "head_residual": model.head_residual,
        "seed": args.seed, "epochs": args.epochs, "steps_per_epoch": steps_per_epoch,
        "total_steps": total_steps, "batch_size": args.batch_size,
        "beta": args.beta, "lam": args.lam, "lr": args.lr, "lr_min": args.lr_min,
        "train_samples": len(train_ds),
        "trainable_parameters": sum(p.numel() for p in trainable),
        "a_checkpoint": str(args.a_checkpoint), "a_checkpoint_sha256": a_sha,
    }), flush=True)

    t0 = time.perf_counter()
    for epoch in range(start_epoch, args.epochs + 1):
        seed_everything(args.seed + 100 + epoch, deterministic=True)
        loader = training_loader(train_ds, 25 + epoch, args.seed, args.batch_size,
                                 args.workers, pin_memory=False)
        model.train()
        ep_loss = 0.0
        ep_steps = 0
        ep_clean = 0.0
        ep_ce = 0.0
        ep_kl = 0.0
        ep_bce = 0.0
        g_clean_sum = 0.0
        g_clean_max = 0.0
        g_cloud_sum = 0.0
        g_cloud_min = 1.0
        n_samples = 0

        for batch in loader:
            valid_mask = batch["valid_mask"].to(device, non_blocking=True)
            if int(valid_mask.sum().item()) == 0:
                continue
            target = batch["target"].to(device, non_blocking=True)
            x_clean = flatten_s2(batch["s2_clean"].to(device, non_blocking=True))
            x_cloud = flatten_s2(batch["s2_cloud"].to(device, non_blocking=True))
            bsz = x_clean.shape[0]

            optimizer.zero_grad(set_to_none=True)
            with torch.no_grad():
                logits_a_clean = model.backbone_a(x_clean).float()
            gate_logit_clean, g_clean = model.gate(x_clean)
            loss_clean = args.beta * g_clean.mean()
            logits_cloud, gate_logit_cloud, g_cloud = model(x_cloud, return_gate=True)
            ce_cloud, _ = masked_ce_loss(logits_cloud, target, valid_mask)
            kl_cloud = masked_kl(logits_a_clean, logits_cloud.float(), valid_mask)
            bce_cloud = F.binary_cross_entropy_with_logits(
                gate_logit_cloud, torch.ones_like(gate_logit_cloud))
            loss_cloud = ce_cloud + args.lam * kl_cloud + bce_cloud
            total = loss_clean + loss_cloud
            if not bool(torch.isfinite(total)):
                raise RuntimeError(f"Non-finite loss at epoch {epoch} step {global_step + 1}")

            total.backward()
            torch.nn.utils.clip_grad_norm_(trainable, args.grad_clip, error_if_nonfinite=True)
            optimizer.step()
            scheduler.step()

            global_step += 1
            ep_steps += 1
            ep_loss += float(total.item())
            ep_clean += float(loss_clean.item())
            ep_ce += float(ce_cloud.item())
            ep_kl += float(kl_cloud.item())
            ep_bce += float(bce_cloud.item())
            with torch.no_grad():
                g_clean_sum += float(g_clean.mean().item()) * bsz
                g_clean_max = max(g_clean_max, float(g_clean.max().item()))
                g_cloud_sum += float(g_cloud.mean().item()) * bsz
                g_cloud_min = min(g_cloud_min, float(g_cloud.min().item()))
                n_samples += bsz
            if args.log_every > 0 and global_step % args.log_every == 0:
                print(json.dumps({
                    "epoch": epoch, "step": global_step,
                    "total": round(float(total.item()), 5),
                    "clean": round(float(loss_clean.item()), 5),
                    "ce_cloud": round(float(ce_cloud.item()), 5),
                    "kl_cloud": round(float(kl_cloud.item()), 5),
                    "bce_cloud": round(float(bce_cloud.item()), 5),
                    "g_clean_mean": round(float(g_clean.mean().item()), 5),
                    "g_cloud_mean": round(float(g_cloud.mean().item()), 5),
                    "lr": round(scheduler.get_last_lr()[0], 8),
                }), flush=True)

            if args.max_steps_per_epoch > 0 and ep_steps >= args.max_steps_per_epoch:
                break

        rec = {
            "epoch": epoch, "global_step": global_step,
            "steps": ep_steps, "samples": n_samples,
            "mean_total": round(ep_loss / max(1, ep_steps), 5),
            "mean_clean": round(ep_clean / max(1, ep_steps), 5),
            "mean_ce_cloud": round(ep_ce / max(1, ep_steps), 5),
            "mean_kl_cloud": round(ep_kl / max(1, ep_steps), 5),
            "mean_bce_cloud": round(ep_bce / max(1, ep_steps), 5),
            "g_clean_mean": round(g_clean_sum / max(1, n_samples), 5),
            "g_clean_max": round(g_clean_max, 5),
            "g_cloud_mean": round(g_cloud_sum / max(1, n_samples), 5),
            "g_cloud_min": round(g_cloud_min, 5),
            "elapsed_s": round(time.perf_counter() - t0, 1),
        }
        history.append(rec)
        payload = {
            "format_version": "step2c3_v1",
            "group": "GatedAdapter",
            "seed": args.seed,
            "epoch": epoch,
            "global_step": global_step,
            "adapter_config": adapter_config,
            "adapter_state_dict": model.trainable_state_dict(),
            "a_checkpoint": str(args.a_checkpoint),
            "a_checkpoint_sha256": a_sha,
            "history": history,
            "provenance": provenance,
        }
        atomic_torch_save({**payload,
                           "optimizer": optimizer.state_dict(),
                           "scheduler": scheduler.state_dict()}, last_path)
        if epoch in save_epochs:
            atomic_torch_save(payload, out_dir / f"epoch_{epoch}.pt")
        print(json.dumps({"event": "epoch_done", **rec,
                          "last_pt_sha256": file_sha256(last_path)}), flush=True)

    if (out_dir / f"epoch_{args.epochs}.pt").is_file() is False:
        raise RuntimeError(f"Missing final checkpoint epoch_{args.epochs}.pt")
    write_json(out_dir / "train_summary.json", {
        "protocol": "step2c3_frozen_a_gated_adapter_v1",
        "mode": args.mode, "head_residual": model.head_residual,
        "seed": args.seed, "epochs": args.epochs,
        "fixed_checkpoint": f"epoch_{args.epochs}.pt",
        "final_checkpoint_sha256": file_sha256(out_dir / f"epoch_{args.epochs}.pt"),
        "provenance": provenance, "history": history,
        "elapsed_seconds": round(time.perf_counter() - t0, 1),
    })
    print(json.dumps({"event": "training_complete",
                      "final_checkpoint": str(out_dir / f"epoch_{args.epochs}.pt"),
                      "final_sha256": file_sha256(out_dir / f"epoch_{args.epochs}.pt"),
                      "elapsed_s": round(time.perf_counter() - t0, 1)}), flush=True)


if __name__ == "__main__":
    main()
