"""Step 2C-1F Steps 2 & 3: Clean-anchored fine-tuning from alpha=0.2 or A.

Loss (strictly over valid pixels V==1):
  L = CE_clean + alpha * CE_cloud
      + lambda * KL(sg(p_clean) || p_cloud)
      + gamma  * KL(sg(p_A)     || p_clean)
      + mu     * sum ||theta - theta_A||_2^2

Uses Clean-BN (momentum=0.0 during x_cloud forward while keeping bn.train()),
Adam + cosine LR schedule, and saves every epoch checkpoint (epoch_1.pt..epoch_E.pt)
in standard v7.2 format.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

WORK = Path("/home/ubuntu/paper1-v72/step2c_v73_2c1")
REPO = WORK / "repo"
INPUTS = Path("/home/ubuntu/paper1-v72/step2a_seed20261113/inputs")
DATA_ROOT = Path("/opt/dlami/nvme/paper1-v72-step2a/data_npz")

sys.path.insert(0, str(REPO))
from forest_unet import MODEL_VERSION  # noqa: E402
from forty_adapter import flatten_s2  # noqa: E402
from train_v72 import (  # noqa: E402
    atomic_torch_save, clean_bn_cloud_forward, evaluate_clean,
    git_head_commit, make_lr_lambda, seed_everything, training_loader,
)
from v72_data import ForTyV72Dataset, NormStats, file_sha256  # noqa: E402
from v72_eval_common import (  # noqa: E402
    load_checkpoint, require_frozen_cloud, write_json,
)
from v72_losses import masked_ce_loss  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402


def masked_kl(logits_teacher: torch.Tensor, logits_student: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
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
    p.add_argument("--init-ckpt", type=Path, required=True)
    p.add_argument("--anchor-ckpt", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--seed", type=int, default=20261113)
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--lr-min", type=float, default=1e-5)
    p.add_argument("--alpha", type=float, default=0.0)
    p.add_argument("--lam", type=float, default=1.0)
    p.add_argument("--gamma", type=float, default=0.5)
    p.add_argument("--mu", type=float, default=1e-4)
    p.add_argument("--cloud-teacher", choices=("anchor", "clean"), default="anchor",
                   help="Teacher for cloud KL: frozen p_A ('anchor') or current p_clean ('clean')")
    p.add_argument("--recal-last-bn", action="store_true",
                   help="After final epoch, run 1 clean cumulative BN pass on train_20k and save epoch_last_recal.pt")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--log-every", type=int, default=100)
    args = p.parse_args()

    cloud_sha = require_frozen_cloud()
    device = torch.device(args.device)
    seed_everything(args.seed, deterministic=True)

    norm_path = INPUTS / "norm_stats.json"
    train_manifest = INPUTS / "train_20k.csv"
    monitor_manifest = INPUTS / "val_2000.csv"
    norm = NormStats.from_json(norm_path)

    net, init_ckpt = load_checkpoint(args.init_ckpt, norm.sha256)
    net.to(device)
    anchor_net, _ = load_checkpoint(args.anchor_ckpt, norm.sha256, group="A")
    anchor_net.to(device).eval()
    for param in anchor_net.parameters():
        param.requires_grad_(False)
    anchor_params = {name: param.detach().clone() for name, param in anchor_net.named_parameters()}

    train_ds = ForTyV72Dataset(
        train_manifest, "train", norm, data_root=DATA_ROOT,
        storage="tar_npz", scale_mode="reflectance", mode="dual",
        train_seed=args.seed, epoch=1, augment_geom=True,
        allow_test=False, verify_sha256=False,
    )
    val_ds = ForTyV72Dataset(
        monitor_manifest, "validation", norm, data_root=DATA_ROOT,
        storage="tar_npz", scale_mode="reflectance", mode="eval",
        eval_scene="S0", augment_geom=False, allow_test=False, verify_sha256=False,
    )
    val_loader = DataLoader(val_ds, batch_size=32, shuffle=False, num_workers=args.workers, pin_memory=False)

    out_dir = args.output.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    optimizer = torch.optim.Adam(net.parameters(), lr=args.lr, weight_decay=0.0)
    steps_per_epoch = max(1, math.ceil(len(train_ds) / args.batch_size))
    total_steps = args.epochs * steps_per_epoch
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, make_lr_lambda(total_steps, 0, args.lr, args.lr_min)
    )

    provenance = {
        **init_ckpt["provenance"],
        "step2c1f_protocol": "clean_anchored_ft_v1",
        "git_commit": git_head_commit(),
        "cloud_haze_v2_sha256": cloud_sha,
        "init_ckpt": str(args.init_ckpt),
        "init_ckpt_sha256": file_sha256(args.init_ckpt),
        "anchor_ckpt": str(args.anchor_ckpt),
        "anchor_ckpt_sha256": file_sha256(args.anchor_ckpt),
        "ft_epochs": args.epochs, "ft_lr": args.lr, "ft_lr_min": args.lr_min,
        "ft_alpha": args.alpha, "ft_lambda": args.lam, "ft_gamma": args.gamma, "ft_mu": args.mu,
        "cloud_teacher": args.cloud_teacher, "clean_bn": True,
    }

    print(json.dumps({
        "event": "start_anchored_ft", "init": str(args.init_ckpt), "anchor": str(args.anchor_ckpt),
        "epochs": args.epochs, "lr": args.lr, "alpha": args.alpha,
        "lam": args.lam, "gamma": args.gamma, "mu": args.mu,
    }), flush=True)

    global_step = 0
    history = []
    t0 = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
        seed_everything(args.seed + 100 + epoch, deterministic=True)
        loader = training_loader(train_ds, 25 + epoch, args.seed, args.batch_size, args.workers, pin_memory=False)
        net.train()
        ep_loss = 0.0
        ep_steps = 0

        for batch in loader:
            valid_mask = batch["valid_mask"].to(device, non_blocking=True)
            if int(valid_mask.sum().item()) == 0:
                continue
            target = batch["target"].to(device, non_blocking=True)
            x_clean = flatten_s2(batch["s2_clean"].to(device, non_blocking=True))
            x_cloud = flatten_s2(batch["s2_cloud"].to(device, non_blocking=True))

            optimizer.zero_grad(set_to_none=True)
            with torch.no_grad():
                logits_a = anchor_net(x_clean).float()
            logits_clean = net(x_clean).float()
            with clean_bn_cloud_forward(net):
                logits_cloud = net(x_cloud).float()

            ce_clean, _ = masked_ce_loss(logits_clean, target, valid_mask)
            ce_cloud, _ = masked_ce_loss(logits_cloud, target, valid_mask)
            kl_teacher = logits_a if args.cloud_teacher == "anchor" else logits_clean
            kl_cloud = masked_kl(kl_teacher, logits_cloud, valid_mask)
            kl_anchor = masked_kl(logits_a, logits_clean, valid_mask)
            if args.mu > 0.0:
                l2_anchor = sum(((param - anchor_params[name]) ** 2).sum() for name, param in net.named_parameters())
            else:
                l2_anchor = ce_clean.new_zeros(())

            total = (ce_clean + args.alpha * ce_cloud + args.lam * kl_cloud
                     + args.gamma * kl_anchor + args.mu * l2_anchor)
            if not bool(torch.isfinite(total)):
                raise RuntimeError(f"Non-finite loss at epoch {epoch} step {global_step + 1}")
            total.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 10.0, error_if_nonfinite=True)
            optimizer.step()
            scheduler.step()

            global_step += 1
            ep_steps += 1
            ep_loss += float(total.item())
            if args.log_every > 0 and global_step % args.log_every == 0:
                print(json.dumps({
                    "epoch": epoch, "step": global_step,
                    "total": round(float(total.item()), 5),
                    "ce_c": round(float(ce_clean.item()), 5),
                    "ce_cl": round(float(ce_cloud.item()), 5),
                    "kl_cl": round(float(kl_cloud.item()), 5),
                    "kl_a": round(float(kl_anchor.item()), 5),
                    "l2_a": round(float((args.mu * l2_anchor).item()), 5),
                    "lr": round(scheduler.get_last_lr()[0], 7),
                }), flush=True)

        val_res = evaluate_clean(net, val_loader, device)
        val_s0 = val_res["metrics"]["forest_macro_f1"]
        ckpt_path = out_dir / f"epoch_{epoch}.pt"
        payload = {
            "format_version": "v7.2", "model_version": MODEL_VERSION,
            "model_config": net.config(), "state_dict": net.state_dict(),
            "group": "CAC", "seed": args.seed, "epoch": epoch, "global_step": global_step,
            "val_clean": val_res, "provenance": provenance,
        }
        atomic_torch_save(payload, ckpt_path)
        rec = {
            "epoch": epoch, "global_step": global_step,
            "mean_loss": ep_loss / max(1, ep_steps),
            "monitor_val_2000_s0": None if val_s0 is None else round(val_s0 * 100.0, 3),
            "checkpoint": str(ckpt_path), "sha256": file_sha256(ckpt_path),
            "elapsed_s": round(time.perf_counter() - t0, 1),
        }
        history.append(rec)
        print(json.dumps({"event": "epoch_done", **rec}), flush=True)

    if args.recal_last_bn:
        print("[recal-last-bn] running 1 cumulative clean BN pass over train_20k (625 batches)...", flush=True)
        clean_ds = ForTyV72Dataset(
            train_manifest, "train", norm, data_root=DATA_ROOT,
            storage="tar_npz", scale_mode="reflectance", mode="clean",
            augment_geom=False, allow_test=False, verify_sha256=False,
        )
        clean_loader = DataLoader(clean_ds, batch_size=32, shuffle=False,
                                  num_workers=args.workers, pin_memory=True, drop_last=False)
        net.eval()
        bns = [m for m in net.modules() if isinstance(m, torch.nn.BatchNorm2d)]
        for m in bns:
            m.reset_running_stats()
            m.momentum = None
            m.train()
        n_batches = 0
        with torch.inference_mode():
            for batch in clean_loader:
                x_c = flatten_s2(batch["s2_clean"].to(device, non_blocking=True))
                _ = net(x_c)
                n_batches += 1
        for m in bns:
            m.momentum = 0.1
        net.eval()
        clean_ds.close()
        recal_path = out_dir / "epoch_last_recal.pt"
        recal_payload = {
            "format_version": "v7.2", "model_version": MODEL_VERSION,
            "model_config": net.config(), "state_dict": net.state_dict(),
            "group": "CAC", "seed": args.seed, "epoch": args.epochs, "global_step": global_step,
            "provenance": {**provenance, "post_train_clean_bn_recal": True, "recal_batches": n_batches},
        }
        atomic_torch_save(recal_payload, recal_path)
        print(json.dumps({"event": "recal_last_bn_done", "batches": n_batches,
                          "checkpoint": str(recal_path), "sha256": file_sha256(recal_path)}), flush=True)

    write_json(out_dir / "ft_summary.json", {
        "protocol": "step2c1f_clean_anchored_ft_v1",
        "provenance": provenance, "history": history,
        "elapsed_seconds": round(time.perf_counter() - t0, 1),
    })


if __name__ == "__main__":
    main()
