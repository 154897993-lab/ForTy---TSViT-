"""Step 3 (160k) Clean-Anchored 5-epoch FT for CAC* (locked 2C-2 recipe).

Hard-asserts:
  - cloud_haze_v2.py SHA-256 == 19b34161d244...
  - train_parent.csv SHA-256 == aa0adf990bd9... (160,191 samples, NEVER 20k!)
  - pin_memory=False (15GB RAM OOM protection)
  - Saves last.pt after every epoch and supports --resume cleanly.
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
from torch.utils.data import DataLoader

WORK = Path("/home/ubuntu/paper1-v72/step3_160k_gaohui")
REPO = WORK / "repo"
INPUTS = Path("/home/ubuntu/paper1-v72/step2a_seed20261113/inputs")
DATA_ROOT_160K = Path("/opt/dlami/nvme/p1-v73-160k-baselines/data_npz")
TRAIN_160K_SHA = "aa0adf990bd9f1fed917202e781b996ac98451fa9da7d9463dc51f5abe79270e"

sys.path.insert(0, str(REPO))
from forest_unet import MODEL_VERSION  # noqa: E402
from forty_adapter import flatten_s2  # noqa: E402
from train_v72 import (  # noqa: E402
    atomic_torch_save, clean_bn_cloud_forward, evaluate_clean,
    git_head_commit, make_lr_lambda, seed_everything, training_loader,
)
from v72_data import ForTyV72Dataset, NormStats, file_sha256  # noqa: E402
from v72_eval_common import load_checkpoint, require_frozen_cloud, write_json  # noqa: E402
from v72_losses import masked_ce_loss  # noqa: E402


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
    p.add_argument("--train-manifest", type=Path, default=INPUTS / "train_parent.csv")
    p.add_argument("--data-root", type=Path, default=DATA_ROOT_160K)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--lr-min", type=float, default=1e-5)
    p.add_argument("--alpha", type=float, default=0.1)
    p.add_argument("--lam", type=float, default=1.0)
    p.add_argument("--gamma", type=float, default=0.5)
    p.add_argument("--mu", type=float, default=0.0)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--log-every", type=int, default=200)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--max-steps", type=int, default=None,
                   help="Optional cap on optimizer steps (smoke gate only)")
    # v8.1 continuous random cloud concentration (default OFF; cloud_haze_v2.py unchanged)
    p.add_argument("--rand-cloud-v81", action="store_true")
    p.add_argument("--rand-cloud-mode", choices=("sample",), default="sample")
    p.add_argument("--cov-min", type=float, default=0.10)
    p.add_argument("--cov-max", type=float, default=0.70)
    p.add_argument("--alpha-min", type=float, default=0.35)
    p.add_argument("--alpha-max", type=float, default=0.85)
    args = p.parse_args()

    cloud_sha = require_frozen_cloud()
    train_sha = file_sha256(args.train_manifest)
    if train_sha != TRAIN_160K_SHA:
        raise RuntimeError(f"Expected 160k train_parent.csv ({TRAIN_160K_SHA}), got {train_sha}")

    device = torch.device(args.device)
    seed_everything(args.seed, deterministic=True)

    norm = NormStats.from_json(INPUTS / "norm_stats.json")
    net, init_ckpt = load_checkpoint(args.init_ckpt, norm.sha256)
    net.to(device)
    anchor_net, _ = load_checkpoint(args.anchor_ckpt, norm.sha256, group="A")
    anchor_net.to(device).eval()
    for param in anchor_net.parameters():
        param.requires_grad_(False)
    anchor_params = {name: param.detach().clone() for name, param in anchor_net.named_parameters()}

    train_ds = ForTyV72Dataset(
        args.train_manifest, "train", norm, data_root=args.data_root,
        storage="tar_npz", scale_mode="reflectance", mode="dual",
        train_seed=args.seed, epoch=1, augment_geom=True,
        allow_test=False, verify_sha256=False,
        rand_cloud_v81=args.rand_cloud_v81,
        cov_min=args.cov_min, cov_max=args.cov_max,
        alpha_min=args.alpha_min, alpha_max=args.alpha_max,
        rand_cloud_mode=args.rand_cloud_mode,
    )
    if len(train_ds) != 160191:
        raise RuntimeError(f"Expected 160,191 train rows, got {len(train_ds)}")

    val_ds = ForTyV72Dataset(
        INPUTS / "val_2000.csv", "validation", norm, data_root=args.data_root,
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
        "step3_160k_protocol": "cacstar_clean_anchored_ft_160k_v1",
        "git_commit": git_head_commit(),
        "cloud_haze_v2_sha256": cloud_sha,
        "train_manifest_sha256": train_sha,
        "init_ckpt": str(args.init_ckpt), "init_ckpt_sha256": file_sha256(args.init_ckpt),
        "anchor_ckpt": str(args.anchor_ckpt), "anchor_ckpt_sha256": file_sha256(args.anchor_ckpt),
        "ft_epochs": args.epochs, "ft_lr": args.lr, "ft_lr_min": args.lr_min,
        "ft_alpha": args.alpha, "ft_lambda": args.lam, "ft_gamma": args.gamma, "ft_mu": args.mu,
        "clean_bn": True,
        "rand_cloud_v81": bool(args.rand_cloud_v81),
        "rand_cloud_mode": args.rand_cloud_mode,
        "rand_cov_range": [args.cov_min, args.cov_max],
        "rand_alpha_range": [args.alpha_min, args.alpha_max],
        "rand_cloud_seed_formula": (
            "alpha_i=U(alpha_min,alpha_max) via derived_seed('rand_alpha_v81',seed,epoch,sample_id); "
            "coverage=U(cov_min,cov_max) via derived_seed('train_cloud_params',seed,epoch,sample_id)"
        ) if args.rand_cloud_v81 else None,
    }

    start_epoch = 0
    global_step = 0
    history = []
    if args.resume and (out_dir / "last.pt").is_file():
        st = torch.load(out_dir / "last.pt", map_location="cpu", weights_only=True)
        net.load_state_dict(st["state_dict"], strict=True)
        optimizer.load_state_dict(st["optimizer"])
        scheduler.load_state_dict(st["scheduler"])
        start_epoch = int(st["epoch"])
        global_step = int(st["global_step"])
        history = list(st.get("history", []))
        print(json.dumps({"event": "resumed_160k_ft", "start_epoch": start_epoch, "global_step": global_step}), flush=True)

    t0 = time.perf_counter()
    reached_max = False
    for epoch in range(start_epoch + 1, args.epochs + 1):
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
            kl_cloud = masked_kl(logits_clean, logits_cloud, valid_mask)
            kl_anchor = masked_kl(logits_a, logits_clean, valid_mask)
            l2_anchor = (sum(((p_ - anchor_params[n_]) ** 2).sum() for n_, p_ in net.named_parameters())
                         if args.mu > 0.0 else ce_clean.new_zeros(()))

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
                    "epoch": epoch, "step": global_step, "total": round(float(total.item()), 5),
                    "ce_c": round(float(ce_clean.item()), 5), "kl_cl": round(float(kl_cloud.item()), 5),
                    "kl_a": round(float(kl_anchor.item()), 5), "lr": round(scheduler.get_last_lr()[0], 7),
                }), flush=True)
            if args.max_steps is not None and global_step >= args.max_steps:
                reached_max = True
                break

        if reached_max:
            break
        val_res = evaluate_clean(net, val_loader, device)
        val_s0 = val_res["metrics"]["forest_macro_f1"]
        ckpt_path = out_dir / f"epoch_{epoch}.pt"
        payload = {
            "format_version": "v7.2", "model_version": MODEL_VERSION,
            "model_config": net.config(), "state_dict": net.state_dict(),
            "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
            "group": "CAC", "seed": args.seed, "epoch": epoch, "global_step": global_step,
            "val_clean": val_res, "provenance": provenance, "history": history,
        }
        atomic_torch_save(payload, ckpt_path)
        atomic_torch_save(payload, out_dir / "last.pt")
        rec = {
            "epoch": epoch, "global_step": global_step, "mean_loss": ep_loss / max(1, ep_steps),
            "monitor_val_2000_s0": None if val_s0 is None else round(val_s0 * 100.0, 3),
            "checkpoint": str(ckpt_path), "sha256": file_sha256(ckpt_path),
            "elapsed_s": round(time.perf_counter() - t0, 1),
        }
        history.append(rec)
        print(json.dumps({"event": "epoch_done", **rec}), flush=True)

    smoke_extra = {}
    if args.max_steps is not None:
        peak_mb = (torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
                   if torch.cuda.is_available() else 0.0)
        smoke_extra = {
            "smoke": True, "max_steps": int(args.max_steps),
            "global_step": int(global_step), "reached_max": bool(reached_max),
            "peak_vram_allocated_mb": round(float(peak_mb), 2),
        }
    write_json(out_dir / "ft_summary.json", {
        "protocol": "step3_160k_cacstar_ft_v1", "provenance": provenance,
        "history": history, "elapsed_seconds": round(time.perf_counter() - t0, 1),
        **smoke_extra,
    })


if __name__ == "__main__":
    main()
