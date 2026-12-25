#!/usr/bin/env python3
"""E05: DualSup-Matched 160k x 3 seeds.

Copied from train_anchored_160k.py logic:
  - load DualSup13/14/15 best.pt; new Adam(lr=5e-5 -> 1e-5 step-wise cosine, wd=0.0)
  - continue 5 epochs with the SAME epoch 26-30 data order and cloud stream as CAC* stage two:
      dataset.set_epoch(25+epoch); shuffle generator seed=seed + 25 + epoch; seed_everything(seed+100+epoch)
  - loss strictly DualSup native shared-BN: CE_V(p_clean,y)+CE_V(p_cloud,y); no KL, no anchor, no clean_bn
  - val monitoring batch_size=8; fixed take epoch_5.pt; payload group field = "DualSup"
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

OLD = Path("/home/ubuntu/paper1-v72/ext_v31_ocm_r")
REPO = OLD / "repo"
OUT = Path("/home/ubuntu/paper1-v72/ext_v31_all")
DATA_ROOT = Path("/opt/dlami/nvme/ext_v31_all/data_root")
MANIFEST_160K = OUT / "data" / "manifests" / "train_parent.csv"
VAL_2000 = OUT / "data" / "manifests" / "val_2000.csv"
NORM_PATH = OUT / "data" / "manifests" / "norm_stats.json"
TRAIN_160K_SHA = "aa0adf990bd9f1fed917202e781b996ac98451fa9da7d9463dc51f5abe79270e"
NORM_SHA = "bbe9370b99efc208be45b0b609eacc99093e1a6d633f2d8caeeb7e158023d6a0"
CLOUD_SHA = "19b34161d244cd5c29e669d09a9b7f1e434d1cd7355f6edcad882312cccb81da"
VAL2000_SHA = "17119879c9bbc2975885c1f46a20334c1c6f90e6be0b7d284d350a39e212c2d8"

for p in (str(REPO), str(OUT / "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

from forest_unet import MODEL_VERSION  # noqa: E402
from forty_adapter import flatten_s2  # noqa: E402
from train_v72 import (atomic_torch_save, evaluate_clean, git_head_commit,  # noqa: E402
                       make_lr_lambda, seed_everything)
from v72_data import ForTyV72Dataset, NormStats, file_sha256  # noqa: E402
from v72_eval_common import load_checkpoint, require_frozen_cloud, write_json  # noqa: E402
from v72_losses import masked_ce_loss  # noqa: E402


def make_loader(ds, batch_size, epoch_arg, seed):
    ds.set_epoch(epoch_arg)
    return DataLoader(ds, batch_size=batch_size, shuffle=True,
                      generator=torch.Generator().manual_seed(seed + epoch_arg),
                      num_workers=2, pin_memory=False, prefetch_factor=1,
                      persistent_workers=False, drop_last=False)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--init-ckpt", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--train-manifest", type=Path, default=MANIFEST_160K)
    p.add_argument("--data-root", type=Path, default=DATA_ROOT)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--lr-min", type=float, default=1e-5)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--log-every", type=int, default=200)
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    args.device = torch.device(args.device)
    cloud_sha = require_frozen_cloud()
    if cloud_sha != CLOUD_SHA:
        raise ValueError("cloud_haze_v2 sha mismatch")
    train_sha = file_sha256(args.train_manifest)
    if train_sha != TRAIN_160K_SHA:
        raise RuntimeError(f"Expected 160k train_parent.csv ({TRAIN_160K_SHA}), got {train_sha}")
    if file_sha256(VAL_2000) != VAL2000_SHA:
        raise RuntimeError("val_2000.csv sha mismatch")
    norm = NormStats.from_json(NORM_PATH, expected_sha256=NORM_SHA)
    device = args.device
    seed_everything(args.seed, deterministic=True)

    net, init_ckpt = load_checkpoint(args.init_ckpt, norm.sha256, group="DualSup")
    if init_ckpt.get("seed") != args.seed or init_ckpt.get("group") != "DualSup":
        raise ValueError("init checkpoint seed/group mismatch")
    model_config = net.config()
    if model_config.get("base_channels") != 16:
        raise ValueError(f"unexpected base_channels {model_config}")
    net.to(device)

    train_ds = ForTyV72Dataset(args.train_manifest, "train", norm, data_root=args.data_root,
                               storage="tar_npz", scale_mode="reflectance", mode="dual",
                               train_seed=args.seed, epoch=1, augment_geom=True,
                               allow_test=False, verify_sha256=False)
    if len(train_ds) != 160191:
        raise RuntimeError(f"Expected 160,191 train rows, got {len(train_ds)}")
    val_ds = ForTyV72Dataset(VAL_2000, "validation", norm, data_root=args.data_root,
                             storage="tar_npz", scale_mode="reflectance", mode="eval",
                             eval_scene="S0", augment_geom=False, allow_test=False,
                             verify_sha256=False)
    val_loader = DataLoader(val_ds, batch_size=8, shuffle=False, num_workers=2,
                            pin_memory=False, prefetch_factor=1, persistent_workers=False)

    out_dir = args.output.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    optimizer = torch.optim.Adam(net.parameters(), lr=args.lr, weight_decay=0.0)
    steps_per_epoch = max(1, math.ceil(len(train_ds) / args.batch_size))
    total_steps = args.epochs * steps_per_epoch
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, make_lr_lambda(total_steps, 0, args.lr, args.lr_min))
    provenance = {
        **init_ckpt["provenance"],
        "step3_160k_protocol": "dualsup_matched_160k_v1",
        "git_commit": git_head_commit(),
        "cloud_haze_v2_sha256": cloud_sha,
        "train_manifest_sha256": train_sha,
        "init_ckpt": str(args.init_ckpt), "init_ckpt_sha256": file_sha256(args.init_ckpt),
        "ft_epochs": args.epochs, "ft_lr": args.lr, "ft_lr_min": args.lr_min,
        "loss": "CE_V(p_clean,y) + CE_V(p_cloud,y) (DualSup native, no KL/anchor, shared BN)",
        "validation_batch_size": 8,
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
        print(json.dumps({"event": "resumed_dualsup_matched", "start_epoch": start_epoch,
                          "global_step": global_step}), flush=True)
    t0 = time.perf_counter()
    for epoch in range(start_epoch + 1, args.epochs + 1):
        seed_everything(args.seed + 100 + epoch, deterministic=True)
        loader = make_loader(train_ds, args.batch_size, 25 + epoch, args.seed)
        net.train()
        ep_loss = 0.0
        ep_steps = 0
        for batch in loader:
            valid_mask = batch["valid_mask"].to(device, non_blocking=False)
            if int(valid_mask.sum().item()) == 0:
                continue
            target = batch["target"].to(device, non_blocking=False)
            x_clean = flatten_s2(batch["s2_clean"].to(device, non_blocking=False))
            x_cloud = flatten_s2(batch["s2_cloud"].to(device, non_blocking=False))
            optimizer.zero_grad(set_to_none=True)
            logits_clean = net(x_clean).float()
            logits_cloud = net(x_cloud).float()
            ce_clean, _ = masked_ce_loss(logits_clean, target, valid_mask)
            ce_cloud, _ = masked_ce_loss(logits_cloud, target, valid_mask)
            total = ce_clean + ce_cloud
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
                    "ce_clean": round(float(ce_clean.item()), 5),
                    "ce_cloud": round(float(ce_cloud.item()), 5),
                    "lr": round(scheduler.get_last_lr()[0], 7),
                }), flush=True)
        val_res = evaluate_clean(net, val_loader, device)
        val_s0 = val_res["metrics"]["forest_macro_f1"]
        ckpt_path = out_dir / f"epoch_{epoch}.pt"
        payload = {
            "format_version": "v7.2", "model_version": MODEL_VERSION,
            "model_config": model_config, "state_dict": net.state_dict(),
            "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
            "group": "DualSup", "seed": args.seed, "epoch": epoch, "global_step": global_step,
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
    write_json(out_dir / "ft_summary.json", {
        "protocol": "dualsup_matched_160k_v1", "provenance": provenance,
        "history": history, "epoch_5_sha256": file_sha256(out_dir / "epoch_5.pt"),
        "elapsed_seconds": round(time.perf_counter() - t0, 1),
        "group": "DualSup", "seed": args.seed,
    })
    print("DUALSUP_MATCHED_DONE " + json.dumps({"seed": args.seed, "epoch_5": str(out_dir / "epoch_5.pt"),
                                               "elapsed_s": round(time.perf_counter() - t0, 1)}), flush=True)


if __name__ == "__main__":
    main()
