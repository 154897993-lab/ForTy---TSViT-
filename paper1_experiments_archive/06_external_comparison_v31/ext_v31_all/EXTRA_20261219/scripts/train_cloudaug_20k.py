#!/usr/bin/env python3
"""ForTy 20k single-seed A+CloudAug control (EXTRA 2026-12-19 task 3).

Single-view ForestUNet A trained with cloud-morphology augmentation only:
each training sample is fed as one cloud-augmented view produced by the frozen
cloud_haze_v2.apply_training_cloud defaults (same parameter draw as DualSup /
CAC* cloud view and G erase budget: apply_prob=1.0, 1-3 seasons,
coverage~U(0.20,0.65), alpha in {0.35,0.60,0.85}, overlap_prob=0.5).
Loss = masked CE on the single cloud view only; no clean branch, no KL, no
dual BN, no extra parameters.  Protocol otherwise identical to the v3.1 20k
standard method: 25 epochs, bs=32, Adam(1e-3 -> 1e-5, warmup 1ep + cosine,
wd=0), grad clip 10, strict fp32/TF32 off, pin_memory=False,
num_workers=2/prefetch_factor=1/persistent_workers=False, last-three full
val_19661 clean-S0 selection.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

OLD = Path("/home/ubuntu/paper1-v72/ext_v31_ocm_r")
REPO = OLD / "repo"
OUT = Path("/home/ubuntu/paper1-v72/ext_v31_all")
EXTRA = OUT / "EXTRA_20261219"
NV_DATA = Path("/opt/dlami/nvme/ext_v31_all/EXTRA_20261219/data_root")
ROOT_DATA = OUT / "data"
MAN_ROOT = OUT / "data" / "manifests"
TRAIN20K = MAN_ROOT / "train_20k.csv"
VAL_FULL = MAN_ROOT / "validation_manifest.csv"
VAL_2000 = MAN_ROOT / "val_2000.csv"
NORM_PATH = MAN_ROOT / "norm_stats.json"
SHAS = {
    "train_20k.csv": "f854b2e2c65461cec2f043d57249310fae7cd681a6c70a12dd592a4e90af9229",
    "validation_manifest.csv": "9e9f41aa8b3777654bf44f20ea3abecd3e509706541ea4ed33e8caef7ed24ac3",
    "val_2000.csv": "17119879c9bbc2975885c1f46a20334c1c6f90e6be0b7d284d350a39e212c2d8",
    "norm_stats.json": "bbe9370b99efc208be45b0b609eacc99093e1a6d633f2d8caeeb7e158023d6a0",
}
CLOUD_SHA = "19b34161d244cd5c29e669d09a9b7f1e434d1cd7355f6edcad882312cccb81da"
GROUP = "A-CloudAug"
METHOD = "A+CloudAug"

for p in (str(REPO), str(OUT / "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

torch.backends.cudnn.allow_tf32 = False
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.benchmark = False

from forest_unet import ForestUNet, MODEL_VERSION  # noqa: E402
from forty_adapter import flatten_s2  # noqa: E402
from metrics_reference import summarize  # noqa: E402
from v72_data import ForTyV72Dataset, NormStats, file_sha256  # noqa: E402
from v72_eval_common import require_frozen_cloud  # noqa: E402
from v72_losses import masked_ce_loss  # noqa: E402
from train_v72 import atomic_torch_save, git_head_commit, make_lr_lambda, seed_everything  # noqa: E402


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def utcnow():
    from datetime import datetime, timezone
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def to_jsonable(o):
    if isinstance(o, dict):
        return {str(k): to_jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [to_jsonable(v) for v in o]
    if isinstance(o, torch.Tensor):
        return o.tolist()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    return o


def check_frozen_inputs():
    cloud_sha = require_frozen_cloud()
    if cloud_sha != CLOUD_SHA:
        raise ValueError("cloud_haze_v2 sha mismatch")
    norm = NormStats.from_json(NORM_PATH, expected_sha256=SHAS["norm_stats.json"])
    for name, sha in SHAS.items():
        if file_sha256(MAN_ROOT / name) != sha:
            raise ValueError(f"manifest {name} sha mismatch")
    return norm, cloud_sha


def make_train_ds(norm, seed):
    ds = ForTyV72Dataset(TRAIN20K, "train", norm, data_root=NV_DATA, storage="tar_npz",
                         scale_mode="reflectance", mode="dual", train_seed=seed, epoch=1,
                         augment_geom=True, allow_test=False, verify_sha256=False)
    if len(ds) != 20000:
        raise RuntimeError(f"train len {len(ds)} != 20000")
    return ds


def make_val_ds(norm):
    # Validation tars are already present under ROOT_DATA/validation.
    ds = ForTyV72Dataset(VAL_FULL, "validation", norm, data_root=ROOT_DATA, storage="tar_npz",
                         scale_mode="reflectance", mode="clean", augment_geom=False,
                         allow_test=False, verify_sha256=False)
    if len(ds) != 19661:
        raise RuntimeError(f"val len {len(ds)} != 19661")
    return ds


def train_loader(ds, epoch, seed, batch_size):
    ds.set_epoch(epoch)
    return DataLoader(ds, batch_size=batch_size, shuffle=True,
                      generator=torch.Generator().manual_seed(seed + epoch),
                      num_workers=2, pin_memory=False, prefetch_factor=1,
                      persistent_workers=False, drop_last=False)


@torch.no_grad()
def evaluate_s0_full(net, val_ds, device, batch_size=8):
    net.eval()
    loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=2,
                        pin_memory=False, prefetch_factor=1, persistent_workers=False)
    cm = torch.zeros(9, 9, dtype=torch.int64)
    n = 0
    for batch in loader:
        x = flatten_s2(batch["s2_clean"].to(device)).float()
        logits = net(x)
        if not bool(torch.isfinite(logits).all()):
            raise RuntimeError("non-finite validation logits")
        pred = logits.argmax(dim=1).cpu().long() + 1
        label = batch["label_raw"].long()
        valid = batch["valid_mask"].bool()
        idx = (9 * label[valid] + pred[valid]).to(torch.int64)
        cm += torch.bincount(idx, minlength=81).reshape(9, 9)
        n += len(label)
    if n != 19661:
        raise RuntimeError(f"evaluated {n} samples != 19661")
    rep = summarize(cm)
    return {"samples": n, "forest_macro_f1": rep["forest_macro_f1"],
            "planted_f1": rep["planted_f1"], "miou": rep["miou"], "macro_f1": rep["macro_f1"],
            "valid_classes": rep["valid_classes"], "confusion": cm.tolist()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=20261113)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--lr-min", type=float, default=1e-5)
    ap.add_argument("--warmup-epochs", type=float, default=1.0)
    ap.add_argument("--grad-clip", type=float, default=10.0)
    ap.add_argument("--log-every", type=int, default=200)
    args = ap.parse_args()
    if args.epochs != 25:
        raise ValueError("This protocol requires fixed 25 epochs")
    out_dir = args.output.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    norm, cloud_sha = check_frozen_inputs()
    train_sha = file_sha256(TRAIN20K)
    val_sha = file_sha256(VAL_FULL)
    seed_everything(args.seed, deterministic=True)

    net = ForestUNet(in_channels=40, num_classes=8, base_channels=16, use_edge=False).to(device)
    train_ds = make_train_ds(norm, args.seed)
    val_ds = make_val_ds(norm)
    steps_per_epoch = max(1, math.ceil(len(train_ds) / args.batch_size))
    total_steps = args.epochs * steps_per_epoch
    warmup_steps = int(round(args.warmup_epochs * steps_per_epoch))
    optimizer = torch.optim.Adam(net.parameters(), lr=args.lr, weight_decay=0.0)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, make_lr_lambda(total_steps, warmup_steps, args.lr, args.lr_min))
    provenance = {
        "git_commit": git_head_commit(), "cloud_haze_v2_sha256": cloud_sha,
        "norm_stats_sha256": SHAS["norm_stats.json"], "train_manifest_sha256": train_sha,
        "val_manifest_sha256": val_sha, "monitor_val_manifest_sha256": file_sha256(VAL_2000),
        "select_val_manifest_sha256": val_sha,
        "group": GROUP, "method": METHOD, "seed": args.seed, "epochs": args.epochs,
        "planned_epochs": args.epochs, "batch_size": args.batch_size,
        "lr": args.lr, "lr_min": args.lr_min, "lr_warmup_epochs": args.warmup_epochs,
        "weight_decay": 0.0, "grad_clip_norm": args.grad_clip, "precision": "float32",
        "deterministic": True, "eval_batch_size": 8,
        "selection_scope": "S0_last_three", "scene": "S0", "metric": "forest_macro_f1",
        "tie_break": "earlier_epoch", "purpose": "research",
        "protocol_version": "external_v3_1_extra_cloudaug_A",
        "training_config": {
            "method": "single_view_cloud_augmented_A",
            "cloud_augmentation": "frozen cloud_haze_v2.apply_training_cloud defaults: apply_prob=1.0, min_seasons=1, max_seasons=3, coverage_range=(0.20,0.65), alpha_choices=(0.35,0.60,0.85), overlap_prob=0.5; single cloud view as model input",
            "loss": "masked CE on single cloud-augmented view only (no clean view, no KL, no dual BN)",
            "scale": "20k", "steps_per_epoch": steps_per_epoch,
            "total_steps": total_steps, "warmup_steps": warmup_steps,
            "optimizer": "Adam(lr=1e-3 -> 1e-5, warmup 1ep + step-wise cosine, wd=0.0)",
            "dataloader": "num_workers=2, prefetch_factor=1, persistent_workers=False, pin_memory=False",
            "selection": "full val_19661 clean S0 at epochs 23-25, highest, tie earlier",
        },
    }
    start_epoch = 0
    global_step = 0
    history = []
    candidates = []
    pc = net.parameter_counts()
    log(f"START {METHOD} scale=20k seed={args.seed} params={pc} train_len={len(train_ds)} "
        f"steps/ep={steps_per_epoch} total_steps={total_steps} warmup={warmup_steps}")
    t_start = time.time()
    torch.cuda.reset_peak_memory_stats()
    for epoch in range(1, args.epochs + 1):
        t_ep = time.time()
        seed_everything(args.seed + epoch, deterministic=True)
        loader = train_loader(train_ds, epoch, args.seed, args.batch_size)
        net.train()
        optimizer.zero_grad(set_to_none=True)
        ep_loss = 0.0
        ep_steps = 0
        for batch in loader:
            valid = batch["valid_mask"].to(device, non_blocking=False).bool()
            if int(valid.sum().item()) == 0:
                continue
            target = batch["target"].to(device, non_blocking=False)
            # Single-view cloud-augmented input (same frozen cloud parameters as DualSup/CAC cloud view).
            x_cloud = flatten_s2(batch["s2_cloud"].to(device, non_blocking=False)).float()
            optimizer.zero_grad(set_to_none=True)
            logits = net(x_cloud)
            loss, _ = masked_ce_loss(logits, target, valid)
            if not bool(torch.isfinite(loss)):
                raise RuntimeError(f"non-finite loss {METHOD} epoch {epoch} step {global_step+1}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), args.grad_clip, error_if_nonfinite=True)
            optimizer.step()
            scheduler.step()
            global_step += 1
            ep_steps += 1
            ep_loss += float(loss.item())
            if args.log_every > 0 and global_step % args.log_every == 0:
                log(f"{METHOD} e{epoch} step {ep_steps}/{steps_per_epoch} g={global_step} "
                    f"loss={float(loss.item()):.4f} lr={scheduler.get_last_lr()[0]:.3e}")
        if global_step != epoch * steps_per_epoch:
            raise RuntimeError(f"global_step {global_step} != {epoch*steps_per_epoch}")
        ep_mean = ep_loss / max(1, ep_steps)
        val = None
        in_last3 = epoch in (23, 24, 25)
        if in_last3:
            val = evaluate_s0_full(net, val_ds, device, batch_size=8)
            log(f"{METHOD} e{epoch} VAL19661 S0={100*val['forest_macro_f1']:.4f}% planted={100*val['planted_f1']:.4f}%")
        rec = {"epoch": epoch, "global_step": global_step, "mean_loss": ep_mean,
               "lr_last": scheduler.get_last_lr()[0], "val_s0": val,
               "epoch_wall_s": time.time() - t_ep}
        history.append(rec)
        payload = {
            "format_version": "v7.2", "model_version": MODEL_VERSION,
            "model_config": net.config(), "state_dict": net.state_dict(),
            "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
            "group": GROUP, "seed": args.seed, "epoch": epoch, "global_step": global_step,
            "val_clean": val, "provenance": provenance, "history": history,
        }
        if in_last3:
            p = out_dir / f"epoch_{epoch}.pt"
            atomic_torch_save(payload, p)
            candidates.append({"epoch": epoch, "s0_forest_macro_f1": val["forest_macro_f1"],
                               "result": val, "candidate_sha256": file_sha256(p), "path": p.name})
        atomic_torch_save(payload, out_dir / "last.pt")
        log(f"{METHOD} e{epoch} done loss={ep_mean:.4f} wall={rec['epoch_wall_s']:.1f}s")

    if [c["epoch"] for c in sorted(candidates, key=lambda x: x["epoch"])] != [23, 24, 25]:
        raise RuntimeError("missing last3 candidates")
    best = max(candidates, key=lambda c: (c["s0_forest_macro_f1"], -c["epoch"]))
    chosen = torch.load(out_dir / best["path"], map_location="cpu", weights_only=True)
    selection = {"scene": "S0", "metric": "forest_macro_f1", "tie_break": "earlier_epoch",
                 "last3_select_s0_scores": [{"epoch": c["epoch"], "s0_forest_macro_f1": c["s0_forest_macro_f1"],
                                              "candidate_sha256": c["candidate_sha256"]}
                                             for c in sorted(candidates, key=lambda x: x["epoch"])],
                 "selected_last3_epoch": best["epoch"]}
    chosen["val_select_clean"] = best["result"]
    chosen["provenance"] = {**chosen["provenance"], **selection}
    best_path = out_dir / "best.pt"
    atomic_torch_save(chosen, best_path)
    selection["best_pt_sha256"] = file_sha256(best_path)
    summary = {
        "protocol_version": "external_v3_1_extra_cloudaug_A",
        "task": "EXTRA_20261219_A_CloudAug_20k_single_seed",
        "group": GROUP, "method": METHOD, "scale": "20k", "seed": args.seed,
        "epochs": args.epochs, "batch_size": args.batch_size, "steps_per_epoch": steps_per_epoch,
        "total_steps": global_step, "expected_total_steps": total_steps,
        "params": pc, "model_config": net.config(), "provenance": provenance,
        "elapsed_seconds": time.time() - t_start,
        "peak_vram_allocated_mb": float(torch.cuda.max_memory_allocated() / 2 ** 20),
        "peak_vram_reserved_mb": float(torch.cuda.max_memory_reserved() / 2 ** 20),
        "history": history, **selection,
        "epoch_checkpoints_sha256": {p.name: file_sha256(p) for p in sorted(out_dir.glob("epoch_*.pt"))},
        "generated_utc": utcnow(), "hostname": os.uname().nodename,
        "split": "validation", "official_test_accessed": False,
        "test_20148_accessed": False, "pastis_test_accessed": False,
    }
    tmp = out_dir / "run_summary.json.tmp"
    tmp.write_text(json.dumps(to_jsonable(summary), ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(tmp, out_dir / "run_summary.json")
    L = [f"# {METHOD} 训练报告（20k seed={args.seed}）", "",
         f"- 生成时间（UTC）：{summary['generated_utc']}；主机：{summary['hostname']}",
         "- 合规：`split=validation`、`official_test_accessed=false`、`test_20148_accessed=false`、`pastis_test_accessed=false`",
         f"- 协议：单视图 ForestUNet A，输入为 frozen `cloud_haze_v2.apply_training_cloud` 默认参数生成的单云视图，"
         f"仅对云视图做 masked CE；无 clean 分支/KL/双 BN。25 轮，bs=32，Adam(1e-3→1e-5, warmup 1ep+cosine, wd=0)，"
         f"clip=10，严格 float32（TF32 关闭）；steps={global_step}，params={pc['total'] if isinstance(pc, dict) and 'total' in pc else pc}",
         f"- 耗时 {summary['elapsed_seconds']:.1f}s；峰值显存 {summary['peak_vram_allocated_mb']:.1f}/{summary['peak_vram_reserved_mb']:.1f} MB",
         "", "| epoch | full val_19661 S0 forest macro F1 (%) |", "|---:|---:|"]
    for c in sorted(candidates, key=lambda x: x["epoch"]):
        L.append(f"| {c['epoch']} | {100*c['s0_forest_macro_f1']:.4f} |")
    L.append("")
    L.append(f"- 末三轮选模：epoch **{best['epoch']}**, S0={100*best['s0_forest_macro_f1']:.4f}%；"
             f"`best.pt` SHA-256 `{selection['best_pt_sha256']}`")
    (out_dir / "training_summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    log(f"TRAIN_DONE {METHOD} scale=20k seed={args.seed} selected_epoch={best['epoch']} "
        f"S0={100*best['s0_forest_macro_f1']:.4f}% best_sha={selection['best_pt_sha256']} "
        f"elapsed={summary['elapsed_seconds']:.1f}s")


if __name__ == "__main__":
    main()
