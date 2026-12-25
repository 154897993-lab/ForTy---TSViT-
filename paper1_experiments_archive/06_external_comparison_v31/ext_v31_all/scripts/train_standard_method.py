#!/usr/bin/env python3
"""Standard ForestUNet trainers for the remaining P0 external comparison methods:

  --method dualbns : E01/E02 Cloud Dual-BN (AdvProp-inspired)
      ForestUNetDualBN, all conv/enc/dec/head shared; every BN2d split into
      independent clean_bn / cloud_bn (running stats + affine). Loss = CE_V(clean) + CE_V(cloud).
  --method jsd     : E03 Cloud-JSD (AugMix-inspired)
      ForestUNet; loss = CE_V(clean)+CE_V(cloud) + eta(e)*1.0*JSD(p_mix||p_clean, p_mix||p_cloud),
      symmetric, no detach, eta(e)=min(1, e/2) (v72 linear 2-epoch warmup).
  --method mt_sup  : E04 MT-sup (MaskTwins-inspired supervised complementary masking)
      3 forwards on xc, x1=D*xh, x2=(1-D)*xh (D: 16x16 Bernoulli(0.5) upsampled 8x8 blocks,
      shared across 4 seasons & 10 bands, zero-filled after Z-score);
      L = CE_V(zc,y) + 0.5*(CE_V(z1,y)+CE_V(z2,y)) + 1.0*L_cm,
      L_cm = mean_{i in V} sum_{c=1..8}(p1_ic - p2_ic)^2 (both branches keep gradients).

Protocol (all methods): 25 epochs, bs=32, eff samples 32/step, Adam(lr=1e-3 -> 1e-5,
warmup 1 epoch + cosine, weight_decay=0.0), grad clip 10.0, strict float32, TF32 off,
epoch-1..25; selection on full val_19661 clean S0 at epochs 23-25 (highest, tie earlier);
outputs epoch_23/24/25.pt, last.pt, best.pt, run_summary.json, training_summary.md.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

OLD = Path("/home/ubuntu/paper1-v72/ext_v31_ocm_r")
REPO = OLD / "repo"
OUT = Path("/home/ubuntu/paper1-v72/ext_v31_all")
DATA_ROOT = Path("/opt/dlami/nvme/ext_v31_all/data_root")
MAN_ROOT = OUT / "data" / "manifests"
TRAIN20K = MAN_ROOT / "train_20k.csv"
TRAIN160K = MAN_ROOT / "train_parent.csv"
VAL_FULL = MAN_ROOT / "validation_manifest.csv"
VAL_2000 = MAN_ROOT / "val_2000.csv"
NORM_PATH = MAN_ROOT / "norm_stats.json"
SHAS = {
    "train_20k.csv": "f854b2e2c65461cec2f043d57249310fae7cd681a6c70a12dd592a4e90af9229",
    "train_parent.csv": "aa0adf990bd9f1fed917202e781b996ac98451fa9da7d9463dc51f5abe79270e",
    "validation_manifest.csv": "9e9f41aa8b3777654bf44f20ea3abecd3e509706541ea4ed33e8caef7ed24ac3",
    "val_2000.csv": "17119879c9bbc2975885c1f46a20334c1c6f90e6be0b7d284d350a39e212c2d8",
    "norm_stats.json": "bbe9370b99efc208be45b0b609eacc99093e1a6d633f2d8caeeb7e158023d6a0",
}
CLOUD_SHA = "19b34161d244cd5c29e669d09a9b7f1e434d1cd7355f6edcad882312cccb81da"
GROUP = {"dualbns": "Cloud-DualBN", "jsd": "Cloud-JSD", "mt_sup": "MT-sup"}

for p in (str(REPO), str(OUT / "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

torch.backends.cudnn.allow_tf32 = False
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.benchmark = False

from forest_unet import ForestUNet, MODEL_VERSION  # noqa: E402
from dualbn_model import ForestUNetDualBN  # noqa: E402
from forty_adapter import flatten_s2  # noqa: E402
from metrics_reference import summarize  # noqa: E402
from v72_data import ForTyV72Dataset, NormStats, file_sha256  # noqa: E402
from v72_eval_common import require_frozen_cloud  # noqa: E402
from v72_losses import kl_rampup_eta, masked_ce_loss  # noqa: E402
from train_v72 import (atomic_torch_save, git_head_commit, make_lr_lambda,  # noqa: E402
                       seed_everything)
from novel_losses import jsd_symmetric_loss, mt_sup_lcm_from_logits  # noqa: E402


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
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return o


def seed_all(seed):
    seed_everything(seed, deterministic=True)


def check_frozen_inputs(train_manifest_name):
    cloud_sha = require_frozen_cloud()
    if cloud_sha != CLOUD_SHA:
        raise ValueError("cloud_haze_v2 sha mismatch")
    norm = NormStats.from_json(NORM_PATH, expected_sha256=SHAS["norm_stats.json"])
    for name, sha in SHAS.items():
        p = MAN_ROOT / name
        if file_sha256(p) != sha:
            raise ValueError(f"manifest {name} sha mismatch")
    if train_manifest_name not in SHAS:
        raise ValueError(train_manifest_name)
    return norm, cloud_sha


def make_train_ds(scale, norm, seed):
    manifest = TRAIN20K if scale == "20k" else TRAIN160K
    expected_len = 20000 if scale == "20k" else 160191
    ds = ForTyV72Dataset(manifest, "train", norm, data_root=DATA_ROOT, storage="tar_npz",
                         scale_mode="reflectance", mode="dual", train_seed=seed, epoch=1,
                         augment_geom=True, allow_test=False, verify_sha256=False)
    if len(ds) != expected_len:
        raise RuntimeError(f"train len {len(ds)} != {expected_len}")
    return ds


def make_val_ds(norm):
    ds = ForTyV72Dataset(VAL_FULL, "validation", norm, data_root=DATA_ROOT, storage="tar_npz",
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
def evaluate_s0_full(net, val_ds, device, batch_size=8, branch=None):
    net.eval()
    loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=2,
                        pin_memory=False, prefetch_factor=1, persistent_workers=False)
    cm = torch.zeros(9, 9, dtype=torch.int64)
    n = 0
    for batch in loader:
        x = flatten_s2(batch["s2_clean"].to(device)).float()
        logits = net(x, branch) if branch is not None else net(x)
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


def make_mt_mask(batch, seed, epoch, device):
    sids = batch["id"].tolist()
    if isinstance(sids, int):
        sids = [sids]
    arr = np.zeros((len(sids), 1, 16, 16), dtype=np.float32)
    for i, sid in enumerate(sids):
        rng = np.random.default_rng([int(seed), int(epoch), int(sid)])
        arr[i, 0] = (rng.random((16, 16)) < 0.5).astype(np.float32)
    m = torch.from_numpy(arr).to(device)
    m = F.interpolate(m, size=(128, 128), mode="nearest")
    if m.shape != (len(sids), 1, 128, 128):
        raise RuntimeError("mt mask shape")
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", choices=tuple(GROUP.keys()), required=True)
    ap.add_argument("--scale", choices=("20k", "160k"), required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--lr-min", type=float, default=1e-5)
    ap.add_argument("--warmup-epochs", type=float, default=1.0)
    ap.add_argument("--grad-clip", type=float, default=10.0)
    ap.add_argument("--lambda-jsd", type=float, default=1.0)
    ap.add_argument("--lambda-cm", type=float, default=1.0)
    ap.add_argument("--log-every", type=int, default=200)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    if args.epochs != 25:
        raise ValueError("This protocol requires fixed 25 epochs")
    method = args.method
    group = GROUP[method]
    out_dir = args.output.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    train_manifest_name = "train_20k.csv" if args.scale == "20k" else "train_parent.csv"
    norm, cloud_sha = check_frozen_inputs(train_manifest_name)
    train_sha = file_sha256(MAN_ROOT / train_manifest_name)
    val_sha = file_sha256(VAL_FULL)
    seed_all(args.seed)

    if method == "dualbns":
        net = ForestUNetDualBN(in_channels=40, num_classes=8, base_channels=16).to(device)
    else:
        net = ForestUNet(in_channels=40, num_classes=8, base_channels=16, use_edge=False).to(device)
    train_ds = make_train_ds(args.scale, norm, args.seed)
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
        "group": group, "seed": args.seed, "epochs": args.epochs,
        "planned_epochs": args.epochs, "batch_size": args.batch_size,
        "lr": args.lr, "lr_min": args.lr_min, "lr_warmup_epochs": args.warmup_epochs,
        "weight_decay": 0.0, "grad_clip_norm": args.grad_clip, "precision": "float32",
        "deterministic": True, "eval_batch_size": 8,
        "selection_scope": "S0_last_three", "scene": "S0", "metric": "forest_macro_f1",
        "tie_break": "earlier_epoch", "purpose": "research",
        "protocol_version": "external_v3_1_standard_%s" % method,
        "training_config": {
            "method": method, "scale": args.scale, "steps_per_epoch": steps_per_epoch,
            "total_steps": total_steps, "warmup_steps": warmup_steps,
            "optimizer": "Adam(lr=1e-3 -> 1e-5, warmup 1ep + step-wise cosine, wd=0.0)",
            "dataloader": "num_workers=2, prefetch_factor=1, persistent_workers=False, pin_memory=False",
            "selection": "full val_19661 clean S0 at epochs 23-25, highest, tie earlier",
        },
    }
    if method == "jsd":
        provenance.update({"jsd_weight": args.lambda_jsd, "jsd_warmup_epochs": 2.0,
                           "jsd_warmup_mode": "epoch", "jsd_formula":
                           "0.5*(KL(p_mix||p_clean)+KL(p_mix||p_cloud)), p_mix=0.5*(p_clean+p_cloud), no detach, V==1 mean"})
    elif method == "mt_sup":
        provenance.update({"lambda_cm": args.lambda_cm, "mask":
                           "16x16 grid Bernoulli(0.5), nearest upsample 8x8 px blocks, shared across 4 seasons and 10 bands, x1=D*xh, x2=(1-D)*xh, Z-score domain, masked=0",
                           "lcm_formula": "mean over V==1 pixels of sum over 8 classes (p1-p2)^2, both branches keep gradients",
                           "inference": "single raw input, no mask"})
    elif method == "dualbns":
        provenance.update({"dual_bn":
                           "all conv/enc/dec/head shared; every BN2d replaced by independent clean_bn and cloud_bn (running stats + affine); 36 BN modules (18 pairs)",
                           "loss": "CE_V(clean via clean_bn)+CE_V(cloud via cloud_bn); no KL/CE downweight",
                           "main_inference_branch": "clean_bn (all scenes)", "supplementary_inference_branch": "cloud_bn (all scenes)",
                           "selection_branch": "clean_bn on full val_19661 clean S0"})

    start_epoch = 0
    global_step = 0
    history = []
    candidates = []
    if args.resume and (out_dir / "last.pt").is_file():
        st = torch.load(out_dir / "last.pt", map_location="cpu", weights_only=True)
        net.load_state_dict(st["state_dict"], strict=True)
        optimizer.load_state_dict(st["optimizer"])
        scheduler.load_state_dict(st["scheduler"])
        start_epoch = int(st["epoch"])
        global_step = int(st["global_step"])
        history = list(st.get("history", []))
        for e in (23, 24, 25):
            p = out_dir / f"epoch_{e}.pt"
            if e <= start_epoch and p.is_file():
                c = torch.load(p, map_location="cpu", weights_only=True)
                v = c.get("val_clean")
                candidates.append({"epoch": e, "s0_forest_macro_f1": v["metrics"]["forest_macro_f1"] if v else None,
                                   "result": v, "candidate_sha256": file_sha256(p), "path": p.name})
        log(f"RESUME {group} seed={args.seed} from epoch {start_epoch} step {global_step}")
    pc = net.parameter_counts()
    log(f"START {group} scale={args.scale} seed={args.seed} params={pc} train_len={len(train_ds)} "
        f"steps/ep={steps_per_epoch} total_steps={total_steps} warmup={warmup_steps}")
    t_start = time.time()
    torch.cuda.reset_peak_memory_stats()
    for epoch in range(start_epoch + 1, args.epochs + 1):
        t_ep = time.time()
        seed_all(args.seed + epoch)
        loader = train_loader(train_ds, epoch, args.seed, args.batch_size)
        net.train()
        opt = optimizer
        opt.zero_grad(set_to_none=True)
        ep_loss = 0.0
        ep_steps = 0
        comp = {"ce_clean": 0.0, "ce_cloud": 0.0, "jsd": 0.0, "l_cm": 0.0, "ce_1": 0.0, "ce_2": 0.0}
        for batch in loader:
            valid = batch["valid_mask"].to(device, non_blocking=False).bool()
            if int(valid.sum().item()) == 0:
                continue
            target = batch["target"].to(device, non_blocking=False)
            x_clean = flatten_s2(batch["s2_clean"].to(device, non_blocking=False)).float()
            x_cloud = flatten_s2(batch["s2_cloud"].to(device, non_blocking=False)).float()
            opt.zero_grad(set_to_none=True)
            if method == "dualbns":
                logits_c = net(x_clean, "clean")
                logits_h = net(x_cloud, "cloud")
                ce_c, _ = masked_ce_loss(logits_c, target, valid)
                ce_h, _ = masked_ce_loss(logits_h, target, valid)
                total = ce_c + ce_h
                comp["ce_clean"] += float(ce_c.item()); comp["ce_cloud"] += float(ce_h.item())
            elif method == "jsd":
                logits_c = net(x_clean)
                logits_h = net(x_cloud)
                ce_c, _ = masked_ce_loss(logits_c, target, valid)
                ce_h, _ = masked_ce_loss(logits_h, target, valid)
                jsd = jsd_symmetric_loss(logits_c, logits_h, valid)
                eta = kl_rampup_eta(float(epoch), 2.0)
                total = ce_c + ce_h + eta * args.lambda_jsd * jsd
                comp["ce_clean"] += float(ce_c.item()); comp["ce_cloud"] += float(ce_h.item())
                comp["jsd"] += float(jsd.item())
            else:  # mt_sup
                D = make_mt_mask(batch, args.seed, epoch, device)
                x1 = x_cloud * D
                x2 = x_cloud * (1.0 - D)
                zc = net(x_clean)
                z1 = net(x1)
                z2 = net(x2)
                ce_c, _ = masked_ce_loss(zc, target, valid)
                ce_1, _ = masked_ce_loss(z1, target, valid)
                ce_2, _ = masked_ce_loss(z2, target, valid)
                l_ce = ce_c + 0.5 * (ce_1 + ce_2)
                l_cm = mt_sup_lcm_from_logits(z1, z2, valid)
                total = l_ce + args.lambda_cm * l_cm
                comp["ce_clean"] += float(ce_c.item()); comp["ce_1"] += float(ce_1.item())
                comp["ce_2"] += float(ce_2.item()); comp["l_cm"] += float(l_cm.item())
            if not bool(torch.isfinite(total)):
                raise RuntimeError(f"non-finite loss {group} epoch {epoch} step {global_step+1}")
            total.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), args.grad_clip, error_if_nonfinite=True)
            opt.step()
            scheduler.step()
            global_step += 1
            ep_steps += 1
            ep_loss += float(total.item())
            if args.log_every > 0 and global_step % args.log_every == 0:
                log(f"{group} e{epoch} step {ep_steps}/{steps_per_epoch} g={global_step} "
                    f"loss={float(total.item()):.4f} lr={scheduler.get_last_lr()[0]:.3e} "
                    + " ".join(f"{k}={v/max(ep_steps,1):.4f}" for k, v in comp.items() if v != 0.0))
        if global_step != epoch * steps_per_epoch:
            raise RuntimeError(f"global_step {global_step} != {epoch*steps_per_epoch}")
        ep_mean = ep_loss / max(1, ep_steps)
        comp_mean = {k: v / max(1, ep_steps) for k, v in comp.items()}
        val = None
        in_last3 = epoch in (23, 24, 25)
        if in_last3:
            val = evaluate_s0_full(net, val_ds, device, batch_size=8,
                                   branch=("clean" if method == "dualbns" else None))
            log(f"{group} e{epoch} VAL19661 S0={100*val['forest_macro_f1']:.4f}% planted={100*val['planted_f1']:.4f}%")
        rec = {"epoch": epoch, "global_step": global_step, "mean_loss": ep_mean,
               "components": comp_mean, "lr_last": scheduler.get_last_lr()[0],
               "val_s0": val, "epoch_wall_s": time.time() - t_ep}
        history.append(rec)
        payload = {
            "format_version": "v7.2", "model_version": MODEL_VERSION,
            "model_config": net.config(), "state_dict": net.state_dict(),
            "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
            "group": group, "seed": args.seed, "epoch": epoch, "global_step": global_step,
            "val_clean": val, "provenance": provenance, "history": history,
        }
        if in_last3:
            p = out_dir / f"epoch_{epoch}.pt"
            atomic_torch_save(payload, p)
            candidates.append({"epoch": epoch, "s0_forest_macro_f1": val["forest_macro_f1"],
                               "result": val, "candidate_sha256": file_sha256(p), "path": p.name})
        atomic_torch_save(payload, out_dir / "last.pt")
        log(f"{group} e{epoch} done loss={ep_mean:.4f} wall={rec['epoch_wall_s']:.1f}s")

    # last-three selection: highest full val_19661 S0, ties -> earlier epoch
    if [c["epoch"] for c in sorted(candidates, key=lambda x: x["epoch"])] != [23, 24, 25]:
        raise RuntimeError(f"missing last3 candidates {[c['epoch'] for c in candidates]}")
    scored = [c for c in candidates if c["s0_forest_macro_f1"] is not None]
    if not scored:
        raise RuntimeError("no valid S0 selection score")
    best = max(scored, key=lambda c: (c["s0_forest_macro_f1"], -c["epoch"]))
    chosen = torch.load(out_dir / best["path"], map_location="cpu", weights_only=True)
    selection = {"scene": "S0", "metric": "forest_macro_f1", "tie_break": "earlier_epoch",
                 "last3_select_s0_scores": [{"epoch": c["epoch"], "s0_forest_macro_f1": c["s0_forest_macro_f1"],
                                              "candidate_sha256": c["candidate_sha256"]} for c in sorted(candidates, key=lambda x: x["epoch"])],
                 "selected_last3_epoch": best["epoch"]}
    chosen["val_select_clean"] = best["result"]
    chosen["provenance"] = {**chosen["provenance"], **selection}
    best_path = out_dir / "best.pt"
    atomic_torch_save(chosen, best_path)
    selection["best_pt_sha256"] = file_sha256(best_path)
    summary = {
        "protocol_version": "external_v3_1_standard_%s" % method,
        "task": {"dualbns": "E01/E02", "jsd": "E03", "mt_sup": "E04"}[method],
        "group": group, "method": method, "scale": args.scale, "seed": args.seed,
        "epochs": args.epochs, "batch_size": args.batch_size, "steps_per_epoch": steps_per_epoch,
        "total_steps": global_step, "expected_total_steps": total_steps,
        "params": pc, "model_config": net.config(), "provenance": provenance,
        "elapsed_seconds": time.time() - t_start,
        "peak_vram_allocated_mb": float(torch.cuda.max_memory_allocated() / 2 ** 20),
        "peak_vram_reserved_mb": float(torch.cuda.max_memory_reserved() / 2 ** 20),
        "history": history,
        **selection,
        "epoch_checkpoints_sha256": {p.name: file_sha256(p) for p in sorted(out_dir.glob("epoch_*.pt"))},
        "generated_utc": utcnow(), "hostname": os.uname().nodename,
        "split": "validation", "official_test_accessed": False,
        "test_20148_accessed": False, "pastis_test_accessed": False,
    }
    tmp = out_dir / "run_summary.json.tmp"
    tmp.write_text(json.dumps(to_jsonable(summary), ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(tmp, out_dir / "run_summary.json")
    L = [f"# {group} 训练报告（{args.scale} seed={args.seed}）", "",
         f"- 生成时间（UTC）：{summary['generated_utc']}；主机：{summary['hostname']}",
         "- 合规：`split=validation`、`official_test_accessed=false`、`test_20148_accessed=false`、`pastis_test_accessed=false`",
         f"- 协议：25 轮，bs=32，Adam(1e-3→1e-5, warmup 1ep+cosine, wd=0)，clip=10，严格 float32（TF32 关闭）；"
         f"steps={global_step}（预期 {total_steps}），params={pc['total'] if isinstance(pc, dict) and 'total' in pc else pc}",
         f"- 耗时 {summary['elapsed_seconds']:.1f}s；峰值显存 {summary['peak_vram_allocated_mb']:.1f}/{summary['peak_vram_reserved_mb']:.1f} MB",
         "", "| epoch | full val_19661 S0 forest macro F1 (%) |", "|---:|---:|"]
    for c in sorted(candidates, key=lambda x: x["epoch"]):
        L.append(f"| {c['epoch']} | {100*c['s0_forest_macro_f1']:.4f} |")
    L.append("")
    L.append(f"- 末三轮选模：epoch **{best['epoch']}**, S0={100*best['s0_forest_macro_f1']:.4f}%；"
             f"`best.pt` SHA-256 `{selection['best_pt_sha256']}`")
    (out_dir / "training_summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    log(f"TRAIN_DONE {group} scale={args.scale} seed={args.seed} selected_epoch={best['epoch']} "
        f"S0={100*best['s0_forest_macro_f1']:.4f}% best_sha={selection['best_pt_sha256']} "
        f"elapsed={summary['elapsed_seconds']:.1f}s")


if __name__ == "__main__":
    main()
