#!/usr/bin/env python3
"""E07: TSViT-A (20k, seed 20261113) fixed 25 epochs, eff_bs=32 (15,625 updates),
BF16 training, gate evaluation S0 on full val_19661 at epochs 21-25."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

OLD = Path("/home/ubuntu/paper1-v72/ext_v31_ocm_r")
REPO = OLD / "repo"
OUT = Path("/home/ubuntu/paper1-v72/ext_v31_all")
DATA_ROOT = Path("/opt/dlami/nvme/ext_v31_all/data_root")
MANIFEST_20K = OLD / "data" / "manifests" / "train_20k.csv"
VAL_MANIFEST = OLD / "data" / "manifests" / "validation_manifest.csv"
NORM_PATH = OLD / "data" / "manifests" / "norm_stats.json"
NORM_SHA = "bbe9370b99efc208be45b0b609eacc99093e1a6d633f2d8caeeb7e158023d6a0"
CLOUD_SHA = "19b34161d244cd5c29e669d09a9b7f1e434d1cd7355f6edcad882312cccb81da"
TRAIN20K_SHA = "f854b2e2c65461cec2f043d57249310fae7cd681a6c70a12dd592a4e90af9229"
VAL_SHA = "9e9f41aa8b3777654bf44f20ea3abecd3e509706541ea4ed33e8caef7ed24ac3"
SEED = 20261113
EPOCHS = 25
STEPS_PER_EPOCH = 625
TOTAL_STEPS = EPOCHS * STEPS_PER_EPOCH  # 15,625
WARMUP_STEPS = 3 * STEPS_PER_EPOCH
MICRO_BS = 8
GRAD_ACCUM = 4
TEACHER_FORCE = [21, 22, 23, 24, 25]
EDIR = OUT / "E07"

for p in (str(REPO), str(OUT / "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

torch.backends.cudnn.allow_tf32 = False
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.benchmark = False


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def utcnow():
    from datetime import datetime, timezone
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_file(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed % (2 ** 32))
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def make_train_dataset(norm):
    from v72_data import ForTyV72Dataset
    ds = ForTyV72Dataset(MANIFEST_20K, "train", norm, data_root=DATA_ROOT, storage="tar_npz",
                         scale_mode="reflectance", mode="clean", train_seed=SEED, epoch=1,
                         augment_geom=True, allow_test=False, verify_sha256=False)
    if len(ds) != 20000:
        raise ValueError(f"train_20k len={len(ds)}")
    return ds


def make_val_dataset(norm):
    from v72_data import ForTyV72Dataset
    ds = ForTyV72Dataset(VAL_MANIFEST, "validation", norm, data_root=DATA_ROOT, storage="tar_npz",
                         scale_mode="reflectance", mode="clean", augment_geom=False,
                         allow_test=False, verify_sha256=False)
    if len(ds) != 19661:
        raise ValueError(f"val len={len(ds)}")
    return ds


@torch.no_grad()
def evaluate_s0(model, val_ds, batch_size=8):
    from metrics_reference import summarize
    model.eval()
    loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=2,
                        pin_memory=False, prefetch_factor=1, persistent_workers=False)
    cm = torch.zeros(9, 9, dtype=torch.int64)
    n = 0
    for batch in loader:
        x = batch["s2_clean"].cuda(non_blocking=False).permute(0, 1, 4, 2, 3).contiguous()
        logits = model(x)
        if not bool(torch.isfinite(logits).all()):
            raise RuntimeError("non-finite TSViT validation logits")
        pred = logits.argmax(dim=1).cpu().long() + 1  # raw class IDs 1..8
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
            "confusion": cm.tolist()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--patch-size", type=int, choices=(4, 8), required=True)
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    if args.epochs != 25:
        raise ValueError("E07 requires fixed 25 epochs")
    EDIR.mkdir(parents=True, exist_ok=True)
    ckpt_dir = EDIR / "checkpoints"
    ckpt_dir.mkdir(exist_ok=True)
    from v72_data import NormStats, file_sha256
    from v72_eval_common import require_frozen_cloud
    from v72_losses import masked_ce_loss
    from train_v72 import make_lr_lambda
    from tsvit_adapter import TSViTSeasonDense, official_commit
    if file_sha256(MANIFEST_20K) != TRAIN20K_SHA:
        raise ValueError("train_20k sha mismatch")
    if file_sha256(VAL_MANIFEST) != VAL_SHA:
        raise ValueError("validation_manifest sha mismatch")
    cloud_sha = require_frozen_cloud()
    if cloud_sha != CLOUD_SHA:
        raise ValueError("cloud_haze_v2 sha mismatch")
    norm = NormStats.from_json(NORM_PATH, expected_sha256=NORM_SHA)
    device = torch.device("cuda")

    seed_all(SEED)
    model = TSViTSeasonDense(patch_size=args.patch_size, img_res=128, num_classes=8,
                             num_frames=4, num_channels=10, dim=128, temporal_depth=4,
                             spatial_depth=4, heads=4, dim_head=32, mlp_dim=256,
                             dropout=0.1, emb_dropout=0.1, pool="cls").to(device)
    pc = model.parameter_counts()
    opt = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, make_lr_lambda(TOTAL_STEPS, WARMUP_STEPS, 5e-4, 5e-6))
    train_ds = make_train_dataset(norm)
    val_ds = make_val_dataset(norm)
    log(f"E07 TSViT-A patch={args.patch_size} params={pc['total']} official_commit={official_commit()}")

    start_epoch = 0
    global_step = 0
    history = []
    eval_rows = []
    if args.resume and (ckpt_dir / "last.pt").is_file():
        saved = torch.load(ckpt_dir / "last.pt", map_location="cpu", weights_only=False)
        if saved["model_config"]["patch_size"] != args.patch_size:
            raise ValueError("resume patch mismatch")
        model.load_state_dict(saved["state_dict"], strict=True)
        opt.load_state_dict(saved["optimizer"])
        sched.load_state_dict(saved["scheduler"])
        start_epoch = int(saved["epoch"])
        global_step = int(saved["global_step"])
        history = list(saved.get("history", []))
        ep_path = EDIR / "e07_ep21_25_s0.csv"
        if ep_path.is_file():
            with ep_path.open(newline="", encoding="utf-8") as f:
                eval_rows = list(csv.DictReader(f))
        log(f"E07 resumed from epoch {start_epoch} global_step {global_step}")

    provenance = {
        "task": "E07", "model": "TSViT-A", "group": "TSViT-A",
        "official_repo": "michaeltrs/DeepSatModels",
        "official_commit": official_commit(),
        "adaptation": "official TSViTdense.TSViT architecture; date encoding replaced by fixed "
                      "four-season nn.Embedding(4,128); input [B,4,10,128,128]; pixelwise patch unpack; no pretrained weights",
        "cloud_haze_v2_sha256": cloud_sha, "norm_stats_sha256": NORM_SHA,
        "train_manifest_sha256": TRAIN20K_SHA, "val_manifest_sha256": VAL_SHA,
        "seed": SEED, "epochs": EPOCHS, "eff_bs": 32, "micro_bs": MICRO_BS, "grad_accum": GRAD_ACCUM,
        "optimizer": "AdamW(lr=5e-4 -> 5e-6, wd=0.01, warmup 3 epochs + cosine)",
        "precision": "bfloat16 autocast", "grad_clip_norm": 1.0,
        "patch_size": args.patch_size, "samples": 19661, "split": "validation",
        "official_test_accessed": False, "test_20148_accessed": False,
    }
    t_start = time.time()
    torch.cuda.reset_peak_memory_stats()
    for epoch in range(start_epoch + 1, EPOCHS + 1):
        t_ep = time.time()
        seed_all(SEED + epoch)
        train_ds.set_epoch(epoch)
        loader = DataLoader(train_ds, batch_size=MICRO_BS, shuffle=True,
                            generator=torch.Generator().manual_seed(SEED + epoch),
                            num_workers=2, pin_memory=False, prefetch_factor=1,
                            persistent_workers=False, drop_last=False)
        model.train()
        opt.zero_grad(set_to_none=True)
        it = iter(loader)
        ep_loss = 0.0
        ep_steps = 0
        for step in range(STEPS_PER_EPOCH):
            for _ in range(GRAD_ACCUM):
                batch = next(it)
                x = batch["s2_clean"].to(device).permute(0, 1, 4, 2, 3).contiguous()
                target = batch["target"].to(device)
                valid = batch["valid_mask"].to(device)
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    logits = model(x)
                    loss, _ = masked_ce_loss(logits, target, valid)
                    loss = loss / GRAD_ACCUM
                if not bool(torch.isfinite(loss)):
                    raise RuntimeError(f"non-finite E07 loss epoch {epoch} step {step+1}")
                loss.backward()
                ep_loss += float(loss.detach().item()) * GRAD_ACCUM
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            global_step += 1
            ep_steps += 1
            if global_step % 100 == 0:
                log(f"E07 epoch {epoch} step {step+1}/{STEPS_PER_EPOCH} global={global_step} "
                    f"loss={ep_loss/max(ep_steps,1):.4f} lr={sched.get_last_lr()[0]:.3e}")
        if global_step != epoch * STEPS_PER_EPOCH:
            raise RuntimeError(f"global_step {global_step} != {epoch*STEPS_PER_EPOCH}")
        val = None
        if epoch in TEACHER_FORCE:
            val = evaluate_s0(model, val_ds, batch_size=8)
            eval_rows.append({"epoch": epoch, "s0_forest_macro_f1": val["forest_macro_f1"],
                              "s0_planted_f1": val["planted_f1"], "miou": val["miou"],
                              "macro_f1": val["macro_f1"]})
            with (EDIR / "e07_ep21_25_s0.csv").open("w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=["epoch", "s0_forest_macro_f1", "s0_planted_f1", "miou", "macro_f1"])
                w.writeheader()
                w.writerows(eval_rows)
            log(f"E07 VAL epoch {epoch} S0={100*val['forest_macro_f1']:.4f}% planted={100*val['planted_f1']:.4f}%")
        rec = {"epoch": epoch, "global_step": global_step,
               "train_loss": ep_loss / STEPS_PER_EPOCH,
               "lr_last": sched.get_last_lr()[0],
               "epoch_wall_s": time.time() - t_ep,
               "val_s0": val}
        history.append(rec)
        payload = {
            "format_version": "tsvit_v1", "model_config": model.config(),
            "state_dict": model.state_dict(), "optimizer": opt.state_dict(),
            "scheduler": sched.state_dict(), "epoch": epoch, "global_step": global_step,
            "seed": SEED, "group": "TSViT-A", "provenance": provenance,
            "history": history, "patch_size": args.patch_size,
        }
        tmp = ckpt_dir / f"epoch_{epoch}.pt.tmp"
        torch.save(payload, tmp)
        os.replace(tmp, ckpt_dir / f"epoch_{epoch}.pt")
        tmp2 = ckpt_dir / "last.pt.tmp"
        torch.save(payload, tmp2)
        os.replace(tmp2, ckpt_dir / "last.pt")
        with (EDIR / "e07_history.json").open("w", encoding="utf-8") as f:
            json.dump(history, f, ensure_ascii=False, indent=2)
        log(f"E07 epoch {epoch} done loss={rec['train_loss']:.4f} wall={rec['epoch_wall_s']:.1f}s")

    # gate statistics from ep21-25 S0
    ep_s0 = {int(r["epoch"]): float(r["s0_forest_macro_f1"]) for r in eval_rows}
    if set(ep_s0) != set(TEACHER_FORCE):
        raise RuntimeError(f"missing eval epochs {sorted(ep_s0)}")
    xs = np.asarray(TEACHER_FORCE, dtype=np.float64)
    ys = np.asarray([ep_s0[e] * 100.0 for e in TEACHER_FORCE], dtype=np.float64)
    slope_pp_per_epoch = float(np.polyfit(xs, ys, 1)[0])
    # selected last3 ep23-25 highest S0, ties earlier
    cand = [(ep_s0[e], -e, e) for e in (23, 24, 25)]
    selected_s0, _, selected_epoch = max(cand)
    if not np.isfinite(ys).all() or any(v is None for v in ep_s0.values()):
        gate = "RED_NAN"
    elif selected_s0 * 100.0 >= 60.0 and abs(slope_pp_per_epoch) <= 0.20:
        gate = "GREEN"
    elif selected_s0 * 100.0 >= 55.0:
        gate = "YELLOW"
    else:
        gate = "RED_S0_LT_55"
    ckpt_shas = {}
    for e in range(1, EPOCHS + 1):
        p = ckpt_dir / f"epoch_{e}.pt"
        if p.is_file():
            ckpt_shas[p.name] = sha256_file(p)
    report = {
        "task": "E07", "generated_utc": utcnow(), "hostname": os.uname().nodename,
        "split": "validation", "official_test_accessed": False,
        "test_20148_accessed": False, "pastis_test_accessed": False,
        "patch_size": args.patch_size, "seed": SEED,
        "steps_per_epoch": STEPS_PER_EPOCH, "total_steps": global_step,
        "expected_total_steps": TOTAL_STEPS,
        "sample_count": 20000, "train_samples_per_step": 32,
        "precision": "bfloat16 autocast", "strict_fp32_tf32_disabled_for_eval": True,
        "params": pc, "model_config": model.config(), "provenance": provenance,
        "elapsed_seconds": time.time() - t_start,
        "peak_vram_allocated_mb": float(torch.cuda.max_memory_allocated() / 2 ** 20),
        "peak_vram_reserved_mb": float(torch.cuda.max_memory_reserved() / 2 ** 20),
        "ep21_25_s0_forest_macro_f1": {str(e): ep_s0[e] for e in TEACHER_FORCE},
        "ep21_25_s0_pct": {str(e): 100.0 * ep_s0[e] for e in TEACHER_FORCE},
        "slope_pp_per_epoch_ep21_25": slope_pp_per_epoch,
        "selected_last3_epoch": selected_epoch,
        "selected_last3_s0": selected_s0,
        "gate_suggestion": gate,
        "gate_rule": "GREEN: selected last3 S0>=60.0% and |slope|<=0.20 pp/ep; YELLOW: 55<=S0<60; "
                     "RED: S0<55 or NaN -> stop and report; TSVIT_GATE_RELEASED requires user written sign-off",
        "checkpoint_sha256": ckpt_shas,
        "history": history,
    }
    (EDIR / "e07_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                                          encoding="utf-8")
    L = ["# E07 报告：TSViT-A（20k seed 20261113，固定 25 轮 / 15,625 步，BF16）", ""]
    L.append(f"- 生成时间（UTC）：{report['generated_utc']}；主机：{report['hostname']}；patch={args.patch_size}")
    L.append("- 合规：`split=validation`、`official_test_accessed=false`、`test_20148_accessed=false`")
    L.append(f"- 协议：eff_bs=32（micro bs={MICRO_BS}×grad_accum={GRAD_ACCUM}），25 轮 × 625 步 = {global_step} 步；"
             f"AdamW lr=5e-4→5e-6 wd=0.01 warmup 3ep+cosine；BF16；grad clip 1.0；无阶段二")
    L.append(f"- 模型：官方 DeepSatModels TSViTdense 架构（commit `{official_commit()}`），仅日期编码替换为固定四季 "
             f"nn.Embedding(4,128)；params={pc['total']}；耗时 {report['elapsed_seconds']/3600:.2f} h")
    L.append("")
    L.append("| epoch | S0 forest macro F1 (%) | planted F1 (%) | mIoU (%) | macro F1 (%) |")
    L.append("|---:|---:|---:|---:|---:|")
    for r in eval_rows:
        L.append(f"| {r['epoch']} | {100*r['s0_forest_macro_f1']:.4f} | {100*r['s0_planted_f1']:.4f} | "
                 f"{100*r['miou']:.4f} | {100*r['macro_f1']:.4f} |")
    L.append("")
    L.append(f"- ep21–25 线性斜率 s = **{slope_pp_per_epoch:+.4f} pp/轮**；末三轮最高选模 epoch={selected_epoch}，"
             f"S0={100*selected_s0:.4f}%；门禁建议：**{gate}**（需你方书面签发 `TSVIT_GATE_RELEASED` 后 E08/E09 才可启动）")
    L.append(f"- 峰值显存 allocated {report['peak_vram_allocated_mb']:.1f} MB / reserved {report['peak_vram_reserved_mb']:.1f} MB")
    L.append("")
    (EDIR / "e07_summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    log(f"E07_DONE gate={gate} selected_epoch={selected_epoch} selected_s0={100*selected_s0:.4f}% "
        f"slope={slope_pp_per_epoch:+.4f} ep_s0={ {k: round(100*v,4) for k,v in ep_s0.items()} }")


if __name__ == "__main__":
    main()
