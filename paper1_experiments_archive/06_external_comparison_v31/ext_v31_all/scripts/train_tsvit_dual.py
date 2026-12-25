#!/usr/bin/env python3
"""E08 TSViT-DualSup / E09 TSViT-CAC-LN (20k x 3 seeds each).

Frozen protocol (08 instruction book §3.6):
  - official DeepSatModels TSViTdense architecture (pinned commit), only date encoding
    replaced by fixed four-season nn.Embedding(4,128), input [B,4,10,128,128], pixelwise
    patch unpack; patch_size=8 locked from Q01a;
  - 25 epochs, eff_bs=32 (micro bs=8 x grad_accum=4; exactly 15,625 optimizer updates,
    32 independent original samples per update), no stage two;
  - AdamW(lr=5e-4 -> 5e-6, wd=0.01, warmup 3 epochs + cosine, grad_clip=1.0), BF16 autocast;
  - E08 TSViT-DualSup loss: CE_V(p_clean, y) + CE_V(p_cloud, y) (shared LayerNorm, no KL);
  - E09 TSViT-CAC-LN loss: CE_V(p_c, y) + 0.2*CE_V(p_h, y) + 1.0*KL_V(sg(p_c) || p_h)
    (V==1 pixels only, KL teacher stop-gradient on clean view, cloud view keeps gradient);
  - selection: epochs 23-25 highest full val_19661 clean-view S0 forest macro F1, ties earlier;
  - hard barrier: requires OUT/TSVIT_GATE_RELEASED + matching E07 GREEN report SHA.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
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
OFFICIAL_COMMIT = "53e655936be088522ec419b3ead38684c20ae1ec"
PATCH_SIZE = 8
EPOCHS = 25
STEPS_PER_EPOCH = 625
TOTAL_STEPS = EPOCHS * STEPS_PER_EPOCH
WARMUP_STEPS = 3 * STEPS_PER_EPOCH
MICRO_BS = 8
GRAD_ACCUM = 4
TEACHER_FORCE = [23, 24, 25]
METHODS = {
    "e08": {
        "task": "E08", "group": "TSViT-DualSup", "method": "e08",
        "loss_name": "CE_V(p_clean,y) + CE_V(p_cloud,y)",
    },
    "e09": {
        "task": "E09", "group": "TSViT-CAC-LN", "method": "e09",
        "loss_name": "CE_V(p_c,y) + 0.2*CE_V(p_h,y) + 1.0*KL_V(sg(p_c)||p_h)",
    },
}

for p in (str(REPO), str(OUT / "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

torch.backends.cudnn.allow_tf32 = False
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.benchmark = False


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def utcnow():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_file(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_torch_save(obj, path):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed % (2 ** 32))
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def check_tsvit_release(task):
    rel_path = OUT / "TSVIT_GATE_RELEASED"
    if not rel_path.is_file():
        raise RuntimeError(f"hard barrier: missing global release flag {rel_path}")
    rel = json.loads(rel_path.read_text(encoding="utf-8"))
    if rel.get("gate") != "TSVIT_GATE_RELEASED" or rel.get("released") is not True:
        raise RuntimeError("hard barrier: TSVIT_GATE_RELEASED not released=true")
    scope = rel.get("scope") or []
    if task not in scope:
        raise RuntimeError(f"hard barrier: task {task} not in release scope {scope}")
    e07_path = OUT / "E07" / "e07_report.json"
    if not e07_path.is_file():
        raise RuntimeError(f"hard barrier: missing E07 audit report {e07_path}")
    actual = sha256_file(e07_path)
    if actual != rel.get("e07_report_sha256"):
        raise RuntimeError(f"hard barrier: E07 report sha mismatch {actual} != {rel.get('e07_report_sha256')}")
    e07 = json.loads(e07_path.read_text(encoding="utf-8"))
    if e07.get("gate_suggestion") != "GREEN":
        raise RuntimeError(f"hard barrier: E07 gate is not GREEN ({e07.get('gate_suggestion')})")
    s0_pct = float(e07["selected_last3_s0"]) * 100.0
    slope = float(e07["slope_pp_per_epoch_ep21_25"])
    if not (s0_pct >= 60.0 and abs(slope) <= 0.20):
        raise RuntimeError(f"hard barrier: E07 GREEN rule not met S0={s0_pct:.4f}% slope={slope:+.4f}")
    if int(e07.get("selected_last3_epoch")) != 23:
        log(f"WARNING E07 selected epoch={e07.get('selected_last3_epoch')} (release recorded)")
    return {"release_sha256": sha256_file(rel_path), "e07_report_sha256": actual,
            "e07_gate": e07.get("gate_suggestion"), "e07_selected_epoch": int(e07["selected_last3_epoch"]),
            "e07_selected_s0": float(e07["selected_last3_s0"]), "e07_slope": slope}


def make_train_dataset(norm, seed):
    from v72_data import ForTyV72Dataset
    ds = ForTyV72Dataset(MANIFEST_20K, "train", norm, data_root=DATA_ROOT, storage="tar_npz",
                         scale_mode="reflectance", mode="dual", train_seed=seed, epoch=1,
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


def cac_ln_kl_loss(logits_clean, logits_cloud, valid_mask):
    """KL_V(sg(p_c) || p_h): V==1 only, teacher stop-gradient, cloud view differentiable."""
    v = valid_mask.bool()
    n_valid = int(v.sum().item())
    if n_valid == 0:
        return logits_cloud.new_zeros((), dtype=torch.float32)
    clean_v = logits_clean.float().movedim(1, -1)[v].detach()  # [N_valid, C]
    cloud_v = logits_cloud.float().movedim(1, -1)[v]           # [N_valid, C]
    log_p_c = F.log_softmax(clean_v, dim=-1)
    p_c = log_p_c.exp()
    log_p_h = F.log_softmax(cloud_v, dim=-1)
    per_pix = (p_c * (log_p_c - log_p_h)).sum(dim=-1)
    return per_pix.mean()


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
    ap.add_argument("--method", choices=tuple(METHODS.keys()), required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--patch-size", type=int, default=PATCH_SIZE, choices=(PATCH_SIZE,))
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--log-every", type=int, default=100)
    args = ap.parse_args()
    if args.epochs != EPOCHS:
        raise ValueError("TSViT protocol requires fixed 25 epochs / 15,625 updates")
    if args.patch_size != PATCH_SIZE:
        raise ValueError("Q01a locked patch_size=8 for all TSViT runs")
    spec = METHODS[args.method]
    task, group = spec["task"], spec["group"]
    edir = args.output.resolve()
    edir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = edir / "checkpoints"
    ckpt_dir.mkdir(exist_ok=True)
    device = torch.device("cuda")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")

    from v72_data import NormStats, file_sha256
    from v72_eval_common import require_frozen_cloud
    from v72_losses import masked_ce_loss
    from train_v72 import make_lr_lambda
    from tsvit_adapter import TSViTSeasonDense, official_commit

    release = check_tsvit_release(task)
    if file_sha256(MANIFEST_20K) != TRAIN20K_SHA:
        raise ValueError("train_20k sha mismatch")
    if file_sha256(VAL_MANIFEST) != VAL_SHA:
        raise ValueError("validation_manifest sha mismatch")
    cloud_sha = require_frozen_cloud()
    if cloud_sha != CLOUD_SHA:
        raise ValueError("cloud_haze_v2 sha mismatch")
    norm = NormStats.from_json(NORM_PATH, expected_sha256=NORM_SHA)
    official = official_commit()
    if official != OFFICIAL_COMMIT:
        raise ValueError(f"official DeepSatModels commit mismatch: {official} != {OFFICIAL_COMMIT}")

    seed = args.seed
    seed_all(seed)
    model = TSViTSeasonDense(patch_size=PATCH_SIZE, img_res=128, num_classes=8,
                             num_frames=4, num_channels=10, dim=128, temporal_depth=4,
                             spatial_depth=4, heads=4, dim_head=32, mlp_dim=256,
                             dropout=0.1, emb_dropout=0.1, pool="cls").to(device)
    pc = model.parameter_counts()
    opt = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, make_lr_lambda(TOTAL_STEPS, WARMUP_STEPS, 5e-4, 5e-6))
    train_ds = make_train_dataset(norm, seed)
    val_ds = make_val_dataset(norm)
    log(f"{task} {group} seed={seed} patch={PATCH_SIZE} params={pc['total']} official_commit={official} "
        f"loss={spec['loss_name']} release={release['release_sha256'][:12]}")

    start_epoch = 0
    global_step = 0
    history = []
    eval_rows = []
    sel_csv = edir / "last3_s0.csv"
    if args.resume and (ckpt_dir / "last.pt").is_file():
        saved = torch.load(ckpt_dir / "last.pt", map_location="cpu", weights_only=False)
        if saved["model_config"]["patch_size"] != PATCH_SIZE or saved.get("group") != group:
            raise ValueError("resume model config/group mismatch")
        model.load_state_dict(saved["state_dict"], strict=True)
        opt.load_state_dict(saved["optimizer"])
        sched.load_state_dict(saved["scheduler"])
        start_epoch = int(saved["epoch"])
        global_step = int(saved["global_step"])
        history = list(saved.get("history", []))
        if sel_csv.is_file():
            with sel_csv.open(newline="", encoding="utf-8") as f:
                eval_rows = list(csv.DictReader(f))
        log(f"{task} resumed from epoch {start_epoch} global_step {global_step}")

    provenance = {
        "task": task, "model": group, "group": group, "method": args.method,
        "official_repo": "michaeltrs/DeepSatModels",
        "official_commit": official,
        "adaptation": "official TSViTdense.TSViT architecture; date encoding replaced by fixed "
                      "four-season nn.Embedding(4,128); input [B,4,10,128,128]; pixelwise patch unpack; no pretrained weights",
        "cloud_haze_v2_sha256": cloud_sha, "norm_stats_sha256": NORM_SHA,
        "train_manifest_sha256": TRAIN20K_SHA, "val_manifest_sha256": VAL_SHA,
        "seed": seed, "epochs": EPOCHS, "eff_bs": 32, "micro_bs": MICRO_BS, "grad_accum": GRAD_ACCUM,
        "steps_per_epoch": STEPS_PER_EPOCH, "total_steps": TOTAL_STEPS,
        "optimizer": "AdamW(lr=5e-4 -> 5e-6, wd=0.01, warmup 3 epochs + cosine)",
        "precision": "bfloat16 autocast", "grad_clip_norm": 1.0,
        "loss": spec["loss_name"],
        "patch_size": PATCH_SIZE, "samples": 19661, "split": "validation",
        "official_test_accessed": False, "test_20148_accessed": False,
        "tsvit_gate_release": release,
    }
    t_start = time.time()
    torch.cuda.reset_peak_memory_stats()
    for epoch in range(start_epoch + 1, EPOCHS + 1):
        t_ep = time.time()
        seed_all(seed + epoch)
        train_ds.set_epoch(epoch)
        loader = DataLoader(train_ds, batch_size=MICRO_BS, shuffle=True,
                            generator=torch.Generator().manual_seed(seed + epoch),
                            num_workers=2, pin_memory=False, prefetch_factor=1,
                            persistent_workers=False, drop_last=False)
        model.train()
        opt.zero_grad(set_to_none=True)
        it = iter(loader)
        ep_loss = 0.0
        ep_comp = {"ce_clean": 0.0, "ce_cloud": 0.0, "kl": 0.0}
        for step in range(STEPS_PER_EPOCH):
            step_total = 0.0
            step_comp = {"ce_clean": 0.0, "ce_cloud": 0.0, "kl": 0.0}
            for _ in range(GRAD_ACCUM):
                try:
                    batch = next(it)
                except StopIteration:
                    raise RuntimeError(f"train loader exhausted at epoch {epoch} step {step + 1}")
                x_clean = batch["s2_clean"].to(device, non_blocking=False).permute(0, 1, 4, 2, 3).contiguous()
                x_cloud = batch["s2_cloud"].to(device, non_blocking=False).permute(0, 1, 4, 2, 3).contiguous()
                target = batch["target"].to(device, non_blocking=False)
                valid = batch["valid_mask"].to(device, non_blocking=False).bool()
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    logits_c = model(x_clean)
                    logits_h = model(x_cloud)
                    ce_c, _ = masked_ce_loss(logits_c, target, valid)
                    ce_h, _ = masked_ce_loss(logits_h, target, valid)
                    if args.method == "e08":
                        total = ce_c + ce_h
                        kl = None
                    else:
                        kl = cac_ln_kl_loss(logits_c, logits_h, valid)
                        total = ce_c + 0.2 * ce_h + 1.0 * kl
                    loss = total / GRAD_ACCUM
                if not bool(torch.isfinite(loss)):
                    raise RuntimeError(f"non-finite {task} loss epoch {epoch} step {step + 1}")
                step_total += float(total.detach().item())
                step_comp["ce_clean"] += float(ce_c.detach().item())
                step_comp["ce_cloud"] += float(ce_h.detach().item())
                if kl is not None:
                    step_comp["kl"] += float(kl.detach().item())
                loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            global_step += 1
            ep_loss += step_total
            for k in ep_comp:
                ep_comp[k] += step_comp[k]
            if args.log_every > 0 and global_step % args.log_every == 0:
                done = step + 1
                log(f"{task} {group} epoch {epoch} step {done}/{STEPS_PER_EPOCH} global={global_step} "
                    f"loss={ep_loss/done:.4f} lr={sched.get_last_lr()[0]:.3e} "
                    f"ce_clean={ep_comp['ce_clean']/done:.4f} ce_cloud={ep_comp['ce_cloud']/done:.4f} "
                    f"kl={ep_comp['kl']/done:.4f}")
        if global_step != epoch * STEPS_PER_EPOCH:
            raise RuntimeError(f"global_step {global_step} != {epoch * STEPS_PER_EPOCH}")
        comp_mean = {k: v / STEPS_PER_EPOCH for k, v in ep_comp.items()}
        val = None
        if epoch in TEACHER_FORCE:
            val = evaluate_s0(model, val_ds, batch_size=8)
            eval_rows.append({"epoch": epoch, "s0_forest_macro_f1": val["forest_macro_f1"],
                              "s0_planted_f1": val["planted_f1"], "miou": val["miou"],
                              "macro_f1": val["macro_f1"], "epoch_sha256": ""})
            with sel_csv.open("w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=["epoch", "s0_forest_macro_f1", "s0_planted_f1",
                                                  "miou", "macro_f1", "epoch_sha256"])
                w.writeheader()
                w.writerows(eval_rows)
            log(f"{task} VAL epoch {epoch} S0={100*val['forest_macro_f1']:.4f}% "
                f"planted={100*val['planted_f1']:.4f}%")
        rec = {"epoch": epoch, "global_step": global_step,
               "train_loss": ep_loss / STEPS_PER_EPOCH, "components": comp_mean,
               "lr_last": sched.get_last_lr()[0], "epoch_wall_s": time.time() - t_ep,
               "val_s0": val}
        history.append(rec)
        payload = {
            "format_version": "tsvit_v1", "model_config": model.config(),
            "state_dict": model.state_dict(), "optimizer": opt.state_dict(),
            "scheduler": sched.state_dict(), "epoch": epoch, "global_step": global_step,
            "seed": seed, "group": group, "provenance": provenance,
            "history": history, "patch_size": PATCH_SIZE,
        }
        ep_path = ckpt_dir / f"epoch_{epoch}.pt"
        atomic_torch_save(payload, ep_path)
        if epoch in TEACHER_FORCE:
            for row in eval_rows:
                if int(row["epoch"]) == epoch:
                    row["epoch_sha256"] = file_sha256(ep_path)
            with sel_csv.open("w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=["epoch", "s0_forest_macro_f1", "s0_planted_f1",
                                                  "miou", "macro_f1", "epoch_sha256"])
                w.writeheader()
                w.writerows(eval_rows)
        atomic_torch_save(payload, ckpt_dir / "last.pt")
        with (edir / "train_history.json").open("w", encoding="utf-8") as f:
            json.dump(history, f, ensure_ascii=False, indent=2)
        log(f"{task} epoch {epoch} done loss={rec['train_loss']:.4f} wall={rec['epoch_wall_s']:.1f}s")

    # last-three selection: highest full val_19661 clean S0, ties -> earlier epoch
    if sorted(int(r["epoch"]) for r in eval_rows) != TEACHER_FORCE:
        raise RuntimeError(f"missing eval epochs {eval_rows}")
    scored = []
    for r in eval_rows:
        e = int(r["epoch"])
        p = ckpt_dir / f"epoch_{e}.pt"
        if not p.is_file():
            raise RuntimeError(f"missing candidate checkpoint {p}")
        scored.append({"epoch": e, "s0_forest_macro_f1": float(r["s0_forest_macro_f1"]),
                       "s0_planted_f1": float(r["s0_planted_f1"]), "miou": float(r["miou"]),
                       "macro_f1": float(r["macro_f1"]), "candidate_sha256": file_sha256(p),
                       "path": p.name})
    best = max(scored, key=lambda c: (c["s0_forest_macro_f1"], -c["epoch"]))
    chosen = torch.load(ckpt_dir / best["path"], map_location="cpu", weights_only=False)
    chosen["val_select_clean"] = {
        "samples": 19661, "forest_macro_f1": best["s0_forest_macro_f1"],
        "planted_f1": best["s0_planted_f1"], "miou": best["miou"], "macro_f1": best["macro_f1"],
    }
    selection = {"scene": "S0", "metric": "forest_macro_f1", "tie_break": "earlier_epoch",
                 "last3_select_s0_scores": [{k: c[k] for k in ("epoch", "s0_forest_macro_f1",
                                                               "candidate_sha256")} for c in sorted(scored, key=lambda c: c["epoch"])],
                 "selected_last3_epoch": best["epoch"]}
    chosen["provenance"] = {**chosen["provenance"], **selection}
    best_path = edir / "best.pt"
    atomic_torch_save(chosen, best_path)
    selection["best_pt_sha256"] = file_sha256(best_path)

    summary = {
        "protocol_version": f"external_v3_1_tsvit_{spec['method']}",
        "task": task, "group": group, "method": spec["method"], "scale": "20k", "seed": seed,
        "epochs": EPOCHS, "eff_bs": 32, "micro_bs": MICRO_BS, "grad_accum": GRAD_ACCUM,
        "steps_per_epoch": STEPS_PER_EPOCH, "total_steps": global_step,
        "expected_total_steps": TOTAL_STEPS, "params": pc, "model_config": model.config(),
        "provenance": provenance,
        "elapsed_seconds": time.time() - t_start,
        "peak_vram_allocated_mb": float(torch.cuda.max_memory_allocated() / 2 ** 20),
        "peak_vram_reserved_mb": float(torch.cuda.max_memory_reserved() / 2 ** 20),
        "history": history, **selection,
        "epoch_checkpoints_sha256": {p.name: file_sha256(p) for p in sorted(ckpt_dir.glob("epoch_*.pt"))},
        "generated_utc": utcnow(), "hostname": os.uname().nodename,
        "split": "validation", "official_test_accessed": False,
        "test_20148_accessed": False, "pastis_test_accessed": False,
    }
    tmp = edir / "run_summary.json.tmp"
    tmp.write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(tmp, edir / "run_summary.json")
    L = [f"# {group} 训练报告（20k seed={seed}）", "",
         f"- 生成时间（UTC）：{summary['generated_utc']}；主机：{summary['hostname']}；patch={PATCH_SIZE}",
         "- 合规：`split=validation`、`official_test_accessed=false`、`test_20148_accessed=false`、`pastis_test_accessed=false`",
         f"- 协议：25 轮 × 625 步 = {global_step} 步；eff_bs=32（micro bs={MICRO_BS}×grad_accum={GRAD_ACCUM}）；"
         f"AdamW 5e-4→5e-6 wd=0.01 warmup 3ep+cosine；BF16；clip=1.0；无阶段二",
         f"- 损失：`{spec['loss_name']}`；官方 DeepSatModels commit `{official}`",
         f"- 耗时 {summary['elapsed_seconds']:.1f}s；峰值显存 {summary['peak_vram_allocated_mb']:.1f}/"
         f"{summary['peak_vram_reserved_mb']:.1f} MB；params={pc['total']}",
         "", "| epoch | full val_19661 S0 forest macro F1 (%) |", "|---:|---:|"]
    for c in sorted(scored, key=lambda c: c["epoch"]):
        L.append(f"| {c['epoch']} | {100*c['s0_forest_macro_f1']:.4f} |")
    L.append("")
    L.append(f"- 末三轮选模：epoch **{best['epoch']}**, S0={100*best['s0_forest_macro_f1']:.4f}%；"
             f"`best.pt` SHA-256 `{selection['best_pt_sha256']}`")
    (edir / "training_summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    log(f"TRAIN_DONE {group} seed={seed} selected_epoch={best['epoch']} "
        f"S0={100*best['s0_forest_macro_f1']:.4f}% best_sha={selection['best_pt_sha256']} "
        f"elapsed={summary['elapsed_seconds']:.1f}s")


if __name__ == "__main__":
    main()
