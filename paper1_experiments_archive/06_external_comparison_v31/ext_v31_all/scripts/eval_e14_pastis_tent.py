#!/usr/bin/env python3
"""E14: PASTIS 5-fold val TENT-Norm adaptation (13 GroupNorm + 14 BatchNorm2d + 1 BatchNorm1d).

Protocol (user-approved 方案 2):
  - batch_size=32, episodic=True, steps=1, Adam(lr=1e-4, betas=(0.9,0.999)), fresh optimizer per batch,
    weights reset to source checkpoint every batch.
  - all 28 normalization layers affine weight/bias trainable (3,686 scalars); all other params frozen/eval.
  - GroupNorm: native computation; BatchNorm2d/1d: batch statistics (track_running_stats=False) without
    modifying source running stats. bs==1 tail guard: BN falls back to source running stats eval mode.
  - pass 1 logits_pre (also recorded as BN-only 0-step baseline) -> Shannon entropy over inference-visible
    valid observation region (season_present.any(); NO labels/oracle masks) -> backward/step -> pass 2
    no_grad logits_post under same norm rule; both scored on labels!=0 (18 crop classes).
  - views clean & cloud evaluated independently with fixed manifest order; val only, never PASTIS test.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

OLD = Path("/home/ubuntu/paper1-v72/ext_v31_ocm_r")
REPO = OLD / "repo"
OUT = Path("/home/ubuntu/paper1-v72/ext_v31_all")
NV = Path("/opt/dlami/nvme/ext_v31_all")
PASTIS = NV / "pastis_stage0"
CACHE = PASTIS / "cache"
META = PASTIS / "metadata"
WEIGHTS = OUT / "weights" / "PASTIS_A"
QDIR = OUT / "E14"
UTAE_DIR = Path("/home/ubuntu/pastis-cac-finetune-fold1-20261216/utae")
UTAE_COMMIT = "987874e27a98bb399277f2d55eb010744d26f881"
BATCH = 32
FOLD_VAL_COUNTS = {1: 482, 2: 496, 3: 487, 4: 494, 5: 474}
FOLD_VAL_GROUP = {1: "4", 2: "5", 3: "1", 4: "2", 5: "3"}
FOLD_INFO = None

if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

torch.backends.cudnn.allow_tf32 = False
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.benchmark = False
torch.set_num_threads(2)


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


def class_scores(cm):
    true = cm.sum(axis=1)[1:]
    predicted = cm.sum(axis=0)[1:]
    tp = np.diag(cm)[1:]
    union = true + predicted - tp
    present = true > 0
    iou = (tp[present] / union[present]).mean().item() if present.any() else 0.0
    f1 = (2 * tp[present] / (true + predicted)[present]).mean().item() if present.any() else 0.0
    per_class_f1 = {}
    per_class_iou = {}
    support = {}
    for i in range(1, 19):
        denom = true[i - 1] + predicted[i - 1]
        per_class_f1[str(i)] = float(2 * tp[i - 1] / denom) if denom > 0 else None
        per_class_iou[str(i)] = float(tp[i - 1] / union[i - 1]) if union[i - 1] > 0 else None
        support[str(i)] = int(true[i - 1])
    return {"miou": float(iou), "macro_f1": float(f1),
            "crop_classes_with_support": int(present.sum()), "pixels": int(true.sum()),
            "per_class_f1": per_class_f1, "per_class_iou": per_class_iou, "support": support}


def summarize_cm(cm):
    s = class_scores(cm)
    return {k: s[k] for k in ("miou", "macro_f1", "crop_classes_with_support", "pixels",
                              "per_class_f1", "per_class_iou", "support")}


def load_fold_meta(k):
    rec = json.loads((WEIGHTS / f"fold{k}" / "receipt.json").read_text(encoding="utf-8"))
    val_path = META / f"fold{k}_val.csv"
    norm_path = META / f"fold{k}_norm_stats.json"
    val_sha = sha256_file(val_path)
    norm_sha = sha256_file(norm_path)
    if rec.get("val_manifest_sha256") and rec["val_manifest_sha256"] != val_sha:
        raise ValueError(f"fold{k} val manifest sha mismatch: {val_sha} != {rec.get('val_manifest_sha256')}")
    if rec.get("normalization_sha256") and rec["normalization_sha256"] != norm_sha:
        raise ValueError(f"fold{k} norm stats sha mismatch: {norm_sha} != {rec.get('normalization_sha256')}")
    w_path = WEIGHTS / f"fold{k}" / "best.pt"
    w_sha = sha256_file(w_path)
    if rec.get("checkpoint_sha256") and rec["checkpoint_sha256"] != w_sha:
        raise ValueError(f"fold{k} weight sha mismatch: {w_sha} != {rec.get('checkpoint_sha256')}")
    with val_path.open(newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    if len(rows) != FOLD_VAL_COUNTS[k]:
        raise ValueError(f"fold{k} val rows {len(rows)} != {FOLD_VAL_COUNTS[k]}")
    if {r["fold"] for r in rows} != {FOLD_VAL_GROUP[k]}:
        raise ValueError(f"fold{k} unexpected val fold group {set(r['fold'] for r in rows)}")
    if len({int(r["patch_id"]) for r in rows}) != len(rows):
        raise ValueError("duplicate patch_id in val manifest")
    norm = json.loads(norm_path.read_text(encoding="utf-8"))
    mean = np.asarray(norm["mean"], dtype=np.float32).reshape(4, 11, 1, 1)
    std = np.asarray(norm["std"], dtype=np.float32).reshape(4, 11, 1, 1)
    if not np.isfinite(mean).all() or not np.isfinite(std).all() or (std <= 0).any():
        raise ValueError("bad norm stats")
    ck = torch.load(w_path, map_location="cpu", weights_only=False)
    if ck.get("config", {}).get("fold") != k or ck.get("config", {}).get("group") != "A":
        raise ValueError(f"fold{k} checkpoint config mismatch")
    return rec, rows, mean, std, w_path, val_sha, norm_sha, ck


def iter_pastis_batches(rows, mean, std, k):
    for start in range(0, len(rows), BATCH):
        br = rows[start:start + BATCH]
        clean_l, cloud_l, lab_l, pres_l, ids_l = [], [], [], [], []
        for r in br:
            pid = int(r["patch_id"])
            if r["cache_path"] != f"cache/{pid}.npz":
                raise ValueError("unexpected cache_path")
            with np.load(CACHE / f"{pid}.npz", allow_pickle=False) as d:
                if int(d["patch_id"]) != pid or str(int(d["fold"])) != r["fold"]:
                    raise ValueError(f"cache identity mismatch {pid}")
                present = np.asarray(d["season_present"], dtype=bool)
                if present.shape != (4,):
                    raise ValueError("season_present shape")
                label = np.asarray(d["label"], dtype=np.int64)
                if label.shape != (128, 128) or label.min() < 0 or label.max() > 18:
                    raise ValueError("invalid labels")
                for name, dest in (("clean", clean_l), ("cloud", cloud_l)):
                    img = np.asarray(d[name], dtype=np.float32).reshape(4, 11, 128, 128)
                    img = (img - mean) / std
                    img[~present] = 0.0
                    if not np.isfinite(img).all():
                        raise ValueError(f"non-finite {name} input {pid}")
                    dest.append(img)
            lab_l.append(label)
            pres_l.append(present)
            ids_l.append(pid)
        yield {
            "clean": np.stack(clean_l).astype(np.float32),
            "cloud": np.stack(cloud_l).astype(np.float32),
            "labels": np.stack(lab_l),
            "present": np.stack(pres_l),
            "patch_ids": ids_l,
        }


def norm_module_list(model):
    out = []
    for name, m in model.named_modules():
        if isinstance(m, nn.GroupNorm) or isinstance(m, nn.modules.batchnorm._BatchNorm):
            out.append((name, m, type(m).__name__))
    return out


def reset_source_state(model, src_state):
    model.load_state_dict(src_state, strict=True)


def arm_tent_norm(model, batch_size):
    """Freeze all, then enable affine weight/bias of all 28 norm layers; configure BN stats mode."""
    for p in model.parameters():
        p.requires_grad_(False)
    model.eval()
    train_vars = []
    bs1_guard = batch_size < 2
    for name, m, tname in norm_module_list(model):
        if tname == "GroupNorm":
            if m.weight is not None:
                m.weight.requires_grad_(True)
                m.bias.requires_grad_(True)
                train_vars.extend([m.weight, m.bias])
        else:  # BatchNorm1d / BatchNorm2d
            if m.weight is not None:
                m.weight.requires_grad_(True)
                m.bias.requires_grad_(True)
                train_vars.extend([m.weight, m.bias])
            if batch_size >= 2:
                m.track_running_stats = False
                m.train()  # uses current batch stats, no running-stat update when track_running_stats=False
            else:
                m.track_running_stats = True
                m.eval()   # tail bs==1 guard: source running stats
    return train_vars, bs1_guard


def running_stats_unchanged(model, src_state):
    sd = model.state_dict()
    return all(torch.equal(sd[k].cpu(), src_state[k]) for k in src_state
               if ("running_" in k or "num_batches_tracked" in k))


def positions_for(bs, device):
    return torch.arange(4, device=device).expand(bs, 4)


def source_eval_view(model, src_state, x_cpu, labels_cpu, cm):
    reset_source_state(model, src_state)
    for _, m, _t in norm_module_list(model):
        if isinstance(m, nn.modules.batchnorm._BatchNorm):
            m.track_running_stats = True
    model.eval()
    x = torch.as_tensor(x_cpu, dtype=torch.float32, device="cuda")
    with torch.no_grad():
        logits = model(x, batch_positions=positions_for(x.shape[0], x.device))
        if not bool(torch.isfinite(logits).all()):
            raise RuntimeError("non-finite source logits")
        pred = logits.argmax(dim=1).cpu().numpy()
    labels = np.asarray(labels_cpu)
    valid = labels != 0
    idx = (labels[valid] * 19 + pred[valid]).astype(np.int64)
    cm += np.bincount(idx, minlength=361).reshape(19, 19)


def tent_norm_step(model, src_state, x_cpu, labels_cpu, view_name, k, batch_idx, diag_collect):
    """Run one episodic TENT-Norm batch; returns confusion matrices for pred_pre and pred_post."""
    bs = int(x_cpu.shape[0])
    reset_source_state(model, src_state)
    train_vars, bs1_guard = arm_tent_norm(model, bs)
    opt = torch.optim.Adam(train_vars, lr=1e-4, betas=(0.9, 0.999))
    x = torch.as_tensor(x_cpu, dtype=torch.float32, device="cuda")
    positions = positions_for(bs, x.device)
    logits_pre = model(x, batch_positions=positions)
    if not bool(torch.isfinite(logits_pre).all()):
        raise RuntimeError("non-finite logits_pre")
    logp = torch.log_softmax(logits_pre, dim=1)
    prob = logp.exp()
    ent = -(prob * logp).sum(dim=1)  # [B,H,W]
    # inference-visible valid observation region: patches with any season present -> all pixels;
    # no labels or oracle cloud masks used.
    any_present = torch.as_tensor(np.asarray(diag_collect["present_any"], dtype=bool), dtype=torch.bool, device="cuda")
    mask = any_present[:, None, None].expand_as(ent)
    if not bool(mask.any()):
        raise RuntimeError("empty entropy mask")
    loss = ent[mask].mean()
    if not bool(torch.isfinite(loss)):
        raise RuntimeError("non-finite entropy loss")
    opt.zero_grad(set_to_none=True)
    loss.backward()
    grad_sq = 0.0
    n_grad = 0
    for v in train_vars:
        if v.grad is not None:
            grad_sq += float(v.grad.detach().pow(2).sum().item())
            n_grad += 1
    if n_grad != len(train_vars):
        raise RuntimeError(f"missing gradients: {n_grad}/{len(train_vars)}")
    opt.step()
    with torch.no_grad():
        logits_post = model(x, batch_positions=positions)
        if not bool(torch.isfinite(logits_post).all()):
            raise RuntimeError("non-finite logits_post")
        pre_d = logits_pre.detach()
        diff = pre_d - logits_post
        pred_pre = pre_d.argmax(dim=1).cpu().numpy()
        pred_post = logits_post.argmax(dim=1).cpu().numpy()
        logit_mae = float(diff.abs().mean().item())
        logit_max = float(diff.abs().max().item())
    if not running_stats_unchanged(model, src_state):
        raise RuntimeError("source running stats modified in TENT-Norm step")
    labels = np.asarray(labels_cpu)
    valid = labels != 0
    cm_pre = np.bincount((labels[valid] * 19 + pred_pre[valid]).astype(np.int64), minlength=361).reshape(19, 19)
    cm_post = np.bincount((labels[valid] * 19 + pred_post[valid]).astype(np.int64), minlength=361).reshape(19, 19)
    changed = float((pred_pre != pred_post).mean())
    rec = {
        "view": view_name, "fold": k, "batch_idx": batch_idx, "batch_size": bs, "bs1_guard": bool(bs1_guard),
        "loss": float(loss.detach().item()), "grad_norm": math.sqrt(grad_sq),
        "pred_changed_frac": changed, "logit_mean_abs_diff": logit_mae, "logit_max_abs_diff": logit_max,
        "trainable_scalars": int(sum(v.numel() for v in train_vars)),
    }
    return cm_pre, cm_post, rec


def run_selfcheck(model, src_state):
    """One batch (fold1 val first batch, cloud view) before/after prediction-diff self-check."""
    rec_meta, rows, mean, std, _, _, _, _ = load_fold_meta(1)
    batch = next(iter_pastis_batches(rows, mean, std, 1))
    present_any = batch["present"].any(axis=1)
    diag = {"present_any": present_any.tolist()}
    cm_pre, cm_post, rec = tent_norm_step(model, src_state, batch["cloud"], batch["labels"],
                                          "cloud", 1, 0, diag)
    pre_s = summarize_cm(cm_pre)
    post_s = summarize_cm(cm_post)
    passed = (bool(np.isfinite([rec["loss"], rec["grad_norm"], rec["logit_mean_abs_diff"]]).all())
              and rec["grad_norm"] > 0 and rec["logit_mean_abs_diff"] > 0 and rec["pred_changed_frac"] > 0
              and rec["trainable_scalars"] == 3686 and rec["bs1_guard"] is False)
    out = {
        "generated_utc": utcnow(),
        "split": "validation", "official_test_accessed": False, "test_20148_accessed": False,
        "pastis_test_accessed": False,
        "protocol_naming": "TENT-Norm adaptation (13 GN + 14 BN2d + 1 BN1d)",
        "fold": 1, "view": "cloud", "batch_size": rec["batch_size"],
        "first_batch_patch_ids": batch["patch_ids"],
        "step_diagnostics": rec,
        "bn_only_0step_metrics": {k: pre_s[k] for k in ("miou", "macro_f1", "pixels")},
        "tent_norm_postupdate_metrics": {k: post_s[k] for k in ("miou", "macro_f1", "pixels")},
        "passed": bool(passed),
    }
    pop = (QDIR / "e14_selfcheck.json")
    pop.write_text(json.dumps(out, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    if not passed:
        raise RuntimeError(f"E14 single-batch self-check failed: {json.dumps(out, ensure_ascii=False)}")
    return out


def main():
    global FOLD_INFO
    QDIR.mkdir(parents=True, exist_ok=True)
    t_all = time.time()
    sys.path.insert(0, str(UTAE_DIR))
    if subprocess.check_output(["git", "-C", str(UTAE_DIR), "rev-parse", "HEAD"], text=True).strip() != UTAE_COMMIT:
        raise ValueError("U-TAE commit mismatch")
    from src.backbones.utae import UTAE

    # verify fold metadata/weights once
    meta_all = {}
    for k in range(1, 6):
        rec, rows, mean, std, w_path, val_sha, norm_sha, ck = load_fold_meta(k)
        meta_all[k] = {"receipt": rec, "rows": rows, "mean": mean, "std": std, "w_path": w_path,
                       "val_sha": val_sha, "norm_sha": norm_sha, "ck": ck}

    # build model from fold1 checkpoint for selfcheck, then per fold reload
    k0 = 1
    model = UTAE(input_dim=11, out_conv=[32, 19]).to("cuda")
    ck0 = meta_all[k0]["ck"]
    model.load_state_dict(ck0["model"], strict=True)
    src0 = {kk: v.detach().cpu().clone() for kk, v in model.state_dict().items()}
    norms = norm_module_list(model)
    counts = {t: sum(1 for _, _, tt in norms if tt == t) for t in ("GroupNorm", "BatchNorm2d", "BatchNorm1d")}
    if counts != {"GroupNorm": 13, "BatchNorm2d": 14, "BatchNorm1d": 1}:
        raise ValueError(f"unexpected norm counts {counts}")
    log(f"E14 TENT-Norm adaptation | norm counts {counts} | selfcheck starting")
    selfcheck = run_selfcheck(model, src0)
    log(f"E14 selfcheck PASSED: changed={selfcheck['step_diagnostics']['pred_changed_frac']:.6f}, "
        f"logit_mae={selfcheck['step_diagnostics']['logit_mean_abs_diff']:.6f}, "
        f"loss={selfcheck['step_diagnostics']['loss']:.6f}")

    folds_out = {}
    peak_alloc = 0.0
    peak_res = 0.0
    rows_csv = []
    for k in range(1, 6):
        t_fold = time.time()
        m = meta_all[k]
        rec, rows, mean, std, w_path, val_sha, norm_sha, ck = (
            m["receipt"], m["rows"], m["mean"], m["std"], m["w_path"], m["val_sha"], m["norm_sha"], m["ck"])
        model.load_state_dict(ck["model"], strict=True)
        src_state = {kk: v.detach().cpu().clone() for kk, v in model.state_dict().items()}
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        views_out = {}
        for view in ("clean", "cloud"):
            t_view = time.time()
            cm_src = np.zeros((19, 19), dtype=np.int64)
            cm_pre = np.zeros((19, 19), dtype=np.int64)
            cm_post = np.zeros((19, 19), dtype=np.int64)
            losses, gradn, changed, mae, maxdiff, bs1_count = [], [], [], [], [], 0
            n_batches = 0
            no_present_patches = 0
            for bi, batch in enumerate(iter_pastis_batches(rows, mean, std, k)):
                x_cpu = batch[view]
                labels_cpu = batch["labels"]
                present_any = batch["present"].any(axis=1)
                no_present_patches += int((~present_any).sum())
                diag = {"present_any": present_any.tolist()}
                # source checkpoint eval reference (eval mode, source running stats)
                source_eval_view(model, src_state, x_cpu, labels_cpu, cm_src)
                cm_a, cm_b, step_rec = tent_norm_step(model, src_state, x_cpu, labels_cpu, view, k, bi, diag)
                cm_pre += cm_a
                cm_post += cm_b
                losses.append(step_rec["loss"])
                gradn.append(step_rec["grad_norm"])
                changed.append(step_rec["pred_changed_frac"])
                mae.append(step_rec["logit_mean_abs_diff"])
                maxdiff.append(step_rec["logit_max_abs_diff"])
                bs1_count += int(step_rec["bs1_guard"])
                n_batches += 1
            src_metrics = summarize_cm(cm_src)
            pre_metrics = summarize_cm(cm_pre)
            post_metrics = summarize_cm(cm_post)
            # sanity: source eval reference must match stored receipt validation metrics
            receipt_view = rec.get("selected_val", {}).get("val", {}).get(view, {})
            src_delta_miou = (abs(src_metrics["miou"] - receipt_view["miou"])
                              if "miou" in receipt_view else None)
            src_delta_f1 = (abs(src_metrics["macro_f1"] - receipt_view["macro_f1"])
                            if "macro_f1" in receipt_view else None)
            views_out[view] = {
                "n_patches": len(rows), "n_batches": n_batches,
                "bs1_guard_batches": int(bs1_count), "patches_without_any_present_season": int(no_present_patches),
                "entropy_mask_definition": "all pixels of patch if season_present.any(); no labels/oracle",
                "source_checkpoint_eval_reference": src_metrics,
                "receipt_validation_metrics": receipt_view,
                "source_reference_abs_diff_vs_receipt": {"miou": src_delta_miou, "macro_f1": src_delta_f1},
                "bn_only_0step": pre_metrics,
                "tent_norm_postupdate": post_metrics,
                "delta_post_minus_pre_pp": {
                    "miou": 100.0 * (post_metrics["miou"] - pre_metrics["miou"]),
                    "macro_f1": 100.0 * (post_metrics["macro_f1"] - pre_metrics["macro_f1"]),
                },
                "delta_post_minus_source_pp": {
                    "miou": 100.0 * (post_metrics["miou"] - src_metrics["miou"]),
                    "macro_f1": 100.0 * (post_metrics["macro_f1"] - src_metrics["macro_f1"]),
                },
                "entropy_loss_mean": float(np.mean(losses)),
                "grad_norm_mean": float(np.mean(gradn)),
                "pred_changed_frac_mean": float(np.mean(changed)),
                "logit_mean_abs_diff_mean": float(np.mean(mae)),
                "logit_max_abs_diff_max": float(np.max(maxdiff)),
                "elapsed_s": time.time() - t_view,
            }
            for variant, mm in (("source_checkpoint_eval_reference", src_metrics),
                                ("bn_only_0step", pre_metrics),
                                ("tent_norm_postupdate", post_metrics)):
                rows_csv.append({"fold": k, "view": view, "variant": variant, "miou": mm["miou"],
                                 "macro_f1": mm["macro_f1"],
                                 "crop_classes_with_support": mm["crop_classes_with_support"],
                                 "pixels": mm["pixels"]})
            log(f"fold{k} {view}: BN-only miou={pre_metrics['miou']:.5f} f1={pre_metrics['macro_f1']:.5f} -> "
                f"TENT-Norm miou={post_metrics['miou']:.5f} f1={post_metrics['macro_f1']:.5f} "
                f"(source ref miou={src_metrics['miou']:.5f}, receipt diff={src_delta_miou})")
        peak_alloc = max(peak_alloc, float(torch.cuda.max_memory_allocated() / 2 ** 20))
        peak_res = max(peak_res, float(torch.cuda.max_memory_reserved() / 2 ** 20))
        folds_out[str(k)] = {
            "fold": k, "val_fold_group": FOLD_VAL_GROUP[k], "n_val_patches": len(rows),
            "best_epoch": int(ck.get("best_epoch", -1)),
            "checkpoint_path": str(w_path), "checkpoint_sha256": sha256_file(w_path),
            "val_manifest_sha256": val_sha, "norm_stats_sha256": norm_sha,
            "views": views_out, "elapsed_s": time.time() - t_fold,
        }

    # summary across folds
    summary = {}
    for view in ("clean", "cloud"):
        summary[view] = {}
        for variant in ("source_checkpoint_eval_reference", "bn_only_0step", "tent_norm_postupdate"):
            vals_m = [folds_out[str(k)]["views"][view][variant]["miou"] for k in range(1, 6)]
            vals_f = [folds_out[str(k)]["views"][view][variant]["macro_f1"] for k in range(1, 6)]
            summary[view][variant] = {
                "miou_mean": float(np.mean(vals_m)), "miou_sd": float(np.std(vals_m, ddof=1)),
                "macro_f1_mean": float(np.mean(vals_f)), "macro_f1_sd": float(np.std(vals_f, ddof=1)),
                "miou_per_fold": vals_m, "macro_f1_per_fold": vals_f,
            }
        d_m = [folds_out[str(k)]["views"][view]["delta_post_minus_pre_pp"]["miou"] for k in range(1, 6)]
        d_f = [folds_out[str(k)]["views"][view]["delta_post_minus_pre_pp"]["macro_f1"] for k in range(1, 6)]
        summary[view]["delta_post_minus_pre_pp"] = {
            "miou_mean": float(np.mean(d_m)), "miou_sd": float(np.std(d_m, ddof=1)),
            "macro_f1_mean": float(np.mean(d_f)), "macro_f1_sd": float(np.std(d_f, ddof=1)),
        }
        # mean/sd csv rows
        for variant in ("source_checkpoint_eval_reference", "bn_only_0step", "tent_norm_postupdate"):
            s = summary[view][variant]
            rows_csv.append({"fold": "mean", "view": view, "variant": variant, "miou": s["miou_mean"],
                             "macro_f1": s["macro_f1_mean"], "crop_classes_with_support": "", "pixels": ""})
            rows_csv.append({"fold": "sd", "view": view, "variant": variant, "miou": s["miou_sd"],
                             "macro_f1": s["macro_f1_sd"], "crop_classes_with_support": "", "pixels": ""})

    stage_manifest_path = OUT / "logs" / "stage_wave1_manifest.json"
    report = {
        "task": "E14",
        "protocol_naming": "TENT-Norm adaptation (13 GN + 14 BN2d + 1 BN1d)",
        "generated_utc": utcnow(),
        "hostname": os.uname().nodename,
        "split": "validation", "official_test_accessed": False,
        "test_20148_accessed": False, "pastis_test_accessed": False,
        "utae_commit": UTAE_COMMIT,
        "stage_wave1_manifest_sha256": sha256_file(stage_manifest_path),
        "protocol": {
            "dataset": "PASTIS 5 folds val only (fold{1..5}_val.csv; official rotation val fold groups 4/5/1/2/3); "
                       "PASTIS test never accessed",
            "views": "clean and cloud independently, fixed manifest order, reset each batch",
            "batch_size": BATCH, "episodic": True, "steps": 1,
            "optimizer": "Adam(lr=1e-4, betas=(0.9, 0.999)) fresh per batch",
            "reset": "model.load_state_dict(source checkpoint) every batch; source running stats never modified",
            "trainable_params": "all 28 normalization layers affine weight+bias = 3,686 scalars "
                                "(13 GroupNorm 2,176 + 14 BatchNorm2d 1,254 + 1 BatchNorm1d 256)",
            "norm_rule": "GroupNorm native; BatchNorm2d/1d use current batch statistics with track_running_stats=False; "
                         "bs==1 tail guard falls back to source running stats eval mode (recorded bs1_guard_batches)",
            "pass1": "logits_pre scored as BN-only 0-step baseline",
            "entropy": "Shannon entropy mean over inference-visible valid observation region; "
                       "mask = all pixels of patch if season_present.any(); NO labels or oracle cloud masks",
            "pass2": "logits_post under torch.no_grad with same norm statistics rule; scored",
            "metric": "18 crop classes (labels 1..18; label 0 ignored); per-view confusion matrix over fold val; "
                      "class_scores identical to PASTIS U-TAE training evaluator",
        },
        "selfcheck_single_batch": selfcheck,
        "folds": folds_out,
        "summary_5fold": summary,
        "peak_vram_allocated_mb": peak_alloc,
        "peak_vram_reserved_mb": peak_res,
        "strict_fp32_tf32_disabled": {"cudnn_allow_tf32": bool(torch.backends.cudnn.allow_tf32),
                                      "matmul_allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32)},
        "elapsed_seconds": time.time() - t_all,
    }
    (QDIR / "e14_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                                           encoding="utf-8")
    with (QDIR / "e14_per_fold.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["fold", "view", "variant", "miou", "macro_f1",
                                          "crop_classes_with_support", "pixels"])
        w.writeheader()
        w.writerows(rows_csv)

    L = []
    L.append("# E14 报告：PASTIS 5 折 val TENT-Norm adaptation（13 GN + 14 BN2d + 1 BN1d）")
    L.append("")
    L.append(f"- 生成时间（UTC）：{report['generated_utc']}")
    L.append("- 合规：`split=validation`、`official_test_accessed=false`、`test_20148_accessed=false`、`pastis_test_accessed=false`")
    L.append("- 协议：**TENT-Norm adaptation (13 GN + 14 BN2d + 1 BN1d)**；bs=32、episodic=True、"
             "每批重置权重回源 checkpoint + 新 Adam(lr=1e-4, betas=(0.9,0.999))、更新全部 28 层归一化仿射参数 3,686 标量；"
             "GroupNorm 原生计算，BatchNorm2d/1d 批统计且不改写源 running stats；bs==1 尾批退源 running stats 保护；"
             "第1遍 logits_pre 记 BN-only 0-step，有效观测区熵反传更新后第2遍 no_grad logits_post 计分")
    L.append("")
    sc = selfcheck["step_diagnostics"]
    L.append("## 一、单批更新前后预测差自检（fold1 val 第 1 批 cloud 视图，bs=32）")
    L.append("")
    L.append(f"- 结果：**通过={selfcheck['passed']}**；loss={sc['loss']:.6f}，grad_norm={sc['grad_norm']:.6f}，"
             f"可训练标量={sc['trainable_scalars']}，bs1_guard={sc['bs1_guard']}")
    L.append(f"- 更新前后：argmax 变化像素比例={sc['pred_changed_frac']:.6f}，logit MAE={sc['logit_mean_abs_diff']:.6f}，"
             f"logit max abs diff={sc['logit_max_abs_diff']:.6f}；源 running stats 未改动=True")
    L.append(f"- 该批指标：BN-only 0-step mIoU={selfcheck['bn_only_0step_metrics']['miou']:.4f} / "
             f"TENT-Norm post mIoU={selfcheck['tent_norm_postupdate_metrics']['miou']:.4f}"
             f"（macro F1 {selfcheck['bn_only_0step_metrics']['macro_f1']:.4f} → {selfcheck['tent_norm_postupdate_metrics']['macro_f1']:.4f}）")
    L.append("")
    L.append("## 二、五折 val 结果（18 crop classes；mean ± SD across 5 folds）")
    L.append("")
    L.append("| 视图 | 方法 | mIoU (%) | Macro F1 (%) |")
    L.append("|---|---|---:|---:|")
    for view in ("clean", "cloud"):
        for variant, label in (("source_checkpoint_eval_reference", "源 checkpoint eval（参考，校验 receipt）"),
                               ("bn_only_0step", "BN-only 0-step（logits_pre）"),
                               ("tent_norm_postupdate", "**TENT-Norm post-update（logits_post）**")):
            s = summary[view][variant]
            L.append(f"| {view} | {label} | {100*s['miou_mean']:.3f} ± {100*s['miou_sd']:.3f} | "
                     f"{100*s['macro_f1_mean']:.3f} ± {100*s['macro_f1_sd']:.3f} |")
        d = summary[view]["delta_post_minus_pre_pp"]
        L.append(f"| {view} | TENT-Norm − BN-only (pp) | {d['miou_mean']:+.3f} ± {d['miou_sd']:.3f} | "
                 f"{d['macro_f1_mean']:+.3f} ± {d['macro_f1_sd']:.3f} |")
    L.append("")
    L.append("## 三、逐折明细（mIoU % / Macro F1 %）")
    L.append("")
    L.append("| 折 | val 折组 | patches | 视图 | BN-only 0-step | TENT-Norm post | Δ (pp) |")
    L.append("|---:|---|---:|---|---:|---:|---:|")
    for k in range(1, 6):
        fo = folds_out[str(k)]
        for view in ("clean", "cloud"):
            v = fo["views"][view]
            pre = v["bn_only_0step"]; post = v["tent_norm_postupdate"]
            L.append(f"| {k} | {fo['val_fold_group']} | {fo['n_val_patches']} | {view} | "
                     f"{100*pre['miou']:.3f} / {100*pre['macro_f1']:.3f} | "
                     f"{100*post['miou']:.3f} / {100*post['macro_f1']:.3f} | "
                     f"{v['delta_post_minus_pre_pp']['miou']:+.3f} / {v['delta_post_minus_pre_pp']['macro_f1']:+.3f} |")
    L.append("")
    L.append("## 四、权重 SHA-256 与合规 / 资源")
    L.append("")
    for k in range(1, 6):
        fo = folds_out[str(k)]
        L.append(f"- fold{k} best.pt: `{fo['checkpoint_sha256']}`（best_epoch={fo['best_epoch']}；val manifest `{fo['val_manifest_sha256']}`）")
    L.append(f"- 峰值显存：allocated {peak_alloc:.1f} MB / reserved {peak_res:.1f} MB；总耗时 {report['elapsed_seconds']:.1f} s")
    L.append(f"- 逐折 bs==1 尾批保护命中次数：clean/cloud 见 JSON `bs1_guard_batches`（本次五折 val 计数均为 0，保护逻辑已启用）")
    L.append(f"- 每折 source checkpoint eval 参考指标与 receipt 最大差异：见 JSON `source_reference_abs_diff_vs_receipt`")
    L.append("")
    (QDIR / "e14_summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    log("E14_DONE " + json.dumps({"elapsed_s": report["elapsed_seconds"],
                                  "selfcheck_passed": selfcheck["passed"],
                                  "summary_5fold": {v: {k: {kk: vv for kk, vv in s.items() if "mean" in kk or "sd" in kk}
                                                        for k, s in summary[v].items() if k != "delta_post_minus_pre_pp"}
                                                    for v in ("clean", "cloud")}}, ensure_ascii=False))


if __name__ == "__main__":
    main()
