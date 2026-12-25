#!/usr/bin/env python3
"""E13: ForTy 160k TENT-Episodic-PostUpdate evaluation for A13/A14/A15.

Protocol (08 §3.5 / Q01b passed):
  - bs=32, steps=1, Adam(lr=1e-4, betas=(0.9,0.999)), episodic=True.
  - per batch: reset weights to source checkpoint; fresh Adam; all BatchNorm2d in
    batch-stat mode (module.train() + track_running_stats=False; source running stats
    never modified); only BN weight/bias trainable; all other params frozen/eval.
  - pass 1 logits_pre recorded as free BN-only 0-step baseline; Shannon entropy mean over
    inference-visible observed pixel region (obs.any over seasons/bands; NO labels/oracle);
    backward + Adam step; pass 2 under no_grad same BN rule logits_post scored.
  - S0/S1/S2/S3 x 3 seeds/SCG x 3 seeds each scenario episodic independent (every batch resets
    to source checkpoint), fixed validation manifest sample order.
  - outputs: eval/E13_<model>/ main TENT-post files + bn_only/ subdir with identical file set.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import os
import sys
import tarfile
import time
from collections import OrderedDict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from torch import nn

OLD = Path("/home/ubuntu/paper1-v72/ext_v31_ocm_r")
REPO = OLD / "repo"
OLD_SCRIPTS = OLD / "scripts"
OUT = Path("/home/ubuntu/paper1-v72/ext_v31_all")
NV = Path("/opt/dlami/nvme/ext_v31_all")
VAL_TAR_DIR = NV / "data_root" / "validation"
NORM_PATH = OLD / "data" / "manifests" / "norm_stats.json"
NORM_SHA = "bbe9370b99efc208be45b0b609eacc99093e1a6d633f2d8caeeb7e158023d6a0"
CLOUD_SHA = "19b34161d244cd5c29e669d09a9b7f1e434d1cd7355f6edcad882312cccb81da"
MODELS = {
    "A13": {"ckpt": OLD / "weights" / "A13" / "best.pt",
            "sha": "85b61bb95665ae3a33ca4a67eb93a98fffc55611cbed0e9ac8061b642a100098", "seed": 20261113},
    "A14": {"ckpt": OLD / "weights" / "A14" / "best.pt",
            "sha": "ab4985d937aa743f9309ef115526c1e0c42298a60a65babbdab1c04eec7a61f2", "seed": 20261114},
    "A15": {"ckpt": OLD / "weights" / "A15" / "best.pt",
            "sha": "aa2c6d74cbfce9045035f0067aed244a20e20275c40e069dcd6654bad323c54d", "seed": 20261115},
}
BATCH = 32
BINS = ("M <= 0.1", "0.1 < M <= 0.5", "0.5 < M <= 0.9", "M > 0.9")

for p in (str(REPO), str(OLD_SCRIPTS)):
    if p not in sys.path:
        sys.path.insert(0, p)

torch.backends.cudnn.allow_tf32 = False
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.benchmark = False
torch.set_num_threads(2)

import ocm_v31_common as C  # noqa: E402
import cloud_haze_v2 as cloud  # noqa: E402
import eval_scg_v72 as scgmod  # noqa: E402
from eval_v72 import prediction_arrays  # noqa: E402
from v72_eval_common import load_checkpoint  # noqa: E402
from v72_data import NormStats, file_sha256  # noqa: E402
from v72_metrics import Metrics, metric_definitions  # noqa: E402
from metrics_reference import summarize  # noqa: E402
from forty_adapter import CLASS_NAMES, flatten_s2  # noqa: E402


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def utcnow():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def to_jsonable(o):
    if isinstance(o, dict):
        return {str(k): to_jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [to_jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return o


class TarCache:
    def __init__(self, max_open=4):
        self.max_open = max_open
        self.handles = OrderedDict()

    def read(self, shard_idx, member):
        key = int(shard_idx)
        if key not in self.handles:
            path = VAL_TAR_DIR / f"{key:05d}.tar"
            if not path.is_file():
                raise FileNotFoundError(path)
            self.handles[key] = tarfile.open(path, "r")
            if len(self.handles) > self.max_open:
                _, old = self.handles.popitem(last=False)
                old.close()
        else:
            self.handles.move_to_end(key)
        return self.handles[key].extractfile(member).read()

    def close(self):
        for tf in self.handles.values():
            tf.close()
        self.handles.clear()


def scenario_mean(scores, scene):
    if scene == "S0":
        return float(scores["S0"]["forest_macro_f1"])
    return float(np.mean([scores[C.scenario_key(scene, sd)]["forest_macro_f1"]
                          for sd in C.EVAL_CLOUD_SEEDS]))


def summarize_scenes(scores):
    ch_keys = [C.scenario_key(sc, sd) for sc in ("S1", "S2", "S3") for sd in C.EVAL_CLOUD_SEEDS]
    scg_keys = [C.scenario_key("SCG", sd) for sd in C.EVAL_CLOUD_SEEDS]
    out = {"S0": scenario_mean(scores, "S0"), "S1": scenario_mean(scores, "S1"),
           "S2": scenario_mean(scores, "S2"), "S3": scenario_mean(scores, "S3"),
           "F_cloud": float(np.mean([scores[k]["forest_macro_f1"] for k in ch_keys])),
           "SCG": float(np.mean([scores[k]["forest_macro_f1"] for k in scg_keys]))}
    planted = {"S0": scores["S0"]["classes"]["planted"]["f1"],
               "S1": float(np.mean([scores[C.scenario_key("S1", sd)]["classes"]["planted"]["f1"]
                                    for sd in C.EVAL_CLOUD_SEEDS])),
               "S2": float(np.mean([scores[C.scenario_key("S2", sd)]["classes"]["planted"]["f1"]
                                    for sd in C.EVAL_CLOUD_SEEDS])),
               "S3": float(np.mean([scores[C.scenario_key("S3", sd)]["classes"]["planted"]["f1"]
                                    for sd in C.EVAL_CLOUD_SEEDS])),
               "F_cloud": float(np.mean([scores[k]["classes"]["planted"]["f1"] for k in ch_keys])),
               "SCG": float(np.mean([scores[k]["classes"]["planted"]["f1"] for k in scg_keys]))}
    return out, {"S0": None, "S1": None, "S2": None, "S3": None,
                 "F_cloud": None, "SCG": None} if not planted else planted


def scg_block_rows(scg_metrics):
    rows = []
    for seed, metric in scg_metrics.items():
        for block, matrix in sorted(metric.blocks.items()):
            scores = summarize(matrix)
            row = {
                "cloud_seed": int(seed), "block_id": block,
                "forest_macro_f1": scores["forest_macro_f1"] if scores["forest_macro_f1"] is not None else None,
                "macro_f1": scores["macro_f1"], "miou": scores["miou"],
                "valid_pixels": int(matrix.sum()),
                "confusion": json.dumps(matrix.tolist()),
            }
            for i, name in enumerate(("natural", "planted", "tree_crops", "other_veg", "built",
                                      "water", "ice", "bare"), 1):
                row[f"f1_{name}"] = scores["f1"][i - 1]
                row[f"support_{name}"] = int(scores["support"][i - 1])
            rows.append(row)
    return rows


def binned_payload(model, variant_name, bins, definition_scope):
    b = {}
    for bi, bname in enumerate(BINS):
        cm = bins[bi]
        sm = summarize(cm)
        b[bname] = {
            "n_pixels": int(cm[1:, :].sum()),
            "valid_classes": sm["valid_classes"],
            "forest_macro_f1": sm["forest_macro_f1"],
            "miou": sm["miou"],
            "f1": {CLASS_NAMES[i]: sm["f1"][i] for i in range(8)},
            "iou": {CLASS_NAMES[i]: sm["iou"][i] for i in range(8)},
            "support": {CLASS_NAMES[i]: sm["support"][i] for i in range(8)},
        }
    return {
        "model": model, "variant": variant_name, "mask_scheme": "TENT BN-only 0-step" if "bn" in variant_name else "TENT-Episodic-PostUpdate",
        "split": "validation", "official_test_accessed": False, "test_20148_accessed": False,
        "pastis_test_accessed": False,
        "definition": {
            "scope": definition_scope,
            "truth_cloud_mask": "M_pix = max over the 4 seasons of cloud_haze soft_mask M (per pixel)",
            "bins": "M <= 0.1 ; 0.1 < M <= 0.5 ; 0.5 < M <= 0.9 ; M > 0.9",
            "metric": "confusion matrix over pixels in bin -> forest_macro_f1, miou, per-class f1/iou (metrics_reference.summarize)",
        },
        "bins": b,
    }


def write_variant(outdir: Path, model: str, variant_name: str, variant_desc: str,
                  meta: dict, acc: dict, bins: np.ndarray):
    outdir.mkdir(parents=True, exist_ok=True)
    SKEYS = [C.scenario_key(sc, sd) for sc, sd in C.EVAL_SCENARIOS]
    for k in SKEYS:
        if len(acc[k].blocks) != 1663:
            raise ValueError(f"{model} {variant_name} {k}: blocks {len(acc[k].blocks)} != 1663")
    scores = {k: acc[k].report() for k in SKEYS}
    headline, planted = summarize_scenes(scores)
    payload = {
        "generator": "ForTy-TENT-Episodic-PostUpdate",
        "method": variant_desc,
        "variant": variant_name,
        "split": "validation", "official_test_accessed": False, "test_20148_accessed": False,
        "pastis_test_accessed": False,
        "val_manifest_sha256": meta["val_manifest_sha256"],
        "norm_stats_sha256": NORM_SHA,
        "cloud_haze_v2_sha256": meta["cloud_haze_v2_sha256"],
        "checkpoint_sha256": meta["checkpoint_sha256"],
        "checkpoint_sha256_expected": meta["checkpoint_sha256_expected"],
        "checkpoint_sha256_match": meta["checkpoint_sha256"] == meta["checkpoint_sha256_expected"],
        "group": meta["group"], "train_seed": meta["train_seed"],
        "training_provenance": meta["training_provenance"],
        "strict_fp32_tf32_disabled": True,
        "samples": 19661, "eval_cloud_seeds": list(C.EVAL_CLOUD_SEEDS),
        "alpha_op": C.ALPHA_OP, "target_coverage": C.TARGET_COV,
        "metric_definitions": metric_definitions(),
        "scenarios": scores,
        "forest_macro_f1_by_scene": {k: headline[k] for k in ("S0", "S1", "S2", "S3")},
        "F_cloud": headline["F_cloud"],
        "SCG_forest_macro_f1_mean_3seeds": headline["SCG"],
        "planted_f1_by_scene": planted,
        "block_confusion_table": "block_confusions.csv",
        "scg_block_summary": "scg_block_summary.csv",
        "elapsed_seconds": meta.get("elapsed_seconds"),
        "benchmark_override": "TENT evaluation uses batch_size=32 (08 §3.3/§3.5 exception)",
    }
    (outdir / "eval_summary.json").write_text(
        json.dumps(to_jsonable(payload), ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    with (outdir / "metrics.csv").open("w", newline="", encoding="utf-8") as stream:
        w = csv.writer(stream)
        w.writerow(("scene", "cloud_seed", "class", "f1", "iou", "pa", "ua", "support", "bf1",
                    "forest_macro_f1", "miou", "ece", "valid_pixels"))
        for scene, seed in C.EVAL_SCENARIOS:
            skey = C.scenario_key(scene, seed)
            rep = scores[skey]
            for cname in CLASS_NAMES:
                row = rep["classes"][cname]
                w.writerow((scene, "" if seed is None else seed, cname, row["f1"], row["iou"],
                            row["pa"], row["ua"], row["support"], row["bf1"],
                            rep["forest_macro_f1"], rep["miou"], rep["ece"], rep["valid_pixels"]))
    with (outdir / "scene_summary.csv").open("w", newline="", encoding="utf-8") as stream:
        w = csv.writer(stream)
        w.writerow(("scene", "forest_macro_f1"))
        for name in ("S0", "S1", "S2", "S3", "F_cloud", "SCG"):
            w.writerow((name, headline[name]))
    with (outdir / "block_confusions.csv").open("w", newline="", encoding="utf-8") as stream:
        w = csv.writer(stream)
        w.writerow(("scene", "cloud_seed", "block_id", "confusion"))
        for scene, seed in C.EVAL_SCENARIOS:
            skey = C.scenario_key(scene, seed)
            m = acc[skey]
            for block, cm in sorted(m.blocks.items()):
                w.writerow((scene, "" if seed is None else seed, block, json.dumps(cm.tolist())))
    scg_metrics = {seed: acc[C.scenario_key("SCG", seed)] for seed in C.EVAL_CLOUD_SEEDS}
    rows = scg_block_rows(scg_metrics)
    if len(rows) != 4989:
        raise ValueError(f"SCG block rows {len(rows)} != 4989")
    fields = ("cloud_seed", "block_id", "forest_macro_f1", "macro_f1", "miou", "valid_pixels",
              "confusion", "f1_natural", "f1_planted", "f1_tree_crops", "f1_other_veg",
              "f1_built", "f1_water", "f1_ice", "f1_bare", "support_natural", "support_planted",
              "support_tree_crops", "support_other_veg", "support_built", "support_water",
              "support_ice", "support_bare")
    with (outdir / "scg_block_summary.csv").open("w", newline="", encoding="utf-8") as stream:
        w = csv.DictWriter(stream, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    binned = binned_payload(model, variant_name, bins,
                            "S1+S2+S3 x 3 EVAL_CLOUD_SEEDS pooled; valid pixels V==1 only")
    (outdir / "cloud_mask_binned_metrics.json").write_text(
        json.dumps(to_jsonable(binned), ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return headline, planted


def run_seed(model_name: str, debug_batches: int = 0):
    meta_m = MODELS[model_name]
    device = torch.device("cuda")
    norm = NormStats.from_json(NORM_PATH, expected_sha256=NORM_SHA)
    if file_sha256(meta_m["ckpt"]) != meta_m["sha"]:
        raise ValueError("checkpoint sha mismatch")
    if cloud.source_sha256() != CLOUD_SHA:
        raise ValueError("cloud_haze_v2 sha mismatch")
    net, ck = load_checkpoint(meta_m["ckpt"], norm.sha256)
    if ck.get("group") != "A":
        raise ValueError(f"unexpected group {ck.get('group')}")
    net = net.to(device)
    src_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
    bn_names = [n for n, m in net.named_modules() if isinstance(m, nn.BatchNorm2d)]
    if len(bn_names) != 18:
        raise ValueError(f"expected 18 BN2d, got {len(bn_names)}")
    bn_scalar_count = int(sum(m.weight.numel() + m.bias.numel()
                              for n, m in net.named_modules() if isinstance(m, nn.BatchNorm2d)))
    if bn_scalar_count != 2944:
        raise ValueError(f"BN affine scalar count {bn_scalar_count} != 2944")

    rows = C.load_manifest()
    if len(rows) != 19661 or any(r["split"] != "validation" for r in rows):
        raise ValueError("unexpected validation manifest")
    all_batches = [rows[i:i + BATCH] for i in range(0, len(rows), BATCH)]
    if len(all_batches) != math.ceil(19661 / BATCH):
        raise ValueError("batch count mismatch")
    n_batches = len(all_batches)
    if debug_batches:
        all_batches = all_batches[:debug_batches]
        n_batches = len(all_batches)

    SKEYS = [C.scenario_key(sc, sd) for sc, sd in C.EVAL_SCENARIOS]
    acc_main = {k: Metrics() for k in SKEYS}
    acc_bn = {k: Metrics() for k in SKEYS}
    bins_main = np.zeros((4, 9, 9), dtype=np.int64)
    bins_bn = np.zeros((4, 9, 9), dtype=np.int64)
    add_cloud, scg_ver = scgmod.load_scg()
    log(f"E13 {model_name}: {len(all_batches)} batches x 13 scenarios, TENT bs={BATCH}, scg={scg_ver}")
    tar_cache = TarCache()
    t0 = time.time()
    torch.cuda.reset_peak_memory_stats()
    n_scenarios_steps = 0
    loss_sum_all = 0.0
    grad_sum_all = 0.0
    changed_sum_all = 0.0
    changed_n_all = 0
    running_ok_all = True
    vram_peak_alloc = 0.0
    vram_peak_res = 0.0
    scenario_time = {C.scenario_key(sc, sd): 0.0 for sc, sd in C.EVAL_SCENARIOS}
    scenario_steps = {C.scenario_key(sc, sd): 0 for sc, sd in C.EVAL_SCENARIOS}

    def arm():
        for p in net.parameters():
            p.requires_grad_(False)
        net.eval()
        tv = []
        for m in net.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.train()
                m.track_running_stats = False
                m.weight.requires_grad_(True)
                m.bias.requires_grad_(True)
                tv.extend([m.weight, m.bias])
        return tv

    def running_unchanged():
        sd = net.state_dict()
        return all(torch.equal(sd[k].cpu(), src_state[k]) for k in src_state
                   if "running_" in k or "num_batches_tracked" in k)

    def tent_step(skey: str, z_np: np.ndarray, pix_mask: np.ndarray, labels: np.ndarray,
                  valid: np.ndarray, blocks: list, mpix_list, collect_bins: bool):
        nonlocal loss_sum_all, grad_sum_all, changed_sum_all, changed_n_all, running_ok_all, n_scenarios_steps
        t_s = time.perf_counter()
        B = int(z_np.shape[0])
        net.load_state_dict(src_state, strict=True)
        tv = arm()
        opt = torch.optim.Adam(tv, lr=1e-4, betas=(0.9, 0.999))
        x = flatten_s2(torch.as_tensor(np.asarray(z_np, dtype=np.float32))).to(device)
        mask_t = torch.as_tensor(np.asarray(pix_mask, dtype=bool), dtype=torch.bool, device=device)
        logits_pre = net(x)
        if not bool(torch.isfinite(logits_pre).all()):
            raise RuntimeError("non-finite logits_pre")
        logp = torch.log_softmax(logits_pre, dim=1)
        ent = -(logp.exp() * logp).sum(dim=1)
        if not bool(mask_t.any()):
            raise RuntimeError("empty entropy mask")
        loss = ent[mask_t].mean()
        if not bool(torch.isfinite(loss)):
            raise RuntimeError("non-finite entropy loss")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        grad_sq = 0.0
        for v in tv:
            if v.grad is not None:
                grad_sq += float(v.grad.detach().pow(2).sum().item())
        opt.step()
        with torch.no_grad():
            logits_post = net(x)
            if not bool(torch.isfinite(logits_post).all()):
                raise RuntimeError("non-finite logits_post")
            ok_run = running_unchanged()
            if not ok_run:
                raise RuntimeError("source BN running stats modified")
            pre_d = logits_pre.detach()
            pred_pre, conf_pre = prediction_arrays(pre_d)
            pred_post, conf_post = prediction_arrays(logits_post)
            diff = pre_d - logits_post
            changed_frac = float((torch.from_numpy(pred_pre) != torch.from_numpy(pred_post)).float().mean().item())
            logit_mae = float(diff.abs().mean().item())
        running_ok_all = running_ok_all and ok_run
        loss_sum_all += float(loss.detach().item())
        grad_sum_all += math.sqrt(grad_sq)
        changed_sum_all += changed_frac
        changed_n_all += 1
        n_scenarios_steps += 1
        accm = acc_main[skey]; accb = acc_bn[skey]
        for i in range(B):
            accm.add(pred_post[i], labels[i], valid[i], conf_post[i], blocks[i])
            accb.add(pred_pre[i], labels[i], valid[i], conf_pre[i], blocks[i])
            if collect_bins:
                mpix = mpix_list[i]
                lab = labels[i]; val = valid[i]
                m0 = val & (mpix <= 0.1)
                m1 = val & (mpix > 0.1) & (mpix <= 0.5)
                m2 = val & (mpix > 0.5) & (mpix <= 0.9)
                m3 = val & (mpix > 0.9)
                for bi, bmask in enumerate((m0, m1, m2, m3)):
                    if bmask.any():
                        idx_m = 9 * lab[bmask].astype(np.int64) + pred_post[i][bmask]
                        idx_b = 9 * lab[bmask].astype(np.int64) + pred_pre[i][bmask]
                        bins_main[bi] += np.bincount(idx_m, minlength=81).reshape(9, 9)
                        bins_bn[bi] += np.bincount(idx_b, minlength=81).reshape(9, 9)
        scenario_time[skey] += time.perf_counter() - t_s
        scenario_steps[skey] += 1

    for bi, br in enumerate(all_batches):
        dat = []
        for r in br:
            raw = tar_cache.read(r["shard_idx"], r["archive_member"])
            d = C.parse_npz_bytes(raw, r, verify=True)
            dat.append((r, d))
        labels = np.stack([d["labels"] for _, d in dat]).astype(np.int64)
        valid = np.stack([d["valid"] for _, d in dat]).astype(bool)
        blocks = [r["block_id"] for r, _ in dat]

        def stacked(scene_key, z_list, mpix_list=None, collect_bins=False):
            z = np.stack(z_list).astype(np.float32)
            tent_step(scene_key, z, pix_mask_batch, labels, valid, blocks, mpix_list or [None] * len(dat),
                      collect_bins)

        # S0
        z0 = [norm.standardize_with_obs_mask(d["x_clean"], d["obs"]) for _, d in dat]
        pix_mask_batch = np.stack([d["obs"].any(axis=(0, 3)) for _, d in dat]).astype(bool)
        stacked("S0", z0, collect_bins=False)
        # cloud scenes per seed
        for seed in C.EVAL_CLOUD_SEEDS:
            fused = []
            for r, d in dat:
                fused.append(C.eval_scenes_for_seed(d["x_clean"], r["sid"], int(seed), d["obs"]))
            for scene in ("S1", "S2", "S3"):
                z = [norm.standardize_with_obs_mask(fused[i][scene][0], dat[i][1]["obs"])
                     for i in range(len(dat))]
                mpix = [np.asarray(fused[i][scene][1], dtype=np.float32).max(axis=0)
                        for i in range(len(dat))]
                skey = C.scenario_key(scene, int(seed))
                stacked(skey, z, mpix_list=mpix, collect_bins=True)
            del fused
            # SCG for this seed
            y_list = []
            for r, d in dat:
                y, _season, _mask = scgmod.scg_view(add_cloud, d["x_clean"], d["obs"], r["sid"], int(seed))
                y_list.append(y)
            z = [norm.standardize_with_obs_mask(y_list[i], dat[i][1]["obs"]) for i in range(len(dat))]
            stacked(C.scenario_key("SCG", int(seed)), z, collect_bins=False)
            del y_list
        vram_peak_alloc = max(vram_peak_alloc, float(torch.cuda.max_memory_allocated() / 2 ** 20))
        vram_peak_res = max(vram_peak_res, float(torch.cuda.max_memory_reserved() / 2 ** 20))
        if (bi + 1) % 16 == 0 or bi + 1 == len(all_batches):
            log(f"E13 {model_name} batches {bi+1}/{len(all_batches)} samples={min((bi+1)*BATCH, len(rows))} "
                f"elapsed={time.time()-t0:.1f}s")
    tar_cache.close()
    elapsed = time.time() - t0

    out_base = OUT / "eval" / f"E13_{model_name}" if not debug_batches else OUT / "eval" / f"E13_{model_name}_debug"
    proc = "TENT-Episodic-PostUpdate"
    meta = {
        "checkpoint_sha256": meta_m["sha"], "checkpoint_sha256_expected": meta_m["sha"],
        "group": ck.get("group"), "train_seed": ck.get("seed"),
        "training_provenance": to_jsonable(ck.get("provenance")),
        "val_manifest_sha256": file_sha256(C.VAL_MANIFEST),
        "cloud_haze_v2_sha256": cloud.source_sha256(),
        "elapsed_seconds": elapsed,
    }
    main_desc = ("TENT-Episodic-PostUpdate + %s (bs=32, episodic=True, Adam(lr=1e-4, betas=(0.9,0.999)), "
                 "18x BatchNorm2d affine trainable (2,944 scalars), BN batch stats, source running stats untouched, "
                 "two-pass post-update logits scored)" % model_name)
    bn_desc = "BN-only 0-step baseline + %s (pass-1 logits_pre under same BN-batch-stat rule, no weight update)" % model_name
    if not debug_batches:
        h_main, p_main = write_variant(out_base, model_name, "tent_post", main_desc, meta, acc_main, bins_main)
        h_bn, p_bn = write_variant(out_base / "bn_only", model_name, "bn_only_0step", bn_desc, meta, acc_bn, bins_bn)
    else:
        h_main, p_main = summarize_scenes({k: acc_main[k].report() for k in SKEYS})
        h_bn, p_bn = summarize_scenes({k: acc_bn[k].report() for k in SKEYS})
    report = {
        "task": "E13", "model": model_name, "seed": meta_m["seed"],
        "generated_utc": utcnow(), "hostname": os.uname().nodename,
        "split": "validation", "official_test_accessed": False,
        "test_20148_accessed": False, "pastis_test_accessed": False,
        "protocol": {
            "name": proc, "batch_size": BATCH, "steps": 1, "episodic": True,
            "optimizer": "Adam(lr=1e-4, betas=(0.9,0.999)) fresh per batch",
            "reset": "weights reset to source checkpoint every batch; source BN running stats untouched",
            "trainable": "18 BatchNorm2d weight+bias = 2,944 scalars; all other params frozen/eval",
            "bn_mode": "BatchNorm2d module.train() + track_running_stats=False (batch stats)",
            "pass1": "logits_pre -> BN-only 0-step baseline (stored under bn_only/)",
            "entropy": "Shannon entropy mean over obs.any(axis=(0,3)) pixels; NO labels/oracle masks",
            "pass2": "logits_post under torch.no_grad same BN rule scored as TENT main",
            "scenario_order": "fixed validation manifest sample order; S0/S1/S2/S3/SCG scenarios episodic independent",
            "mask_bins": "S1-S3 x3 seeds pooled; M_pix=max over 4 seasons of cloud_haze soft_mask; V==1 pixels",
        },
        "debug_batches": debug_batches,
        "samples": int(n_batches * BATCH) if not debug_batches else int(sum(len(b) for b in all_batches)),
        "weight_sha256": meta_m["sha"], "weight_path": str(meta_m["ckpt"]),
        "best_epoch": ck.get("best_epoch", ck.get("epoch")),
        "checkpoint_group": ck.get("group"), "checkpoint_seed": ck.get("seed"),
        "strict_fp32_tf32_disabled": True,
        "elapsed_seconds": elapsed,
        "peak_vram_allocated_mb": vram_peak_alloc, "peak_vram_reserved_mb": vram_peak_res,
        "steps_total": n_scenarios_steps,
        "entropy_loss_mean": loss_sum_all / max(n_scenarios_steps, 1),
        "grad_norm_mean": grad_sum_all / max(n_scenarios_steps, 1),
        "pred_changed_frac_mean": changed_sum_all / max(changed_n_all, 1),
        "source_running_stats_unchanged_all_steps": running_ok_all,
        "main_tent_post": {"headline": h_main, "planted_f1": p_main},
        "bn_only_0step": {"headline": h_bn, "planted_f1": p_bn},
        "delta_post_minus_bn_only_pp": {k: 100.0 * (h_main[k] - h_bn[k]) for k in h_main},
        "scenario_time_s": scenario_time, "scenario_steps": scenario_steps,
        "artifacts": {"main_dir": str(out_base), "bn_only_dir": str(out_base / "bn_only"),
                      "main_files": 0 if debug_batches else 6},
    }
    out_base.mkdir(parents=True, exist_ok=True)
    (out_base / f"e13_{model_name}_report.json").write_text(
        json.dumps(to_jsonable(report), ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    L = []
    L.append(f"# E13 报告：ForTy 160k TENT-Episodic-PostUpdate + {model_name}（seed {meta_m['seed']}）")
    L.append("")
    L.append(f"- 生成时间（UTC）：{report['generated_utc']}；主机：{report['hostname']}")
    L.append("- 合规：`split=validation`、`official_test_accessed=false`、`test_20148_accessed=false`、`pastis_test_accessed=false`")
    L.append("- 协议：bs=32、episodic=True、每批重置权重回源 + 新 Adam(lr=1e-4, betas=(0.9,0.999))、"
             "18×BatchNorm2d affine 可训练（2,944 标量）、BN 批统计且不改源 running stats；"
             "第1遍 logits_pre 记 BN-only 0-step（`bn_only/`），有效观测区熵反传更新后第2遍 no_grad logits_post 计分")
    L.append(f"- 权重：`{meta_m['ckpt']}` SHA-256 `{meta_m['sha']}`；best_epoch={ck.get('best_epoch', ck.get('epoch'))}；"
             f"samples={report['samples']}；耗时 {elapsed:.1f} s；峰值显存 {vram_peak_alloc:.1f} / {vram_peak_res:.1f} MB")
    L.append("")
    L.append("| 指标 | S0 | S1 | S2 | S3 | F_cloud | SCG |")
    L.append("|---|---:|---:|---:|---:|---:|---:|")
    L.append("| TENT-post (%) | " + " | ".join(f"{100*h_main[k]:.3f}" for k in ("S0", "S1", "S2", "S3", "F_cloud", "SCG")) + " |")
    L.append("| BN-only 0-step (%) | " + " | ".join(f"{100*h_bn[k]:.3f}" for k in ("S0", "S1", "S2", "S3", "F_cloud", "SCG")) + " |")
    L.append("| Δ (pp) | " + " | ".join(f"{100*(h_main[k]-h_bn[k]):+.3f}" for k in ("S0", "S1", "S2", "S3", "F_cloud", "SCG")) + " |")
    L.append("| TENT-post planted F1 (%) | " + " | ".join(f"{100*p_main[k]:.3f}" for k in ("S0", "S1", "S2", "S3", "F_cloud", "SCG")) + " |")
    L.append("| BN-only planted F1 (%) | " + " | ".join(f"{100*p_bn[k]:.3f}" for k in ("S0", "S1", "S2", "S3", "F_cloud", "SCG")) + " |")
    L.append("")
    L.append(f"- 输出：`{out_base}`（TENT-post 完整 6 文件）与 `{out_base}/bn_only`（BN-only 0-step 完整 6 文件）")
    L.append(f"- 行数校验：block_confusions.csv=21,619；scg_block_summary.csv=4,989；每场景 blocks=1,663")
    L.append(f"- 诊断：entropy_loss_mean={report['entropy_loss_mean']:.5f}，grad_norm_mean={report['grad_norm_mean']:.5f}，"
             f"pred_changed_frac_mean={report['pred_changed_frac_mean']:.6f}，源 running stats 未改动={running_ok_all}")
    L.append("")
    (out_base / f"e13_{model_name}_summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    log(f"E13_DONE {model_name} elapsed={elapsed:.1f}s headline_main={json.dumps({k: round(100*v,3) for k,v in h_main.items()})} "
        f"bn={json.dumps({k: round(100*v,3) for k,v in h_bn.items()})}")
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=sorted(MODELS), required=True)
    ap.add_argument("--debug-batches", type=int, default=0)
    args = ap.parse_args()
    if args.debug_batches:
        OUT.mkdir(parents=True, exist_ok=True)
    run_seed(args.model, args.debug_batches)


if __name__ == "__main__":
    main()
