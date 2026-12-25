#!/usr/bin/env python3
"""Full F evaluation for Cloud Dual-BN checkpoints (E01/E02).

Red line: main result uses clean_bn fixed for ALL scenes S0/S1-S3/SCG; supplementary
result uses cloud_bn fixed for ALL scenes. Never route BN by ground-truth scene.
Strict float32, TF32 disabled, eval_batch_size=8, pin_memory=False, workers=2/prefetch=1.
Outputs: out-dir root = clean_bn (primary); out-dir/cloud_bn = cloud_bn supplementary.
Each contains eval_summary.json, metrics.csv, scene_summary.csv, block_confusions.csv,
cloud_mask_binned_metrics.json, scg_block_summary.csv (+ eval_summary.md at root & subdir).
"""
from __future__ import annotations

import argparse
import csv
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

OLD = Path("/home/ubuntu/paper1-v72/ext_v31_ocm_r")
REPO = OLD / "repo"
OLD_SCRIPTS = OLD / "scripts"
OUT = Path("/home/ubuntu/paper1-v72/ext_v31_all")
DATA_ROOT = Path("/opt/dlami/nvme/ext_v31_all/data_root")
NORM_PATH = OUT / "data" / "manifests" / "norm_stats.json"
NORM_SHA = "bbe9370b99efc208be45b0b609eacc99093e1a6d633f2d8caeeb7e158023d6a0"
CLOUD_SHA = "19b34161d244cd5c29e669d09a9b7f1e434d1cd7355f6edcad882312cccb81da"
BATCH = 8
BINS = ("M <= 0.1", "0.1 < M <= 0.5", "0.5 < M <= 0.9", "M > 0.9")

for p in (str(REPO), str(OLD_SCRIPTS), str(OUT / "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

torch.backends.cudnn.allow_tf32 = False
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.benchmark = False

import ocm_v31_common as C  # noqa: E402
import cloud_haze_v2 as cloud  # noqa: E402
import eval_scg_v72 as scgmod  # noqa: E402
from eval_v72 import prediction_arrays  # noqa: E402
from v72_data import NormStats, file_sha256  # noqa: E402
from v72_metrics import Metrics, metric_definitions  # noqa: E402
from metrics_reference import summarize  # noqa: E402
from forty_adapter import CLASS_NAMES, flatten_s2  # noqa: E402
from forest_unet import MODEL_VERSION  # noqa: E402
from dualbn_model import ForestUNetDualBN  # noqa: E402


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
            path = DATA_ROOT / "validation" / f"{key:05d}.tar"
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


def summarize_scenes(scores):
    ch_keys = [C.scenario_key(sc, sd) for sc in ("S1", "S2", "S3") for sd in C.EVAL_CLOUD_SEEDS]
    scg_keys = [C.scenario_key("SCG", sd) for sd in C.EVAL_CLOUD_SEEDS]
    headline = {"S0": float(scores["S0"]["forest_macro_f1"])}
    for sc in ("S1", "S2", "S3"):
        headline[sc] = float(np.mean([scores[C.scenario_key(sc, sd)]["forest_macro_f1"]
                                      for sd in C.EVAL_CLOUD_SEEDS]))
    headline["F_cloud"] = float(np.mean([scores[k]["forest_macro_f1"] for k in ch_keys]))
    headline["SCG"] = float(np.mean([scores[k]["forest_macro_f1"] for k in scg_keys]))
    planted = {"S0": scores["S0"]["classes"]["planted"]["f1"]}
    for sc in ("S1", "S2", "S3"):
        planted[sc] = float(np.mean([scores[C.scenario_key(sc, sd)]["classes"]["planted"]["f1"]
                                     for sd in C.EVAL_CLOUD_SEEDS]))
    planted["F_cloud"] = float(np.mean([scores[k]["classes"]["planted"]["f1"] for k in ch_keys]))
    planted["SCG"] = float(np.mean([scores[k]["classes"]["planted"]["f1"] for k in scg_keys]))
    return headline, planted


def scg_block_rows(scg_metrics):
    rows = []
    for seed, metric in scg_metrics.items():
        for block, matrix in sorted(metric.blocks.items()):
            scores = summarize(matrix)
            row = {"cloud_seed": int(seed), "block_id": block,
                   "forest_macro_f1": scores["forest_macro_f1"] if scores["forest_macro_f1"] is not None else None,
                   "macro_f1": scores["macro_f1"], "miou": scores["miou"],
                   "valid_pixels": int(matrix.sum()), "confusion": json.dumps(matrix.tolist())}
            for i, name in enumerate(("natural", "planted", "tree_crops", "other_veg", "built",
                                      "water", "ice", "bare"), 1):
                row[f"f1_{name}"] = scores["f1"][i - 1]
                row[f"support_{name}"] = int(scores["support"][i - 1])
            rows.append(row)
    return rows


def write_variant(outdir: Path, name: str, branch: str, meta: dict, acc: dict, bins: np.ndarray):
    outdir.mkdir(parents=True, exist_ok=True)
    SKEYS = [C.scenario_key(sc, sd) for sc, sd in C.EVAL_SCENARIOS]
    for k in SKEYS:
        if len(acc[k].blocks) != 1663:
            raise ValueError(f"{name} {branch} {k}: blocks {len(acc[k].blocks)} != 1663")
    scores = {k: acc[k].report() for k in SKEYS}
    headline, planted = summarize_scenes(scores)
    payload = {
        "generator": "ForTy-v72-DualBN-full-F-eval",
        "method": f"Cloud Dual-BN fixed {branch} (all scenes)",
        "variant": branch, "fixed_bn_branch": branch,
        "split": "validation", "official_test_accessed": False, "test_20148_accessed": False,
        "pastis_test_accessed": False,
        "val_manifest_sha256": file_sha256(C.VAL_MANIFEST),
        "norm_stats_sha256": NORM_SHA, "cloud_haze_v2_sha256": meta["cloud_sha"],
        "checkpoint_path": str(meta["checkpoint"]), "checkpoint_sha256": meta["checkpoint_sha256"],
        "checkpoint_group": meta["group"], "checkpoint_seed": meta["seed"],
        "checkpoint_epoch": meta["epoch"], "checkpoint_global_step": meta["global_step"],
        "epoch": meta["epoch"], "group": meta["group"], "train_seed": meta["seed"],
        "training_provenance": meta["training_provenance"],
        "strict_fp32_tf32_disabled": True, "eval_batch_size": BATCH,
        "samples": 19661, "eval_cloud_seeds": list(C.EVAL_CLOUD_SEEDS),
        "alpha_op": C.ALPHA_OP, "target_coverage": C.TARGET_COV,
        "metric_definitions": metric_definitions(),
        "scenarios": scores,
        "forest_macro_f1_by_scene": {k: headline[k] for k in ("S0", "S1", "S2", "S3")},
        "F_cloud": headline["F_cloud"],
        "SCG_forest_macro_f1_mean_3seeds": headline["SCG"],
        "planted_f1_by_scene": planted,
        "headline": headline,
        "block_confusion_table": "block_confusions.csv",
        "scg_block_summary": "scg_block_summary.csv",
        "elapsed_seconds": meta["elapsed_seconds"],
        "peak_vram_allocated_mb": meta["peak_vram_allocated_mb"],
        "peak_vram_reserved_mb": meta["peak_vram_reserved_mb"],
    }
    (outdir / "eval_summary.json").write_text(
        json.dumps(to_jsonable(payload), ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    with (outdir / "metrics.csv").open("w", newline="", encoding="utf-8") as stream:
        w = csv.writer(stream)
        w.writerow(("scene", "cloud_seed", "class", "f1", "iou", "pa", "ua", "support", "bf1",
                    "forest_macro_f1", "miou", "ece", "valid_pixels"))
        for scene, seed in C.EVAL_SCENARIOS:
            rep = scores[C.scenario_key(scene, seed)]
            for cname in CLASS_NAMES:
                row = rep["classes"][cname]
                w.writerow((scene, "" if seed is None else seed, cname, row["f1"], row["iou"],
                            row["pa"], row["ua"], row["support"], row["bf1"],
                            rep["forest_macro_f1"], rep["miou"], rep["ece"], rep["valid_pixels"]))
    with (outdir / "scene_summary.csv").open("w", newline="", encoding="utf-8") as stream:
        w = csv.writer(stream)
        w.writerow(("scene", "forest_macro_f1"))
        for nm in ("S0", "S1", "S2", "S3", "F_cloud", "SCG"):
            w.writerow((nm, headline[nm]))
    with (outdir / "block_confusions.csv").open("w", newline="", encoding="utf-8") as stream:
        w = csv.writer(stream)
        w.writerow(("scene", "cloud_seed", "block_id", "confusion"))
        for scene, seed in C.EVAL_SCENARIOS:
            m = acc[C.scenario_key(scene, seed)]
            for block, cm in sorted(m.blocks.items()):
                w.writerow((scene, "" if seed is None else seed, block, json.dumps(cm.tolist())))
    scg_rows = scg_block_rows({seed: acc[C.scenario_key("SCG", seed)] for seed in C.EVAL_CLOUD_SEEDS})
    if len(scg_rows) != 4989:
        raise ValueError("scg rows mismatch")
    fields = ("cloud_seed", "block_id", "forest_macro_f1", "macro_f1", "miou", "valid_pixels",
              "confusion", "f1_natural", "f1_planted", "f1_tree_crops", "f1_other_veg",
              "f1_built", "f1_water", "f1_ice", "f1_bare", "support_natural", "support_planted",
              "support_tree_crops", "support_other_veg", "support_built", "support_water",
              "support_ice", "support_bare")
    with (outdir / "scg_block_summary.csv").open("w", newline="", encoding="utf-8") as stream:
        w = csv.DictWriter(stream, fieldnames=fields)
        w.writeheader()
        w.writerows(scg_rows)
    binned = {}
    for bi, bname in enumerate(BINS):
        cm = bins[bi]
        sm = summarize(cm)
        binned[bname] = {
            "n_pixels": int(cm[1:, :].sum()), "valid_classes": sm["valid_classes"],
            "forest_macro_f1": sm["forest_macro_f1"], "miou": sm["miou"],
            "f1": {CLASS_NAMES[i]: sm["f1"][i] for i in range(8)},
            "iou": {CLASS_NAMES[i]: sm["iou"][i] for i in range(8)},
            "support": {CLASS_NAMES[i]: sm["support"][i] for i in range(8)},
        }
    (outdir / "cloud_mask_binned_metrics.json").write_text(json.dumps(to_jsonable({
        "model": name, "variant": branch, "fixed_bn_branch": branch,
        "split": "validation", "official_test_accessed": False, "test_20148_accessed": False,
        "pastis_test_accessed": False,
        "definition": {
            "scope": "S1+S2+S3 x 3 EVAL_CLOUD_SEEDS pooled; valid pixels V==1 only",
            "truth_cloud_mask": "M_pix = max over the 4 seasons of cloud_haze soft_mask M (per pixel)",
            "bins": "M <= 0.1 ; 0.1 < M <= 0.5 ; 0.5 < M <= 0.9 ; M > 0.9",
            "metric": "confusion matrix -> forest_macro_f1, miou, per-class f1/iou",
        },
        "bins": binned,
    }), ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return headline, planted


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--expected-group", default="Cloud-DualBN")
    args = ap.parse_args()
    outdir = args.out_dir
    outdir.mkdir(parents=True, exist_ok=True)
    norm = NormStats.from_json(NORM_PATH, expected_sha256=NORM_SHA)
    cloud_sha = cloud.source_sha256()
    if cloud_sha != CLOUD_SHA:
        raise ValueError("cloud_haze_v2 sha mismatch")
    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if ck.get("format_version") != "v7.2" or ck.get("model_version") != MODEL_VERSION:
        raise ValueError("checkpoint format mismatch")
    prov = ck.get("provenance", {})
    if prov.get("cloud_haze_v2_sha256") != cloud_sha:
        raise ValueError("cloud sha mismatch in checkpoint")
    if prov.get("norm_stats_sha256") != norm.sha256:
        raise ValueError("norm sha mismatch in checkpoint")
    if args.expected_group is not None and ck.get("group") != args.expected_group:
        raise ValueError(f"group {ck.get('group')} != {args.expected_group}")
    cfg = ck["model_config"]
    if cfg.get("in_channels") != 40 or cfg.get("num_classes") != 8 or cfg.get("base_channels") != 16:
        raise ValueError(f"unexpected model config {cfg}")
    net = ForestUNetDualBN(in_channels=cfg["in_channels"], num_classes=cfg["num_classes"],
                           base_channels=cfg["base_channels"])
    net.load_state_dict(ck["state_dict"], strict=True)
    device = torch.device("cuda")
    net = net.to(device).eval()
    bn_pairs = [(n, m) for n, m in net.named_modules() if hasattr(m, "clean_bn") and hasattr(m, "cloud_bn")]
    if len(bn_pairs) != 18:
        raise ValueError(f"expected 18 DualBN pairs, got {len(bn_pairs)}")
    rows = C.load_manifest()
    if len(rows) != 19661 or any(r["split"] != "validation" for r in rows):
        raise ValueError("unexpected validation manifest")
    all_batches = [rows[i:i + BATCH] for i in range(0, len(rows), BATCH)]
    SKEYS = [C.scenario_key(sc, sd) for sc, sd in C.EVAL_SCENARIOS]
    acc_clean = {k: Metrics() for k in SKEYS}
    acc_cloud = {k: Metrics() for k in SKEYS}
    bins_clean = np.zeros((4, 9, 9), dtype=np.int64)
    bins_cloud = np.zeros((4, 9, 9), dtype=np.int64)
    add_cloud, scg_ver = scgmod.load_scg()
    tar_cache = TarCache()
    t0 = time.time()
    torch.cuda.reset_peak_memory_stats()

    @torch.no_grad()
    def run_scene(skey, z_list, labels, valid, blocks, mpix_list=None, collect_bins=False):
        z = np.stack(z_list).astype(np.float32)
        x = flatten_s2(torch.as_tensor(z)).to(device).float()
        logits_clean = net(x, "clean")
        logits_cloud = net(x, "cloud")
        if not bool(torch.isfinite(logits_clean).all()) or not bool(torch.isfinite(logits_cloud).all()):
            raise RuntimeError("non-finite logits")
        pc, cc = prediction_arrays(logits_clean)
        ph, ch = prediction_arrays(logits_cloud)
        mc = acc_clean[skey]; mh = acc_cloud[skey]
        for i in range(len(z_list)):
            mc.add(pc[i], labels[i], valid[i], cc[i], blocks[i])
            mh.add(ph[i], labels[i], valid[i], ch[i], blocks[i])
            if collect_bins:
                mpix = mpix_list[i]; lab = labels[i]; val = valid[i]
                bmasks = (val & (mpix <= 0.1), val & (mpix > 0.1) & (mpix <= 0.5),
                          val & (mpix > 0.5) & (mpix <= 0.9), val & (mpix > 0.9))
                for bi, bmask in enumerate(bmasks):
                    if bmask.any():
                        idx_c = 9 * lab[bmask].astype(np.int64) + pc[i][bmask]
                        idx_h = 9 * lab[bmask].astype(np.int64) + ph[i][bmask]
                        bins_clean[bi] += np.bincount(idx_c, minlength=81).reshape(9, 9)
                        bins_cloud[bi] += np.bincount(idx_h, minlength=81).reshape(9, 9)

    for bi, br in enumerate(all_batches):
        dat = []
        for r in br:
            raw = tar_cache.read(r["shard_idx"], r["archive_member"])
            dat.append((r, C.parse_npz_bytes(raw, r, verify=True)))
        labels = np.stack([d["labels"] for _, d in dat]).astype(np.int64)
        valid = np.stack([d["valid"] for _, d in dat]).astype(bool)
        blocks = [r["block_id"] for r, _ in dat]
        z0 = [norm.standardize_with_obs_mask(d["x_clean"], d["obs"]) for _, d in dat]
        run_scene("S0", z0, labels, valid, blocks)
        for seed in C.EVAL_CLOUD_SEEDS:
            fused = [C.eval_scenes_for_seed(d["x_clean"], r["sid"], int(seed), d["obs"]) for r, d in dat]
            for scene in ("S1", "S2", "S3"):
                z = [norm.standardize_with_obs_mask(fused[i][scene][0], dat[i][1]["obs"]) for i in range(len(dat))]
                mpix = [np.asarray(fused[i][scene][1], dtype=np.float32).max(axis=0) for i in range(len(dat))]
                run_scene(C.scenario_key(scene, int(seed)), z, labels, valid, blocks, mpix, True)
            del fused
            y_list = []
            for r, d in dat:
                y, _s, _m = scgmod.scg_view(add_cloud, d["x_clean"], d["obs"], r["sid"], int(seed))
                y_list.append(y)
            z = [norm.standardize_with_obs_mask(y_list[i], dat[i][1]["obs"]) for i in range(len(dat))]
            run_scene(C.scenario_key("SCG", int(seed)), z, labels, valid, blocks)
            del y_list
        if (bi + 1) % 32 == 0 or bi + 1 == len(all_batches):
            print(f"[dualbns eval {args.name}] batches {bi+1}/{len(all_batches)} elapsed={time.time()-t0:.1f}s", flush=True)
    tar_cache.close()
    elapsed = time.time() - t0
    meta = {
        "checkpoint": args.checkpoint, "checkpoint_sha256": file_sha256(args.checkpoint),
        "group": ck.get("group"), "seed": ck.get("seed"), "epoch": ck.get("epoch"),
        "global_step": ck.get("global_step"), "training_provenance": to_jsonable(ck.get("provenance")),
        "cloud_sha": cloud_sha, "elapsed_seconds": elapsed,
        "peak_vram_allocated_mb": float(torch.cuda.max_memory_allocated() / 2 ** 20),
        "peak_vram_reserved_mb": float(torch.cuda.max_memory_reserved() / 2 ** 20),
    }
    hc, pl_c = write_variant(outdir, args.name, "clean_bn", meta, acc_clean, bins_clean)
    hh, pl_h = write_variant(outdir / "cloud_bn", args.name, "cloud_bn", meta, acc_cloud, bins_cloud)
    L = [f"# {args.name} Cloud Dual-BN 全量 F 评测报告", "",
         f"- 生成时间（UTC）：{utcnow()}；checkpoint `{args.checkpoint}`",
         f"- checkpoint SHA-256：`{meta['checkpoint_sha256']}`；group={ck.get('group')} seed={ck.get('seed')} epoch={ck.get('epoch')}",
         "- 合规：`split=validation`、`official_test_accessed=false`、`test_20148_accessed=false`、`pastis_test_accessed=false`",
         "- 推理红线：主结果全场景固定走 `clean_bn`；附表全场景固定走 `cloud_bn`；不按真值场景切换",
         "", "| 分支 | S0 | S1 | S2 | S3 | F_cloud | SCG |", "|---|---:|---:|---:|---:|---:|---:|"]
    for nm, h in (("clean_bn (main)", hc), ("cloud_bn (suppl)", hh)):
        L.append(f"| {nm} | " + " | ".join(f"{100*h[k]:.3f}" for k in ("S0", "S1", "S2", "S3", "F_cloud", "SCG")) + " |")
    L.append("")
    L.append("| 分支 | planted F1 S0 | planted F1 S1 | planted F1 S2 | planted F1 S3 | planted F1 F_cloud | planted F1 SCG |")
    L.append("|---|---:|---:|---:|---:|---:|---:|")
    for nm, pl in (("clean_bn (main)", pl_c), ("cloud_bn (suppl)", pl_h)):
        L.append(f"| {nm} | " + " | ".join(f"{100*pl[k]:.3f}" for k in ("S0", "S1", "S2", "S3", "F_cloud", "SCG")) + " |")
    L.append("")
    L.append(f"- 耗时 {elapsed:.1f}s；峰值显存 {meta['peak_vram_allocated_mb']:.1f}/{meta['peak_vram_reserved_mb']:.1f} MB")
    (outdir / "eval_summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("DUALBN_EVAL_DONE " + json.dumps({"name": args.name,
                                             "clean": {k: round(100*v, 3) for k, v in hc.items()},
                                             "cloud": {k: round(100*v, 3) for k, v in hh.items()},
                                             "elapsed": elapsed}), flush=True)


if __name__ == "__main__":
    main()
