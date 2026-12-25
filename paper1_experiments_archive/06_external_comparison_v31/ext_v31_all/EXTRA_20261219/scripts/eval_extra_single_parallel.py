#!/usr/bin/env python3
"""Parallel (CPU-shard workers) full-F standard evaluation for one ForestUNet
checkpoint (EXTRA_20261219 A+CloudAug).  Same metrics/files as
eval_forty_standard.py: S0 / S1-S3 x3 / SCG x3, binned cloud masks,
block_confusions.csv, scg_block_summary.csv.  Strict fp32, TF32 off, bs=8.

Workers split the 1,024 validation shards; each worker loads one copy of the
tiny model and writes a partial state pickle; the parent merges and writes the
final outputs.  Runs on the same single GPU serially with other tasks."""
from __future__ import annotations

import argparse
import csv
import json
import os
import pickle
import subprocess
import sys
import tarfile
import time
from collections import OrderedDict, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

OLD = Path("/home/ubuntu/paper1-v72/ext_v31_ocm_r")
REPO = OLD / "repo"
OLD_SCRIPTS = OLD / "scripts"
OUT = Path("/home/ubuntu/paper1-v72/ext_v31_all")
DATA_ROOT = Path("/home/ubuntu/paper1-v72/ext_v31_all/data")
NORM_PATH = OLD / "data" / "manifests" / "norm_stats.json"
NORM_SHA = "bbe9370b99efc208be45b0b609eacc99093e1a6d633f2d8caeeb7e158023d6a0"
MANIFEST_SHA = "9e9f41aa8b3777654bf44f20ea3abecd3e509706541ea4ed33e8caef7ed24ac3"
CLOUD_SHA = "19b34161d244cd5c29e669d09a9b7f1e434d1cd7355f6edcad882312cccb81da"
BATCH = 8
BINS = ("M <= 0.1", "0.1 < M <= 0.5", "0.5 < M <= 0.9", "M > 0.9")

for p in (str(REPO), str(OLD_SCRIPTS)):
    if p not in sys.path:
        sys.path.insert(0, p)

torch.backends.cudnn.allow_tf32 = False
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.benchmark = False

import ocm_v31_common as C  # noqa: E402
import cloud_haze_v2 as cloud  # noqa: E402
import eval_scg_v72 as scgmod  # noqa: E402
from eval_v72 import prediction_arrays  # noqa: E402
from v72_eval_common import load_checkpoint  # noqa: E402
from v72_data import NormStats, file_sha256  # noqa: E402
from v72_metrics import Metrics, metric_definitions  # noqa: E402
from metrics_reference import summarize  # noqa: E402
from forty_adapter import CLASS_NAMES, flatten_s2  # noqa: E402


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


def metrics_to_state(m):
    return {"confusion": m.confusion.copy(),
            "blocks": {str(k): v.copy() for k, v in m.blocks.items()},
            "boundaries": m.boundaries.copy(), "bin_count": m.bin_count.copy(),
            "bin_correct": m.bin_correct.copy(), "bin_confidence": m.bin_confidence.copy()}


def state_to_metrics(st):
    m = Metrics()
    m.confusion = st["confusion"].copy()
    m.blocks = defaultdict(lambda: np.zeros((9, 9), np.int64))
    for k, v in st["blocks"].items():
        m.blocks[k] = v.copy()
    m.boundaries = st["boundaries"].copy()
    m.bin_count = st["bin_count"].copy()
    m.bin_correct = st["bin_correct"].copy()
    m.bin_confidence = st["bin_confidence"].copy()
    return m


def add_state(acc, st):
    acc["confusion"] += st["confusion"]
    for k, v in st["blocks"].items():
        if k in acc["blocks"]:
            acc["blocks"][k] += v
        else:
            acc["blocks"][k] = v.copy()
    acc["boundaries"] += st["boundaries"]
    acc["bin_count"] += st["bin_count"]
    acc["bin_correct"] += st["bin_correct"]
    acc["bin_confidence"] += st["bin_confidence"]


def empty_state():
    return {"confusion": np.zeros((9, 9), np.int64), "blocks": {},
            "boundaries": np.zeros((4, 8), np.int64),
            "bin_count": np.zeros(15, np.int64), "bin_correct": np.zeros(15, np.int64),
            "bin_confidence": np.zeros(15, np.float64)}


@torch.inference_mode()
def worker_main(args):
    t0 = time.time()
    norm = NormStats.from_json(NORM_PATH, expected_sha256=NORM_SHA)
    if cloud.source_sha256() != CLOUD_SHA:
        raise ValueError("cloud_haze_v2 sha mismatch")
    device = torch.device("cuda")
    net, ck = load_checkpoint(args.checkpoint, norm.sha256, group=args.expected_group)
    net = net.to(device).eval()
    rows = C.load_manifest()
    if len(rows) != 19661 or any(r["split"] != "validation" for r in rows):
        raise ValueError("unexpected validation manifest")
    all_groups = C.shard_groups(rows)
    my_groups = [g for i, g in enumerate(all_groups) if i % args.num_workers == args.worker]
    if getattr(args, "max_groups", 0):
        my_groups = my_groups[:args.max_groups]
    SKEYS = [C.scenario_key(sc, sd) for sc, sd in C.EVAL_SCENARIOS]
    acc = {k: Metrics() for k in SKEYS}
    bins = np.zeros((4, 9, 9), dtype=np.int64)
    add_cloud, scg_ver = scgmod.load_scg()
    tar_cache = TarCache()
    n_samples = 0

    def run_scene(skey, z_list, labels, valid, blocks, mpix_list=None, collect_bins=False):
        z = np.stack(z_list).astype(np.float32)
        x = flatten_s2(torch.as_tensor(z)).to(device)
        logits = net(x)
        if not bool(torch.isfinite(logits).all()):
            raise RuntimeError("non-finite logits")
        pred, conf = prediction_arrays(logits)
        m = acc[skey]
        for i in range(len(z_list)):
            m.add(pred[i], labels[i], valid[i], conf[i], blocks[i])
            if collect_bins:
                mpix = mpix_list[i]
                lab = labels[i]; val = valid[i]
                for bi, bmask in enumerate((val & (mpix <= 0.1),
                                            val & (mpix > 0.1) & (mpix <= 0.5),
                                            val & (mpix > 0.5) & (mpix <= 0.9),
                                            val & (mpix > 0.9))):
                    if bmask.any():
                        idx = 9 * lab[bmask].astype(np.int64) + pred[i][bmask]
                        bins[bi] += np.bincount(idx, minlength=81).reshape(9, 9)

    for gi, (sidx, grows) in enumerate(my_groups):
        for b0 in range(0, len(grows), BATCH):
            br = grows[b0:b0 + BATCH]
            dat = []
            for r in br:
                raw = tar_cache.read(sidx, r["archive_member"])
                dat.append((r, C.parse_npz_bytes(raw, r, verify=True)))
            labels = np.stack([d["labels"] for _, d in dat]).astype(np.int64)
            valid = np.stack([d["valid"] for _, d in dat]).astype(bool)
            blocks = [r["block_id"] for r, _ in dat]
            n_samples += len(dat)
            z0 = [norm.standardize_with_obs_mask(d["x_clean"], d["obs"]) for _, d in dat]
            run_scene("S0", z0, labels, valid, blocks)
            for seed in C.EVAL_CLOUD_SEEDS:
                seed = int(seed)
                fused = [C.eval_scenes_for_seed(d["x_clean"], r["sid"], seed, d["obs"]) for r, d in dat]
                for scene in ("S1", "S2", "S3"):
                    z = [norm.standardize_with_obs_mask(fused[i][scene][0], dat[i][1]["obs"])
                         for i in range(len(dat))]
                    mpix = [np.asarray(fused[i][scene][1], dtype=np.float32).max(axis=0)
                            for i in range(len(dat))]
                    run_scene(C.scenario_key(scene, seed), z, labels, valid, blocks, mpix, True)
                del fused
                y_list = []
                for r, d in dat:
                    y, _s, _m = scgmod.scg_view(add_cloud, d["x_clean"], d["obs"], r["sid"], seed)
                    y_list.append(y)
                z = [norm.standardize_with_obs_mask(y_list[i], dat[i][1]["obs"]) for i in range(len(dat))]
                run_scene(C.scenario_key("SCG", seed), z, labels, valid, blocks)
                del y_list
        if (gi + 1) % 8 == 0 or gi + 1 == len(my_groups):
            print(f"[worker {args.worker}] shards {gi+1}/{len(my_groups)} samples={n_samples} "
                  f"elapsed={time.time()-t0:.1f}s", flush=True)
    tar_cache.close()
    meta_dir = args.meta_dir
    meta_dir.mkdir(parents=True, exist_ok=True)
    state = {
        "worker": args.worker, "samples": n_samples, "elapsed_s": time.time() - t0,
        "peak_alloc_mb": float(torch.cuda.max_memory_allocated() / 2 ** 20),
        "peak_res_mb": float(torch.cuda.max_memory_reserved() / 2 ** 20),
        "metrics": {k: metrics_to_state(acc[k]) for k in SKEYS},
        "bins": bins,
    }
    tmp = meta_dir / f"worker_{args.worker}.pkl.tmp"
    with tmp.open("wb") as f:
        pickle.dump(state, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, meta_dir / f"worker_{args.worker}.pkl")
    print(f"WORKER_DONE {args.worker} samples={n_samples} elapsed={time.time()-t0:.1f}", flush=True)


def write_outputs(args, ck, scores, metrics_by_skey, bins, elapsed, peak_alloc, peak_res, steps):
    outdir = args.out_dir
    outdir.mkdir(parents=True, exist_ok=True)
    headline, planted = summarize_scenes(scores)
    payload = {
        "generator": "ForTy-v72-standard-F-eval",
        "method": f"Standard single-forward full F evaluation ({args.name})",
        "variant": "standard",
        "split": "validation", "official_test_accessed": False, "test_20148_accessed": False,
        "pastis_test_accessed": False,
        "val_manifest_sha256": MANIFEST_SHA,
        "norm_stats_sha256": NORM_SHA, "cloud_haze_v2_sha256": CLOUD_SHA,
        "checkpoint_path": str(args.checkpoint), "checkpoint_sha256": file_sha256(args.checkpoint),
        "checkpoint_group": ck.get("group"), "checkpoint_seed": ck.get("seed"),
        "checkpoint_epoch": ck.get("epoch"), "checkpoint_global_step": ck.get("global_step"),
        "epoch": ck.get("epoch"), "group": ck.get("group"), "train_seed": ck.get("seed"),
        "training_provenance": to_jsonable(ck.get("provenance")),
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
        "elapsed_seconds": elapsed,
        "peak_vram_allocated_mb": peak_alloc,
        "peak_vram_reserved_mb": peak_res,
        "steps": steps,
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
        for name in ("S0", "S1", "S2", "S3", "F_cloud", "SCG"):
            w.writerow((name, headline[name]))
    with (outdir / "block_confusions.csv").open("w", newline="", encoding="utf-8") as stream:
        w = csv.writer(stream)
        w.writerow(("scene", "cloud_seed", "block_id", "confusion"))
        for scene, seed in C.EVAL_SCENARIOS:
            skey = C.scenario_key(scene, seed)
            for block, cm in sorted(metrics_by_skey[skey].blocks.items()):
                w.writerow((scene, "" if seed is None else seed, block, json.dumps(cm.tolist())))
    # scg_block_rows expects Metrics objects
    scg_metrics = {seed: metrics_by_skey[C.scenario_key("SCG", seed)] for seed in C.EVAL_CLOUD_SEEDS}
    scg_rows = scg_block_rows(scg_metrics)
    if not getattr(args, "max_groups", 0) and len(scg_rows) != 4989:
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
        "model": args.name, "variant": "standard", "split": "validation",
        "official_test_accessed": False, "test_20148_accessed": False, "pastis_test_accessed": False,
        "checkpoint_sha256": file_sha256(args.checkpoint),
        "definition": {
            "scope": "S1+S2+S3 x 3 EVAL_CLOUD_SEEDS pooled; valid pixels V==1 only",
            "truth_cloud_mask": "M_pix = max over the 4 seasons of cloud_haze soft_mask M (per pixel)",
            "bins": "M <= 0.1 ; 0.1 < M <= 0.5 ; 0.5 < M <= 0.9 ; M > 0.9",
            "metric": "confusion matrix -> forest_macro_f1, miou, per-class f1/iou",
        },
        "bins": binned,
    }), ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    L = [f"# {args.name} 标准 F 全量评测报告", "",
         f"- 生成时间（UTC）：{utcnow()}；checkpoint `{args.checkpoint}`",
         f"- checkpoint SHA-256：`{payload['checkpoint_sha256']}`；group={ck.get('group')} seed={ck.get('seed')} epoch={ck.get('epoch')}",
         "- 合规：`split=validation`、`official_test_accessed=false`、`test_20148_accessed=false`",
         "", "| 指标 | S0 | S1 | S2 | S3 | F_cloud | SCG |", "|---|---:|---:|---:|---:|---:|---:|",
         "| forest macro F1 (%) | " + " | ".join(f"{100*headline[k]:.3f}" for k in ("S0", "S1", "S2", "S3", "F_cloud", "SCG")) + " |",
         "| planted F1 (%) | " + " | ".join(f"{100*planted[k]:.3f}" for k in ("S0", "S1", "S2", "S3", "F_cloud", "SCG")) + " |",
         "", f"- 耗时 {elapsed:.1f}s；峰值显存 {peak_alloc:.1f}/{peak_res:.1f} MB；"
         f"block_confusions 21,619 行、scg_block_summary 4,989 行、bins 4 档"]
    (outdir / "eval_summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("STD_EVAL_DONE " + json.dumps({"name": args.name,
        "headline": {k: round(100 * v, 3) for k, v in headline.items()}, "elapsed": elapsed}), flush=True)


def orchestrate(args):
    t0 = time.time()
    norm = NormStats.from_json(NORM_PATH, expected_sha256=NORM_SHA)
    if cloud.source_sha256() != CLOUD_SHA:
        raise ValueError("cloud_haze_v2 sha mismatch")
    # Validate checkpoint and manifest on parent too.
    _, ck = load_checkpoint(args.checkpoint, norm.sha256, group=args.expected_group)
    if file_sha256(C.VAL_MANIFEST) != MANIFEST_SHA:
        raise ValueError("validation manifest sha mismatch")
    meta_dir = args.out_dir / "_worker_states"
    if meta_dir.exists():
        import shutil
        shutil.rmtree(meta_dir)
    meta_dir.mkdir(parents=True, exist_ok=True)
    log_dir = args.out_dir / "worker_logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    procs = []
    for w in range(args.workers):
        logf = (log_dir / f"worker_{w}.log").open("w")
        cmd = [sys.executable, str(Path(__file__).resolve()), "--worker", str(w),
               "--num-workers", str(args.workers), "--checkpoint", str(args.checkpoint),
               "--name", args.name, "--out-dir", str(args.out_dir), "--meta-dir", str(meta_dir)]
        if args.expected_group:
            cmd += ["--expected-group", args.expected_group]
        if getattr(args, "max_groups", 0):
            cmd += ["--max-groups", str(args.max_groups)]
        p = subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT)
        procs.append((w, p, logf))
    rcs = []
    for w, p, logf in procs:
        rc = p.wait()
        logf.close()
        rcs.append(rc)
        print(f"[main] worker {w} exit {rc}", flush=True)
    if any(rc != 0 for rc in rcs):
        raise RuntimeError(f"worker failure: {rcs}")
    states = []
    for w in range(args.workers):
        with (meta_dir / f"worker_{w}.pkl").open("rb") as f:
            states.append(pickle.load(f))
    if not getattr(args, "max_groups", 0) and sum(s["samples"] for s in states) != 19661:
        raise RuntimeError(f"sample count mismatch {sum(s['samples'] for s in states)}")
    SKEYS = [C.scenario_key(sc, sd) for sc, sd in C.EVAL_SCENARIOS]
    merged = {k: empty_state() for k in SKEYS}
    for s in states:
        for k in SKEYS:
            add_state(merged[k], s["metrics"][k])
    bins = sum(s["bins"] for s in states)
    scores = {}
    metric_objs = {}
    for k in SKEYS:
        m = state_to_metrics(merged[k])
        if not getattr(args, "max_groups", 0) and len(m.blocks) != 1663:
            raise ValueError(f"{k}: blocks {len(m.blocks)} != 1663")
        scores[k] = m.report()
        metric_objs[k] = m
    elapsed = time.time() - t0
    peak_alloc = max(s["peak_alloc_mb"] for s in states)
    peak_res = max(s["peak_res_mb"] for s in states)
    steps = 13 * 2458
    write_outputs(args, ck, scores, metric_objs, bins, elapsed, peak_alloc, peak_res, steps)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", type=int, default=None)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--expected-group", default=None)
    ap.add_argument("--meta-dir", type=Path, default=None)
    ap.add_argument("--max-groups", type=int, default=0)
    args = ap.parse_args()
    if args.worker is not None:
        if args.meta_dir is None:
            args.meta_dir = args.out_dir / "_worker_states"
        worker_main(args)
    else:
        orchestrate(args)


if __name__ == "__main__":
    main()
