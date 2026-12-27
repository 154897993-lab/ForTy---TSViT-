#!/usr/bin/env python3
"""EXTRA 2026-12-19 new task: re-run CAC*13/14/15 on val_19661 S1-S3 with
Q01e-identical protocol; output four-bin macro F1 + block confusion matrices.

Only S1/S2/S3 x 3 EVAL_CLOUD_SEEDS scenes are evaluated (9 scenes per seed);
S0 and SCG are intentionally not computed.  Metrics: exact Q01e bin definition
(S1+S2+S3 x 3 cloud seeds pooled, V==1, M_pix=max over 4 seasons soft mask),
1,663 1-degree blocks per scene; block_confusions.csv has 9*1663=14,967 rows.
Strict fp32/TF32 off/bs=8.  4 workers split the 1,024 validation shards; each
worker loads all three frozen CAC* models; parent merges partial states."""
from __future__ import annotations

import argparse
import csv
import json
import os
import pickle
import shutil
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
DATA_ROOT = OUT / "data"
NORM_PATH = OLD / "data" / "manifests" / "norm_stats.json"
NORM_SHA = "bbe9370b99efc208be45b0b609eacc99093e1a6d633f2d8caeeb7e158023d6a0"
MANIFEST_SHA = "9e9f41aa8b3777654bf44f20ea3abecd3e509706541ea4ed33e8caef7ed24ac3"
CLOUD_SHA = "19b34161d244cd5c29e669d09a9b7f1e434d1cd7355f6edcad882312cccb81da"
BATCH = 8
BINS = ("M <= 0.1", "0.1 < M <= 0.5", "0.5 < M <= 0.9", "M > 0.9")
SCENES = ("S1", "S2", "S3")
MODELS = [
    ("CACstar13", OLD / "weights/CACstar13/epoch_5.pt",
     "178b0f9de2708bd98949b9c8153018b4b2278cdcdbdb969220e4c8adeb0d2e85", "CAC"),
    ("CACstar14", OLD / "weights/CACstar14/epoch_5.pt",
     "a9d51b2538601b5b73b4153eebf1d9a39ec491d5f783d1dab3d7e5db4fda4678", "CAC"),
    ("CACstar15", OLD / "weights/CACstar15/epoch_5.pt",
     "cfd4e280d9a08eb750480785df4c4463b6419f1d7b9c2598aa3dc22d9bf360e7", "CAC"),
]

for p in (str(REPO), str(OLD_SCRIPTS)):
    if p not in sys.path:
        sys.path.insert(0, p)

torch.backends.cudnn.allow_tf32 = False
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.benchmark = False

import ocm_v31_common as C  # noqa: E402
import cloud_haze_v2 as cloud  # noqa: E402
from eval_v72 import prediction_arrays  # noqa: E402
from v72_eval_common import load_checkpoint  # noqa: E402
from v72_data import NormStats, file_sha256  # noqa: E402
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


def pixel_conf(pred, label, valid):
    idx = 9 * label[valid].astype(np.int64) + pred[valid].astype(np.int64)
    return np.bincount(idx, minlength=81).reshape(9, 9)


def bin_update(bins, pred, lab, val, mpix):
    bin_id = np.full(lab.shape, -1, dtype=np.int8)
    bin_id[val & (mpix <= 0.1)] = 0
    bin_id[val & (mpix > 0.1) & (mpix <= 0.5)] = 1
    bin_id[val & (mpix > 0.5) & (mpix <= 0.9)] = 2
    bin_id[val & (mpix > 0.9)] = 3
    m = bin_id >= 0
    if not m.any():
        return
    idx = (bin_id[m].astype(np.int64) * 81
           + 9 * lab[m].astype(np.int64) + pred[m].astype(np.int64))
    bins += np.bincount(idx, minlength=324).reshape(4, 9, 9)


@torch.inference_mode()
def worker_main(args):
    t0 = time.time()
    norm = NormStats.from_json(NORM_PATH, expected_sha256=NORM_SHA)
    if cloud.source_sha256() != CLOUD_SHA:
        raise ValueError("cloud_haze_v2 sha mismatch")
    device = torch.device("cuda")
    nets = {}
    metas = {}
    for name, path, sha, group in MODELS:
        if file_sha256(path) != sha:
            raise ValueError(f"{name} sha mismatch")
        net, ck = load_checkpoint(path, norm.sha256, group=group)
        nets[name] = net.to(device).eval()
        metas[name] = {"checkpoint_sha256": sha, "group": ck.get("group"),
                       "seed": ck.get("seed"), "epoch": ck.get("epoch")}
    rows = C.load_manifest()
    if len(rows) != 19661 or any(r["split"] != "validation" for r in rows):
        raise ValueError("unexpected validation manifest")
    all_groups = C.shard_groups(rows)
    my_groups = [g for i, g in enumerate(all_groups) if i % args.num_workers == args.worker]
    if getattr(args, "max_groups", 0):
        my_groups = my_groups[:args.max_groups]
    SKEYS = [C.scenario_key(sc, sd) for sc in SCENES for sd in C.EVAL_CLOUD_SEEDS]
    names = [m[0] for m in MODELS]
    conf = {n: {k: np.zeros((9, 9), np.int64) for k in SKEYS} for n in names}
    blocks = {n: {k: {} for k in SKEYS} for n in names}
    bins = {n: np.zeros((4, 9, 9), np.int64) for n in names}
    tar_cache = TarCache()
    n_samples = 0
    for gi, (sidx, grows) in enumerate(my_groups):
        for b0 in range(0, len(grows), BATCH):
            br = grows[b0:b0 + BATCH]
            dat = []
            for r in br:
                raw = tar_cache.read(sidx, r["archive_member"])
                dat.append((r, C.parse_npz_bytes(raw, r, verify=True)))
            labels = np.stack([d["labels"] for _, d in dat]).astype(np.int64)
            valid = np.stack([d["valid"] for _, d in dat]).astype(bool)
            block_ids = [r["block_id"] for r, _ in dat]
            n_samples += len(dat)
            for seed in C.EVAL_CLOUD_SEEDS:
                seed = int(seed)
                fused = [C.eval_scenes_for_seed(d["x_clean"], r["sid"], seed, d["obs"]) for r, d in dat]
                for scene in SCENES:
                    skey = C.scenario_key(scene, seed)
                    z = np.stack([norm.standardize_with_obs_mask(fused[i][scene][0], dat[i][1]["obs"])
                                  for i in range(len(dat))]).astype(np.float32)
                    mpix = np.stack([np.asarray(fused[i][scene][1], dtype=np.float32).max(axis=0)
                                     for i in range(len(dat))])
                    x = flatten_s2(torch.as_tensor(z)).to(device)
                    for name in names:
                        logits = nets[name](x)
                        if not bool(torch.isfinite(logits).all()):
                            raise RuntimeError(f"non-finite {name} {skey}")
                        pred, _conf = prediction_arrays(logits)
                        for i in range(len(dat)):
                            cm = pixel_conf(pred[i], labels[i], valid[i])
                            conf[name][skey] += cm
                            bid = block_ids[i]
                            if bid in blocks[name][skey]:
                                blocks[name][skey][bid] += cm
                            else:
                                blocks[name][skey][bid] = cm
                        bin_update(bins[name], pred, labels, valid, mpix)
                del fused
        if (gi + 1) % 8 == 0 or gi + 1 == len(my_groups):
            print(f"[worker {args.worker}] shards {gi+1}/{len(my_groups)} samples={n_samples} "
                  f"elapsed={time.time()-t0:.1f}s", flush=True)
    tar_cache.close()
    meta_dir = args.meta_dir
    meta_dir.mkdir(parents=True, exist_ok=True)
    state = {
        "worker": args.worker, "samples": n_samples, "elapsed_s": time.time() - t0,
        "metas": metas,
        "conf": {n: {k: conf[n][k].copy() for k in SKEYS} for n in names},
        "blocks": {n: {k: {str(b): cm.copy() for b, cm in blocks[n][k].items()} for k in SKEYS} for n in names},
        "bins": {n: bins[n].copy() for n in names},
    }
    tmp = meta_dir / f"worker_{args.worker}.pkl.tmp"
    with tmp.open("wb") as f:
        pickle.dump(state, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, meta_dir / f"worker_{args.worker}.pkl")
    print(f"WORKER_DONE {args.worker} samples={n_samples} elapsed={time.time()-t0:.1f}", flush=True)


def write_model_outputs(out_root, name, meta, conf, blocks, bins, elapsed):
    outdir = out_root / "eval" / name
    outdir.mkdir(parents=True, exist_ok=True)
    # binned JSON identical schema to Q01e/v3.1
    b = {}
    for bi, bname in enumerate(BINS):
        cm = bins[bi]
        sm = summarize(cm)
        b[bname] = {
            "n_pixels": int(cm[1:, :].sum()), "valid_classes": sm["valid_classes"],
            "forest_macro_f1": sm["forest_macro_f1"], "miou": sm["miou"],
            "f1": {CLASS_NAMES[i]: sm["f1"][i] for i in range(8)},
            "iou": {CLASS_NAMES[i]: sm["iou"][i] for i in range(8)},
            "support": {CLASS_NAMES[i]: sm["support"][i] for i in range(8)},
        }
    (outdir / "cloud_mask_binned_metrics.json").write_text(json.dumps(to_jsonable({
        "model": name, "variant": "standard", "split": "validation",
        "official_test_accessed": False, "test_20148_accessed": False,
        "pastis_test_accessed": False,
        "checkpoint_sha256": meta["checkpoint_sha256"], "group": meta["group"],
        "train_seed": meta["seed"], "epoch": meta["epoch"],
        "definition": {
            "scope": "S1+S2+S3 x 3 EVAL_CLOUD_SEEDS pooled; valid pixels V==1 only",
            "truth_cloud_mask": "M_pix = max over the 4 seasons of cloud_haze soft_mask M (per pixel)",
            "bins": "M <= 0.1 ; 0.1 < M <= 0.5 ; 0.5 < M <= 0.9 ; M > 0.9",
            "metric": "confusion matrix over pixels in bin -> forest_macro_f1, miou, per-class f1/iou (metrics_reference.summarize)",
        },
        "bins": b,
    }), ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    SKEYS = [C.scenario_key(sc, sd) for sc in SCENES for sd in C.EVAL_CLOUD_SEEDS]
    # block_confusions.csv: 9 scenes x 1663 blocks = 14,967 data rows
    rows = 0
    with (outdir / "block_confusions.csv").open("w", newline="", encoding="utf-8") as stream:
        w = csv.writer(stream)
        w.writerow(("scene", "cloud_seed", "block_id", "confusion"))
        for scene in SCENES:
            for seed in C.EVAL_CLOUD_SEEDS:
                skey = C.scenario_key(scene, int(seed))
                bm = blocks[skey]
                if len(bm) != 1663:
                    raise ValueError(f"{name} {skey}: blocks {len(bm)} != 1663")
                for bid in sorted(bm.keys()):
                    w.writerow((scene, int(seed), bid, json.dumps(bm[bid].tolist())))
                    rows += 1
    if rows != 9 * 1663:
        raise ValueError(f"block rows {rows} != 14967")

    # per-scene metrics
    scene_reports = {}
    with (outdir / "metrics_by_scene.csv").open("w", newline="", encoding="utf-8") as stream:
        w = csv.writer(stream)
        w.writerow(("scene", "cloud_seed", "forest_macro_f1", "miou", "valid_pixels"))
        for scene in SCENES:
            for seed in C.EVAL_CLOUD_SEEDS:
                skey = C.scenario_key(scene, int(seed))
                rep = summarize(conf[skey])
                scene_reports[skey] = {"forest_macro_f1": rep["forest_macro_f1"],
                                       "miou": rep["miou"], "valid_pixels": int(conf[skey].sum())}
                w.writerow((scene, int(seed), rep["forest_macro_f1"], rep["miou"], int(conf[skey].sum())))
    headline = {}
    for scene in SCENES:
        vals = [scene_reports[C.scenario_key(scene, int(sd))]["forest_macro_f1"] for sd in C.EVAL_CLOUD_SEEDS]
        headline[scene] = float(np.mean(vals))
    headline["F_cloud"] = float(np.mean([headline[s] for s in SCENES]))
    with (outdir / "scene_summary.csv").open("w", newline="", encoding="utf-8") as stream:
        w = csv.writer(stream)
        w.writerow(("scene", "forest_macro_f1"))
        for k in ("S1", "S2", "S3", "F_cloud"):
            w.writerow((k, headline[k]))
    (outdir / "eval_summary_S1S3.json").write_text(json.dumps(to_jsonable({
        "generator": "EXTRA_20261219_CACstar_S1S3_blocks",
        "model": name, "variant": "standard", "split": "validation",
        "official_test_accessed": False, "test_20148_accessed": False,
        "pastis_test_accessed": False,
        "val_manifest_sha256": MANIFEST_SHA, "norm_stats_sha256": NORM_SHA,
        "cloud_haze_v2_sha256": CLOUD_SHA,
        "checkpoint_sha256": meta["checkpoint_sha256"], "group": meta["group"],
        "train_seed": meta["seed"], "epoch": meta["epoch"],
        "samples": 19661, "scenes": ["S1", "S2", "S3"],
        "eval_cloud_seeds": list(C.EVAL_CLOUD_SEEDS),
        "alpha_op": C.ALPHA_OP, "target_coverage": C.TARGET_COV,
        "headline": headline, "scenario_metrics": scene_reports,
        "block_confusion_rows": rows, "elapsed_seconds": elapsed,
    }), ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"[merge] wrote {outdir} rows={rows} F_cloud={100*headline['F_cloud']:.4f}", flush=True)
    return headline, rows


def orchestrate(args):
    t0 = time.time()
    norm = NormStats.from_json(NORM_PATH, expected_sha256=NORM_SHA)
    if cloud.source_sha256() != CLOUD_SHA:
        raise ValueError("cloud_haze_v2 sha mismatch")
    if file_sha256(C.VAL_MANIFEST) != MANIFEST_SHA:
        raise ValueError("validation manifest sha mismatch")
    meta_dir = args.out_dir / "_worker_states"
    if meta_dir.exists():
        shutil.rmtree(meta_dir)
    meta_dir.mkdir(parents=True, exist_ok=True)
    log_dir = args.out_dir / "worker_logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    procs = []
    for w in range(args.workers):
        logf = (log_dir / f"worker_{w}.log").open("w")
        cmd = [sys.executable, str(Path(__file__).resolve()), "--worker", str(w),
               "--num-workers", str(args.workers), "--out-dir", str(args.out_dir),
               "--meta-dir", str(meta_dir)]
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
    SKEYS = [C.scenario_key(sc, sd) for sc in SCENES for sd in C.EVAL_CLOUD_SEEDS]
    names = [m[0] for m in MODELS]
    elapsed = time.time() - t0
    summary = {"task": "EXTRA_20261219_CACstar_S1S3_blocks", "generated_utc": utcnow(),
               "split": "validation", "official_test_accessed": False,
               "test_20148_accessed": False, "pastis_test_accessed": False,
               "val_manifest_sha256": MANIFEST_SHA, "norm_stats_sha256": NORM_SHA,
               "cloud_haze_v2_sha256": CLOUD_SHA, "samples": 19661,
               "eval_batch_size": BATCH, "elapsed_seconds": elapsed,
               "models": {}}
    for name in names:
        meta = states[0]["metas"][name]
        conf = {}
        blocks = {}
        for k in SKEYS:
            c = sum(s["conf"][name][k] for s in states)
            conf[k] = c
            bm = {}
            for s in states:
                for b, cm in s["blocks"][name][k].items():
                    if b in bm:
                        bm[b] += cm
                    else:
                        bm[b] = cm.copy()
            if not getattr(args, "max_groups", 0) and len(bm) != 1663:
                raise ValueError(f"{name} {k}: blocks {len(bm)} != 1663")
            blocks[k] = bm
        bins = sum(s["bins"][name] for s in states)
        if getattr(args, "max_groups", 0):
            # smoke only: write to out_dir/smoke
            continue
        head, nrows = write_model_outputs(args.out_dir, name, meta, conf, blocks, bins, elapsed)
        summary["models"][name] = {"checkpoint_sha256": meta["checkpoint_sha256"],
                                   "headline": head, "block_rows": nrows,
                                   "bins_forest_macro_f1": {bn: float(summarize(bins[i])["forest_macro_f1"])
                                                            for i, bn in enumerate(BINS)}}
    if getattr(args, "max_groups", 0):
        (args.out_dir / "smoke_ok.json").write_text(json.dumps({"samples": sum(s["samples"] for s in states),
                                                                "elapsed": elapsed}) + "\n", encoding="utf-8")
    else:
        (args.out_dir / "summary.json").write_text(
            json.dumps(to_jsonable(summary), ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print("CACSTAR_BLOCKS_DONE " + json.dumps({"elapsed": elapsed}), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", type=int, default=None)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out-dir", type=Path, required=True)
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
