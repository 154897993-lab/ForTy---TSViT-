#!/usr/bin/env python3
"""Step 2.2: E10 (OCM-R + A) and E11 (OCM-R + CAC*) full val_19661 evaluation.

For all 6 frozen checkpoints (A13/14/15, CAC*13/14/15) and both OCM masks
(main: class in {1,2}; thick-only sensitivity: class == 1):

  * S0 uses the S0 OCM mask + restore_cloudy_ref (S0 false positives kept)
  * S1/S2/S3 x 3 EVAL_CLOUD_SEEDS: cloud_haze_v2.apply_eval_scene (alpha 0.60, cov 0.40)
  * SCG x 3 seeds: frozen eval_scg_v72.scg_view protocol
  * restore_cloudy_ref (imported from eval_ar_v72) + standardize_with_obs_mask
  * Metrics from v72_metrics (forest_macro_f1, classes F1/IoU, bf1, ece, blocks)

Outputs per model: $OUT/eval/<model>/{eval_summary.json,metrics.csv,scene_summary.csv,
block_confusions.csv,cloud_mask_binned_metrics.json,scg_block_summary.csv}
and main-variant files again under $OUT/eval/<model>/thick_only/ (except binned json).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import pickle
import shutil
import subprocess
import sys
import tarfile
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

OUT = Path(__file__).resolve().parents[1]
for _p in (str(OUT / "scripts"), str(OUT / "repo")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import ocm_v31_common as C  # noqa: E402
import q01d_ocm_audit as qa  # noqa: E402
import cloud_haze_v2 as cloud  # noqa: E402
import eval_scg_v72 as scgmod  # noqa: E402
from eval_v72 import prediction_arrays  # noqa: E402
from eval_ar_v72 import restore_cloudy_ref  # noqa: E402
from v72_eval_common import infer, load_checkpoint  # noqa: E402
from v72_data import NormStats, file_sha256  # noqa: E402
from v72_metrics import Metrics, metric_definitions  # noqa: E402
from metrics_reference import summarize  # noqa: E402
from forty_adapter import CLASS_NAMES  # noqa: E402

NORM_SHA = "bbe9370b99efc208be45b0b609eacc99093e1a6d633f2d8caeeb7e158023d6a0"
CLOUD_SHA = "19b34161d244cd5c29e669d09a9b7f1e434d1cd7355f6edcad882312cccb81da"

MODELS = [
    ("A13", "weights/A13/best.pt", "A",
     "85b61bb95665ae3a33ca4a67eb93a98fffc55611cbed0e9ac8061b642a100098"),
    ("A14", "weights/A14/best.pt", "A",
     "ab4985d937aa743f9309ef115526c1e0c42298a60a65babbdab1c04eec7a61f2"),
    ("A15", "weights/A15/best.pt", "A",
     "aa2c6d74cbfce9045035f0067aed244a20e20275c40e069dcd6654bad323c54d"),
    ("CACstar13", "weights/CACstar13/epoch_5.pt", "CAC",
     "178b0f9de2708bd98949b9c8153018b4b2278cdcdbdb969220e4c8adeb0d2e85"),
    ("CACstar14", "weights/CACstar14/epoch_5.pt", "CAC",
     "a9d51b2538601b5b73b4153eebf1d9a39ec491d5f783d1dab3d7e5db4fda4678"),
    ("CACstar15", "weights/CACstar15/epoch_5.pt", "CAC",
     "cfd4e280d9a08eb750480785df4c4463b6419f1d7b9c2598aa3dc22d9bf360e7"),
]
MODEL_NAMES = [m[0] for m in MODELS]
SKEYS = [C.scenario_key(sc, sd) for sc, sd in C.EVAL_SCENARIOS]
EVAL_META_DIR = OUT / "eval_meta"
BATCH = 8
BINS = ("M <= 0.1", "0.1 < M <= 0.5", "0.5 < M <= 0.9", "M > 0.9")


# --------------------------------------------------------------------------- #
# Metrics state helpers (plain arrays for pickling across workers)
# --------------------------------------------------------------------------- #
def metrics_to_state(m: Metrics):
    return {
        "confusion": m.confusion.copy(),
        "blocks": {str(k): v.copy() for k, v in m.blocks.items()},
        "boundaries": m.boundaries.copy(),
        "bin_count": m.bin_count.copy(),
        "bin_correct": m.bin_correct.copy(),
        "bin_confidence": m.bin_confidence.copy(),
    }


def _empty_state():
    return {"confusion": np.zeros((9, 9), np.int64), "blocks": {},
            "boundaries": np.zeros((4, 8), np.int64),
            "bin_count": np.zeros(15, np.int64), "bin_correct": np.zeros(15, np.int64),
            "bin_confidence": np.zeros(15, np.float64)}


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


def state_to_metrics(st) -> Metrics:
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


# --------------------------------------------------------------------------- #
# Worker
# --------------------------------------------------------------------------- #
@torch.inference_mode()
def worker_main(widx: int, nworkers: int):
    t0 = time.time()
    rows = C.load_manifest()
    groups = C.shard_groups(rows)
    my_groups = [g for i, g in enumerate(groups) if i % nworkers == widx]
    norm = NormStats.from_json(C.NORM_STATS, expected_sha256=NORM_SHA)
    if norm.sha256 != NORM_SHA:
        raise ValueError("norm stats sha mismatch")
    device = torch.device("cuda")
    nets = {}
    cks = {}
    for mname, relw, gexp, sha in MODELS:
        p = OUT / relw
        if file_sha256(p) != sha:
            raise ValueError(f"weight sha mismatch: {p}")
        net, ck = load_checkpoint(p, norm.sha256)
        if ck.get("group") != gexp:
            raise ValueError(f"{mname} checkpoint group {ck.get('group')!r} != {gexp}")
        net = net.to(device)
        nets[mname] = net
        cks[mname] = ck
    main_acc = {(m, k): Metrics() for m in MODEL_NAMES for k in SKEYS}
    thick_acc = {(m, k): Metrics() for m in MODEL_NAMES for k in SKEYS}
    bins = {m: np.zeros((4, 9, 9), np.int64) for m in MODEL_NAMES}
    add_cloud, scg_ver = scgmod.load_scg()
    n_samples = 0
    for gi, (sidx, grows) in enumerate(my_groups):
        tf = tarfile.open(C.val_tar_path(sidx), "r")
        zc = np.load(C.cache_shard_path(sidx), allow_pickle=False)
        for b0 in range(0, len(grows), BATCH):
            br = grows[b0:b0 + BATCH]
            B = len(br)
            dat = []
            for r in br:
                raw = tf.extractfile(r["archive_member"]).read()
                d = C.parse_npz_bytes(raw, r, verify=True)
                dat.append((r, d))
            labels = np.stack([d["labels"] for r, d in dat])
            valid = np.stack([d["valid"] for r, d in dat])
            blocks = [r["block_id"] for r, d in dat]
            # preload this batch's OCM cache arrays once (avoids repeated npz decompression)
            cache = {}
            for r, d in dat:
                sid = r["sid"]
                cache[sid] = {
                    "s0": np.array(zc[f"{sid}_s0"], copy=True),
                    "tags": {tag: (np.asarray(zc[f"{sid}_{tag}_seasons"]).copy(),
                                   np.asarray(zc[f"{sid}_{tag}_cls"]).copy()) for tag in C.TAGS},
                }
            n_samples += B
            for scene, seed in C.EVAL_SCENARIOS:
                skey = C.scenario_key(scene, seed)
                if scene == "S0":
                    tag = None
                elif scene == "SCG":
                    tag = f"SCG_{seed}"
                else:
                    tag = f"{scene}_{seed}"
                z_main_list, z_thick_list, mpix_list = [], [], []
                for r, d in dat:
                    sid = r["sid"]
                    obs = d["obs"]
                    xc = d["x_clean"]
                    s0_cls = cache[sid]["s0"]
                    if scene == "S0":
                        cls = s0_cls
                        x_ref = xc
                        mpix = None
                    elif scene == "SCG":
                        y, _season, _mask = scgmod.scg_view(add_cloud, xc, obs, sid, seed)
                        x_ref = y
                        ms, mc = cache[sid]["tags"][tag]
                        cls = C.reconstruct_cls(s0_cls, ms, mc)
                        mpix = None
                    else:
                        fused = C.eval_scenes_for_seed(xc, sid, seed, obs)
                        x_ref, soft = fused[scene]
                        ms, mc = cache[sid]["tags"][tag]
                        cls = C.reconstruct_cls(s0_cls, ms, mc)
                        mpix = np.asarray(soft, dtype=np.float32).max(axis=0)
                    mask_main = np.isin(cls, (1, 2))
                    mask_thick = cls == 1
                    rm = restore_cloudy_ref(x_ref, mask_main, obs)
                    z_main_list.append(norm.standardize_with_obs_mask(rm, obs))
                    rt = restore_cloudy_ref(x_ref, mask_thick, obs)
                    z_thick_list.append(norm.standardize_with_obs_mask(rt, obs))
                    mpix_list.append(mpix)
                z_main = np.stack(z_main_list).astype(np.float32)
                z_thick = np.stack(z_thick_list).astype(np.float32)
                do_bins = scene in ("S1", "S2", "S3")
                for mname in MODEL_NAMES:
                    net = nets[mname]
                    logits = infer(net, z_main, device)
                    pred, conf = prediction_arrays(logits)
                    accm = main_acc[(mname, skey)]
                    for i in range(B):
                        accm.add(pred[i], labels[i], valid[i], conf[i], blocks[i])
                    if do_bins:
                        bc = bins[mname]
                        for i in range(B):
                            mpix = mpix_list[i]
                            lab = labels[i]
                            pr = pred[i]
                            val = valid[i]
                            m0 = val & (mpix <= 0.1)
                            m1 = val & (mpix > 0.1) & (mpix <= 0.5)
                            m2 = val & (mpix > 0.5) & (mpix <= 0.9)
                            m3 = val & (mpix > 0.9)
                            for bi, bmask in enumerate((m0, m1, m2, m3)):
                                if bmask.any():
                                    bc[bi] += np.bincount(
                                        9 * lab[bmask].astype(np.int64) + pr[bmask],
                                        minlength=81).reshape(9, 9)
                    logits_t = infer(net, z_thick, device)
                    pred_t, conf_t = prediction_arrays(logits_t)
                    acct = thick_acc[(mname, skey)]
                    for i in range(B):
                        acct.add(pred_t[i], labels[i], valid[i], conf_t[i], blocks[i])
        zc.close()
        tf.close()
        if (gi + 1) % 8 == 0 or gi == len(my_groups) - 1:
            print(f"[eval worker {widx}] shards {gi+1}/{len(my_groups)} samples={n_samples} "
                  f"elapsed={time.time()-t0:.1f}s", flush=True)
    EVAL_META_DIR.mkdir(parents=True, exist_ok=True)
    state = {
        "worker": widx, "samples": n_samples, "elapsed_s": time.time() - t0,
        "main": {f"{m}|{k}": metrics_to_state(v) for (m, k), v in main_acc.items()},
        "thick": {f"{m}|{k}": metrics_to_state(v) for (m, k), v in thick_acc.items()},
        "bins": {m: bins[m] for m in MODEL_NAMES},
    }
    tmp = EVAL_META_DIR / f"worker_{widx}.pkl.tmp"
    with tmp.open("wb") as f:
        pickle.dump(state, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, EVAL_META_DIR / f"worker_{widx}.pkl")
    print(f"EVAL_WORKER_DONE {widx} samples={n_samples} elapsed={time.time()-t0:.1f}s", flush=True)


# --------------------------------------------------------------------------- #
# Writing per-model outputs
# --------------------------------------------------------------------------- #
def _mean_or_none(vals):
    vals = [v for v in vals if v is not None]
    if len(vals) != len([v for v in vals]) or not vals:
        return None
    arr = np.asarray(vals, dtype=np.float64)
    if not np.isfinite(arr).all():
        return None
    return float(arr.mean())


def _scg_block_rows(metrics_by_seed):
    rows = []
    for seed, metric in metrics_by_seed.items():
        # use full-block matrices from metric.blocks (same layout as eval_scg_v72.block_rows)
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


def finalize_model_variant(model_meta, acc_states, bins, outdir: Path, variant: str):
    """Write all files for one (model, variant). acc_states: {skey: state}."""
    outdir.mkdir(parents=True, exist_ok=True)
    metrics = {k: state_to_metrics(acc_states[k]) for k in SKEYS}
    for k in SKEYS:
        if len(metrics[k].blocks) != 1663:
            raise ValueError(f"{model_meta['name']} {variant} {k}: block count {len(metrics[k].blocks)} != 1663")
    scores = {k: metrics[k].report() for k in SKEYS}
    ch_keys = [C.scenario_key(sc, sd) for sc, sd in C.EVAL_SCENARIOS if sc in ("S0", "S1", "S2", "S3")]
    scg_keys = [C.scenario_key("SCG", sd) for sd in C.EVAL_CLOUD_SEEDS]
    s0 = scores["S0"]["forest_macro_f1"]
    scene_f1 = {"S0": s0}
    for sc in ("S1", "S2", "S3"):
        scene_f1[sc] = _mean_or_none([scores[C.scenario_key(sc, sd)]["forest_macro_f1"]
                                      for sd in C.EVAL_CLOUD_SEEDS])
    fcloud = _mean_or_none([scores[k]["forest_macro_f1"] for k in ch_keys if k != "S0"])
    scg_f1 = _mean_or_none([scores[k]["forest_macro_f1"] for k in scg_keys])
    scene_f1["SCG"] = scg_f1
    payload = {
        "generator": "OmniCloudMask-R_v31",
        "method": "OCM-R (%s): OmniCloudMask 1.8.1 model v4.0, mask=%s, restore_cloudy_ref + Z-score" % (
            variant, "class in {1,2}" if variant == "main" else "class == 1 (thick-only)"),
        "variant": variant,
        "mask_scheme": "class in {1,2}" if variant == "main" else "class == 1",
        "split": "validation", "official_test_accessed": False, "test_20148_accessed": False,
        "val_manifest_sha256": C.file_sha256(C.VAL_MANIFEST),
        "norm_stats_sha256": NORM_SHA,
        "cloud_haze_v2_sha256": cloud.source_sha256(),
        "checkpoint_sha256": model_meta["checkpoint_sha256"],
        "checkpoint_sha256_expected": model_meta["checkpoint_sha256_expected"],
        "checkpoint_sha256_match": model_meta["checkpoint_sha256"] == model_meta["checkpoint_sha256_expected"],
        "group": model_meta["group"],
        "train_seed": model_meta["train_seed"],
        "training_provenance": model_meta["training_provenance"],
        "omnicloudmask_version": "1.8.1", "omnicloudmask_model_version": 4.0,
        "ocm_cache_complete_sha256": model_meta["ocm_cache_complete_sha256"],
        "strict_fp32_tf32_disabled": True,
        "samples": 19661, "eval_cloud_seeds": list(C.EVAL_CLOUD_SEEDS),
        "alpha_op": C.ALPHA_OP, "target_coverage": C.TARGET_COV,
        "metric_definitions": metric_definitions(),
        "scenarios": scores,
        "forest_macro_f1_by_scene": {"S0": scene_f1["S0"], "S1": scene_f1["S1"],
                                     "S2": scene_f1["S2"], "S3": scene_f1["S3"]},
        "F_cloud": fcloud,
        "SCG_forest_macro_f1_mean_3seeds": scg_f1,
        "block_confusion_table": "block_confusions.csv",
        "scg_block_summary": "scg_block_summary.csv" if variant == "main" else None,
        "elapsed_seconds": model_meta.get("elapsed_seconds"),
    }
    (outdir / "eval_summary.json").write_text(
        json.dumps(qa.to_jsonable(payload), ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8")
    # metrics.csv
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
    # scene_summary.csv
    with (outdir / "scene_summary.csv").open("w", newline="", encoding="utf-8") as stream:
        w = csv.writer(stream)
        w.writerow(("scene", "forest_macro_f1"))
        for name in ("S0", "S1", "S2", "S3"):
            w.writerow((name, scene_f1[name]))
        w.writerow(("F_cloud", fcloud))
        w.writerow(("SCG", scg_f1))
    # block_confusions.csv (all 13 scenarios x 1663 blocks = 21,619 rows)
    with (outdir / "block_confusions.csv").open("w", newline="", encoding="utf-8") as stream:
        w = csv.writer(stream)
        w.writerow(("scene", "cloud_seed", "block_id", "confusion"))
        for scene, seed in C.EVAL_SCENARIOS:
            skey = C.scenario_key(scene, seed)
            m = metrics[skey]
            for block, cm in sorted(m.blocks.items()):
                w.writerow((scene, "" if seed is None else seed, block, json.dumps(cm.tolist())))
    if variant == "main":
        # SCG block summary (3 seeds x 1663 blocks = 4989 data rows)
        scg_metrics = {seed: metrics[C.scenario_key("SCG", seed)] for seed in C.EVAL_CLOUD_SEEDS}
        rows = _scg_block_rows(scg_metrics)
        if len(rows) != 4989:
            raise ValueError(f"SCG block summary rows {len(rows)} != 4989")
        fields = ("cloud_seed", "block_id", "forest_macro_f1", "macro_f1", "miou", "valid_pixels",
                  "confusion", "f1_natural", "f1_planted", "f1_tree_crops", "f1_other_veg",
                  "f1_built", "f1_water", "f1_ice", "f1_bare", "support_natural", "support_planted",
                  "support_tree_crops", "support_other_veg", "support_built", "support_water",
                  "support_ice", "support_bare")
        with (outdir / "scg_block_summary.csv").open("w", newline="", encoding="utf-8") as stream:
            w = csv.DictWriter(stream, fieldnames=fields)
            w.writeheader()
            w.writerows(rows)
        # binned cloud-mask metrics (from merged bin confusion arrays)
        b = {}
        for bi, bname in enumerate(BINS):
            cm = bins[bi] if bins.ndim == 3 else bins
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
        binned = {
            "model": model_meta["name"], "variant": "main", "mask_scheme": "class in {1,2}",
            "definition": {
                "scope": "S1+S2+S3 x 3 EVAL_CLOUD_SEEDS pooled; valid pixels V==1 only",
                "truth_cloud_mask": "M_pix = max over the 4 seasons of cloud_haze soft_mask M (per pixel)",
                "bins": "M <= 0.1 ; 0.1 < M <= 0.5 ; 0.5 < M <= 0.9 ; M > 0.9",
                "metric": "confusion matrix over pixels in bin -> forest_macro_f1, miou, per-class f1/iou (metrics_reference.summarize)",
            },
            "bins": b,
        }
        (outdir / "cloud_mask_binned_metrics.json").write_text(
            json.dumps(qa.to_jsonable(binned), ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8")


def orchestrate(workers: int):
    t0 = time.time()
    complete_path = C.CACHE_DIR / "OCM_CACHE_COMPLETE.json"
    if not complete_path.is_file():
        raise RuntimeError("OCM_CACHE_COMPLETE.json missing; run run_ocm_cache.py first")
    cache_complete = json.loads(complete_path.read_text(encoding="utf-8"))
    cache_sha = hashlib.sha256(complete_path.read_bytes()).hexdigest()
    if EVAL_META_DIR.exists():
        shutil.rmtree(EVAL_META_DIR)
    EVAL_META_DIR.mkdir(parents=True, exist_ok=True)
    log_dir = OUT / "logs"
    log_dir.mkdir(exist_ok=True)
    procs = []
    for k in range(workers):
        logf = (log_dir / f"eval_ocm_r_worker{k}.log").open("w")
        p = subprocess.Popen([sys.executable, str(Path(__file__).resolve()),
                              "--worker", str(k), "--num-workers", str(workers)],
                             stdout=logf, stderr=subprocess.STDOUT)
        procs.append((k, p, logf))
    rcs = []
    for k, p, logf in procs:
        rc = p.wait()
        logf.close()
        rcs.append(rc)
        print(f"[eval main] worker {k} exit {rc}", flush=True)
    if any(rc != 0 for rc in rcs):
        raise RuntimeError(f"eval worker failure: {rcs}")

    # load partials & merge
    states = []
    for k in range(workers):
        with (EVAL_META_DIR / f"worker_{k}.pkl").open("rb") as f:
            states.append(pickle.load(f))
    samples = sum(s["samples"] for s in states)
    if samples != 19661:
        raise RuntimeError(f"eval sample count mismatch: {samples}")

    for vi, (variant, keyname) in enumerate((("main", "main"), ("thick", "thick"))):
        merged = {}
        for mname in MODEL_NAMES:
            for skey in SKEYS:
                key = f"{mname}|{skey}"
                st = _empty_state()
                for s in states:
                    add_state(st, s[keyname][key])
                merged[(mname, skey)] = st
        bins_merged = {mname: sum(s["bins"][mname] for s in states) for mname in MODEL_NAMES}
        for mname, relw, gexp, sha in MODELS:
            p = OUT / relw
            ck_path_sha = file_sha256(p)
            # load checkpoint metadata once on CPU (small)
            ck = torch.load(p, map_location="cpu", weights_only=True)
            meta = {
                "name": mname, "checkpoint_sha256": ck_path_sha,
                "checkpoint_sha256_expected": sha, "group": ck["group"],
                "train_seed": ck["seed"], "training_provenance": qa.to_jsonable(ck["provenance"]),
                "ocm_cache_complete_sha256": cache_sha,
                "elapsed_seconds": None,
            }
            outdir = C.EVAL_DIR / mname if variant == "main" else C.EVAL_DIR / mname / "thick_only"
            acc_states = {k: merged[(mname, k)] for k in SKEYS}
            finalize_model_variant(meta, acc_states, bins_merged[mname], outdir, variant)
            print(f"[eval main] wrote {outdir}", flush=True)
    elapsed = time.time() - t0
    (EVAL_META_DIR / "eval_run_meta.json").write_text(json.dumps({
        "generated_utc": C.utcnow(), "elapsed_s": elapsed, "workers": workers,
        "samples": samples, "cache_complete_sha256": cache_sha,
        "worker_elapsed_s": {str(s["worker"]): s["elapsed_s"] for s in states},
        "mask_variants": ["main (class in {1,2})", "thick_only (class == 1)"],
    }, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"ok": True, "elapsed_s": elapsed, "samples": samples}), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", type=int, default=None)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    if args.worker is not None:
        worker_main(args.worker, args.num_workers)
    else:
        orchestrate(args.workers)


if __name__ == "__main__":
    main()
