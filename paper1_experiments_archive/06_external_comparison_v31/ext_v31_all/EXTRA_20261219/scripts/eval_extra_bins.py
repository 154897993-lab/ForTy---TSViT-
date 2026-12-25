#!/usr/bin/env python3
"""Extra 2026-12-19 task 1: cloud-mask four-bin evaluation for frozen 160k
A13-15, CAC*13-15 and G13-15 weights on val_19661 (pure inference).

All nine checkpoints share the same ForestUNet (40->8) forward graph, so the
validation batches and synthetic cloud scenes are generated once per batch and
reused across all nine models.  For each model we accumulate the exact four-bin
confusion matrices defined in v3.1 (S1+S2+S3 x 3 EVAL_CLOUD_SEEDS pooled,
V==1, M_pix = max over 4 seasons soft mask).  G13 additionally accumulates the
full F evaluation (S0 + S1-S3 x3 + SCG x3, block_confusions, scg_block_summary)
so the validation table can include G n=3 seeds.

Strict fp32, TF32 off, eval_batch_size=8, pin_memory=False.  Nothing is written
to any historical directory; outputs go under --out-root (default NVMe dir).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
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
DATA_ROOT = OUT / "data"  # validation tars are at OUT/data/validation
NORM_PATH = OLD / "data" / "manifests" / "norm_stats.json"
MANIFEST_PATH = OLD / "data" / "manifests" / "validation_manifest.csv"
NORM_SHA = "bbe9370b99efc208be45b0b609eacc99093e1a6d633f2d8caeeb7e158023d6a0"
MANIFEST_SHA = "9e9f41aa8b3777654bf44f20ea3abecd3e509706541ea4ed33e8caef7ed24ac3"
CLOUD_SHA = "19b34161d244cd5c29e669d09a9b7f1e434d1cd7355f6edcad882312cccb81da"
VAL_SAMPLES = 19661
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

MODELS = [
    ("A13", OLD / "weights/A13/best.pt",
     "85b61bb95665ae3a33ca4a67eb93a98fffc55611cbed0e9ac8061b642a100098", "A"),
    ("A14", OLD / "weights/A14/best.pt",
     "ab4985d937aa743f9309ef115526c1e0c42298a60a65babbdab1c04eec7a61f2", "A"),
    ("A15", OLD / "weights/A15/best.pt",
     "aa2c6d74cbfce9045035f0067aed244a20e20275c40e069dcd6654bad323c54d", "A"),
    ("CACstar13", OLD / "weights/CACstar13/epoch_5.pt",
     "178b0f9de2708bd98949b9c8153018b4b2278cdcdbdb969220e4c8adeb0d2e85", "CAC"),
    ("CACstar14", OLD / "weights/CACstar14/epoch_5.pt",
     "a9d51b2538601b5b73b4153eebf1d9a39ec491d5f783d1dab3d7e5db4fda4678", "CAC"),
    ("CACstar15", OLD / "weights/CACstar15/epoch_5.pt",
     "cfd4e280d9a08eb750480785df4c4463b6419f1d7b9c2598aa3dc22d9bf360e7", "CAC"),
    ("G13", OUT / "EXTRA_20261219/weights/G13/best.pt",
     "8883df593dca09d7a83a3b2d9c07f8c62d156b6e69936ef55351c7bc8932a21c", "G"),
    ("G14", OUT / "EXTRA_20261219/weights/G14/best.pt",
     "1a50c5aea857c5a762ea0322a79211bf431c243f378c8f096d1b0d92392a92ee", "G"),
    ("G15", OUT / "EXTRA_20261219/weights/G15/best.pt",
     "0ee4405aa7231d5252a1f6923e10f7766eddf2ab40edea17202dc0b964fc7480", "G"),
]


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
                   "forest_macro_f1": scores["forest_macro_f1"],
                   "macro_f1": scores["macro_f1"], "miou": scores["miou"],
                   "valid_pixels": int(matrix.sum()),
                   "confusion": json.dumps(matrix.tolist())}
            for i, name in enumerate(CLASS_NAMES, 1):
                row[f"f1_{name}"] = scores["f1"][i - 1]
                row[f"support_{name}"] = int(scores["support"][i - 1])
            rows.append(row)
    return rows


def bin_update(bins, pred, lab, val, mpix):
    """Vectorized update of 4 bin confusion matrices for one model/scene batch."""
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


def write_binned(outdir, name, bins, meta):
    outdir.mkdir(parents=True, exist_ok=True)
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
    payload = {
        "model": name, "variant": "standard", "split": "validation",
        "official_test_accessed": False, "test_20148_accessed": False,
        "pastis_test_accessed": False,
        "checkpoint_path": str(meta["path"]), "checkpoint_sha256": meta["sha"],
        "group": meta["group"], "train_seed": meta["seed"], "epoch": meta["epoch"],
        "definition": {
            "scope": "S1+S2+S3 x 3 EVAL_CLOUD_SEEDS pooled; valid pixels V==1 only",
            "truth_cloud_mask": "M_pix = max over the 4 seasons of cloud_haze soft_mask M (per pixel)",
            "bins": "M <= 0.1 ; 0.1 < M <= 0.5 ; 0.5 < M <= 0.9 ; M > 0.9",
            "metric": "confusion matrix over pixels in bin -> forest_macro_f1, miou, per-class f1/iou (metrics_reference.summarize)",
        },
        "bins": b,
    }
    (outdir / "cloud_mask_binned_metrics.json").write_text(
        json.dumps(to_jsonable(payload), ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8")


def write_g13_full(outdir, meta, acc, elapsed, n_steps):
    SKEYS = [C.scenario_key(sc, sd) for sc, sd in C.EVAL_SCENARIOS]
    scores = {k: acc[k].report() for k in SKEYS}
    headline, planted = summarize_scenes(scores)
    payload = {
        "generator": "ForTy-v72-standard-F-eval",
        "method": "Standard single-forward full F evaluation (G13)",
        "variant": "standard",
        "split": "validation", "official_test_accessed": False, "test_20148_accessed": False,
        "pastis_test_accessed": False,
        "val_manifest_sha256": MANIFEST_SHA,
        "norm_stats_sha256": NORM_SHA, "cloud_haze_v2_sha256": CLOUD_SHA,
        "checkpoint_path": str(meta["path"]), "checkpoint_sha256": meta["sha"],
        "checkpoint_group": meta["group"], "checkpoint_seed": meta["seed"],
        "checkpoint_epoch": meta["epoch"], "checkpoint_global_step": meta.get("global_step"),
        "epoch": meta["epoch"], "group": meta["group"], "train_seed": meta["seed"],
        "training_provenance": meta.get("provenance"),
        "strict_fp32_tf32_disabled": True, "eval_batch_size": BATCH,
        "samples": VAL_SAMPLES, "eval_cloud_seeds": list(C.EVAL_CLOUD_SEEDS),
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
        "steps": n_steps,
    }
    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / "eval_summary.json").write_text(
        json.dumps(to_jsonable(payload), ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8")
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
    L = [f"# G13 标准 F 全量评测报告（Q01f 重跑验证）", "",
         f"- 生成时间（UTC）：{utcnow()}；checkpoint `{meta['path']}`",
         f"- checkpoint SHA-256：`{meta['sha']}`；group={meta['group']} seed={meta['seed']} epoch={meta['epoch']}",
         "- 合规：`split=validation`、`official_test_accessed=false`、`test_20148_accessed=false`",
         "", "| 指标 | S0 | S1 | S2 | S3 | F_cloud | SCG |", "|---|---:|---:|---:|---:|---:|---:|",
         "| forest macro F1 (%) | " + " | ".join(f"{100*headline[k]:.4f}" for k in ("S0", "S1", "S2", "S3", "F_cloud", "SCG")) + " |",
         "| planted F1 (%) | " + " | ".join(f"{100*planted[k]:.4f}" for k in ("S0", "S1", "S2", "S3", "F_cloud", "SCG")) + " |",
         "", f"- 耗时 {elapsed:.1f}s；block_confusions 21,619 行、scg_block_summary 4,989 行"]
    (outdir / "eval_summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-root", type=Path,
                    default=Path("/opt/dlami/nvme/ext_v31_all/EXTRA_20261219"))
    ap.add_argument("--limit-batches", type=int, default=0)
    args = ap.parse_args()
    out_root = args.out_root
    out_root.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    if file_sha256(NORM_PATH) != NORM_SHA:
        raise ValueError("norm stats sha mismatch")
    if file_sha256(MANIFEST_PATH) != MANIFEST_SHA:
        raise ValueError("validation manifest sha mismatch")
    cloud_sha = cloud.source_sha256()
    if cloud_sha != CLOUD_SHA:
        raise ValueError("cloud_haze_v2 sha mismatch")
    norm = NormStats.from_json(NORM_PATH, expected_sha256=NORM_SHA)
    rows = C.load_manifest()
    if len(rows) != VAL_SAMPLES or any(r["split"] != "validation" for r in rows):
        raise ValueError("unexpected validation manifest")

    # Load and verify all nine frozen checkpoints.
    nets = {}
    metas = {}
    for name, path, expected_sha, expected_group in MODELS:
        if not path.is_file():
            raise FileNotFoundError(path)
        got = file_sha256(path)
        if got != expected_sha:
            raise ValueError(f"{name} checkpoint sha mismatch: {got} != {expected_sha}")
        net, ck = load_checkpoint(path, norm.sha256, group=expected_group)
        net = net.to(device).eval()
        nets[name] = net
        metas[name] = {
            "path": str(path), "sha": got, "group": ck.get("group"), "seed": ck.get("seed"),
            "epoch": ck.get("epoch"), "global_step": ck.get("global_step"),
            "provenance": to_jsonable(ck.get("provenance")),
        }
        print(f"[load] {name} group={ck.get('group')} seed={ck.get('seed')} epoch={ck.get('epoch')} sha={got[:12]}", flush=True)

    names = [m[0] for m in MODELS]
    bins = {name: np.zeros((4, 9, 9), dtype=np.int64) for name in names}
    SKEYS = [C.scenario_key(sc, sd) for sc, sd in C.EVAL_SCENARIOS]
    g13_acc = {k: Metrics() for k in SKEYS}
    add_cloud, scg_ver = scgmod.load_scg()
    tar_cache = TarCache()
    t0 = time.time()
    torch.cuda.reset_peak_memory_stats()
    all_batches = [rows[i:i + BATCH] for i in range(0, len(rows), BATCH)]
    if args.limit_batches > 0:
        all_batches = all_batches[:args.limit_batches]
    n_steps = 0
    g13_i = names.index("G13")

    for bi, br in enumerate(all_batches):
        dat = []
        for r in br:
            raw = tar_cache.read(r["shard_idx"], r["archive_member"])
            dat.append((r, C.parse_npz_bytes(raw, r, verify=True)))
        labels = np.stack([d["labels"] for _, d in dat]).astype(np.int64)
        valid = np.stack([d["valid"] for _, d in dat]).astype(bool)
        blocks = [r["block_id"] for r, _ in dat]
        # S0 only needed for G13 full-F
        z0 = np.stack([norm.standardize_with_obs_mask(d["x_clean"], d["obs"]) for _, d in dat]).astype(np.float32)
        x0 = flatten_s2(torch.as_tensor(z0)).to(device)
        logits0 = nets["G13"](x0)
        if not bool(torch.isfinite(logits0).all()):
            raise RuntimeError("non-finite G13 S0 logits")
        pred0, conf0 = prediction_arrays(logits0)
        for i in range(len(dat)):
            g13_acc["S0"].add(pred0[i], labels[i], valid[i], conf0[i], blocks[i])
        n_steps += 1

        for seed in C.EVAL_CLOUD_SEEDS:
            seed = int(seed)
            fused = [C.eval_scenes_for_seed(d["x_clean"], r["sid"], seed, d["obs"]) for r, d in dat]
            for scene in ("S1", "S2", "S3"):
                skey = C.scenario_key(scene, seed)
                z = np.stack([norm.standardize_with_obs_mask(fused[i][scene][0], dat[i][1]["obs"])
                              for i in range(len(dat))]).astype(np.float32)
                mpix = np.stack([np.asarray(fused[i][scene][1], dtype=np.float32).max(axis=0)
                                 for i in range(len(dat))])
                x = flatten_s2(torch.as_tensor(z)).to(device)
                for name in names:
                    logits = nets[name](x)
                    if not bool(torch.isfinite(logits).all()):
                        raise RuntimeError(f"non-finite {name} {skey} logits")
                    if name == "G13":
                        pred, conf = prediction_arrays(logits)
                        for i in range(len(dat)):
                            g13_acc[skey].add(pred[i], labels[i], valid[i], conf[i], blocks[i])
                    else:
                        pred = (logits.argmax(dim=1).cpu().numpy() + 1).astype(np.int16)
                    bin_update(bins[name], pred, labels, valid, mpix)
                n_steps += 1
            del fused
            # SCG only needed for G13 full-F
            y_list = []
            for r, d in dat:
                y, _s, _m = scgmod.scg_view(add_cloud, d["x_clean"], d["obs"], r["sid"], seed)
                y_list.append(y)
            z = np.stack([norm.standardize_with_obs_mask(y_list[i], dat[i][1]["obs"])
                          for i in range(len(dat))]).astype(np.float32)
            x = flatten_s2(torch.as_tensor(z)).to(device)
            logits = nets["G13"](x)
            if not bool(torch.isfinite(logits).all()):
                raise RuntimeError(f"non-finite G13 SCG:{seed} logits")
            pred, conf = prediction_arrays(logits)
            skey = C.scenario_key("SCG", seed)
            for i in range(len(dat)):
                g13_acc[skey].add(pred[i], labels[i], valid[i], conf[i], blocks[i])
            n_steps += 1
            del y_list

        if (bi + 1) % 16 == 0 or bi + 1 == len(all_batches):
            print(f"[q01f bins] batches {bi+1}/{len(all_batches)} elapsed={time.time()-t0:.1f}s", flush=True)
    tar_cache.close()
    elapsed = time.time() - t0

    if args.limit_batches > 0:
        smoke = out_root / "smoke_summary.json"
        smoke.write_text(json.dumps({
            "limit_batches": args.limit_batches, "samples": sum(len(b) for b in all_batches),
            "elapsed_s": elapsed, "bins_sum": {n: int(bins[n].sum()) for n in names},
            "per_batch_s": elapsed / len(all_batches),
        }, indent=2) + "\n", encoding="utf-8")
        print("SMOKE_DONE", json.dumps({"elapsed": elapsed, "batches": len(all_batches)}), flush=True)
        return

    # Write binned JSONs for all nine models; full-F files for G13.
    for name in names:
        outdir = out_root / "eval" / name
        write_binned(outdir, name, bins[name], metas[name])
    write_g13_full(out_root / "eval" / "G13", metas["G13"], g13_acc, elapsed, n_steps)
    summary = {
        "generated_utc": utcnow(), "task": "EXTRA_20261219 cloud-bin pure inference",
        "split": "validation", "official_test_accessed": False, "test_20148_accessed": False,
        "val_manifest_sha256": MANIFEST_SHA, "norm_stats_sha256": NORM_SHA,
        "cloud_haze_v2_sha256": cloud_sha, "samples": VAL_SAMPLES, "eval_batch_size": BATCH,
        "elapsed_seconds": elapsed, "peak_vram_allocated_mb": float(torch.cuda.max_memory_allocated() / 2 ** 20),
        "peak_vram_reserved_mb": float(torch.cuda.max_memory_reserved() / 2 ** 20),
        "models": {n: metas[n] for n in names},
        "bins": {n: {b: float(summarize(bins[n][i])["forest_macro_f1"]) for i, b in enumerate(BINS)}
                 for n in names},
    }
    (out_root / "extra_bins_summary.json").write_text(
        json.dumps(to_jsonable(summary), ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8")
    print("EXTRA_BINS_DONE " + json.dumps({"elapsed": elapsed, "bins": summary["bins"]}), flush=True)


if __name__ == "__main__":
    main()
