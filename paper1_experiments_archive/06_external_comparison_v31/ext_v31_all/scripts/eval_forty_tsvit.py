#!/usr/bin/env python3
"""Standard full F evaluation for TSViT checkpoints (E08 TSViT-DualSup / E09 TSViT-CAC-LN).

Mirrors eval_forty_standard.py exactly: S0 / S1-S3 x3 seeds / SCG x3 seeds, truth-mask
binned metrics, block_confusions.csv (21,619 rows), scg_block_summary.csv (4,989 rows),
strict float32 with TF32 disabled, eval_batch_size=8, single forward per tile."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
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
NORM_PATH = OLD / "data" / "manifests" / "norm_stats.json"
NORM_SHA = "bbe9370b99efc208be45b0b609eacc99093e1a6d633f2d8caeeb7e158023d6a0"
CLOUD_SHA = "19b34161d244cd5c29e669d09a9b7f1e434d1cd7355f6edcad882312cccb81da"
OFFICIAL_COMMIT = "53e655936be088522ec419b3ead38684c20ae1ec"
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
from forty_adapter import CLASS_NAMES  # noqa: E402
from tsvit_adapter import TSViTSeasonDense, official_commit  # noqa: E402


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


def load_tsvit_checkpoint(path, expected_group):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    if ck.get("format_version") != "tsvit_v1":
        raise ValueError(f"unexpected checkpoint format {ck.get('format_version')}")
    mc = ck.get("model_config") or {}
    if int(mc.get("patch_size", -1)) != 8:
        raise ValueError(f"TSViT checkpoint patch_size must be 8, got {mc.get('patch_size')}")
    if expected_group is not None and ck.get("group") != expected_group:
        raise ValueError(f"checkpoint group {ck.get('group')!r} != expected {expected_group!r}")
    if str(ck.get("provenance", {}).get("official_commit")) != OFFICIAL_COMMIT:
        raise ValueError("checkpoint official_commit mismatch")
    model = TSViTSeasonDense(
        patch_size=int(mc["patch_size"]), img_res=int(mc["img_res"]), num_classes=int(mc["num_classes"]),
        num_frames=int(mc["max_seq_len"]), num_channels=int(mc["num_channels"]), dim=int(mc["dim"]),
        temporal_depth=int(mc["temporal_depth"]), spatial_depth=int(mc["spatial_depth"]),
        heads=int(mc["heads"]), dim_head=int(mc["dim_head"]), mlp_dim=int(mc["mlp_dim"]),
        dropout=float(mc["dropout"]), emb_dropout=float(mc["emb_dropout"]), pool=str(mc["pool"]),
    )
    model.load_state_dict(ck["state_dict"], strict=True)
    return model, ck


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--expected-group", default=None)
    args = ap.parse_args()
    outdir = args.out_dir
    outdir.mkdir(parents=True, exist_ok=True)
    norm = NormStats.from_json(NORM_PATH, expected_sha256=NORM_SHA)
    cloud_sha = cloud.source_sha256()
    if cloud_sha != CLOUD_SHA:
        raise ValueError("cloud_haze_v2 sha mismatch")
    official = official_commit()
    if official != OFFICIAL_COMMIT:
        raise ValueError(f"official commit mismatch {official}")
    net, ck = load_tsvit_checkpoint(args.checkpoint, args.expected_group)
    net = net.to(torch.device("cuda")).eval()
    rows = C.load_manifest()
    if len(rows) != 19661 or any(r["split"] != "validation" for r in rows):
        raise ValueError("unexpected validation manifest")
    all_batches = [rows[i:i + BATCH] for i in range(0, len(rows), BATCH)]
    SKEYS = [C.scenario_key(sc, sd) for sc, sd in C.EVAL_SCENARIOS]
    acc = {k: Metrics() for k in SKEYS}
    bins = np.zeros((4, 9, 9), dtype=np.int64)
    add_cloud, scg_ver = scgmod.load_scg()
    tar_cache = TarCache()
    device = torch.device("cuda")
    t0 = time.time()
    torch.cuda.reset_peak_memory_stats()
    n_steps = 0

    @torch.no_grad()
    def run_scene(skey, z_list, labels, valid, blocks, mpix_list=None, collect_bins=False):
        nonlocal n_steps
        z = np.stack(z_list).astype(np.float32)  # [B,4,128,128,10]
        x = torch.as_tensor(z).to(device).permute(0, 1, 4, 2, 3).contiguous()  # [B,4,10,128,128]
        if tuple(x.shape) != (len(z_list), 4, 10, 128, 128):
            raise RuntimeError(f"unexpected TSViT eval input shape {tuple(x.shape)}")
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
        n_steps += 1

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
            print(f"[tsvit eval {args.name}] batches {bi+1}/{len(all_batches)} elapsed={time.time()-t0:.1f}s", flush=True)
    tar_cache.close()
    elapsed = time.time() - t0
    for k in SKEYS:
        if len(acc[k].blocks) != 1663:
            raise ValueError(f"{k}: blocks {len(acc[k].blocks)} != 1663")
    scores = {k: acc[k].report() for k in SKEYS}
    headline, planted = summarize_scenes(scores)
    payload = {
        "generator": "ForTy-v72-standard-F-eval-tsvit",
        "method": f"Standard single-forward full F evaluation (TSViT, {args.name})",
        "variant": "standard",
        "split": "validation", "official_test_accessed": False, "test_20148_accessed": False,
        "pastis_test_accessed": False,
        "val_manifest_sha256": file_sha256(C.VAL_MANIFEST),
        "norm_stats_sha256": NORM_SHA, "cloud_haze_v2_sha256": cloud_sha,
        "model": "TSViTSeasonDense", "official_commit": official, "patch_size": 8,
        "checkpoint_path": str(args.checkpoint), "checkpoint_sha256": file_sha256(args.checkpoint),
        "checkpoint_group": ck.get("group"), "checkpoint_seed": ck.get("seed"),
        "checkpoint_epoch": ck.get("epoch"), "checkpoint_global_step": ck.get("global_step"),
        "epoch": ck.get("epoch"), "group": ck.get("group"), "train_seed": ck.get("seed"),
        "training_provenance": to_jsonable(ck.get("provenance")),
        "strict_fp32_tf32_disabled": True, "eval_precision": "float32", "eval_batch_size": BATCH,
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
        "peak_vram_allocated_mb": float(torch.cuda.max_memory_allocated() / 2 ** 20),
        "peak_vram_reserved_mb": float(torch.cuda.max_memory_reserved() / 2 ** 20),
        "steps": n_steps,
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
    block_rows = 0
    with (outdir / "block_confusions.csv").open("w", newline="", encoding="utf-8") as stream:
        w = csv.writer(stream)
        w.writerow(("scene", "cloud_seed", "block_id", "confusion"))
        for scene, seed in C.EVAL_SCENARIOS:
            m = acc[C.scenario_key(scene, seed)]
            for block, cm in sorted(m.blocks.items()):
                w.writerow((scene, "" if seed is None else seed, block, json.dumps(cm.tolist())))
                block_rows += 1
    if block_rows != 21619:
        raise ValueError(f"block_confusions rows {block_rows} != 21619")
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
        "model": args.name, "variant": "standard", "split": "validation",
        "official_test_accessed": False, "test_20148_accessed": False, "pastis_test_accessed": False,
        "definition": {
            "scope": "S1+S2+S3 x 3 EVAL_CLOUD_SEEDS pooled; valid pixels V==1 only",
            "truth_cloud_mask": "M_pix = max over the 4 seasons of cloud_haze soft_mask M (per pixel)",
            "bins": "M <= 0.1 ; 0.1 < M <= 0.5 ; 0.5 < M <= 0.9 ; M > 0.9",
            "metric": "confusion matrix -> forest_macro_f1, miou, per-class f1/iou",
        },
        "bins": binned,
    }), ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    L = [f"# {args.name} 标准 F 全量评测报告（TSViT）", "",
         f"- 生成时间（UTC）：{utcnow()}；checkpoint `{args.checkpoint}`",
         f"- checkpoint SHA-256：`{payload['checkpoint_sha256']}`；group={ck.get('group')} seed={ck.get('seed')} epoch={ck.get('epoch')}",
         "- 合规：`split=validation`、`official_test_accessed=false`、`test_20148_accessed=false`、`pastis_test_accessed=false`",
         "- 推理：TSViTSeasonDense（patch=8，逐像素解包），单次前向，严格 float32（TF32 关闭），eval_batch_size=8",
         "",
         "| 指标 | S0 | S1 | S2 | S3 | F_cloud | SCG |", "|---|---:|---:|---:|---:|---:|---:|",
         "| forest macro F1 (%) | " + " | ".join(f"{100*headline[k]:.3f}" for k in ("S0", "S1", "S2", "S3", "F_cloud", "SCG")) + " |",
         "| planted F1 (%) | " + " | ".join(f"{100*planted[k]:.3f}" for k in ("S0", "S1", "S2", "S3", "F_cloud", "SCG")) + " |",
         "",
         f"- 耗时 {elapsed:.1f}s；峰值显存 {payload['peak_vram_allocated_mb']:.1f}/{payload['peak_vram_reserved_mb']:.1f} MB；"
         f"block_confusions {block_rows} 行、scg_block_summary {len(scg_rows)} 行、bins 4 档"]
    (outdir / "eval_summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("TSVIT_EVAL_DONE " + json.dumps({"name": args.name, "headline": {k: round(100*v, 3) for k, v in headline.items()},
                                          "elapsed": elapsed}), flush=True)


if __name__ == "__main__":
    main()
