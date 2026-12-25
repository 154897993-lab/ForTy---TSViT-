#!/usr/bin/env python3
"""Local audits for EXTRA task 3 (A+CloudAug), task 4 (CAC* S1-S3 blocks) and
new full-F supplemental evals if present.  Pure CPU."""
from __future__ import annotations

import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

EXTRA = Path(__file__).resolve().parent.parent


def sha256(p):
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def jload(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def audit_cloudaug():
    out = {}
    tr = EXTRA / "train" / "A_CloudAug_s13"
    rs = jload(tr / "run_summary.json")
    best = tr / "best.pt"
    out["train"] = {
        "method": rs.get("method"), "group": rs.get("group"), "seed": rs.get("seed"),
        "epochs": rs.get("epochs"), "batch_size": rs.get("batch_size"),
        "steps_per_epoch": rs.get("steps_per_epoch"), "total_steps": rs.get("total_steps"),
        "selected_last3_epoch": rs.get("selected_last3_epoch"),
        "last3_select_s0_scores": rs.get("last3_select_s0_scores"),
        "elapsed_seconds": rs.get("elapsed_seconds"),
        "peak_vram_allocated_mb": rs.get("peak_vram_allocated_mb"),
        "peak_vram_reserved_mb": rs.get("peak_vram_reserved_mb"),
        "best_pt_sha256_recorded": rs.get("best_pt_sha256"),
        "best_pt_sha256_local": sha256(best),
        "best_sha_match": rs.get("best_pt_sha256") == sha256(best),
        "params": rs.get("params"),
        "provenance": {k: rs.get("provenance", {}).get(k) for k in
                       ("cloud_haze_v2_sha256", "norm_stats_sha256", "train_manifest_sha256",
                        "val_manifest_sha256", "method", "group", "selection_scope", "precision")},
        "split": rs.get("split"), "official_test_accessed": rs.get("official_test_accessed"),
    }
    ev = EXTRA / "eval_A_CloudAug_s13"
    es = jload(ev / "eval_summary.json")
    out["eval"] = {
        "headline": es.get("headline"), "planted_f1_by_scene": es.get("planted_f1_by_scene"),
        "checkpoint_sha256": es.get("checkpoint_sha256"),
        "checkpoint_sha_match": es.get("checkpoint_sha256") == sha256(best),
        "samples": es.get("samples"), "split": es.get("split"),
        "official_test_accessed": es.get("official_test_accessed"),
        "eval_batch_size": es.get("eval_batch_size"),
        "strict_fp32_tf32_disabled": es.get("strict_fp32_tf32_disabled"),
        "elapsed_seconds": es.get("elapsed_seconds"),
        "block_rows": sum(1 for _ in (ev / "block_confusions.csv").open(encoding="utf-8")) - 1,
        "scg_rows": sum(1 for _ in (ev / "scg_block_summary.csv").open(encoding="utf-8")) - 1,
    }
    (EXTRA / "A_CloudAug_training_eval_audit.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("== CloudAug training ==")
    print(json.dumps(out["train"], ensure_ascii=False, indent=2))
    print("== CloudAug eval ==")
    print(json.dumps(out["eval"], ensure_ascii=False, indent=2))


def audit_cac_blocks():
    base = EXTRA / "cacstar_s1s3_blocks"
    summ = jload(base / "summary.json")
    print("== CAC S1-S3 blocks ==")
    print("elapsed", summ.get("elapsed_seconds"), "models", list(summ["models"]))
    out = {"summary_elapsed": summ.get("elapsed_seconds"), "models": {}}
    for name in ("CACstar13", "CACstar14", "CACstar15"):
        d = base / "eval" / name
        bj = jload(d / "cloud_mask_binned_metrics.json")
        old = jload(EXTRA / "eval" / name / "cloud_mask_binned_metrics.json")
        diffs = []
        for b in old["bins"]:
            for m in ("forest_macro_f1", "miou"):
                diffs.append(abs(bj["bins"][b][m] - old["bins"][b][m]))
            for c in old["bins"][b]["f1"]:
                diffs.append(abs(bj["bins"][b]["f1"][c] - old["bins"][b]["f1"][c]))
        # block rows and sums
        rows = list(csv.DictReader((d / "block_confusions.csv").open(encoding="utf-8")))
        scene_keys = sorted({(r["scene"], r["cloud_seed"]) for r in rows})
        block_ids_by_scene = defaultdict(set)
        total_by_scene = defaultdict(int)
        for r in rows:
            key = (r["scene"], r["cloud_seed"])
            block_ids_by_scene[key].add(r["block_id"])
            cm = np.asarray(json.loads(r["confusion"]), dtype=np.int64)
            total_by_scene[key] += int(cm.sum())
        # compare to metrics_by_scene valid_pixels
        mrows = list(csv.DictReader((d / "metrics_by_scene.csv").open(encoding="utf-8")))
        pix_ok = True
        for r in mrows:
            key = (r["scene"], r["cloud_seed"])
            if int(r["valid_pixels"]) != total_by_scene[key]:
                pix_ok = False
        blocks_ok = all(len(v) == 1663 for v in block_ids_by_scene.values())
        out["models"][name] = {
            "headline_s1s3": summ["models"][name]["headline"],
            "binned_abs_max_diff_vs_task1": float(max(diffs)),
            "block_rows": len(rows),
            "scene_keys": len(scene_keys),
            "blocks_per_scene_ok": blocks_ok,
            "sum_confusion_equals_valid_pixels": pix_ok,
            "block_rows_expected": 9 * 1663,
        }
        print(name, json.dumps(out["models"][name], ensure_ascii=False))
    # mean headline over seeds
    means = {}
    for k in ("S1", "S2", "S3", "F_cloud"):
        vals = [summ["models"][n]["headline"][k] for n in ("CACstar13", "CACstar14", "CACstar15")]
        means[k] = float(np.mean(vals))
    out["mean_headline_pct"] = {k: 100 * v for k, v in means.items()}
    print("CAC mean headline pct", out["mean_headline_pct"])
    (EXTRA / "CACstar_S1S3_blocks_audit.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def audit_fullf_if_present():
    fx = EXTRA / "fullf_eval"
    if not fx.is_dir():
        return
    rows = []
    for d in sorted(fx.iterdir()):
        es = d / "eval_summary.json"
        if es.is_file():
            s = jload(es)
            rows.append({"name": d.name, "headline": s.get("headline"),
                         "planted": s.get("planted_f1_by_scene"),
                         "checkpoint_sha256": s.get("checkpoint_sha256")})
    if rows:
        (EXTRA / "fullf_eval_summary.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print("fullf_eval done models:", [r["name"] for r in rows])


if __name__ == "__main__":
    audit_cloudaug()
    audit_cac_blocks()
    audit_fullf_if_present()
