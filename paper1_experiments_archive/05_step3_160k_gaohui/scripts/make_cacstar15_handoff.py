#!/usr/bin/env python3
"""Generate CACstar15 handoff receipt (stage1 + stage2 + eval + SCG)."""
import json
import hashlib
import datetime
from pathlib import Path

G = Path("/home/ubuntu/paper1-v72/step3_160k_gaohui")


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load(p):
    with open(p, encoding="utf-8") as f:
        return json.load(f)


rs = load(G / "train/CACstar15_v53_stage1/run_summary.json")
ft = load(G / "train/CACstar15_v53_ft/ft_summary.json")
ev = load(G / "eval/CACstar15_ep5/eval_summary.json")
scg = load(G / "scg/CACstar15_ep5/scg_interface_check.json")

ep25 = G / "train/CACstar15_v53_stage1/epoch_25.pt"
best = G / "train/CACstar15_v53_stage1/best.pt"
ep5 = G / "train/CACstar15_v53_ft/epoch_5.pt"
anchor = G / "train/A15/best.pt"

scenes = ev["forest_macro_f1_by_scene"]
ts = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

payload = {
    "model_id": "CACstar15",
    "owner": "高辉 (GPU-A, 184.73.81.241)",
    "timestamp_utc": ts,
    "seed": 20261115,
    "group": "CAC",
    "stage1": {
        "output_dir": str(G / "train/CACstar15_v53_stage1"),
        "epoch_25_pt": str(ep25),
        "epoch_25_pt_sha256": sha(ep25),
        "best_pt": str(best),
        "best_pt_sha256": sha(best),
        "selected_epoch": rs.get("selected_last3_epoch"),
        "last3_select_s0_scores": [
            {"epoch": s["epoch"], "s0_forest_macro_f1": s["s0_forest_macro_f1"]}
            for s in rs.get("last3_select_s0_scores", [])
        ],
        "global_step": rs.get("steps_completed"),
        "wall_seconds": rs.get("timing_seconds", {}).get("total_wall_s"),
        "peak_vram_allocated_mb": rs.get("peak_vram_allocated_mb"),
        "peak_vram_reserved_mb": rs.get("peak_vram_reserved_mb"),
        "training_completed": rs.get("training_completed"),
    },
    "stage2": {
        "output_dir": str(G / "train/CACstar15_v53_ft"),
        "init_ckpt": str(best),
        "init_ckpt_sha256": sha(best),
        "anchor_ckpt": str(anchor),
        "anchor_ckpt_sha256": sha(anchor),
        "anchor_epoch": 23,
        "selected_epoch": 5,
        "epoch_5_pt": str(ep5),
        "epoch_5_pt_sha256": sha(ep5),
        "global_step": ft["history"][-1]["global_step"],
        "wall_seconds": ft.get("elapsed_seconds"),
        "peak_vram_note": "train_anchored_160k.py does not instrument max_memory_allocated; observed nvidia-smi memory.used ~2713 MiB during FT",
        "recipe": {"epochs": 5, "lr": 5e-5, "lr_min": 1e-5, "alpha": 0.1, "lam": 1.0, "gamma": 0.5, "mu": 0.0},
    },
    "evaluation": {
        "split": ev["split"],
        "official_test_accessed": ev["official_test_accessed"],
        "samples": ev["samples"],
        "S0": scenes["S0"],
        "S1": scenes["S1"],
        "S2": scenes["S2"],
        "S3": scenes["S3"],
        "F_cloud": ev["F_cloud"],
        "alpha_op": ev["alpha_op"],
        "target_coverage": ev["target_coverage"],
        "eval_cloud_seeds": ev["eval_cloud_seeds"],
        "scg_mean_f1": scg["mean_forest_macro_f1_across_cloud_seeds"],
        "scg_blocks": scg["block_count"],
        "scg_passed": scg["passed"],
    },
    "provenance": {
        "cloud_haze_v2_sha256": "19b34161d244cd5c29e669d09a9b7f1e434d1cd7355f6edcad882312cccb81da",
        "train_manifest_sha256": "aa0adf990bd9f1fed917202e781b996ac98451fa9da7d9463dc51f5abe79270e",
        "monitor_val_manifest_sha256": "17119879c9bbc2975885c1f46a20334c1c6f90e6be0b7d284d350a39e212c2d8",
        "select_val_manifest_sha256": "9e9f41aa8b3777654bf44f20ea3abecd3e509706541ea4ed33e8caef7ed24ac3",
        "norm_stats_sha256": "bbe9370b99efc208be45b0b609eacc99093e1a6d633f2d8caeeb7e158023d6a0",
        "sampling": {
            "coverage": "U(0.20, 0.65)",
            "alpha_choices": [0.35, 0.6, 0.85],
            "granularity": "per_sample",
            "rand_cloud_v81": False,
        },
    },
    "split": "validation",
    "official_test_accessed": False,
}

out = G / "handoff/CACstar15_handoff.json"
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

s0 = scenes["S0"] * 100
s1 = scenes["S1"] * 100
s2 = scenes["S2"] * 100
s3 = scenes["S3"] * 100
fc = ev["F_cloud"] * 100
scg_f1 = scg["mean_forest_macro_f1_across_cloud_seeds"] * 100
blocks = scg["block_count"]
ep25_sha = payload["stage1"]["epoch_25_pt_sha256"]
best_sha = payload["stage1"]["best_pt_sha256"]
ep5_sha = payload["stage2"]["epoch_5_pt_sha256"]
anchor_sha = payload["stage2"]["anchor_ckpt_sha256"]
sel_ep = payload["stage1"]["selected_epoch"]

lines = [
    "# CAC*15（seed 20261115）交接单",
    "",
    "- 生成时间（UTC）：" + ts,
    "- stage1：`epoch_25.pt` SHA `" + ep25_sha + "`；`best.pt`（epoch " + str(sel_ep) + "）SHA `" + best_sha + "`",
    "- stage2：`epoch_5.pt` SHA `" + ep5_sha + "`；锚点 `A15/best.pt`（epoch 23）SHA `" + anchor_sha + "`",
    "- 评测（全量 val_19661）：S0 **" + f"{s0:.3f}" + "%**、S1 " + f"{s1:.3f}" + "%、S2 " + f"{s2:.3f}" + "%、S3 " + f"{s3:.3f}" + "%、F_cloud **" + f"{fc:.3f}" + "%**、SCG **" + f"{scg_f1:.3f}" + "%**（" + str(blocks) + " blocks）",
    "- 采样：cov U(0.20,0.65) + alpha {0.35,0.60,0.85}，粒度 per_sample；引擎 SHA `19b34161…`",
    "- `split=validation`，`official_test_accessed=false`",
    "",
]
md = G / "handoff/CACstar15_handoff.md"
md.write_text("\n".join(lines), encoding="utf-8")

print(json.dumps({
    "json": str(out),
    "md": str(md),
    "shas": {"ep25": ep25_sha, "best": best_sha, "ep5": ep5_sha, "anchor": anchor_sha},
}, indent=1))
