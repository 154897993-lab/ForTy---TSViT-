#!/usr/bin/env python3
"""Generate G14 handoff receipt (G group, 25 epochs, eval + SCG)."""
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


rs = load(G / "train/G14/run_summary.json")
ev = load(G / "eval/G14/eval_summary.json")
scg = load(G / "scg/G14/scg_interface_check.json")

best = G / "train/G14/best.pt"
ep25 = G / "train/G14/epoch_25.pt"
scenes = ev["forest_macro_f1_by_scene"]
ts = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

payload = {
    "model_id": "G14",
    "owner": "高辉 (GPU-A, 184.73.81.241)",
    "timestamp_utc": ts,
    "seed": 20261114,
    "group": "G",
    "recipe": "G group rectangular-erasing baseline (budget-matched, v7.2 §4.1); no cloud overlay",
    "weight": {
        "best_pt": str(best),
        "best_pt_sha256": sha(best),
        "epoch_25_pt": str(ep25),
        "epoch_25_pt_sha256": sha(ep25),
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
    },
    "split": "validation",
    "official_test_accessed": False,
}

out = G / "handoff/G14_handoff.json"
out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

s0 = scenes["S0"] * 100
fc = ev["F_cloud"] * 100
scg_f1 = scg["mean_forest_macro_f1_across_cloud_seeds"] * 100
lines = [
    "# G14（seed 20261114）交接单",
    "",
    "- 生成时间（UTC）：" + ts,
    "- 组/配方：G 组矩形擦除基线（预算匹配，v7.2 §4.1；无云叠加）",
    "- 训练：25 轮 / " + str(rs.get("steps_completed")) + " 步；墙钟 " + f"{rs.get('timing_seconds', {}).get('total_wall_s', 0):.1f}" + " s；峰值显存 " + str(rs.get("peak_vram_allocated_mb")) + " MB",
    "- 末三轮全量选模：" + "、".join(f"ep{s['epoch']} {s['s0_forest_macro_f1']*100:.3f}%" for s in rs.get("last3_select_s0_scores", [])) + "；选中 epoch **" + str(rs.get("selected_last3_epoch")) + "**",
    "- `best.pt` SHA-256 `" + payload["weight"]["best_pt_sha256"] + "`；`epoch_25.pt` SHA-256 `" + payload["weight"]["epoch_25_pt_sha256"] + "`",
    "- 全量评测（val_19661）：S0 **" + f"{s0:.3f}" + "%**、S1 " + f"{scenes['S1']*100:.3f}" + "%、S2 " + f"{scenes['S2']*100:.3f}" + "%、S3 " + f"{scenes['S3']*100:.3f}" + "%、F_cloud **" + f"{fc:.3f}" + "%**、SCG **" + f"{scg_f1:.3f}" + "%**（" + str(scg["block_count"]) + " blocks）",
    "- `split=validation`，`official_test_accessed=false`；引擎 SHA `19b34161…`",
    "",
]
md = G / "handoff/G14_handoff.md"
md.write_text("\n".join(lines), encoding="utf-8")

print(json.dumps({
    "json": str(out),
    "md": str(md),
    "best_sha": payload["weight"]["best_pt_sha256"],
    "ep25_sha": payload["weight"]["epoch_25_pt_sha256"],
}, indent=1))
