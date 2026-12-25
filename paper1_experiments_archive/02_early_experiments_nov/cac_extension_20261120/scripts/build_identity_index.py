#!/usr/bin/env python3
"""Build the CAC comparison identity index for A, B_ind 30% and B_ind 50%."""
from __future__ import annotations

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "evidence" / "identity"
B = "/root/autodl-tmp/paper1_forty_unet/results"
SCOPES = {
    "A": ("P2_PRE3000_ATOMIC10_PROVISIONAL_20261118",
          "1e48b94ab5ed486e12f411cefee1a784b396f1cbd6a4524ec07ef264217e6118",
          "a3d5ce86ad82b22a5583867105c3093c76c16b2f9df54e7c01a883555099607a"),
    "B_ind_50pct": ("P2_PRE3000_ATOMIC10_PROVISIONAL_20261118",
                    "1e48b94ab5ed486e12f411cefee1a784b396f1cbd6a4524ec07ef264217e6118",
                    "a3d5ce86ad82b22a5583867105c3093c76c16b2f9df54e7c01a883555099607a"),
    "B_ind_30pct": ("P2_PRE3000_MAINB_RETRY_20261119_V1",
                    "ca4ef525b4841ca146b1de76d223a6a7ef3544685fa8d36b8d8bbaa50bd809f6",
                    "0df6fdce67a1d9ee561c94eb3f62a5186c211d926dc8b1d67593bd2966439a81"),
}
A_SNAP = {
    20261113: "/root/autodl-tmp/paper1_forty_unet/contracts/P2_formal_eval_20261118_v2/checkpoint_snapshots/A_seed20261113/best.pt",
    20261114: "/root/autodl-tmp/paper1_forty_unet/ruan_delivery_20261117/s3_supplement17_20261118_v1/checkpoint_snapshots/A_seed20261114/best.pt",
    20261115: "/root/autodl-tmp/paper1_forty_unet/ruan_delivery_20261117/s3_supplement17_20261118_v1/checkpoint_snapshots/A_seed20261115/best.pt",
}
A_SHA = {
    20261113: "ec4a70e38343d2ee8d3f6e5d71e2d713e1a8ea40f888b5875215da586eb3372a",
    20261114: "fddea422219df82b8fee760f9aea4e492329a928bfcbd133b9071458e804d0bb",
    20261115: "f5dc99eeddb915cd9a694c76ae5efd02057bfe1a81c75f3518ec5070790e8cea",
}
A_EVAL = {
    20261113: ("P2_formal_validation_20261118_v1", "P2_formal_validation_20261118_v1"),
    20261114: ("P2_formal_validation_supplement17_20261118_v1", "P2_formal_validation_supplement17_20261118_v1"),
    20261115: ("P2_formal_validation_supplement17_20261118_v1", "P2_formal_validation_supplement17_20261118_v1"),
}
B50_ROOTS = {
    20261113: "P2_core_atomic10_20261118_v1",
    20261114: "P2_core_s20261114_atomic10_20261118_v1",
    20261115: "P2_core_s20261115_atomic10_20261118_v1",
}
B50_SHA = {
    20261113: "d7d45c3258e0b0ea0607ff84b3501efa4847e8a3e29ea7ac33f91bb89977001c",
    20261114: "b2ed5d13c6c053fb9ad98374525778917f0815a8a0fa5701c6f44aa5f6eb6cf8",
    20261115: "ad3b70f2da952c10ce70f0c28676e9103d792a6258b7393e809048d912fce312",
}
B50_EVAL = {
    20261113: "P2_formal_validation_20261118_v1",
    20261114: "P2_formal_validation_supplement17_20261118_v1",
    20261115: "P2_formal_validation_supplement17_20261118_v1",
}
B30_SHA = {
    20261113: "8db8a942277d39695211a26db47b4a74397e0cdcf1b8047f65d03b7872b693a0",
    20261114: "e9b2ad3f13c383e567f7373c78d7d6da7e9e15fe8a9b03781c18cbb48c6883bd",
    20261115: "e55fb9be5ae532bc3d009289a5746c6000968d475c871ce16e994e085e919b1a",
}

rows = []
for role, group, seeds in (("A", "A", (20261113, 20261114, 20261115)),
                           ("B_ind_30pct", "B_ind", (20261113, 20261114, 20261115)),
                           ("B_ind_50pct", "B_ind", (20261113, 20261114, 20261115))):
    scope, protocol, runtime = SCOPES[role]
    for seed in seeds:
        if role == "A":
            path = A_SNAP[seed]
            checkpoint = A_SHA[seed]
            main_dir = f"{B}/{A_EVAL[seed][0]}/main_four_scenes/A_seed{seed}"
            derived_dir = f"{B}/{A_EVAL[seed][1]}/derived_scenes/A_seed{seed}"
            status = "available"
        elif role == "B_ind_50pct":
            path = f"{B}/{B50_ROOTS[seed]}/B_ind_seed{seed}/best.pt"
            checkpoint = B50_SHA[seed]
            main_dir = f"{B}/{B50_EVAL[seed]}/main_four_scenes/B_ind_seed{seed}"
            derived_dir = f"{B}/{B50_EVAL[seed]}/derived_scenes/B_ind_seed{seed}"
            status = "available"
        else:
            path = f"{B}/mainB_retry_20261119_v1/train/B_ind_seed{seed}/best.pt"
            checkpoint = B30_SHA[seed]
            main_dir = None
            derived_dir = None
            status = "pending_ruan_uniform_evaluation"
        rows.append({
            "role": role,
            "group": group,
            "seed": seed,
            "scope": scope,
            "protocol_sha256": protocol,
            "runtime_protocol_sha256": runtime,
            "checkpoint_path": path,
            "checkpoint_sha256": checkpoint,
            "eval_status": status,
            "main_eval_dir": main_dir,
            "derived_eval_dir": derived_dir,
            "main_predictions": 2000 if main_dir else None,
            "derived_predictions": 7000 if derived_dir else None,
            "eval_contract_main_sha256": "1ac97baa8e5e6884ddfbc7be05be85989cfd8f2bf00bde59a5af5dfb8f126840" if main_dir else None,
            "eval_contract_derived_sha256": "57d14a8660a6b2302fd59b84fd813bc93423c738721ede23740c10a5bfecc418" if main_dir else None,
            "eval_contract_dir": "/root/autodl-tmp/paper1_forty_unet/contracts/P2_formal_eval_20261118_v2" if main_dir else None,
            "note": "read-only comparator; never retrained",
        })

OUT.mkdir(parents=True, exist_ok=True)
csv_path = ROOT / "04_身份索引_CAC对照_20261120.csv"
with csv_path.open("w", encoding="utf-8-sig", newline="") as stream:
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
json_path = ROOT / "04_身份索引_CAC对照_20261120.json"
json_path.write_text(json.dumps({
    "date": "2026-11-20",
    "note": "A is the main gate baseline; B_ind 30% is the confirmatory evolution comparator; B_ind 50% is the first-round ablation comparator. None are retrained.",
    "rows": rows,
}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
print(json.dumps({"csv": str(csv_path), "rows": len(rows)}, ensure_ascii=False))
