#!/usr/bin/env python3
"""Build the final CAC comparison identity index (CAC, A, B_ind 30%, B_ind 50%)."""
from __future__ import annotations

import csv
import datetime as dt
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OLD = ROOT / "04_身份索引_CAC对照_20261120.json"
OUT_JSON = ROOT / "12_最终身份索引_CAC对照_20261121.json"
OUT_CSV = ROOT / "12_最终身份索引_CAC对照_20261121.csv"

CAC_CHECKPOINTS = {
    20261113: ("/root/autodl-tmp/paper1_forty_unet/results/cac_20261120_v1/train/CAC_seed20261113/best.pt",
               "e7896f41ba2356de10ec2a0c34f43b86991925d10261621070a76b5c042208e0"),
    20261114: ("/root/autodl-tmp/paper1_forty_unet/results/cac_20261120_v1/train/CAC_seed20261114/best.pt",
               "acc1cb6f98bd612a2c8f68bdba0d35775fd814120af72c6fdc8fcdb8a3fbb420"),
    20261115: ("/root/autodl-tmp/paper1_forty_unet/results/cac_20261120_v1/train/CAC_seed20261115/best.pt",
               "2157d249127b71b2b850876d7a6bd117494b43507e16bca357b82af50539790a"),
}
CONTRACTS = {
    "CAC": ("7b770ac9ecbb22337b42b1bfe120f8ca5157147b188f81dbcb41d87742d49b0e",
            "bf1b45858539111a1c1cef6c6f40b252de959e1224dd1774dd9ea9b2da4d73b7"),
    "B_ind_30pct": ("eb1b964d1bdcd6f362209b3e64739b0f8c39cff15398bd7a95623b3df5fe2a6f",
                    "6add2f55e600b5044df05606948b622f027eeed18d2d04892edd288321107f08"),
    "B_ind_50pct": ("1ac97baa8e5e6884ddfbc7be05be85989cfd8f2bf00bde59a5af5dfb8f126840",
                    "57d14a8660a6b2302fd59b84fd813bc93423c738721ede23740c10a5bfecc418"),
}


def main() -> int:
    old = json.loads(OLD.read_text(encoding="utf-8"))
    rows = []
    for seed in (20261113, 20261114, 20261115):
        path, sha = CAC_CHECKPOINTS[seed]
        rows.append({
            "role": "CAC", "group": "CAC", "seed": seed,
            "scope": "P2_PRE3000_CAC_20261120_V1",
            "protocol_sha256": "f538394303b21acc82ba6e580337da46d121a1da842beae81747e2d4ba1256ce",
            "runtime_protocol_sha256": "4682d2e643bff29145de8df5877b33e8d7bc66e2252e2693973f6490844d4ee6",
            "checkpoint_path": path, "checkpoint_sha256": sha,
            "main_eval_dir": f"/root/autodl-tmp/paper1_forty_unet/results/cac_20261120_v1/validation/main/CAC_seed{seed}",
            "derived_eval_dir": f"/root/autodl-tmp/paper1_forty_unet/results/cac_20261120_v1/validation/derived/CAC_seed{seed}",
            "main_predictions": 2000, "derived_predictions": 7000,
            "eval_contract_main_sha256": CONTRACTS["CAC"][0],
            "eval_contract_derived_sha256": CONTRACTS["CAC"][1],
            "eval_contract_dir": "/root/autodl-tmp/paper1_forty_unet/contracts/cac_20261120_v1",
            "eval_status": "available",
            "note": "CAC new-run; operator=GAOHUI_SIDE delegated by leader relay",
        })
    for item in old["rows"]:
        role = item["role"]
        if role == "B_ind_30pct":
            item = dict(item,
                        main_eval_dir=f"/root/autodl-tmp/paper1_forty_unet/results/mainB_retry_20261119_v1/ruan_validation_s0_s3_20261120T025258Z/B_ind_seed{item['seed']}",
                        derived_eval_dir=f"/root/autodl-tmp/paper1_forty_unet/results/mainB_retry_20261119_v1/validation/derived/B_ind_seed{item['seed']}",
                        main_predictions=2000, derived_predictions=7000,
                        eval_contract_main_sha256=CONTRACTS["B_ind_30pct"][0],
                        eval_contract_derived_sha256=CONTRACTS["B_ind_30pct"][1],
                        eval_contract_dir="/root/autodl-tmp/paper1_forty_unet/contracts/mainB_retry_20261119_v1",
                        eval_status="available", note="main pre-existing; derived completed in this run")
        else:
            item = dict(item,
                        eval_contract_main_sha256=CONTRACTS["B_ind_50pct"][0],
                        eval_contract_derived_sha256=CONTRACTS["B_ind_50pct"][1],
                        eval_status="available", note="archived result; reused read-only")
        rows.append(item)
    payload = {
        "date": "2026-11-21",
        "note": "A is the main gate baseline; B_ind 30% is the confirmatory evolution comparator; "
                "B_ind 50% is the first-round ablation comparator. No model was retrained for this index.",
        "rows": rows,
    }
    OUT_JSON.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                        encoding="utf-8", newline="\n")
    columns = ["role", "group", "seed", "scope", "protocol_sha256", "runtime_protocol_sha256",
               "checkpoint_path", "checkpoint_sha256",
               "eval_status", "main_eval_dir", "derived_eval_dir", "main_predictions", "derived_predictions",
               "eval_contract_main_sha256", "eval_contract_derived_sha256", "eval_contract_dir", "note"]
    with OUT_CSV.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key) for key in columns})
    print(json.dumps({"json": str(OUT_JSON), "csv": str(OUT_CSV), "rows": len(rows)},
                     ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
