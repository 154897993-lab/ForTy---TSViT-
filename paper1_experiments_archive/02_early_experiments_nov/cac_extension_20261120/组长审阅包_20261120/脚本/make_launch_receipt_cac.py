#!/usr/bin/env python3
"""Generate the CAC launch receipt after the leader release.

Refuses to run without leader_release.json, a clean production preflight, and
the exact final contract hashes.  This script does NOT start training.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from datetime import datetime
from pathlib import Path

D = Path("/root/autodl-tmp/paper1_forty_unet/contracts/cac_20261120_v1")
P = "pre3000_protocol_cac_20261120.json"
W = "P2_eval_wrapper_cac_20261120.json"
A = "joint_ack_SIGNED.json"
CM = "P2_eval_contract_cac_20261120_v1.json"
CD = "P2_derived_contract_cac_20261120_v1.json"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--contract-dir", type=Path, default=D)
    parser.add_argument("--launch-time", default=None)
    parser.add_argument("--release", type=Path, default=None)
    parser.add_argument("--preflight", type=Path, default=None)
    args = parser.parse_args()
    d = args.contract_dir.resolve()
    release_path = args.release or d / "leader_release.json"
    preflight_path = args.preflight or d / "preflight_report.json"
    if not release_path.is_file():
        raise SystemExit("Missing leader_release.json; not released")
    release = json.loads(release_path.read_text(encoding="utf-8"))
    if release.get("release") is not True or release.get("scope") != "P2_PRE3000_CAC_20261120_V1":
        raise SystemExit("Leader release is not true or out of scope")
    report = json.loads(preflight_path.read_text(encoding="utf-8"))
    if report.get("fail_count") != 0 or report.get("rehearsal"):
        raise SystemExit("Preflight is not a clean production pass")

    launch_time = args.launch_time or datetime.now().astimezone().isoformat(timespec="seconds")
    gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version",
                          "--format=csv,noheader"], text=True, capture_output=True).stdout.strip()
    receipt = {
        "scope": "P2_PRE3000_CAC_20261120_V1",
        "launch_time": launch_time,
        "machine": gpu,
        "seed_order": [20261113, 20261114, 20261115],
        "group": "CAC",
        "output_root": "/root/autodl-tmp/paper1_forty_unet/results/cac_20261120_v1/train",
        "protocol_sha256": sha256(d / P),
        "wrapper_sha256": sha256(d / W),
        "ack_sha256": sha256(d / A),
        "main_contract_sha256": sha256(d / CM),
        "derived_contract_sha256": sha256(d / CD),
        "preflight_sha256": sha256(preflight_path),
        "leader_release_sha256": sha256(release_path),
        "official_test_accessed": False,
        "training_started_by_this_script": False,
    }
    out = d / "开跑回执.json"
    out.write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (d / "开跑回执.md").write_text(
        "# CAC 开跑回执\n\n"
        f"- 时间：{launch_time}\n- 机器：{gpu}\n- 组/种子：CAC × 20261113/14/15\n"
        f"- P：`{receipt['protocol_sha256']}`\n- W：`{receipt['wrapper_sha256']}`\n"
        f"- ack：`{receipt['ack_sha256']}`\n- 主合同：`{receipt['main_contract_sha256']}`\n"
        f"- 派生合同：`{receipt['derived_contract_sha256']}`\n"
        f"- 预检：`{receipt['preflight_sha256']}`\n- 放行：`{receipt['leader_release_sha256']}`\n"
        "- 官方 test：未访问\n",
        encoding="utf-8")
    print(json.dumps(receipt, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
