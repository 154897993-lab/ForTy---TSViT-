"""Generate standardized formal handoff receipt (JSON + MD) for every completed 160k model.

Follows 02_160k双GPU分工.md: '每个模型完成后先交 SHA-256 和最终 epoch，再交权重路径；不口头传。'
"""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import torch


def sha256_file(path: Path) -> str:
    with path.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-id", required=True, help="e.g. A13, Adapter13, CACstar13, A14, CACstar14, A15, CACstar15")
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, default=Path("/home/ubuntu/paper1-v72/step3_160k_gaohui/handoff"))
    p.add_argument("--notes", default="")
    args = p.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    ckpt_path = args.checkpoint.resolve()
    if not ckpt_path.is_file():
        raise FileNotFoundError(ckpt_path)
    digest = sha256_file(ckpt_path)
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    prov = payload.get("provenance", {})

    receipt = {
        "model_id": args.model_id,
        "owner": "高辉 (GPU-A, 184.73.81.241)",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "checkpoint_sha256": digest,
        "final_epoch": payload.get("epoch"),
        "global_step": payload.get("global_step"),
        "seed": payload.get("seed"),
        "group": payload.get("group", payload.get("mode")),
        "checkpoint_path": str(ckpt_path),
        "bytes": ckpt_path.stat().st_size,
        "cloud_haze_v2_sha256": prov.get("cloud_haze_v2_sha256", payload.get("cloud_haze_v2_sha256")),
        "train_manifest_sha256": prov.get("train_manifest_sha256"),
        "split": "validation",
        "official_test_accessed": False,
        "notes": args.notes,
    }
    json_path = args.output_dir / f"{args.model_id}_handoff.json"
    json_path.write_text(json.dumps(receipt, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    md = (
        f"# 160k 模型正式交接单：{args.model_id}\n\n"
        f"- **SHA-256**：`{digest}`\n"
        f"- **最终 Epoch**：`{receipt['final_epoch']}`（global_step=`{receipt['global_step']}`）\n"
        f"- **权重路径（A10G `184.73.81.241`）**：`{ckpt_path}`（{receipt['bytes'] / 1e6:.2f} MB）\n"
        f"- **Seed / Group**：`{receipt['seed']}` / `{receipt['group']}`\n"
        f"- **云引擎哈希**：`{receipt['cloud_haze_v2_sha256']}`\n"
        f"- **训练清单哈希**：`{receipt['train_manifest_sha256']}`\n"
        f"- **合规回执**：`split=validation`, `official_test_accessed=false`\n"
        f"- **备注**：{args.notes or '无'}\n"
    )
    md_path = args.output_dir / f"{args.model_id}_handoff.md"
    md_path.write_text(md, encoding="utf-8")
    print(json.dumps(receipt, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
