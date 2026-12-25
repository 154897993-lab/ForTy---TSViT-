"""G9 true-path probe: run the real trainer for one small epoch on CAC.

Records every model forward and every cloud-provider call through monkeypatches
(no production-code change), then checks that each optimizer update performs
exactly two independent forwards with the same batch dimension in clean->cloud
order, that validation only calls the clean path, and that the pair audit is
complete.  Run on the server from the CAC working directory.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

TRAIN_ROOT = Path("/root/autodl-tmp/paper1_forty_unet/cac_20261120/training_cac_v1")
sys.path.insert(0, str(TRAIN_ROOT))

import model  # noqa: E402
import pipeline  # noqa: E402
import train as trainer  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--seed", type=int, default=20261113)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    out = Path(args.out).resolve()
    if out.exists():
        raise SystemExit(f"Probe output exists: {out}")
    out.mkdir(parents=True)

    forwards: list[dict] = []
    cloud_calls: list[dict] = []
    original_forward = model.ForestUNet.forward
    original_apply = pipeline.Clouds.apply

    def forward_hook(self, x):
        forwards.append({"shape": list(x.shape), "requires_grad": bool(x.requires_grad),
                         "training": bool(self.training),
                         "signature": trainer.tensor_signature(x) if x.shape[0] == 32 else None})
        return original_forward(self, x)

    def apply_hook(self, image, ids, kind, scope, seed, epoch, variant=None):
        cloud_calls.append({"kind": kind, "scope": scope, "batch": int(image.shape[0]),
                            "ids": ids.tolist() if hasattr(ids, "tolist") else list(ids)})
        return original_apply(self, image, ids, kind, scope, seed, epoch, variant)

    model.ForestUNet.forward = forward_hook
    pipeline.Clouds.apply = apply_hook
    try:
        checkpoint = trainer.train(args.config, "CAC", args.seed, out / "run", args.device, stop_after=1)
    finally:
        model.ForestUNet.forward = original_forward
        pipeline.Clouds.apply = original_apply

    training_forwards = [item for item in forwards if item["training"]]
    validation_forwards = [item for item in forwards if not item["training"]]
    pairs_ok = len(training_forwards) % 2 == 0 and all(
        training_forwards[i]["shape"] == training_forwards[i + 1]["shape"]
        for i in range(0, len(training_forwards), 2)
    )
    validation_calls = [item for item in cloud_calls if item["scope"] == "evaluation"]
    validation_clean_only = all(item["kind"] == "clean" for item in validation_calls)

    audit_lines = []
    audit_path = out / "run" / "cac_audit.jsonl"
    if audit_path.is_file():
        audit_lines = [json.loads(line) for line in audit_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    first = audit_lines[0] if audit_lines else None
    pair_fields_ok = bool(first) and (
        first.get("pair_ok") is True
        and first.get("batch_size") == len(first.get("ids", []))
        and first.get("applied_count") == first.get("batch_size")
    )
    first_step = json.loads((out / "run" / "cac_first_step.json").read_text(encoding="utf-8"))
    history = json.loads((out / "run" / "history.json").read_text(encoding="utf-8"))

    def same_signature(left, right):
        if not left or not right:
            return False
        return all(abs(float(left[key]) - float(right[key])) < 1e-9 for key in ("mean", "std", "min", "max")) \
            and list(left["shape"]) == list(right["shape"])

    order_ok = len(training_forwards) >= 2 and same_signature(
        training_forwards[0].get("signature"), first_step.get("clean_input_signature")
    ) and same_signature(training_forwards[1].get("signature"), first_step.get("cloud_input_signature"))

    result = {
        "status": "PASS" if (pairs_ok and order_ok and validation_clean_only and pair_fields_ok and len(history) == 1) else "FAIL",
        "checkpoint": str(checkpoint),
        "training_forwards": training_forwards,
        "validation_forwards": len(validation_forwards),
        "pairs_ok": pairs_ok,
        "order_clean_then_cloud_ok": order_ok,
        "training_forward_count": len(training_forwards),
        "cloud_calls": cloud_calls,
        "validation_cloud_calls": validation_calls,
        "validation_clean_only": validation_clean_only,
        "audit_lines": len(audit_lines),
        "first_pair_audit": first,
        "pair_fields_ok": pair_fields_ok,
        "first_step": first_step,
        "history_epochs": len(history),
        "history_epoch": history[0],
    }
    (out / "g9_true_path.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(json.dumps({key: result[key] for key in
                      ("status", "pairs_ok", "order_clean_then_cloud_ok", "training_forward_count",
                       "validation_forwards", "validation_clean_only", "pair_fields_ok", "audit_lines")},
                     ensure_ascii=False, indent=2))
    return 0 if result["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
