"""Independent audit: every learnable parameter must be bitwise unchanged.

Compares each original Step 2A/2B checkpoint with its recalibrated copy:
  - learnable parameters: SHA-256 before/after and max_abs_diff (must be 0.0);
  - BatchNorm buffers: pre/post SHA-256 and num_batches_tracked (must be 625).
This produces per-tensor evidence for the 36 recalibrations without re-running
the clean pass.
"""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import torch

WORK = Path("/home/ubuntu/paper1-v72/step2c_v73_2c0")
BN_BUFFERS = ("running_mean", "running_var", "num_batches_tracked")


def tensor_sha(value: torch.Tensor) -> str:
    array = value.detach().cpu().contiguous().numpy()
    header = f"{array.dtype}{list(array.shape)}".encode()
    return hashlib.sha256(header + array.tobytes(order="C")).hexdigest()


def is_bn_buffer(key: str) -> bool:
    return any(key.endswith("." + suffix) for suffix in BN_BUFFERS)


def main() -> None:
    log_path = WORK / "01_recal" / "recalibration_log.csv"
    rows = list(csv.DictReader(log_path.open(encoding="utf8")))
    if len(rows) != 36:
        raise RuntimeError(f"Expected 36 recalibrations, got {len(rows)}")
    audit_rows = []
    per_epoch = []
    for row in rows:
        source = torch.load(row["source_checkpoint"], map_location="cpu", weights_only=True)["state_dict"]
        recal = torch.load(row["recalibrated_checkpoint"], map_location="cpu", weights_only=True)["state_dict"]
        if set(source) != set(recal):
            raise RuntimeError(f"state_dict keys differ: {row['run_id']} epoch {row['epoch']}")
        parameters = 0
        elements = 0
        max_diff_all = 0.0
        bn_layers = 0
        for key in sorted(source):
            before, after = source[key], recal[key]
            if is_bn_buffer(key):
                if key.endswith("num_batches_tracked"):
                    bn_layers += 1
                    if int(after.item()) != 625:
                        raise RuntimeError(f"{row['run_id']} {key}: nbt={int(after.item())}")
                elif before.shape != after.shape:
                    raise RuntimeError(f"{row['run_id']} {key}: shape differs")
                audit_rows.append({
                    "run_id": row["run_id"], "group": row["group"], "seed": row["seed"],
                    "epoch": row["epoch"], "tensor": key, "kind": "bn_buffer",
                    "source_sha256": tensor_sha(before), "recal_sha256": tensor_sha(after),
                    "equal": bool(torch.equal(before, after)),
                    "max_abs_diff": float((before.float() - after.float()).abs().max()),
                    "num_batches_tracked": int(after.item()) if key.endswith("num_batches_tracked") else "",
                })
                continue
            parameters += 1
            elements += before.numel()
            diff = float((before.float() - after.float()).abs().max())
            max_diff_all = max(max_diff_all, diff)
            equal = bool(torch.equal(before, after))
            if not equal or diff != 0.0:
                raise RuntimeError(f"{row['run_id']} {key}: learnable parameter changed (diff {diff})")
            audit_rows.append({
                "run_id": row["run_id"], "group": row["group"], "seed": row["seed"],
                "epoch": row["epoch"], "tensor": key, "kind": "parameter",
                "source_sha256": tensor_sha(before), "recal_sha256": tensor_sha(after),
                "equal": equal, "max_abs_diff": diff, "num_batches_tracked": "",
            })
        if bn_layers != 18:
            raise RuntimeError(f"{row['run_id']}: {bn_layers} BN layers in audit")
        per_epoch.append({"run_id": row["run_id"], "group": row["group"], "seed": int(row["seed"]),
                          "epoch": int(row["epoch"]), "parameters": parameters,
                          "parameter_elements": elements, "bn_layers": bn_layers,
                          "max_abs_parameter_diff": max_diff_all,
                          "all_parameters_bitwise_equal": True})
        print(f"[audit] {row['run_id']} epoch {row['epoch']}: {parameters} tensors, "
              f"{elements} values, max diff {max_diff_all}", flush=True)

    out = WORK / "01_recal"
    fields = ("run_id", "group", "seed", "epoch", "tensor", "kind", "source_sha256",
              "recal_sha256", "equal", "max_abs_diff", "num_batches_tracked")
    with (out / "parameter_audit.csv").open("w", encoding="utf8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(audit_rows)
    summary = {
        "protocol": "step2c0_parameter_audit_v1",
        "checkpoints": len(per_epoch),
        "parameter_tensors_per_checkpoint": per_epoch[0]["parameters"],
        "bn_layers_per_checkpoint": 18,
        "all_parameters_bitwise_equal": all(row["all_parameters_bitwise_equal"] for row in per_epoch),
        "max_abs_parameter_diff_over_all": max(row["max_abs_parameter_diff"] for row in per_epoch),
        "per_checkpoint": per_epoch,
    }
    (out / "parameter_audit.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf8")
    print(json.dumps({"audit_rows": len(audit_rows),
                      "all_parameters_bitwise_equal": summary["all_parameters_bitwise_equal"]}))


if __name__ == "__main__":
    main()
