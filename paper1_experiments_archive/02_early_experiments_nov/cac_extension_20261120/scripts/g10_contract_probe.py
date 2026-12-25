"""G10 contract/weight identity rehearsal for CAC.

Runs on the server inside the rehearsal contract dir.  Builds a synthetic but
structurally legal CAC checkpoint, proves read_contract and validate_provenance
accept it, then proves the reader rejects wrong group, seed, protocol, manifest,
variant and an incomplete source manifest.  This is identity testing only; the
synthetic weights are not training results.
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

import torch

TRAIN_ROOT = Path("/root/autodl-tmp/paper1_forty_unet/cac_20261120/training_cac_v1")


def build_checkpoint(contract: dict, wrapper_sha: str, runtime_sha: str) -> dict:
    sys.path.insert(0, str(TRAIN_ROOT))
    from forest_unet import MODEL_VERSION, ForestUNet

    model_config = {"in_channels": 40, "num_classes": 8, "base_channels": 16, "use_edge": False}
    net = ForestUNet(**model_config)
    with torch.no_grad():
        for parameter in net.parameters():
            parameter.zero_()
    provenance = {
        "native_group": "CAC",
        "group": "CAC",
        "train_seed": 20261113,
        "scope": "P2_PRE3000_CAC_20261120_V1",
        "protocol_sha256": wrapper_sha,
        "runtime_protocol_sha256": runtime_sha,
        "train_manifest_sha256": contract["data"]["manifest_sha256"],
        "model_source_sha256": contract["training_sources"]["forest_unet.py"],
        "source_sha256": {name: contract["training_sources"][name]
                          for name in contract["training_sources"]
                          if "/" not in name and name != "cac.py"},
        "device": "cpu",
        "epochs": 100,
        "batch": 32,
        "optimizer": "Adam",
        "betas": [0.9, 0.9999],
        "eps": 1e-8,
        "lr": 0.001,
        "weight_decay": 0.0,
        "precision": "float32",
        "grad_clip_norm": 10.0,
        "selection_metric": "macro_f1",
        "training_variant": "additive",
        "expected_eval_manifest_sha256": contract["scenes"]["manifest_sha256"],
        "engine_source_sha256": contract["training_sources"]["ruan_vendor/vendor/cloud_haze.py"],
        "training_cloud_source_sha256": contract["training_sources"]["ruan_vendor/src/training_clouds.py"],
        "initial_trunk_sha256": "0" * 64,
        "cac_alpha": 1.0,
        "cac_lambda": 1.0,
        "cac_temperature": 1.0,
    }
    provenance["source_sha256"]["cac.py"] = contract["training_sources"]["cac.py"]
    return {
        "format_version": 2,
        "model_version": MODEL_VERSION,
        "model_config": model_config,
        "state_dict": net.state_dict(),
        "provenance": provenance,
        "epoch": 1,
        "group": "CAC",
        "seed": 20261113,
        "best_score": 0.0,
        "history": [],
        "purpose": "research",
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--contract-dir", required=True)
    args = parser.parse_args()
    d = Path(args.contract_dir).resolve()
    sys.path.insert(0, str(d / "code"))
    from contracts_v2 import read_contract, validate_provenance  # noqa: E402

    checks = []

    def record(name, ok, detail=""):
        checks.append({"id": name, "status": "PASS" if ok else "FAIL", "detail": detail})

    main_contract = d / "P2_eval_contract_cac_20261120_v1.json"
    derived_contract = d / "P2_derived_contract_cac_20261120_v1.json"
    c, sha, rows = read_contract(main_contract)
    record("main.read_contract", True, f"sha={sha} rows={len(rows)}")
    cd, cd_sha, _ = read_contract(derived_contract)
    record("derived.read_contract", True, f"sha={cd_sha}")
    record("main.adapter_version", c["version"] == "ruan-fixed-eval-v2.2-cac-20261120", c["version"])
    record("main.allowed_pairs", c["allowed_group_seed_pairs"] ==
           [["CAC", 20261113], ["CAC", 20261114], ["CAC", 20261115]], str(c["allowed_group_seed_pairs"]))

    wrapper_sha = c["training_delivery"]["sha256"]
    runtime_sha = c["training_delivery"]["runtime_sha256"]
    saved = build_checkpoint(c, wrapper_sha, runtime_sha)
    group, seed = validate_provenance(saved, c, sha)
    record("synthetic.legal_accept", (group, seed) == ("CAC", 20261113), f"{group}/{seed}")

    def reject(name, mutate, expected_fragment):
        value = copy.deepcopy(saved)
        mutate(value)
        try:
            validate_provenance(value, c, sha)
        except Exception as exc:  # noqa: BLE001
            text = str(exc)
            record(name, expected_fragment in text, text)
        else:
            record(name, False, "accepted unexpectedly")

    def set_group(value, target, native, seed, variant):
        value["group"] = target
        value["provenance"]["group"] = target
        value["provenance"]["native_group"] = native
        value["provenance"]["train_seed"] = seed
        value["seed"] = seed
        value["provenance"]["training_variant"] = variant

    reject("reject.B_ind", lambda v: set_group(v, "B_ind", "B_ind", 20261113, "additive"),
           "frozen CAC matrix")
    reject("reject.wrong_seed", lambda v: set_group(v, "CAC", "CAC", 20261116, "additive"),
           "frozen CAC matrix")
    reject("reject.wrong_variant", lambda v: v["provenance"].__setitem__("training_variant", "multiplicative"),
           "Group/variant mismatch")
    reject("reject.wrong_protocol", lambda v: v["provenance"].__setitem__("protocol_sha256", "0" * 64),
           "Wrong original protocol/scope")
    reject("reject.wrong_manifest", lambda v: v["provenance"].__setitem__("train_manifest_sha256", "0" * 64),
           "Data/scene identity mismatch")
    reject("reject.incomplete_sources", lambda v: v["provenance"]["source_sha256"].pop("cac.py"),
           "Incomplete source provenance")
    reject("reject.wrong_cac_source", lambda v: v["provenance"]["source_sha256"].__setitem__("cac.py", "0" * 64),
           "Source drift cac.py")
    reject("reject.wrong_runtime", lambda v: v["provenance"].__setitem__("runtime_protocol_sha256", "0" * 64),
           "SHA256 mismatch")

    result = {
        "status": "PASS" if all(item["status"] == "PASS" for item in checks) else "FAIL",
        "checks": checks,
        "synthetic_checkpoint": "in-memory only; not saved, not a training result",
        "fail_count": sum(item["status"] == "FAIL" for item in checks),
    }
    out = d / "g10_contract_probe.json"
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": result["status"], "fail_count": result["fail_count"],
                      "checks": [item["id"] for item in checks]}, ensure_ascii=False, indent=2))
    return 0 if result["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
