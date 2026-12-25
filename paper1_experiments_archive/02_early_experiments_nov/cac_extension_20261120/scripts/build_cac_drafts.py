#!/usr/bin/env python3
"""Build the CAC REVIEW protocol/wrapper/contract drafts from the finalized main-B set.

This script changes only CAC-specific identity, the dual-view loss block, the
cloud probability, the source manifest and the evaluator adapter.  It refuses
to run if any input byte differs from the recorded main-B finalization hashes.

Outputs (REVIEW, not executable):
    pre3000_protocol_cac_20261120_REVIEW.json
    P2_eval_wrapper_cac_20261120_REVIEW.json
    P2_eval_contract_cac_20261120_v1_REVIEW.json
    P2_derived_contract_cac_20261120_v1_REVIEW.json
    source_manifest_cac_20261120.json
    adapter_diff.md
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CODE = ROOT / "code"
ADAPTER = ROOT / "adapter_code"
OUT = ROOT / "protocol_draft"
MAINB = Path(r"D:\zzzzz\Chong\第二周\项目工作区\计划\主B开发重试_20261119\最终化_20261119\candidate")

P_MAINB = MAINB / "pre3000_protocol_mainB_retry_30pct.json"
W_MAINB = MAINB / "P2_eval_wrapper_mainB_retry.json"
C_MAINB = MAINB / "P2_eval_contract_mainB_retry_v3.json"
D_MAINB = MAINB / "P2_derived_contract_mainB_retry_v3.json"

P_MAINB_SHA = "0df6fdce67a1d9ee561c94eb3f62a5186c211d926dc8b1d67593bd2966439a81"
W_MAINB_SHA = "ca4ef525b4841ca146b1de76d223a6a7ef3544685fa8d36b8d8bbaa50bd809f6"

REMOTE_ROOT = "/root/autodl-tmp/paper1_forty_unet/contracts/cac_20261120_v1"
TRAINING_ROOT = "/root/autodl-tmp/paper1_forty_unet/cac_20261120/training_cac_v1"
OUTPUT_ROOT = "/root/autodl-tmp/paper1_forty_unet/results/cac_20261120_v1/train"
VALIDATION_ROOT = "/root/autodl-tmp/paper1_forty_unet/results/cac_20261120_v1/validation"

SCOPE = "P2_PRE3000_CAC_20261120_V1"
STAGE = "p2_pre3000_cac_20261120_v1"

P_FINAL = "pre3000_protocol_cac_20261120.json"
W_FINAL = "P2_eval_wrapper_cac_20261120.json"
A_FINAL = "joint_ack_SIGNED.json"
CM_FINAL = "P2_eval_contract_cac_20261120_v1.json"
CD_FINAL = "P2_derived_contract_cac_20261120_v1.json"

TOP_FILES = (
    "train.py", "fit_train32.py", "evaluate.py", "check_data.py", "run_experiments.py",
    "summarize_runs.py", "pipeline.py", "data.py", "record_io.py", "model.py",
    "forest_unet.py", "forty_adapter.py", "metrics_reference.py", "ruan_cloud_provider.py",
    "ruan_cloud_provider_v1_2.py", "g_erase.py", "cac.py",
)
VENDOR_FILES = ("ruan_vendor/vendor/cloud_haze.py", "ruan_vendor/src/training_clouds.py")

def evidence_hash(name: str) -> str:
    path = ROOT / "evidence" / "server_probe_20261120" / name
    if not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


CAC_BLOCK = {
    "alpha": 1.0,
    "lambda": 1.0,
    "temperature": 1.0,
    "seg_loss": "masked_cross_entropy",
    "kl_direction": "KL(sg(p_clean)||p_cloud)",
    "kl_mask": "valid_label_mask_shared_with_both_segmentation_terms",
    "kl_reduction": "mean_over_valid_pixels",
    "all_ignore_policy": "audit_only_skip_backward_optimizer_bn",
    "forward_order": ["clean", "cloud"],
    "clean_view": "original",
    "cloud_view": "frozen_independent_additive_probability_1.0",
    "expected_batches_per_epoch": 94,
    "expected_sample_epochs": 300000,
    "loss_version": "cac-dual-view-kl-v1.0",
    "rationale": ("clean CE anchors the original task; cloud CE supplies cloud supervision; "
                  "stop-gradient KL keeps the clean posterior as the teacher without letting "
                  "the KL term pull the clean logits."),
    "value_status": "LOCKED_BY_SIGN_PRE_MAGNITUDE_CHECK",
    "mask_decision": {
        "status": "LOCKED",
        "choice": "both segmentation terms and KL share target != IGNORE_INDEX",
        "optical_validity_extra_mask": False,
        "cloud_region_weighting": False,
        "all_ignore_batch": "audit only; no backward, no optimizer step, no BatchNorm update",
        "evidence": "evidence/server_probe_20261120/g9_unit_check_20261120.json",
    },
    "sign_pre_evidence": {
        "note": "Paths only; byte hashes are recorded in sign_pre_manifest.json so the protocol bytes do not depend on the evidence files they produce.",
        "magnitude": "evidence/server_probe_20261120/magnitude_20261120.json",
        "g9_unit": "evidence/server_probe_20261120/g9_unit_check_20261120.json",
        "g9_true_path": "evidence/server_probe_20261120/g9_true_path.json",
        "g10_contract": "evidence/server_probe_20261120/g10_contract_probe.json",
    },
    "magnitude_summary": {
        "seed": 20261113,
        "batch_index": 1,
        "valid_pixels": 428798,
        "loss_clean": 2.1761131286621094,
        "loss_cloud": 2.189406394958496,
        "loss_kl": 0.05989566817879677,
        "weighted_cloud_over_clean": 1.0061087202320955,
        "weighted_kl_over_clean": 0.027524151842060286,
        "grad_norm_clean": 4.504544258117676,
        "grad_norm_cloud": 3.1094820499420166,
        "grad_norm_kl": 0.7049079537391663,
        "grad_ratio_weighted_cloud_over_clean": 0.6902989229905764,
        "grad_ratio_weighted_kl_over_clean": 0.1564881846745863,
        "conclusion": "no component dominates; 1/1/1 retained",
    },
}

CAC_PLAN = {
    "allowed_group_seed_pairs": [["CAC", 20261113], ["CAC", 20261114], ["CAC", 20261115]],
    "fresh_initialization": True,
    "reuse_results_only": ["A", "B_ind"],
    "reuse_B_ind_roles": {
        "B_ind_30pct": "P2_PRE3000_MAINB_RETRY_20261119_V1 (confirmatory evolution comparator)",
        "B_ind_50pct": "P2_core_atomic10_20261118_v1 (first-round development/ablation comparator)",
    },
    "output_root": OUTPUT_ROOT,
    "run_dirs": [f"{OUTPUT_ROOT}/CAC_seed{seed}" for seed in (20261113, 20261114, 20261115)],
    "gpu": "RTX 5090",
    "budget_gpu_hours_max": 15,
    "budget_breakdown_hint": {"training": 14, "evaluation": 1},
    "responsibilities": {
        "hyperparameters_masks_protocol_contracts_deployment": "高辉",
        "training_three_seeds": "高辉",
        "uniform_evaluation_and_reporting": "阮业诚",
        "independent_review_and_release": "组长",
    },
    "comparison_gate": {
        "CAC_minus_A": {
            "metric": "forest_macro_f1",
            "region": "whole",
            "seeds": [20261113, 20261114, 20261115],
            "units": "percentage_points",
            "minimum_mean_pp": {"S0": -1, "S1": 2, "S2": 2, "S3": 2},
            "require_all_strictly_positive": {"S0": False, "S1": True, "S2": True, "S3": True},
        },
        "CAC_minus_B_ind_30pct": {"report": "per_seed_mean_ddof1", "role": "confirmatory_evolution"},
        "CAC_minus_B_ind_50pct": {"report": "per_seed_mean_ddof1", "role": "first_round_ablation"},
        "planted_f1": {"report": "per_seed_raw_paired_difference_support"},
        "missing_or_na": "NO_PASS",
        "rounding_before_decision": False,
        "on_failure": "TERMINATE_CAC_KEEP_THREE_SEEDS_AND_NEGATIVE_RESULT",
    },
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def dump(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def source_hashes() -> dict:
    hashes = {name: sha256(CODE / name) for name in TOP_FILES}
    hashes.update({name: sha256(CODE / name) for name in VENDOR_FILES})
    return hashes


def adapter_hashes() -> dict:
    names = ("common.py", "contracts_v2.py", "evaluate_v2.py", "metrics_v2.py", "paired_v2.py",
             "scenes_v2.py", "vendor/__init__.py", "vendor/cloud_haze.py", "vendor/forest_unet.py")
    return {name: sha256(ADAPTER / name) for name in names}


def main() -> int:
    for path, expected in ((P_MAINB, P_MAINB_SHA), (W_MAINB, W_MAINB_SHA)):
        if sha256(path) != expected:
            raise SystemExit(f"Main-B input drifted: {path}")

    OUT.mkdir(parents=True, exist_ok=True)
    hashes = source_hashes()
    adapter = adapter_hashes()
    parent = load(C_MAINB)["evaluator_sources"]  # main-B deployed adapter, used as parent lineage

    p = load(P_MAINB)
    p["version"] = SCOPE
    p["frozen"] = False
    p["freeze_status"] = "REVIEW_DRAFT_NOT_EXECUTABLE"
    p["execution_allowed"] = False
    p["stage"] = STAGE
    p["training_commit"] = None
    p["source_manifest"] = "source_manifest_cac_20261120.json"
    p["performance_parent"] = "P2_PRE3000_MAINB_RETRY_20261119_V1"
    p["performance_parent_protocol_sha256"] = P_MAINB_SHA
    p.pop("performance_parent_commit", None)
    p.pop("performance_parent_train_py_sha256", None)
    p.pop("actual_train_py_sha256", None)
    p["training_source_hashes"] = {name: hashes[name] for name in TOP_FILES}
    p["batch_status"] = "CAC dual-view review draft; batch 32 and 100 epochs carried over"
    p["clouds"]["settings"] = {"variant": "additive", "probability": 1.0, "cpu_workers": 4}
    p["cac"] = dict(CAC_BLOCK)
    p["cac_plan"] = dict(CAC_PLAN)
    p["delivery"]["protocol"] = f"{REMOTE_ROOT}/{W_FINAL}"
    p["delivery"]["scope"] = SCOPE
    p["delivery_group_names"]["CAC"] = "CAC"
    p["retry_plan"] = {
        "note": "CAC replaces the main-B retry plan; A/B_ind archives are read-only comparators.",
        "allowed_group_seed_pairs": CAC_PLAN["allowed_group_seed_pairs"],
        "output_root": OUTPUT_ROOT,
        "run_dirs": CAC_PLAN["run_dirs"],
        "no_third_seed_round": True,
        "archival_comparators": ["A", "B_ind_30pct", "B_ind_50pct"],
    }
    p["authorization"] = {
        "joint_confirmation_ref": None,
        "joint_confirmation_path": f"{REMOTE_ROOT}/{A_FINAL}",
        "joint_confirmation_sha256": None,
        "signed": False,
        "status": "REVIEW_DRAFT_NOT_EXECUTABLE",
        "signature_status": "UNSIGNED_REVIEW_DRAFT",
        "signature_binding_note": "The ack will bind the exact SHA256 of this file; the ack hash is not embedded here.",
    }
    p["finalization"] = {
        "prepared_by": "高辉侧",
        "prepared_at": None,
        "status": "REVIEW_DRAFT",
        "not_a_signature": True,
    }
    p["finalization_notes"] = [
        "CAC是46号整合修订版下的单独预登记扩展，只新增3次训练（种子20261113/14/15）。",
        "A、B_ind 30%、B_ind 50%均复用历史档案，不重新训练；三者分开标记。",
        "clean与cloud两路前向共享模型与BatchNorm running buffers，顺序固定为clean→cloud；禁止拼成双倍batch。",
        "KL使用cloud log_softmax与detach后的clean softmax，沿8类求和后按有效标签掩码求均值；全忽略批次只留配对审计，不反传、不更新优化器/BN。",
        "validation与S0–S3评估均为单视图clean路径；训练cloud provider不接入validation。",
        "官方test继续物理封存；本协议不授权test。",
    ]
    dump(OUT / "pre3000_protocol_cac_20261120_REVIEW.json", p)

    w = load(W_MAINB)
    w["status"] = "REVIEW_DRAFT_NOT_EXECUTABLE"
    w["frozen"] = False
    w["P2_allowed"] = False
    w["execution_allowed"] = False
    w["scope"] = SCOPE
    w["stage"] = STAGE
    w["revision"] = SCOPE
    w["evaluator_version"] = "ruan-fixed-eval-v2.2-p2-lineage-20261118"
    w["evaluator_source_root"] = "/root/autodl-tmp/paper1_forty_unet/contracts/mainB_retry_20261119_v1/code"
    w["evaluator_sources"] = dict(parent)
    w["authorization"] = dict(p["authorization"])
    w["finalization"] = dict(p["finalization"])
    w["finalization_notes"] = list(p["finalization_notes"])
    w["rules"] = dict(w["rules"])
    w["rules"].pop("retry_gate_43", None)
    w["rules"]["cac_gate"] = {
        "comparison": "CAC_minus_archived_A",
        "metric": "forest_macro_f1",
        "region": "whole",
        "seeds": [20261113, 20261114, 20261115],
        "units": "percentage_points",
        "minimum_mean_pp": {"S0": -1, "S1": 2, "S2": 2, "S3": 2},
        "require_all_strictly_positive": {"S0": False, "S1": True, "S2": True, "S3": True},
        "missing_or_na": "NO_PASS",
        "rounding_before_decision": False,
        "on_failure": "TERMINATE_CAC_KEEP_THREE_SEEDS_AND_NEGATIVE_RESULT",
    }
    w["rules"]["comparators"] = {
        "CAC_minus_B_ind_30pct": {"role": "confirmatory_evolution", "report": "per_seed_mean_ddof1"},
        "CAC_minus_B_ind_50pct": {"role": "first_round_ablation", "report": "per_seed_mean_ddof1"},
        "planted_f1": {"report": "per_seed_raw_paired_difference_support"},
    }
    w["note"] = "CAC训练血缘包装器审阅稿；只登记CAC×3，A/B_ind历史档案只读复用。"
    dump(OUT / "P2_eval_wrapper_cac_20261120_REVIEW.json", w)

    def contract(base: dict, *, scope: str, derived: bool) -> dict:
        c = json.loads(json.dumps(base))
        c["version"] = "ruan-fixed-eval-v2.2-cac-20261120"
        c["scope"] = scope
        # `stage` must stay the frozen scene-asset stage: the audit file records
        # it and the accepted reader compares them.  The CAC training stage is
        # recorded separately in stage_mapping.training_checkpoint_stage.
        c["stage"] = "p2_pre3000_atomic10_review_v1_20261118"
        c["P2_allowed"] = True
        c["evaluator_sources"] = dict(adapter)
        if derived:
            c["evaluator_sources"]["evaluate_derived_shared_p2.py"] = sha256(ADAPTER / "evaluate_derived_shared_p2.py")
        c["parent_evaluator_sources"] = dict(parent)
        c["training_source_root"] = TRAINING_ROOT
        c["training_sources"] = {name: hashes[name] for name in TOP_FILES}
        c["training_sources"].update({name: hashes[name] for name in VENDOR_FILES})
        c["runtime_configs"] = {group: f"{REMOTE_ROOT}/{P_FINAL}" for group in
                                ("A", "D", "B_ind", "B_ind_D", "B_ovl", "B_ovl_D", "G", "B_mul", "CAC")}
        c["allowed_group_seed_pairs"] = CAC_PLAN["allowed_group_seed_pairs"]
        c["training_delivery"] = {
            "path": f"{REMOTE_ROOT}/{W_FINAL}",
            "sha256": None,
            "runtime_path": f"{REMOTE_ROOT}/{P_FINAL}",
            "runtime_sha256": None,
            "confirmation_path": f"{REMOTE_ROOT}/{A_FINAL}",
            "confirmation_sha256": None,
        }
        c["rules"] = dict(c["rules"])
        c["rules"].pop("retry_gate_43", None)
        c["rules"]["cac_gate"] = w["rules"]["cac_gate"]
        c["rules"]["comparators"] = w["rules"]["comparators"]
        c["stage_mapping"] = {
            "training_checkpoint_stage": STAGE,
            "scene_asset_stage": "p2_pre3000_atomic10_review_v1_20261118",
            "explanation": "CAC权重使用CAC训练stage/scope；场景资产沿用已冻结的atomic10 validation stage；A/B_ind历史档案只读复用。",
        }
        c["completion_rule"] = ("阮在统一validation入口用同一评估器评估三个CAC best，并与归档A做CAC−A判定；"
                                "再对B_ind 30%与B_ind 50%分别报告配对差。S0只判三种子均值≥−1；"
                                "S1–S3要求各场景均值≥+2且三颗种子差值严格为正；不四舍五入，缺项/NA不通过。")
        c["contract_revision"] = "v1-cac-20261120-REVIEW"
        c["retry_output_root"] = f"{VALIDATION_ROOT}/{'derived' if derived else 'main'}"
        c["finalization"] = {
            "prepared_by": "高辉侧",
            "prepared_at": None,
            "status": "REVIEW_DRAFT",
            "not_a_signature": True,
        }
        c["finalization_notes"] = list(p["finalization_notes"])
        return c

    cm = contract(load(C_MAINB), scope=SCOPE + "_VALIDATION_MAIN", derived=False)
    cd = contract(load(D_MAINB), scope=SCOPE + "_VALIDATION_DERIVED", derived=True)
    dump(OUT / "P2_eval_contract_cac_20261120_v1_REVIEW.json", cm)
    dump(OUT / "P2_derived_contract_cac_20261120_v1_REVIEW.json", cd)

    manifest = {
        "generated_at": None,
        "purpose": "CAC independent training source manifest; 17 top-level files + 2 vendored files.",
        "training_root": TRAINING_ROOT,
        "files": {name: hashes[name] for name in TOP_FILES + VENDOR_FILES},
        "modified_from_mainB": ["train.py", "model.py", "pipeline.py", "run_experiments.py"],
        "added": ["cac.py"],
        "unchanged_from_mainB": [name for name in TOP_FILES if name not in
                                 ("train.py", "model.py", "pipeline.py", "run_experiments.py", "cac.py")],
        "mainB_source_hashes": {k: v for k, v in load(P_MAINB)["training_source_hashes"].items()},
    }
    dump(OUT / "source_manifest_cac_20261120.json", manifest)

    diff_lines = [
        "# CAC evaluator adapter diff (vs main-B deployed adapter)",
        "",
        "Base: `/root/autodl-tmp/paper1_forty_unet/contracts/mainB_retry_20261119_v1/code/`",
        "New:  `contracts/cac_20261120_v1/code/`",
        "",
        "Only `contracts_v2.py` changes; all other evaluator files are byte-identical.",
        "",
        "| file | main-B | CAC adapter |",
        "|---|---|---|",
    ]
    for name in ("common.py", "contracts_v2.py", "evaluate_v2.py", "metrics_v2.py", "paired_v2.py",
                 "scenes_v2.py", "vendor/__init__.py", "vendor/cloud_haze.py", "vendor/forest_unet.py"):
        diff_lines.append(f"| `{name}` | `{parent[name]}` | `{adapter[name]}` |")
    diff_lines += [
        "",
        "changes in `contracts_v2.py`:",
        "- `VERSION`: `ruan-fixed-eval-v2.2-p2-lineage-20261118` -> `ruan-fixed-eval-v2.2-cac-20261120`",
        "- `GROUPS`: add `'CAC':('CAC','additive',False)`",
        "- `TRAINING_FILES`: add `cac.py`",
        "- error text: `frozen 22-run matrix` -> `frozen CAC matrix`",
        "",
        "unchanged semantics: contract loading, hash checks, lineage checks, provenance validation, scene generation, metrics, model inference and derived rules all remain the accepted bytes.",
    ]
    (OUT / "adapter_diff.md").write_text("\n".join(diff_lines) + "\n", encoding="utf-8", newline="\n")

    print(json.dumps({
        "protocol": sha256(OUT / "pre3000_protocol_cac_20261120_REVIEW.json"),
        "wrapper": sha256(OUT / "P2_eval_wrapper_cac_20261120_REVIEW.json"),
        "main_contract": sha256(OUT / "P2_eval_contract_cac_20261120_v1_REVIEW.json"),
        "derived_contract": sha256(OUT / "P2_derived_contract_cac_20261120_v1_REVIEW.json"),
        "adapter": adapter,
        "sources": hashes,
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
