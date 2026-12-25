# 最终候选 P/W 相对 v2 REVIEW 的差异

本文件只列最终化引起的字段变化，供阮侧逐项核对。科学变量仍只有 `clouds.settings.probability`；本文件不改变任何数值。

## P：训练协议

变化的顶层字段：`authorization`、`batch_status`、`delivery`、`execution_allowed`、`finalization`、`finalization_notes`、`freeze_status`、`frozen`

| 字段路径 | v2 REVIEW 值 | 最终候选值 |
|---|---|---|
| `authorization.joint_confirmation_path` | `<absent>` | `/root/autodl-tmp/paper1_forty_unet/contracts/mainB_retry_20261119_v1/joint_ack_SIGNED.json` |
| `authorization.joint_confirmation_sha256` | `<absent>` | `null` |
| `authorization.signature_binding_note` | `<absent>` | `The ack binds the exact SHA256 of this file. The ack hash is intentionally not embedded here to avoid a cyclic hash dependency; deployment requires joint_ack_SIGNED.json in the same directory.` |
| `authorization.signature_status` | `<absent>` | `FINALIZED_AWAITING_JOINT_ACK` |
| `authorization.status` | `LEADER_43_APPROVED_PLAN_PENDING_JOINT_CONFIRMATION_NOT_EXECUTABLE` | `FINALIZED_AWAITING_JOINT_ACK_AND_G1_G8_PRECHECK` |
| `batch_status` | `batch 32 carried over; retry joint sign-off pending` | `batch 32 carried over; retry finalized for joint signature and precheck` |
| `delivery.protocol` | `/root/autodl-tmp/paper1_forty_unet/contracts/mainB_retry_20261119_v1/P2_eval_wrapper_mainB_retry_REVIEW.json` | `/root/autodl-tmp/paper1_forty_unet/contracts/mainB_retry_20261119_v1/P2_eval_wrapper_mainB_retry.json` |
| `execution_allowed` | `false` | `true` |
| `finalization` | `<absent>` | `{"do_not_deploy_until_signed": true, "next_step": "Fill joint_ack_TO_SIGN.json with both parties' real consent texts and timestamps; sign_ack.py writes joint_ack_SIGNED.json; then finalize_contracts.py.", "not_a_signature": true, "order_...` |
| `finalization_notes` | `<absent>` | `["39号§六.3的“三种子同向”按43号§二.2解释为仅适用于S1/S2/S3；S0只判三种子均值≥−1，不要求同向。", "43号§三.2引用的06号哈希ee8bb3a5…对应修订前v1；43号§三.6要求修正06号措辞后，v2 06号为244a847b…；参数值与方案未变，参数表内容以v2 06号为准。", "43号§三.6的措辞“300,000个样本-轮次（3,000×100）”已落入06号。", "P/W不内嵌joint_ack哈希，以避免“ack绑定P/W、...` |
| `freeze_status` | `LEADER_43_APPROVED_PLAN_PENDING_JOINT_CONFIRMATION_NOT_EXECUTABLE` | `FINALIZED_AWAITING_JOINT_ACK_AND_G1_G8_PRECHECK` |
| `frozen` | `false` | `true` |

未变化的关键块：`training`、`data`、`g`、`evaluation`、`model`、`seasons`、`bands`、`training_seeds`、`training_source_hashes`、`delivery_group_names`、`clouds`、`retry_plan`、`change_evidence`、`d_minus_a_boundary`、`official_test`、`test_allowed`

## W：评估包装器

变化的顶层字段：`P2_allowed`、`authorization`、`execution_allowed`、`finalization`、`finalization_notes`、`frozen`、`note`、`status`

| 字段路径 | v2 REVIEW 值 | 最终候选值 |
|---|---|---|
| `P2_allowed` | `false` | `true` |
| `authorization.joint_confirmation_path` | `<absent>` | `/root/autodl-tmp/paper1_forty_unet/contracts/mainB_retry_20261119_v1/joint_ack_SIGNED.json` |
| `authorization.joint_confirmation_sha256` | `<absent>` | `null` |
| `authorization.signature_binding_note` | `<absent>` | `The ack binds the exact SHA256 of this file. The ack hash is intentionally not embedded here to avoid a cyclic hash dependency; deployment requires joint_ack_SIGNED.json in the same directory.` |
| `authorization.signature_status` | `<absent>` | `FINALIZED_AWAITING_JOINT_ACK` |
| `authorization.status` | `LEADER_43_APPROVED_PLAN_PENDING_JOINT_CONFIRMATION_NOT_EXECUTABLE` | `FINALIZED_AWAITING_JOINT_ACK_AND_G1_G8_PRECHECK` |
| `execution_allowed` | `false` | `true` |
| `finalization` | `<absent>` | `{"do_not_deploy_until_signed": true, "next_step": "Fill joint_ack_TO_SIGN.json with both parties' real consent texts and timestamps; sign_ack.py writes joint_ack_SIGNED.json; then finalize_contracts.py.", "not_a_signature": true, "order_...` |
| `finalization_notes` | `<absent>` | `["39号§六.3的“三种子同向”按43号§二.2解释为仅适用于S1/S2/S3；S0只判三种子均值≥−1，不要求同向。", "43号§三.2引用的06号哈希ee8bb3a5…对应修订前v1；43号§三.6要求修正06号措辞后，v2 06号为244a847b…；参数值与方案未变，参数表内容以v2 06号为准。", "43号§三.6的措辞“300,000个样本-轮次（3,000×100）”已落入06号。", "P/W不内嵌joint_ack哈希，以避免“ack绑定P/W、...` |
| `frozen` | `false` | `true` |
| `note` | `重试训练血缘包装器草案；保留兼容 version。组长批准、双方签字和预检完成后方可启用。` | `主B重试训练血缘包装器最终版；43号批准方案/规则/预算，签署与预检完成后方可训练。` |
| `status` | `LEADER_43_APPROVED_PLAN_PENDING_JOINT_CONFIRMATION_NOT_EXECUTABLE` | `FINALIZED_AWAITING_JOINT_ACK_AND_G1_G8_PRECHECK` |

未变化的关键块：`evaluator_sources`、`data`、`eval_manifest`、`derived_manifest`、`scene_manifests`、`independent_audit_sha256`、`region_manifest_sha256`、`rules`、`revision`、`scope`、`stage`、`version`

## 结论

- P 只改最终化 flags、`delivery.protocol`、`authorization`、`batch_status`，并新增 `finalization`/`finalization_notes`。
- W 只改最终化 flags、`authorization`、`note`，并新增 `finalization`/`finalization_notes`。
- `clouds.settings.probability=0.30`、训练参数、数据、G、评估、模型、种子、训练源码哈希、`retry_plan`、`change_evidence`、`d_minus_a_boundary` 均未变。
- 最终候选的精确 SHA256 见包内 `SHA256SUMS.txt` 与 `00_先看本包.md`。
