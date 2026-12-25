"""Independent training entry; no historical trainer is used."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import time
import torch
from cac import CAC_LOSS_VERSION, cac_losses
from forty_adapter import IGNORE_INDEX, flatten_s2, encode_labels
from forest_unet import MODEL_VERSION
from g_erase import GErase, G_VERSION
from model import GROUPS, build, delivery_group, training_variant, trunk_hash
from pipeline import (Clouds, delivery_metadata, evaluate_loader, load_protocol, loader,
                      make_data, resolve, seed_everything, sha256, source_hashes, write_json)


def save_checkpoint(path, value):
    temporary = path.with_suffix(".tmp")
    torch.save(value, temporary)
    os.replace(temporary, path)


def validate_cac_config(cfg):
    """Refuse to train CAC unless the signed protocol carries the fixed block.

    The values are part of the pre-registered method; silently changing them
    would make the run a different experiment.
    """
    spec = cfg.get("cac")
    if spec is None:
        raise ValueError("CAC group requires a frozen cac block")
    expected = {
        "seg_loss": "masked_cross_entropy",
        "kl_direction": "KL(sg(p_clean)||p_cloud)",
        "kl_mask": "valid_label_mask_shared_with_both_segmentation_terms",
        "kl_reduction": "mean_over_valid_pixels",
        "all_ignore_policy": "audit_only_skip_backward_optimizer_bn",
        "forward_order": ["clean", "cloud"],
        "clean_view": "original",
        "cloud_view": "frozen_independent_additive_probability_1.0",
    }
    for key, want in expected.items():
        if spec.get(key) != want:
            raise ValueError(f"cac.{key} must be {want!r}, got {spec.get(key)!r}")
    for key in ("alpha", "lambda", "temperature"):
        value = spec.get(key)
        if not isinstance(value, (int, float)) or isinstance(value, bool) or not value > 0:
            raise ValueError(f"cac.{key} must be a positive number")
    if spec.get("kl_mask") == "valid_label_mask_shared_with_both_segmentation_terms" \
            and spec.get("all_ignore_policy") != "audit_only_skip_backward_optimizer_bn":
        raise ValueError("All-ignore handling must skip the update")
    if float(cfg["clouds"]["settings"]["probability"]) != 1.0:
        raise ValueError("CAC cloud view must be generated for every sample (probability=1.0)")
    if cfg["clouds"]["settings"].get("variant", "additive") != "additive":
        raise ValueError("CAC cloud view must use the frozen additive variant")


def component_grad_norms(losses, params):
    """Per-component gradient L2 norms over the shared parameters.

    Called once on the first update of a run, with ``retain_graph=True``; the
    caller then backward()s the total loss exactly once.
    """
    norms = {}
    for name in ("loss_clean", "loss_cloud", "loss_kl"):
        grads = torch.autograd.grad(losses[name], params, retain_graph=True, allow_unused=True)
        squared = None
        for grad in grads:
            if grad is None:
                continue
            term = grad.detach().float().pow(2).sum()
            squared = term if squared is None else squared + term
        norms[name] = float(squared.sqrt().cpu()) if squared is not None else 0.0
    return norms


def tensor_signature(tensor):
    """Small, cheap fingerprint used to prove view identity in the first-step audit."""
    value = tensor.detach().double()
    return {
        "shape": list(value.shape),
        "mean": float(value.mean().cpu()),
        "std": float(value.std(unbiased=False).cpu()),
        "min": float(value.min().cpu()),
        "max": float(value.max().cpu()),
    }


def batch_digest(ids, target):
    """Cheap pairing fingerprint: sample IDs plus class support of valid pixels.

    It is deliberately not a full-image hash: G10 asks for an auditable ID,
    order and label summary at every training batch without adding a 5 MB
    hash per batch to the step time.
    """
    id_bytes = b"".join(int(value).to_bytes(8, "little", signed=False) for value in ids.tolist())
    counts = torch.bincount(target[target != IGNORE_INDEX].cpu().long(), minlength=8).tolist()
    payload = {"ids": hashlib.sha256(id_bytes).hexdigest(), "class_support": counts}
    return payload, hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def reconcile_audit(path, completed_epoch, completed_updates):
    """Keep committed epochs on resume; preserve abandoned attempts separately."""
    if not path.is_file():
        raise ValueError("Resume requires the existing cloud audit")
    temporary = path.with_suffix(".reconcile.tmp")
    removed, clean_lines = 0, 0
    try:
        with path.open(encoding="utf-8") as source, temporary.open("w", encoding="utf-8") as target:
            for line in source:
                item = json.loads(line)
                if item.get("kind") == "clean":
                    clean_lines += 1
                    keep = clean_lines <= completed_updates
                else:
                    keep = item["epoch"] <= completed_epoch
                if keep:
                    target.write(line)
                else:
                    removed += 1
        if removed:
            backup = path.with_name(path.name + f".attempts-{time.time_ns()}")
            shutil.copyfile(path, backup)
            os.replace(temporary, path)
        else:
            temporary.unlink()
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    return removed


def build_provenance(cfg, group, seed, fingerprint, hashes, device):
    """Flat provenance compatible with the shared evaluator contract.

    protocol_sha256 is the delivery protocol hash when a delivery block is
    present; runtime_protocol_sha256 pins this project's runtime config. The
    two are recorded separately so neither side silently changes the other.
    """
    delivery = delivery_metadata(cfg)
    settings = cfg["training"]
    provenance = {
        "native_group": group,
        "group": delivery_group(group),
        "train_seed": seed,
        "scope": delivery["scope"] if delivery else cfg["purpose"],
        "protocol_sha256": delivery["protocol_sha256"] if delivery else fingerprint,
        "runtime_protocol_sha256": fingerprint,
        "train_manifest_sha256": sha256(resolve(cfg, cfg["data"]["manifest"])),
        "model_source_sha256": hashes["forest_unet.py"],
        "source_sha256": hashes,
        "device": device,
        "epochs": settings["epochs"],
        "batch": settings["batch_size"],
        "optimizer": "Adam",
        "betas": list(settings.get("betas", [0.9, 0.9999])),
        "eps": settings.get("eps", 1e-8),
        "lr": settings["lr"],
        "weight_decay": settings["weight_decay"],
        "precision": settings["precision"],
        "grad_clip_norm": settings.get("grad_clip_norm", 10.0),
        "selection_metric": settings["select_metric"],
        "cloud_mode": GROUPS[group][0],
        "training_variant": training_variant(group),
        "cloud_probability": ((cfg.get("g", {}).get("probability") if GROUPS[group][0] == "erase"
                               else (cfg.get("clouds", {}).get("settings") or {}).get("probability"))),
    }
    if delivery:
        provenance.update({
            "expected_eval_manifest_sha256": delivery["eval_manifest_sha256"],
            "engine_source_sha256": delivery["engine_source_sha256"],
            "training_cloud_source_sha256": delivery["training_cloud_source_sha256"],
        })
    else:
        provenance.update({
            "expected_eval_manifest_sha256": cfg.get("evaluation", {}).get("manifest_sha256"),
            "engine_source_sha256": cfg.get("clouds", {}).get("engine_source_sha256"),
            "training_cloud_source_sha256": cfg.get("clouds", {}).get("training_cloud_source_sha256"),
        })
    if group == "CAC":
        spec = cfg["cac"]
        provenance.update({
            "cac_loss_version": CAC_LOSS_VERSION,
            "cac_alpha": spec["alpha"],
            "cac_lambda": spec["lambda"],
            "cac_temperature": spec["temperature"],
            "cac_kl_mask": spec["kl_mask"],
            "cac_all_ignore_policy": spec["all_ignore_policy"],
            "cac_forward_order": list(spec["forward_order"]),
        })
    return provenance


def train(config, group, seed, output, device="cpu", resume=False, stop_after=None):
    cfg, fingerprint = load_protocol(config)
    if group not in GROUPS or seed not in cfg["training_seeds"]:
        raise ValueError("Group/seed must belong to the frozen experiment matrix")
    if group == "B_mul" and seed != 20261113:
        raise ValueError("B_mul is frozen to seed 20261113")
    if group == "CAC":
        allowed = cfg.get("cac_plan", {}).get("allowed_group_seed_pairs")
        if allowed is not None and [group, seed] not in allowed:
            raise ValueError("CAC/seed outside the frozen CAC matrix")
        validate_cac_config(cfg)
    mode = GROUPS[group][0]
    variant = training_variant(group)
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise ValueError("CUDA requested but not available")
    if device.startswith("cuda"):
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    settings = cfg["training"]
    torch.set_num_threads(settings["cpu_threads"])
    seed_everything(seed, settings["deterministic"])
    clouds = Clouds(cfg, required=mode in ("independent", "overlap", "cac"))
    eraser = GErase(cfg) if mode == "erase" else None
    train_data, val_data = make_data(cfg, "train"), make_data(cfg, "validation")
    run = Path(output).resolve()
    hashes = source_hashes()
    provenance = build_provenance(cfg, group, seed, fingerprint, hashes, device)
    if eraser is not None:
        provenance.update({"g_version": G_VERSION,
                           "g_fill_stats_sha256": eraser.fill_stats_sha256})
    net = build(group, settings["base_channels"]).to(device)
    initial_trunk = trunk_hash(net)
    provenance["initial_trunk_sha256"] = initial_trunk
    optimizer = torch.optim.Adam(net.parameters(), lr=settings["lr"], weight_decay=settings["weight_decay"],
                                 betas=tuple(settings.get("betas", [0.9, 0.9999])),
                                 eps=settings.get("eps", 1e-8))
    start, best, history = 0, -float("inf"), []
    if resume:
        checkpoint = torch.load(run / "last.pt", map_location=device, weights_only=True)
        saved_prov = checkpoint.get("provenance", {})
        for key, expected in (("runtime_protocol_sha256", fingerprint), ("source_sha256", hashes),
                              ("group", delivery_group(group)), ("train_seed", seed)):
            actual = saved_prov.get(key, checkpoint.get(key))
            if actual != expected:
                raise ValueError(f"Resume mismatch: {key}; use a new run instead")
        net.load_state_dict(checkpoint["state_dict"], strict=True)
        optimizer.load_state_dict(checkpoint["optimizer"])
        provenance["initial_trunk_sha256"] = saved_prov.get("initial_trunk_sha256", initial_trunk)
        start, best, history = checkpoint["epoch"], checkpoint["best_score"], checkpoint["history"]
    else:
        run.mkdir(parents=True, exist_ok=False)
        write_json(run / "protocol.json", cfg)
        write_json(run / "run.json", {"group": group, "delivery_group": delivery_group(group),
            "seed": seed, "training_cloud": GROUPS[group][0], "training_variant": variant,
            "g_version": G_VERSION if eraser is not None else None,
            "runtime_protocol_sha256": fingerprint, "provenance": provenance, "purpose": cfg["purpose"],
            "scientific_evidence": cfg["purpose"] == "research", "device": device,
            "torch": str(torch.__version__), "sample_counts": {"train": len(train_data), "validation": len(val_data)},
            "parameters": net.parameter_counts()})
    final_epoch = min(settings["epochs"], stop_after) if stop_after is not None else settings["epochs"]
    if final_epoch <= start:
        raise ValueError("No remaining epochs; resume will not silently rerun a completed job")
    if resume:
        reconcile_audit(run / "cloud_audit.jsonl", start, sum(row["updates"] for row in history))
    with (run / "cloud_audit.jsonl").open("a", encoding="utf-8") as audit:
        cac_audit = (run / "cac_audit.jsonl").open("a", encoding="utf-8") if mode == "cac" else None
        cac_first_step = None if (run / "cac_first_step.json").is_file() else {}
        for epoch in range(start + 1, final_epoch + 1):
            # Explicit epoch seeds make an interrupted epoch-boundary resume reproducible.
            seed_everything(seed + epoch, settings["deterministic"])
            net.train()
            begin = time.perf_counter()
            loss_sum, valid_total, updates, skipped = 0.0, 0, 0, 0
            cac_sums, cac_updates, batch_index = {"clean": 0.0, "cloud": 0.0, "kl": 0.0}, 0, 0
            for batch in loader(train_data, cfg, training=True, seed=seed + epoch):
                batch_index += 1
                image, raw = batch["s2"].to(device), batch["label"].to(device)
                target = encode_labels(raw)
                valid = target != IGNORE_INDEX
                count = int(valid.sum())
                if count == 0:
                    skipped += 1
                    if cac_audit is not None:
                        digest, digest_sha = batch_digest(batch["id"], target)
                        cac_audit.write(json.dumps({
                            "kind": "pair_audit", "epoch": epoch, "batch_index": batch_index,
                            "ids": batch["id"].tolist(), "batch_size": int(target.shape[0]),
                            "valid_pixels": 0, "label_digest": digest, "label_digest_sha256": digest_sha,
                            "cloud_generated": False, "skipped_all_ignore": True, "pair_ok": True,
                        }, allow_nan=False) + "\n")
                    continue  # no Adam momentum/weight-decay update on all-ignore batches
                if mode == "erase":
                    affected, _, details = eraser.apply(image, batch["id"], "training", seed, epoch)
                else:
                    affected, _, details = clouds.apply(image, batch["id"], mode, "training", seed, epoch,
                                                        variant=variant)
                audit.write(json.dumps(details, allow_nan=False) + "\n")
                optimizer.zero_grad(set_to_none=True)
                if mode == "cac":
                    spec = cfg["cac"]
                    with torch.autocast(device_type=torch.device(device).type, dtype=torch.bfloat16,
                                        enabled=settings["precision"] == "bfloat16"):
                        # Two independent forwards, same batch dimension; never one doubled batch.
                        clean_input, cloud_input = flatten_s2(image), flatten_s2(affected)
                        logits_clean = net(clean_input).float()
                        logits_cloud = net(cloud_input).float()
                        parts = cac_losses(logits_clean, logits_cloud, target,
                                           alpha=spec["alpha"], lam=spec["lambda"],
                                           temperature=spec["temperature"])
                    loss = parts["loss_total"]
                    if not all(bool(torch.isfinite(parts[name])) for name in
                               ("loss_clean", "loss_cloud", "loss_kl", "loss_total")):
                        raise ValueError("Non-finite CAC loss component")
                    if cac_first_step is not None and not cac_first_step:
                        # One-off, before the single backward, on the first update of the run.
                        grads = component_grad_norms(parts, list(net.parameters()))
                        total = float(loss.detach().cpu())
                        clean = float(parts["loss_clean"].detach().cpu())
                        record = {"epoch": epoch, "batch_index": batch_index, "ids": batch["id"].tolist(),
                                  "loss_clean": clean, "loss_cloud": float(parts["loss_cloud"].detach().cpu()),
                                  "loss_kl": float(parts["loss_kl"].detach().cpu()), "loss_total": total,
                                  "alpha": spec["alpha"], "lambda": spec["lambda"],
                                  "temperature": spec["temperature"], "valid_pixels": count,
                                  "weighted_cloud_over_clean": (spec["alpha"] * float(parts["loss_cloud"].detach().cpu()) / clean) if clean else None,
                                  "weighted_kl_over_clean": (spec["lambda"] * float(parts["loss_kl"].detach().cpu()) / clean) if clean else None,
                                  "grad_norm": grads, "device": device,
                                  "clean_input_signature": tensor_signature(clean_input),
                                  "cloud_input_signature": tensor_signature(cloud_input),
                                  "torch": str(torch.__version__)}
                        write_json(run / "cac_first_step.json", record)
                        cac_first_step = record
                    digest, digest_sha = batch_digest(batch["id"], target)
                    cac_audit.write(json.dumps({
                        "kind": "pair_audit", "epoch": epoch, "batch_index": batch_index,
                        "ids": batch["id"].tolist(), "batch_size": int(target.shape[0]),
                        "valid_pixels": count, "label_digest": digest, "label_digest_sha256": digest_sha,
                        "applied_count": int(sum(details.get("applied", []))),
                        "seasons": details.get("seasons"), "cloud_generated": True,
                        "skipped_all_ignore": False, "pair_ok": True,
                        "loss_clean": float(parts["loss_clean"].detach().cpu()),
                        "loss_cloud": float(parts["loss_cloud"].detach().cpu()),
                        "loss_kl": float(parts["loss_kl"].detach().cpu()),
                        "loss_total": float(loss.detach().cpu()),
                        "alpha": spec["alpha"], "lambda": spec["lambda"],
                        "temperature": spec["temperature"],
                    }, allow_nan=False) + "\n")
                    cac_sums["clean"] += float(parts["loss_clean"].detach().cpu()) * count
                    cac_sums["cloud"] += float(parts["loss_cloud"].detach().cpu()) * count
                    cac_sums["kl"] += float(parts["loss_kl"].detach().cpu()) * count
                    cac_updates += 1
                else:
                    with torch.autocast(device_type=torch.device(device).type, dtype=torch.bfloat16,
                                        enabled=settings["precision"] == "bfloat16"):
                        logits = net(flatten_s2(affected)).float()
                        # Explicit masked logsumexp CE, one ignore convention throughout.
                        scores = logits.movedim(1, -1)[valid]
                        labels = target[valid]
                        loss = (torch.logsumexp(scores, dim=1) - scores.gather(1, labels[:, None])[:, 0]).mean()
                    if not bool(torch.isfinite(loss)):
                        raise ValueError("Non-finite training loss")
                loss.backward()
                if any(p.grad is not None and not bool(torch.isfinite(p.grad).all()) for p in net.parameters()):
                    raise ValueError("Non-finite gradient")
                torch.nn.utils.clip_grad_norm_(net.parameters(), settings.get("grad_clip_norm", 10.0),
                                               error_if_nonfinite=True)
                optimizer.step()
                loss_sum += loss.item() * count
                valid_total += count
                updates += 1
            if not updates:
                raise ValueError("Epoch had no valid optimizer updates")
            # True end-of-epoch clean train-set evaluation, not online training accuracy.
            train_score = evaluate_loader(net, loader(train_data, cfg), cfg, clouds, "clean",
                                          cfg["evaluation"]["seed"], device) if settings["measure_train"] else None
            validation = evaluate_loader(net, loader(val_data, cfg), cfg, clouds, "clean",
                                         cfg["evaluation"]["seed"], device)
            score = validation["whole"][settings["select_metric"]]
            if score is None:
                raise ValueError(f"Selection metric {settings['select_metric']} is NA on validation; "
                                 "refusing to select a checkpoint")
            improved = score > best
            best = max(best, score)
            record = {"epoch": epoch, "loss": loss_sum / valid_total, "updates": updates,
                      "skipped_all_ignore_batches": skipped, "train_clean": train_score,
                      "validation_clean": validation, "seconds": time.perf_counter() - begin,
                      "selected_metric": settings["select_metric"], "score": score, "best_score": best,
                      "training_variant": variant}
            if mode == "cac":
                record["cac"] = {
                    "loss_clean": cac_sums["clean"] / valid_total,
                    "loss_cloud": cac_sums["cloud"] / valid_total,
                    "loss_kl": cac_sums["kl"] / valid_total,
                    "alpha": cfg["cac"]["alpha"], "lambda": cfg["cac"]["lambda"],
                    "temperature": cfg["cac"]["temperature"],
                    "updates": cac_updates, "skipped_all_ignore_batches": skipped,
                }
            history.append(record)
            payload = {"format_version": 2, "model_version": MODEL_VERSION,
                       "model_config": net.config(), "state_dict": net.state_dict(),
                       "optimizer": optimizer.state_dict(), "epoch": epoch,
                       "group": delivery_group(group), "seed": seed, "best_score": best, "history": history,
                       "provenance": provenance, "purpose": cfg["purpose"]}
            if improved:
                save_checkpoint(run / "best.pt", payload)
            save_checkpoint(run / "last.pt", payload)
            write_json(run / "history.json", history)
            print(json.dumps({"group": group, "seed": seed, "epoch": epoch,
                              "loss": record["loss"], "validation": validation["whole"],
                              "train_miou": train_score["whole"]["miou"] if train_score else None}), flush=True)
            if cac_audit is not None:
                cac_audit.flush()
        if cac_audit is not None:
            cac_audit.close()
    return run / "best.pt"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--group", required=True, choices=tuple(GROUPS))
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--stop-after-epoch", type=int, help="Explicit boundary stop; protocol epochs remain unchanged")
    args = parser.parse_args()
    train(args.config, args.group, args.seed, args.output, args.device, args.resume, args.stop_after_epoch)


if __name__ == "__main__":
    main()
