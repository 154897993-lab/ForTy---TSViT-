"""Sign-pre magnitude probe for CAC (disposable model, fixed seed and first batch).

Records exactly what the plan requires before locking alpha/lambda/T:
clean CE, cloud CE, KL, valid pixels, weighted ratios, per-component gradient
L2 norms on the shared parameters, the batch identity, the initial trunk hash
and the runtime environment.  This model is never saved or used for training.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

TRAIN_ROOT = Path("/root/autodl-tmp/paper1_forty_unet/cac_20261120/training_cac_v1")
sys.path.insert(0, str(TRAIN_ROOT))

import cac  # noqa: E402
import model  # noqa: E402
import pipeline  # noqa: E402
import train as trainer  # noqa: E402
from forty_adapter import encode_labels, flatten_s2  # noqa: E402


def grad_norm(loss, params):
    grads = torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True)
    squared = None
    for grad in grads:
        if grad is None:
            continue
        term = grad.detach().float().pow(2).sum()
        squared = term if squared is None else squared + term
    return float(squared.sqrt().cpu()) if squared is not None else 0.0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--seed", type=int, default=20261113)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    cfg, fingerprint = pipeline.load_protocol(args.config)
    settings = cfg["training"]
    torch.set_num_threads(settings["cpu_threads"])
    pipeline.seed_everything(args.seed, settings["deterministic"])
    clouds = pipeline.Clouds(cfg, required=True)
    train_data = pipeline.make_data(cfg, "train")
    net = model.build("CAC", settings["base_channels"]).to(args.device)
    net.train()
    initial_trunk = model.trunk_hash(net)

    batches = pipeline.loader(train_data, cfg, training=True, seed=args.seed + 1)
    batch = next(iter(batches))
    image = batch["s2"].to(args.device)
    raw = batch["label"].to(args.device)
    target = encode_labels(raw)
    valid = target != cac.IGNORE_INDEX
    count = int(valid.sum())
    if count == 0:
        raise SystemExit("First probe batch has no valid pixels")

    affected, mask, details = clouds.apply(image, batch["id"], "cac", "training", args.seed, 1, variant="additive")
    spec = cfg["cac"]
    logits_clean = net(flatten_s2(image)).float()
    logits_cloud = net(flatten_s2(affected)).float()
    parts = cac.cac_losses(logits_clean, logits_cloud, target, alpha=spec["alpha"],
                           lam=spec["lambda"], temperature=spec["temperature"])
    params = list(net.parameters())
    grads = {name: grad_norm(parts[name], params) for name in ("loss_clean", "loss_cloud", "loss_kl")}
    clean = float(parts["loss_clean"].detach().cpu())
    cloud = float(parts["loss_cloud"].detach().cpu())
    kl = float(parts["loss_kl"].detach().cpu())
    total = float(parts["loss_total"].detach().cpu())

    per_sample_coverage = details.get("coverage_per_sample_season")
    record = {
        "kind": "sign_pre_magnitude_probe",
        "not_a_formal_model": True,
        "model_saved": False,
        "group": "CAC",
        "seed": args.seed,
        "epoch": 1,
        "batch_index": 1,
        "batch_size": int(image.shape[0]),
        "ids": batch["id"].tolist(),
        "id_sha256": __import__("hashlib").sha256(
            b"".join(int(v).to_bytes(8, "little", signed=False) for v in batch["id"].tolist())).hexdigest(),
        "valid_pixels": count,
        "total_pixels": int(target.numel()),
        "initial_trunk_sha256": initial_trunk,
        "runtime_protocol_sha256": fingerprint,
        "source_hashes": pipeline.source_hashes(),
        "alpha": spec["alpha"], "lambda": spec["lambda"], "temperature": spec["temperature"],
        "loss_clean": clean, "loss_cloud": cloud, "loss_kl": kl, "loss_total": total,
        "weighted_cloud_pp_over_clean": (spec["alpha"] * cloud / clean) if clean else None,
        "weighted_kl_over_clean": (spec["lambda"] * kl / clean) if clean else None,
        "grad_norm_clean": grads["loss_clean"],
        "grad_norm_cloud": grads["loss_cloud"],
        "grad_norm_kl": grads["loss_kl"],
        "grad_norm_weighted_cloud": spec["alpha"] * grads["loss_cloud"],
        "grad_norm_weighted_kl": spec["lambda"] * grads["loss_kl"],
        "grad_ratio_clean_over_clean": 1.0,
        "grad_ratio_weighted_cloud_over_clean": (spec["alpha"] * grads["loss_cloud"] / grads["loss_clean"]) if grads["loss_clean"] else None,
        "grad_ratio_weighted_kl_over_clean": (spec["lambda"] * grads["loss_kl"] / grads["loss_clean"]) if grads["loss_clean"] else None,
        "cloud_applied": sum(1 for value in details.get("applied", []) if value),
        "cloud_seasons_per_sample": details.get("seasons_per_sample"),
        "mask_pixels": int(mask.sum()),
        "coverage_per_sample_season": per_sample_coverage,
        "environment": {
            "device": args.device,
            "gpu": torch.cuda.get_device_name(0) if args.device.startswith("cuda") and torch.cuda.is_available() else None,
            "torch": str(torch.__version__),
            "cuda": torch.version.cuda,
            "deterministic": str(torch.are_deterministic_algorithms_enabled()),
            "python": sys.version.split()[0],
        },
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(record, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({key: record[key] for key in
                      ("batch_size", "valid_pixels", "loss_clean", "loss_cloud", "loss_kl",
                       "weighted_cloud_pp_over_clean", "weighted_kl_over_clean",
                       "grad_norm_clean", "grad_norm_cloud", "grad_norm_kl",
                       "grad_ratio_weighted_cloud_over_clean", "grad_ratio_weighted_kl_over_clean",
                       "cloud_applied", "initial_trunk_sha256")},
                     ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
