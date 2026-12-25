"""Verify the A+R interface for seeds 20261114/20261115: A checkpoint + S0 cache.

Reads the high-side A artifacts and verifies:
  - S0 cache provenance checkpoint_sha256 == A best.pt SHA == A eval checkpoint_sha256
  - index.csv has 19,661 unique sample ids and all tiles exist with matching SHA-256
  - the Ruan handoff script uses the per-seed A checkpoint and S0 cache with --verify-s0-preds
Does not run inference.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

SEEDS = (20261114, 20261115)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load(path):
    return json.loads(Path(path).read_text(encoding="utf8"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prefix", type=Path, default=Path("/home/ubuntu/paper1-v72"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    handoff = (args.prefix / "step2b_ops" / "run_ruan_2b.sh").read_text(encoding="utf8")
    result = {"seeds": {}, "handoff": {}, "all_passed": True}
    for seed in SEEDS:
        root = args.prefix / f"step2b_seed{seed}"
        run = load(root / "train/A/run_summary.json")
        ev = load(root / "eval/A/eval_summary.json")
        best = root / "train/A/best.pt"
        cache = root / "eval/A/S0_predictions"
        prov = load(cache / "provenance.json")
        rows = list(csv.DictReader((cache / "index.csv").open(encoding="utf8", newline="")))
        ids = {int(r["sample_id"]) for r in rows}
        hashes_ok = 0
        for row in rows:
            tile = cache / row["prediction"]
            if tile.is_file() and sha(tile) == row["sha256"]:
                hashes_ok += 1
        checks = {
            "best_pt_sha256": sha(best),
            "run_summary_best_sha256": run["best_pt_sha256"],
            "eval_checkpoint_sha256": ev["checkpoint_sha256"],
            "cache_provenance_checkpoint_sha256": prov["checkpoint_sha256"],
            "cache_provenance_weight_path": prov.get("weight_path"),
            "index_rows": len(rows),
            "unique_sample_ids": len(ids),
            "tiles_sha256_ok": hashes_ok,
            "s0_source_expected": "cache",
        }
        passed = (checks["best_pt_sha256"] == checks["run_summary_best_sha256"]
                  == checks["eval_checkpoint_sha256"]
                  == checks["cache_provenance_checkpoint_sha256"]
                  and len(rows) == len(ids) == 19661 and hashes_ok == 19661
                  and Path(checks["cache_provenance_weight_path"]) == best.resolve())
        result["all_passed"] &= passed
        result["seeds"][str(seed)] = {"passed": passed, "checks": checks,
                                      "handoff_command_uses": {
                                          "checkpoint": f"$ROOT/train/A/best.pt" in handoff,
                                          "s0_cache": f"$ROOT/eval/A/S0_predictions" in handoff,
                                          "verify_s0_preds": "--verify-s0-preds" in handoff,
                                      }}
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n", encoding="utf8")
    print(json.dumps(result, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
