"""CPU checks for the pinned Step 2A trainer, without opening official test."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import torch


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "_source"
COMMIT = "326d1987c7c48458ea300ed985666153916aba9d"
sys.path.insert(0, str(SOURCE))
import train_v72
from v72_losses import verify_invalid_pixel_isolation


def same(a, b):
    if isinstance(a, torch.Tensor):
        return isinstance(b, torch.Tensor) and torch.equal(a, b)
    if isinstance(a, dict):
        return isinstance(b, dict) and a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    if isinstance(a, (tuple, list)):
        return type(a) is type(b) and len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    return a == b


def run(folder, *args, expect=None):
    wrapper = f"import train_v72 as t; t.git_head_commit=lambda: {COMMIT!r}; t.main()"
    cmd = [sys.executable, "-c", wrapper, "--device", "cpu", "--group", "CAC",
           "--epochs", "4", "--batch-size", "2", "--eval-batch-size", "2",
           "--seed", "20261113", "--base-channels", "4", "--synthetic-smoke",
           "--synthetic-train-size", "2", "--synthetic-val-size", "2", "--output", str(folder), *args]
    proc = subprocess.run(cmd, cwd=SOURCE, env={**os.environ, "CUDA_VISIBLE_DEVICES": "",
                          "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2"}, capture_output=True, text=True)
    if expect:
        assert proc.returncode and expect in proc.stderr, proc.stderr
    else:
        assert proc.returncode == 0, proc.stderr


def main():
    torch.set_num_threads(2)
    isolation = verify_invalid_pixel_isolation(("G",))
    assert isolation["all_passed"], isolation
    (ROOT / "G无效像元隔离_CPU.json").write_text(json.dumps(
        {"commit": COMMIT, "scope": "G production loss and masked metrics, synthetic logits", **isolation},
        indent=2) + "\n", encoding="utf8")
    with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
        continuous, interrupted = (Path(tmp) / name for name in ("continuous", "interrupted"))
        run(continuous)
        run(interrupted, "--stop-after-epoch", "2")
        mid = torch.load(interrupted / "last.pt", map_location="cpu", weights_only=False)
        assert (mid["epoch"], mid["global_step"]) == (2, 2)
        run(interrupted, "--resume", "--lr", "0.002", expect="Resume provenance mismatch")
        run(interrupted, "--resume")
        full = torch.load(continuous / "last.pt", map_location="cpu", weights_only=False)
        resumed = torch.load(interrupted / "last.pt", map_location="cpu", weights_only=False)
        keys = ("state_dict", "optimizer", "scheduler", "epoch", "global_step")
        comparisons = {key: same(full[key], resumed[key]) for key in keys}
        full_summary, resumed_summary = [
            json.loads((folder / "run_summary.json").read_text(encoding="utf8"))
            for folder in (continuous, interrupted)]
        comparisons["history"] = same(full_summary["history"], resumed_summary["history"])
        comparisons["selected_epoch"] = full_summary["selected_last3_epoch"] == resumed_summary["selected_last3_epoch"]
        full_best, resumed_best = [
            torch.load(folder / "best.pt", map_location="cpu", weights_only=False)
            for folder in (continuous, interrupted)]
        comparisons["best_weights"] = same(full_best["state_dict"], resumed_best["state_dict"])
        assert all(comparisons.values()), comparisons
        run(interrupted, "--resume", expect="No remaining epochs")
    (ROOT / "断点续跑_CPU.json").write_text(json.dumps(
        {"commit": COMMIT, "scope": "CPU synthetic CAC, single batch per epoch",
         "stopped_at_epoch": 2, "completed_epochs": 4, "compared_equal": comparisons,
         "changed_lr_rejected": True, "completed_run_resume_rejected": True,
         "official_test_accessed": False}, indent=2) + "\n", encoding="utf8")
    print(comparisons)


if __name__ == "__main__":
    main()
