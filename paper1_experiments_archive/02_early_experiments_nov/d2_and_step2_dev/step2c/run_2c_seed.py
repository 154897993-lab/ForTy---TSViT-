"""Step 2C runner: train one 2C group for one seed, then S0-S3 evaluation.

Runs in the isolated step2c-dev worktree (base commit c508076 + 2C loss/tests/logging).
Frozen settings: 25 epochs, batch 32, FP32, kl_warmup_mode=epoch, lr 1e-3 -> 1e-5,
last-three-epoch selection on val_19661 S0.
Usage: python run_2c_seed.py --seed 20261114 --groups M-CAC P-CAC VF-CAC
"""
import argparse
import hashlib
import json
import math
import os
from datetime import datetime, timezone
from pathlib import Path
import signal
import subprocess
import sys
import time

import torch

REF = Path("/home/ubuntu/paper1-v72/step2a_seed20261113")
REPO = Path("/home/ubuntu/paper1-v72/step2c_dev/repo")
INPUTS = REF / "inputs"
DATA = Path("/opt/dlami/nvme/paper1-v72-step2a/data_npz")
COMMIT = "c508076f0e53a92509f61d97f389fc967883895a"
sys.path.insert(0, str(REPO))
from train_v72 import seed_everything  # noqa: E402
from v72_eval_common import build_forest_unet, initialization_hashes  # noqa: E402
EXPECT = {
    "train_20k.csv": "f854b2e2c65461cec2f043d57249310fae7cd681a6c70a12dd592a4e90af9229",
    "val_2000.csv": "17119879c9bbc2975885c1f46a20334c1c6f90e6be0b7d284d350a39e212c2d8",
    "validation_manifest.csv": "9e9f41aa8b3777654bf44f20ea3abecd3e509706541ea4ed33e8caef7ed24ac3",
    "norm_stats.json": "bbe9370b99efc208be45b0b609eacc99093e1a6d633f2d8caeeb7e158023d6a0",
    "cloud_haze_v2.py": "19b34161d244cd5c29e669d09a9b7f1e434d1cd7355f6edcad882312cccb81da",
}
REF_RUN = json.loads((REF / "train/A/run_summary.json").read_text(encoding="utf8"))
REF_CONFIG = REF_RUN["training_config"]
CODE_FILES = ("v72_losses.py", "train_v72.py", "v72_losses_2c_tests.py", "v72_losses_ref.py")
CODE_EXPECT = {
    "v72_losses.py": "1259ea017efe686a8280e0e0faabbd9c68879766b91fedc22d6c4635f5844c49",
    "train_v72.py": "29cfbc0471fa5a35c5b507951a3a7442460fa1c6b57fef2bd2885a22118ca8c0",
}


def utc():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sha(path):
    with Path(path).open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf8"))


def dump(path, obj):
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf8")
    os.replace(tmp, path)


def history_check(rows, *, final=False):
    if not rows:
        raise RuntimeError("No finished training epochs")
    for row in rows:
        numbers = [row["mean_loss"], row["lr"]]
        if row["val_forest_macro_f1"] is not None:
            numbers.append(row["val_forest_macro_f1"])
        if row["steps_in_epoch"] <= 0 or not all(math.isfinite(v) for v in numbers):
            raise RuntimeError("Non-finite training statistics or epoch with zero optimizer steps")
    losses = [x["mean_loss"] for x in rows]
    scores = [x["val_forest_macro_f1"] for x in rows]
    if len(rows) >= 6 and all(v is not None for v in scores):
        if min(losses[-3:]) > max(losses[:3]) and max(scores[-3:]) <= scores[0]:
            raise RuntimeError("Convergence fuse: three consecutive losses above the initial window and no S0 F1 gain")
    if final:
        if not all(v is not None for v in scores):
            raise RuntimeError("Complete validation scores are required")
        if min(losses[-3:]) >= min(losses[:3]) and max(scores[3:]) <= max(scores[:3]):
            raise RuntimeError("Convergence fuse: the completed run improves neither training loss nor S0 F1")


class Driver:
    def __init__(self, seed):
        self.seed = seed
        self.root = Path(f"/home/ubuntu/paper1-v72/step2c_seed{seed}")
        self.log = self.root / "logs"
        seed_everything(seed, deterministic=True)
        self.expected_init = initialization_hashes(build_forest_unet(16))
        self.state = {"commit": COMMIT, "seed": seed, "epochs": 25,
                      "initialization_expected": self.expected_init,
                      "instance_id": "i-073151d1565d3964e", "region": "us-east-1",
                      "official_test_accessed": False, "step2c_seed": seed}
        self.log.mkdir(parents=True, exist_ok=True)
        self._status = self.log / "phase2c_status.json"

    # bookkeeping
    def note(self, phase, **kwargs):
        self.state.update(phase=phase, updated_utc=utc(), **kwargs)
        dump(self._status, self.state)
        print(utc(), phase, kwargs, flush=True)

    def assert_code_state(self):
        assert subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip() == COMMIT
        changed = {line.strip() for line in subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=REPO, text=True).splitlines() if line.strip()}
        allowed = {"M v72_losses.py", "M train_v72.py",
                   "?? v72_losses_2c_tests.py", "?? v72_losses_ref.py"}
        unexpected = {line for line in changed if line not in allowed}
        assert not unexpected, f"unexpected 2C worktree changes: {sorted(unexpected)}"
        for name, digest in EXPECT.items():
            assert sha((REPO if name == "cloud_haze_v2.py" else INPUTS) / name) == digest, name
        self.state["code_state"] = {name: sha(REPO / name) for name in CODE_FILES}
        for name, digest in CODE_EXPECT.items():
            assert self.state["code_state"][name] == digest, f"2C code drifted: {name}"

    # phases
    def run(self, phase, command, *, checkpoint_watch=None):
        dest = self.log / f"{phase}.log"
        started_utc = utc()
        started = time.perf_counter()
        last_mtime = None
        with dest.open("wb") as log:
            proc = subprocess.Popen([sys.executable, "-u", *map(str, command)], cwd=REPO, stdout=log,
                                    stderr=subprocess.STDOUT, start_new_session=True)
            self.note(phase, child_pid=proc.pid, phase_started_utc=started_utc, checkpoint_epoch=0)
            try:
                while proc.poll() is None:
                    if checkpoint_watch is not None and Path(checkpoint_watch).is_file():
                        mtime = Path(checkpoint_watch).stat().st_mtime_ns
                        if mtime != last_mtime:
                            snap = torch.load(checkpoint_watch, map_location="cpu", weights_only=True)
                            history_check(snap["history"])
                            last_mtime = mtime
                            self.state.update(checkpoint_epoch=snap["epoch"], last_epoch_metrics=snap["history"][-1],
                                              updated_utc=utc())
                            dump(self._status, self.state)
                            print("EPOCH_COMMITTED", phase, snap["history"][-1], flush=True)
                            del snap
                    time.sleep(8)
            except BaseException:
                if proc.poll() is None:
                    os.killpg(proc.pid, signal.SIGTERM)
                    try:
                        proc.wait(timeout=25)
                    except subprocess.TimeoutExpired:
                        os.killpg(proc.pid, signal.SIGKILL)
                        proc.wait()
                raise
            if proc.returncode:
                tail = dest.read_text(encoding="utf8", errors="replace").splitlines()[-12:]
                raise RuntimeError(f"{phase} exit code {proc.returncode}: {' | '.join(tail)}")
        self.state.setdefault("timings", {})[phase] = {
            "start_utc": started_utc, "end_utc": utc(), "wall_seconds": time.perf_counter() - started}
        self.note(phase + "_OK", child_pid=None)

    def train_cmd(self, group):
        return ["train_v72.py", "--group", group, "--seed", str(self.seed), "--epochs", "25",
                "--batch-size", "32", "--eval-batch-size", "32", "--precision", "float32", "--workers", "4",
                "--lr", "0.001", "--lr-min", "0.00001", "--kl-warmup-mode", "epoch", "--device", "cuda:0",
                "--storage", "tar_npz", "--data-root", DATA, "--train-manifest", INPUTS / "train_20k.csv",
                "--monitor-val-manifest", INPUTS / "val_2000.csv",
                "--select-val-manifest", INPUTS / "validation_manifest.csv",
                "--norm-stats", INPUTS / "norm_stats.json", "--skip-sha256-check",
                "--output", self.root / "train" / group, "--log-every", "20"]

    def validation_args(self):
        return ["--val-manifest", INPUTS / "validation_manifest.csv", "--norm-stats", INPUTS / "norm_stats.json",
                "--data-root", DATA, "--storage", "tar_npz", "--batch-size", "32", "--workers", "4",
                "--device", "cuda:0", "--skip-sha256-check"]

    def verify_train(self, group):
        target = self.root / "train" / group
        data = load_json(target / "run_summary.json")
        assert data["training_completed"] and data["last_completed_epoch"] == 25 and data["group"] == group
        assert data["seed"] == self.seed and data["git_commit"] == COMMIT[:7]
        assert data["training_config"] == REF_CONFIG, "training config drifted from Step 2A reference"
        assert data["batch_size"] == 32 and data["precision"] == "float32"
        assert len(data["history"]) == 25 and data["steps_completed"] == sum(r["steps_in_epoch"] for r in data["history"])
        assert [r["steps_in_epoch"] for r in data["history"]] == [r["steps_in_epoch"] for r in REF_RUN["history"]]
        history_check(data["history"], final=True)
        scores = data["last3_select_s0_scores"]
        assert [row["epoch"] for row in scores] == [23, 24, 25]
        assert all(math.isfinite(row["s0_forest_macro_f1"]) for row in scores)
        assert all(sha(target / f"epoch_{row['epoch']}.pt") == row["candidate_sha256"] for row in scores)
        chosen = max(scores, key=lambda row: (row["s0_forest_macro_f1"], -row["epoch"]))
        assert data["selected_last3_epoch"] == chosen["epoch"] and sha(target / "best.pt") == data["best_pt_sha256"]
        best = torch.load(target / "best.pt", map_location="cpu", weights_only=True)
        assert best["epoch"] == chosen["epoch"] and best["val_select_clean"]["samples"] == 19661
        assert best["val_select_clean"]["metrics"]["forest_macro_f1"] == chosen["s0_forest_macro_f1"]
        target_hashes = dict(train_manifest_sha256=EXPECT["train_20k.csv"],
                             monitor_val_manifest_sha256=EXPECT["val_2000.csv"],
                             select_val_manifest_sha256=EXPECT["validation_manifest.csv"],
                             norm_stats_sha256=EXPECT["norm_stats.json"],
                             cloud_haze_v2_sha256=EXPECT["cloud_haze_v2.py"])
        assert all(data[k] == v and best["provenance"][k] == v for k, v in target_hashes.items())
        assert data["initial_trunk_sha256"] == self.expected_init["initial_trunk_sha256"]
        assert data["initial_head_sha256"] == self.expected_init["initial_head_sha256"]
        for row in data["history"]:
            weights = row.get("per_class_mean_weight")
            assert isinstance(weights, dict) and len(weights) == 8, \
                "2C history must log per_class_mean_weight for all 8 classes"
        self.state.setdefault("initial_hashes", {})[group] = {
            "initial_trunk_sha256": data["initial_trunk_sha256"],
            "initial_head_sha256": data["initial_head_sha256"]}
        return data

    def verify_eval(self, group, filename, folder, generator):
        summary = load_json(folder / filename)
        assert summary["group"] == group and summary["generator"] == generator and summary["samples"] == 19661
        assert summary["split"] == "validation" and summary["official_test_accessed"] is False
        assert summary["val_manifest_sha256"] == EXPECT["validation_manifest.csv"]
        assert summary["checkpoint_sha256"] == sha(self.root / "train" / group / "best.pt")
        assert summary["cloud_haze_v2_sha256"] == EXPECT["cloud_haze_v2.py"]
        assert summary["norm_stats_sha256"] == EXPECT["norm_stats.json"]
        if generator == "cloud_haze_v2":
            assert summary["F_cloud"] is not None and len(summary["scenarios"]) == 10
            assert all(x["forest_macro_f1"] is not None for x in summary["scenarios"].values())
        else:
            assert summary["passed"] and summary["zero_finetuning"]
            assert summary["mean_forest_macro_f1_across_cloud_seeds"] is not None
        return summary

    def evaluate(self, group):
        folder = self.root / "eval" / group
        args = ["eval_v72.py", "--checkpoint", self.root / "train" / group / "best.pt", *self.validation_args(),
                "--output", folder]
        self.run(f"{group}_EVAL", args)
        return self.verify_eval(group, "eval_summary.json", folder, "cloud_haze_v2")

    def second_generator(self, group):
        folder = self.root / "eval" / "SCG" / group
        self.run(f"{group}_SCG", ["eval_scg_v72.py", "--checkpoint", self.root / "train" / group / "best.pt",
                                  *self.validation_args(), "--output", folder])
        return self.verify_eval(group, "scg_interface_check.json", folder, "SatelliteCloudGenerator")

    def summary(self, groups):
        metrics = {}
        for group in groups:
            ev = load_json(self.root / "eval" / group / "eval_summary.json")
            run = load_json(self.root / "train" / group / "run_summary.json")
            scen = ev["forest_macro_f1_by_scene"]
            selected = run["selected_last3_epoch"]
            weights = next(row["per_class_mean_weight"] for row in run["history"]
                           if row["epoch"] == selected)
            metrics[group] = {
                "S0": scen["S0"], "S1": scen["S1"], "S2": scen["S2"], "S3": scen["S3"],
                "F_cloud": ev["F_cloud"],
                "selected_last3_epoch": selected,
                "best_pt_sha256": run["best_pt_sha256"],
                "initial_trunk_sha256": run["initial_trunk_sha256"],
                "initial_head_sha256": run["initial_head_sha256"],
                "per_class_mean_weight_selected_epoch": weights,
                "peak_vram_reserved_mb": run["peak_vram_reserved_mb"],
                "train_wall_seconds": run["timing_seconds"]["total_wall_s"],
            }
        receipt = {"status": f"STEP2C_SEED{self.seed}_COMPLETE", "git_commit": COMMIT,
                   "seed": self.seed, "epochs": 25, "official_test_accessed": False,
                   "code_state": self.state.get("code_state", {}),
                   "initialization_expected": self.expected_init,
                   "initialization_by_group": self.state.get("initial_hashes", {}),
                   "metrics": metrics, "timings": self.state.get("timings", {}),
                   "note": "2C method matrix uses the isolated step2c-dev worktree; U-CAC baseline is "
                           "the Step 2B CAC run of the same seed. No SCG evaluation for 2C."}
        dump(self.root / "phase2c_seed_summary.json", receipt)
        print(json.dumps(receipt, ensure_ascii=False, indent=1), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--groups", nargs="+", default=["M-CAC", "P-CAC", "VF-CAC"])
    args = parser.parse_args()
    driver = Driver(args.seed)
    driver.assert_code_state()
    for group in args.groups:
        driver.note(f"{group}_TRAIN", child_pid=None, checkpoint_epoch=0)
        driver.run(f"{group}_TRAIN", driver.train_cmd(group),
                   checkpoint_watch=driver.root / "train" / group / "last.pt")
        driver.verify_train(group)
        driver.evaluate(group)
    driver.summary(args.groups)
    driver.note("COMPLETE", child_pid=None)


if __name__ == "__main__":
    try:
        main()
    except BaseException as exc:
        traceback_note = f"FAILED: {exc}"
        try:
            root = Path(f"/home/ubuntu/paper1-v72/step2c_seed{[a for a in sys.argv if a.isdigit()][0]}")
            (root / "logs").mkdir(parents=True, exist_ok=True)
            (root / "logs/FAILED.txt").write_text(traceback_note, encoding="utf8")
        finally:
            raise
