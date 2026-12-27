"""Run the Ruan side of ForTy Step 2B on the shared, frozen EC2 instance."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from urllib.request import ProxyHandler, Request, build_opener


HOME = Path("/home/ubuntu/paper1-v72")
REF = HOME / "step2a_seed20261113"
OPS = HOME / "step2b_ops"
PYTHON = Path("/opt/dlami/nvme/paper1-v72-step1/chong-paper1/bin/python")
DATA = Path("/opt/dlami/nvme/paper1-v72-step2a/data_npz")
COMMIT = "c508076f0e53a92509f61d97f389fc967883895a"
INSTANCE = "i-073151d1565d3964e"
N_VAL = 19661
N_TRAIN = 20000
SEEDS = {
    20261114: (
        "b24adc26a06d9e3867313b9863a77bdfef3aae4e285332564be61b7583e58134",
        "368f3fce41f26f53cd574ae8fc626e6634a13f02c2c4a7c6ca5123d839834967",
    ),
    20261115: (
        "d9bf2d0614313859dd417078f9a3f3beb7691bb6a210b4ec0e908b5e2de5eaa2",
        "665688d2db2664eb1e5c13f72bfcc477d255eacf35b4c4dc679e09f0f8c86214",
    ),
}


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def csv_rows(path):
    with path.open(encoding="utf-8", newline="") as handle:
        yield from csv.DictReader(handle)


def identity():
    host = "http://169.254.169.254"
    client = build_opener(ProxyHandler({}))
    token_request = Request(host + "/latest/api/token", method="PUT",
                            headers={"X-aws-ec2-metadata-token-ttl-seconds": "60"})
    with client.open(token_request, timeout=3) as response:
        token = response.read().decode()
    doc_request = Request(host + "/latest/dynamic/instance-identity/document",
                          headers={"X-aws-ec2-metadata-token": token})
    with client.open(doc_request, timeout=3) as response:
        return json.load(response)


def gpu_idle():
    active = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid,process_name", "--format=csv,noheader"],
        text=True,
    ).strip()
    require(not active, f"GPU is in use. Wait for handoff or existing job completion: {active}")


def check_handoff():
    require(sys.flags.optimize == 0, "Do not run this script with Python optimization")
    require(Path(sys.executable) == PYTHON, f"Run with the frozen interpreter: {PYTHON}")
    instance = identity()
    require((instance["instanceId"], instance["instanceType"], instance["region"])
            == (INSTANCE, "g5.xlarge", "us-east-1"), "Unexpected EC2 instance")
    log = (OPS / "driver_all.log").read_text(encoding="utf-8").strip().splitlines()
    require(log and log[-1].startswith("ALL_DONE "), "Gao's two-seed driver has not reached ALL_DONE")
    for seed in SEEDS:
        status = read_json(HOME / f"step2b_seed{seed}" / "logs" / "phase2b_status.json")
        require(status["phase"] == "COMPLETE" and status["seed"] == seed
                and status["commit"] == COMMIT and status["official_test_accessed"] is False,
                f"Gao's seed {seed} has not reached the expected COMPLETE state")
    gpu_idle()


def verify_inputs(gao):
    git_head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=gao.REPO, text=True).strip()
    require(git_head == COMMIT == gao.COMMIT, "The repository commit differs from the frozen commit")
    require(Path(gao.DATA) == DATA and Path(gao.INPUTS) == REF / "inputs", "Gao runner paths changed")
    for name, expected in gao.EXPECT.items():
        file = (gao.REPO if name == "cloud_haze_v2.py" else gao.INPUTS) / name
        require(digest(file) == expected, f"Frozen file hash mismatch: {name}")
    torch = gao.torch
    import numpy as np
    require((sys.version.split()[0], torch.__version__, torch.version.cuda, np.__version__)
            == ("3.12.3", "2.13.0+cu126", "12.6", "2.5.4"), "Python, PyTorch, CUDA or NumPy drift")
    gpu = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"], text=True
    ).strip()
    require(gpu == "NVIDIA A10G, 595.112.07", f"Unexpected GPU or driver: {gpu}")
    stage_train = read_json(REF / "logs" / "stage_train_timing.json")
    stage_val = read_json(REF / "logs" / "stage_validation_timing.json")
    require(stage_train["verified_files"] == N_TRAIN and stage_train["npz_sha256_calls"] == N_TRAIN
            and stage_val["succeeded"] and stage_val["sha256_calls"] == N_VAL,
            "Could not confirm the earlier NPZ staging hashes")
    ids = {}
    manifests = (("train_20k.csv", "train", N_TRAIN),
                 ("validation_manifest.csv", "validation", N_VAL),
                 ("val_2000.csv", "validation", 2000))
    for filename, split, count in manifests:
        found = {}
        for row in csv_rows(gao.INPUTS / filename):
            sample = row["sample_id"]
            member = row["archive_member"]
            require(row["split"] == split and sample.isdecimal() and member == f"{sample}.npz"
                    and sample not in found, f"Unexpected input row in {filename}: {sample}")
            path = DATA / split / member
            require(path.is_file() and path.stat().st_size == int(row["npz_bytes"]),
                    f"Missing or wrong-size cached NPZ: {path}")
            found[sample] = row["block_id"]
        require(len(found) == count, f"Unexpected row count in {filename}")
        ids[filename] = found
    return ids["validation_manifest.csv"]


def verify_cache(root, seed, validation, gao):
    a = root / "train" / "A" / "best.pt"
    cache = root / "eval" / "A" / "S0_predictions"
    meta = read_json(cache / "provenance.json")
    require(meta["split"] == "validation" and meta["official_test_accessed"] is False
            and meta["train_seed"] == seed and meta["group"] == "A"
            and meta["checkpoint_sha256"] == digest(a)
            and meta["val_manifest_sha256"] == gao.EXPECT["validation_manifest.csv"],
            f"Wrong A checkpoint or S0 cache for seed {seed}")
    seen = {}
    for row in csv_rows(cache / "index.csv"):
        sample = row["sample_id"]
        expected = f"tiles/{sample}.npz"
        require(sample in validation and sample not in seen and row["prediction"] == expected
                and re.fullmatch(r"[0-9a-f]{64}", row["sha256"])
                and (cache / expected).is_file(), f"Missing or invalid A prediction: {sample}")
        seen[sample] = row["block_id"]
    require(seen == validation, f"Wrong S0 cache sample IDs or blocks for seed {seed}")
    return a, cache


def verify_tabular(folder, summary):
    metrics = list(csv_rows(folder / "metrics.csv"))
    blocks = list(csv_rows(folder / "block_confusions.csv"))
    expected = set(summary["scenarios"])
    key = lambda row: row["scene"] + (":" + row["cloud_seed"] if row["cloud_seed"] else "")
    require(metrics and {"class", "pa", "ua", "f1", "support"}.issubset(metrics[0])
            and {key(row) for row in metrics} == expected, "Per-class metrics missing")
    require(blocks and {"block_id", "confusion"}.issubset(blocks[0])
            and {key(row) for row in blocks} == expected, "Spatial confusion matrices missing")
    require(all("confusion" in row for row in summary["scenarios"].values()), "Pooled confusion matrices missing")


def evaluate_atomic(driver, label, command, dest, verify):
    if dest.exists():
        verify(dest)
        print(f"REUSE {label}: {dest}", flush=True)
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    pending = Path(tempfile.mkdtemp(prefix=f".{dest.name}-pending-", dir=dest.parent))
    driver.run(label, [*command, "--output", pending])
    verify(pending)
    require(not dest.exists(), f"Output already published by another process: {dest}")
    pending.rename(dest)


def verify_ar(folder, driver, a, gao):
    summary = read_json(folder / "eval_summary.json")
    require(summary["group"] == "A+R" and summary["train_seed"] == driver.seed
            and summary["split"] == "validation" and summary["samples"] == N_VAL
            and summary["official_test_accessed"] is False and summary["s0_source"] == "cache"
            and summary["s0_cache_predictions_verified"]
            and summary["checkpoint_sha256"] == digest(a)
            and summary["val_manifest_sha256"] == gao.EXPECT["validation_manifest.csv"]
            and summary["norm_stats_sha256"] == gao.EXPECT["norm_stats.json"]
            and summary["cloud_haze_v2_sha256"] == gao.EXPECT["cloud_haze_v2.py"],
            "A+R did not verify the same-seed A checkpoint and S0 cache")
    verify_tabular(folder, summary)
    source = read_json(driver.root / "eval" / "A" / "eval_summary.json")
    require(summary["scenarios"]["S0"]["confusion"] == source["scenarios"]["S0"]["confusion"],
            "A+R S0 confusion differs from the same-seed A result")


def run_seed(driver, a, cache, gao):
    driver.log.mkdir(parents=True, exist_ok=True)
    driver.note("Ruan_start")
    for group in ("G", "DualSup"):
        target = driver.root / "train" / group
        summary = target / "run_summary.json"
        if not (summary.is_file() and read_json(summary).get("training_completed")):
            command = driver.train_cmd(group)
            if (target / "last.pt").is_file():
                checkpoint = gao.torch.load(target / "last.pt", map_location="cpu", weights_only=True)
                require(checkpoint["epoch"] < 25, f"{target}: epoch 25 exists without a complete summary; retain it for review")
                command += ["--resume"]
            driver.run(f"{group}_TRAIN", command, checkpoint_watch=target / "last.pt")
        driver.verify_train(group)
        best = target / "best.pt"

        def standard(folder):
            report = driver.verify_eval(group, "eval_summary.json", folder, "cloud_haze_v2")
            verify_tabular(folder, report)

        evaluate_atomic(driver, f"{group}_EVAL",
                        ["eval_v72.py", "--checkpoint", best, *driver.validation_args()],
                        driver.root / "eval" / group, standard)
        evaluate_atomic(driver, f"{group}_SCG",
                        ["eval_scg_v72.py", "--checkpoint", best, *driver.validation_args()],
                        driver.root / "eval" / "SCG" / group,
                        lambda folder: driver.verify_eval(group, "scg_interface_check.json", folder,
                                                          "SatelliteCloudGenerator"))
    evaluate_atomic(driver, "A_PLUS_R",
                    ["eval_ar_v72.py", "--checkpoint", a, "--s0-preds-dir", cache,
                     "--verify-s0-preds", *driver.validation_args()],
                    driver.root / "eval" / "A_plus_R", lambda folder: verify_ar(folder, driver, a, gao))

    def verify_pair(folder):
        summary = read_json(folder / "paired_bootstrap.json")
        require(summary["train_seed"] == driver.seed and summary["contrast"] == "CAC-DualSup"
                and summary["split"] == "validation" and summary["repeats"] == 2000
                and summary["val_manifest_sha256"] == gao.EXPECT["validation_manifest.csv"],
                "Unexpected paired-bootstrap provenance")

    ev = driver.root / "eval"
    evaluate_atomic(driver, "PAIRED_BOOTSTRAP",
                    ["eval_v72.py", "--paired-bootstrap", ev / "CAC", ev / "DualSup"],
                    ev / "paired_CAC_vs_DualSup", verify_pair)
    driver.note("COMPLETE", child_pid=None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, choices=tuple(SEEDS), help="Default is both new seeds")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="Read-only handoff and reference-input verification")
    mode.add_argument("--run", action="store_true", help="Explicitly start the handoff workload")
    args = parser.parse_args()
    chosen = [args.seed] if args.seed else list(SEEDS)
    if not (args.check or args.run):
        for seed in chosen:
            print(f"{seed}: G (train, S0–S3, SCG), DualSup (train, S0–S3, SCG), A+R, paired bootstrap")
        print("Plan only. --check checks the handoff. --run starts work after handoff.")
        return

    check_handoff()
    sys.path.insert(0, str(OPS))
    import run_2b_seed as gao

    class RuanDriver(gao.Driver):
        def __init__(self, seed):
            super().__init__(seed)
            self.log = self.root / "logs" / "ruan"
            self._status = self.log / "phase2b_ruan_status.json"

        def run(self, phase, command, **kwargs):
            gpu_idle()
            base = phase
            attempt = 2
            while (self.log / f"{phase}.log").exists():
                phase = f"{base}_{attempt}"
                attempt += 1
            return super().run(phase, command, **kwargs)

    validation = verify_inputs(gao)
    jobs = []
    for seed in chosen:
        driver = RuanDriver(seed)
        driver.assert_frozen()
        require((driver.expected_init["initial_trunk_sha256"], driver.expected_init["initial_head_sha256"])
                == SEEDS[seed], f"Initialization mismatch for {seed}")
        driver.verify_train("A")
        driver.verify_train("CAC")
        driver.verify_eval("A", "eval_summary.json", driver.root / "eval" / "A", "cloud_haze_v2")
        driver.verify_eval("CAC", "eval_summary.json", driver.root / "eval" / "CAC", "cloud_haze_v2")
        jobs.append((driver, *verify_cache(driver.root, seed, validation, gao)))
    print(f"Handoff preflight passed: {chosen}", flush=True)
    if args.check:
        return

    import fcntl
    lock_path = HOME / "step2b_ruan.lock"
    with lock_path.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for driver, a, cache in jobs:
            gpu_idle()
            run_seed(driver, a, cache, gao)


if __name__ == "__main__":
    main()
