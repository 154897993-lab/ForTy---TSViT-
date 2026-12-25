"""Run stock eval_v72.py and eval_scg_v72.py for the 12 recalibrated selections.

The script is resumable: a step is skipped when its output already exists and
passes the validation-only / row-count checks. Two streams may run in parallel
(one process per stream) to use the four vCPUs more efficiently.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

WORK = Path("/home/ubuntu/paper1-v72/step2c_v73_2c0")
REPO = WORK / "repo"
INPUTS = Path("/home/ubuntu/paper1-v72/step2a_seed20261113/inputs")
DATA_ROOT = Path("/opt/dlami/nvme/paper1-v72-step2a/data_npz")
VAL_COUNT = 19661
SCG_ROWS = 4989


def utc() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf8"))


def base_args(checkpoint: str, output: Path, workers: int) -> list[str]:
    return ["--checkpoint", checkpoint, "--output", str(output),
            "--val-manifest", str(INPUTS / "validation_manifest.csv"),
            "--norm-stats", str(INPUTS / "norm_stats.json"),
            "--data-root", str(DATA_ROOT), "--storage", "tar_npz", "--scale-mode", "reflectance",
            "--batch-size", "32", "--workers", str(workers), "--device", "cuda:0",
            "--skip-sha256-check"]


def run(cmd: list[str], log_path: Path) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    with log_path.open("a", encoding="utf8") as log:
        log.write(f"\n[{utc()}] {' '.join(cmd)}\n")
        log.flush()
        subprocess.run(cmd, check=True, stdout=log, stderr=subprocess.STDOUT, env=env)


def verify_eval(folder: Path, group: str, seed: int) -> None:
    summary = read_json(folder / "eval_summary.json")
    if summary.get("split") != "validation" or summary.get("official_test_accessed") is not False:
        raise RuntimeError(f"{folder}: not a validation-only summary")
    if summary.get("samples") != VAL_COUNT:
        raise RuntimeError(f"{folder}: samples={summary.get('samples')}")
    if summary.get("group") != group or int(summary.get("train_seed")) != seed:
        raise RuntimeError(f"{folder}: group/seed mismatch")
    if summary.get("F_cloud") is None:
        raise RuntimeError(f"{folder}: missing F_cloud")


def verify_scg(folder: Path, group: str, seed: int) -> None:
    payload = read_json(folder / "scg_interface_check.json")
    if payload.get("split") != "validation" or payload.get("official_test_accessed") is not False:
        raise RuntimeError(f"{folder}: not a validation-only SCG receipt")
    if payload.get("group") != group or int(payload.get("train_seed")) != seed:
        raise RuntimeError(f"{folder}: SCG group/seed mismatch")
    if payload.get("block_count") != SCG_ROWS:
        raise RuntimeError(f"{folder}: block_count={payload.get('block_count')}")
    rows = sum(1 for _ in (folder / "scg_block_summary.csv").open(encoding="utf8")) - 1
    if rows != SCG_ROWS:
        raise RuntimeError(f"{folder}: {rows} SCG block rows")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selection", type=Path, default=WORK / "02_s0_scan" / "selection_2c0.json")
    parser.add_argument("--stream", type=int, default=1)
    parser.add_argument("--streams", type=int, default=2)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--mode", choices=("all", "eval", "scg"), default="all")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    selections = read_json(args.selection)["selections"]
    selections.sort(key=lambda row: (row["group"], row["seed"]))
    if not (1 <= args.stream <= args.streams):
        raise SystemExit("--stream must be within 1..streams")
    selections = [row for index, row in enumerate(selections)
                  if index % args.streams == args.stream - 1]
    status_path = WORK / "logs" / f"selected_evals_stream{args.stream}.json"
    status = {"stream": args.stream, "streams": args.streams, "workers": args.workers,
              "started_utc": utc(), "steps": []}
    for row in selections:
        group, seed, epoch = row["group"], int(row["seed"]), int(row["selected_epoch"])
        run_id = f"{group}_seed{seed}_epoch{epoch:02d}"
        checkpoint = row["checkpoint"]
        eval_dir = WORK / "03_eval" / run_id
        scg_dir = WORK / "04_scg" / run_id
        if args.mode in ("all", "eval"):
            if eval_dir.joinpath("eval_summary.json").exists():
                verify_eval(eval_dir, group, seed)
                print(f"[skip] eval {run_id}", flush=True)
            else:
                cmd = [sys.executable, str(REPO / "eval_v72.py"), *base_args(checkpoint, eval_dir, args.workers)]
                print(f"[run ] eval {run_id}", flush=True)
                if not args.dry_run:
                    run(cmd, WORK / "logs" / f"{run_id}_eval.log")
                    verify_eval(eval_dir, group, seed)
                status["steps"].append({"run_id": run_id, "step": "eval", "started_utc": utc()})
        if args.mode in ("all", "scg"):
            if scg_dir.joinpath("scg_interface_check.json").exists():
                verify_scg(scg_dir, group, seed)
                print(f"[skip] scg  {run_id}", flush=True)
            else:
                cmd = [sys.executable, str(REPO / "eval_scg_v72.py"), *base_args(checkpoint, scg_dir, args.workers)]
                print(f"[run ] scg  {run_id}", flush=True)
                if not args.dry_run:
                    run(cmd, WORK / "logs" / f"{run_id}_scg.log")
                    verify_scg(scg_dir, group, seed)
                status["steps"].append({"run_id": run_id, "step": "scg", "started_utc": utc()})
        status["completed_utc"] = utc()
        if not args.dry_run:
            status_path.write_text(json.dumps(status, indent=2) + "\n", encoding="utf8")
    print(json.dumps({"stream": args.stream, "selections": len(selections), "done": True}))


if __name__ == "__main__":
    main()
