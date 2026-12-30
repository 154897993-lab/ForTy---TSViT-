#!/usr/bin/env python3
"""Single-instance low-frequency B-3200 batch puller (Windows local).

Polls remote /opt/dlami/nvme/p012_stageB_3200/batches for batch_*.sha256,
downloads tar.gz, verifies SHA-256, saves locally, writes remote ACK.
"""
from __future__ import annotations
import argparse, json, os, subprocess, sys, time, hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LOCAL_BATCHES = ROOT / "batches"
LOGS = ROOT / "logs"
KEY = r"C:/Users/lenovo/.ssh/forest-key.pem"
HOST = "ubuntu@54.236.11.198"
BIND_ADDRESS = "192.168.1.204"
REMOTE = "/opt/dlami/nvme/p012_stageB_3200"


def sha256_file(p: Path):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def ssh(args, input_text=None, timeout=90):
    cmd = ["ssh", "-i", KEY, "-o", "StrictHostKeyChecking=no", "-o", "ConnectTimeout=15",
           "-o", "ServerAliveInterval=15", "-o", f"BindAddress={BIND_ADDRESS}", HOST] + args
    return subprocess.run(cmd, input=input_text, text=True, capture_output=True, encoding="utf-8", errors="replace", timeout=timeout)


def scp(args, timeout=180):
    cmd = ["scp", "-i", KEY, "-o", "StrictHostKeyChecking=no", "-o", "ConnectTimeout=15",
           "-o", f"BindAddress={BIND_ADDRESS}"] + args
    return subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout)


def load_state(p: Path):
    if p.exists():
        try:
            return json.loads(p.read_text(encoding="utf8"))
        except Exception:
            pass
    return {"verified": {}, "updated_utc": None}


def save_state(p: Path, st):
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(json.dumps(st, indent=2, sort_keys=True), encoding="utf8")
    os.replace(tmp, p)


def acquire_lock():
    import msvcrt
    f = open(LOGS / "pull_b3200.lock", "a+")
    try:
        f.seek(0)
        msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
    except OSError:
        print("another puller holds the lock", flush=True)
        raise SystemExit(2)
    return f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--interval", type=int, default=30)
    ap.add_argument("--until", type=int, default=50)
    args = ap.parse_args()
    LOCAL_BATCHES.mkdir(parents=True, exist_ok=True)
    LOGS.mkdir(parents=True, exist_ok=True)
    lockf = acquire_lock()
    state_path = LOGS / "pull_state.json"
    state = load_state(state_path)
    log_path = LOGS / "pull_b3200.log"

    def log(msg):
        line = f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} {msg}"
        print(line, flush=True)
        with open(log_path, "a", encoding="utf8") as f:
            f.write(line + "\n")

    log(f"puller start interval={args.interval} until={args.until}")
    while True:
        try:
            r = ssh(["ls -1 " + REMOTE + "/batches/batch_*.sha256 2>/dev/null || true"], timeout=60)
            names = []
            for line in r.stdout.splitlines():
                line = line.strip()
                if line.endswith(".sha256"):
                    names.append(Path(line).name[:-7])
            for stem in sorted(names):
                if stem in state["verified"]:
                    continue
                # get expected sha
                r2 = ssh(["cat " + REMOTE + "/batches/" + stem + ".sha256"], timeout=60)
                if r2.returncode != 0 or not r2.stdout.strip():
                    continue
                expected = r2.stdout.strip().split()[0]
                local_tar = LOCAL_BATCHES / (stem + ".tar.gz")
                local_sha = LOCAL_BATCHES / (stem + ".sha256")
                if local_tar.exists() and sha256_file(local_tar) == expected:
                    ok = True
                else:
                    tmp = LOCAL_BATCHES / (stem + ".tar.gz.part")
                    if tmp.exists():
                        tmp.unlink()
                    r3 = scp([HOST + ":" + REMOTE + "/batches/" + stem + ".tar.gz", str(tmp)], timeout=300)
                    if r3.returncode != 0 or not tmp.exists():
                        log(f"download failed {stem}: {r3.stderr[-300:]}")
                        continue
                    got = sha256_file(tmp)
                    if got != expected:
                        log(f"sha mismatch {stem}: {got} != {expected}; retry later")
                        try:
                            tmp.unlink()
                        except Exception:
                            pass
                        continue
                    os.replace(tmp, local_tar)
                    ok = True
                if ok:
                    local_sha.write_text(f"{expected}  {stem}.tar.gz\n", encoding="utf8")
                    # remote ACK
                    ack = ssh(["cat > " + REMOTE + "/ack/" + stem + ".ack"], input_text=expected + "\n", timeout=60)
                    state["verified"][stem] = {
                        "sha256": expected,
                        "bytes": local_tar.stat().st_size,
                        "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                        "ack_rc": ack.returncode,
                    }
                    state["updated_utc"] = state["verified"][stem]["utc"]
                    save_state(state_path, state)
                    log(f"verified {stem} sha={expected[:16]} bytes={local_tar.stat().st_size} ack_rc={ack.returncode}")
            if len(state["verified"]) >= args.until:
                log(f"puller complete verified={len(state['verified'])}; exiting")
                break
        except subprocess.TimeoutExpired as ex:
            log(f"ssh timeout: {ex}")
        except Exception as ex:
            log(f"loop error: {type(ex).__name__}: {ex}")
        time.sleep(args.interval)
    # release lock
    try:
        import msvcrt
        lockf.seek(0)
        msvcrt.locking(lockf.fileno(), msvcrt.LK_UNLCK, 1)
    except Exception:
        pass
    lockf.close()


if __name__ == "__main__":
    main()
