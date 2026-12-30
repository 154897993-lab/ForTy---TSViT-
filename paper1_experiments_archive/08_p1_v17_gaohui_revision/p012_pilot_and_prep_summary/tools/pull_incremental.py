#!/usr/bin/env python3
"""Low-frequency incremental bundle puller for Stage B prep (local Windows)."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tarfile
import time
from datetime import datetime, timezone
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
STATE_PATH = BASE / "received" / "pull_state.json"
LOG_PATH = BASE / "logs" / "pull_incremental.log"
HOSTS = [
    {"name": "va", "ip": "54.236.11.198", "key": r"C:\Users\lenovo\.ssh\forest-key.pem"},
]
REMOTE = "/opt/dlami/nvme/p012_stageB_prep"


def log(msg):
    line = f"{datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')} {msg}"
    print(line, flush=True)
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(LOG_PATH, "a", encoding="utf8") as f:
        f.write(line + "\n")


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_state():
    if STATE_PATH.exists():
        try:
            return json.loads(STATE_PATH.read_text(encoding="utf8"))
        except Exception:
            pass
    return {h["name"]: [] for h in HOSTS}


def save_state(state):
    STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = STATE_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    os.replace(tmp, STATE_PATH)


def ssh_base(host):
    return ["ssh", "-i", host["key"], "-o", "BatchMode=yes", "-o", "ConnectTimeout=10",
            "-o", "ServerAliveInterval=5", "-o", "ServerAliveCountMax=2",
            f"ubuntu@{host['ip']}"]


def scp_base(host):
    return ["scp", "-i", host["key"], "-o", "BatchMode=yes", "-o", "ConnectTimeout=10",
            "-o", "ServerAliveInterval=5", "-o", "ServerAliveCountMax=2"]


def relocate_stac(local_dir):
    src = local_dir / "stac"
    if not src.exists():
        return 0
    dst = BASE / "stac"
    dst.mkdir(parents=True, exist_ok=True)
    moved = 0
    for p in sorted(src.iterdir()):
        if p.is_file():
            os.replace(p, dst / p.name)
            moved += 1
    try:
        src.rmdir()
    except Exception:
        pass
    return moved


def remote_cleanup(host, archive, timeout=20):
    try:
        fn = archive[:-len(".tar.gz")] if archive.endswith(".tar.gz") else archive
        cmd = (f"rm -f {REMOTE}/outbox/{archive} {REMOTE}/outbox/{archive}.sha256")
        subprocess.run(ssh_base(host) + [cmd], capture_output=True, text=True, timeout=timeout)
    except Exception as e:
        log(f"{host['name']} cleanup {archive} error={e}")


def safe_extract(tar_path, dst_dir):
    dst_dir = Path(dst_dir).resolve()
    with tarfile.open(tar_path, "r:gz") as tf:
        for m in tf.getmembers():
            if not m.isfile():
                continue
            target = (dst_dir / m.name).resolve()
            if not str(target).startswith(str(dst_dir) + os.sep):
                raise RuntimeError(f"unsafe tar member {m.name}")
        tf.extractall(dst_dir)


def sync_host(host, state, timeout=25):
    name = host["name"]
    pulled = set(state.get(name, []))
    try:
        r = subprocess.run(ssh_base(host) + [f"ls -1 {REMOTE}/outbox/*.sha256 2>/dev/null || true"],
                           capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        log(f"{name} ssh list timeout")
        return 0
    if r.returncode != 0:
        log(f"{name} ssh list rc={r.returncode} err={r.stderr.strip()[:200]}")
        return 0
    names = []
    for line in r.stdout.splitlines():
        line = line.strip()
        if not line:
            continue
        b = os.path.basename(line)
        if b.endswith(".sha256"):
            names.append(b[:-len(".sha256")])
    new = sorted(n for n in names if n not in pulled)
    if not new:
        return 0
    local_dir = BASE / "received" / name
    bundles_dir = local_dir / "_bundles"
    bundles_dir.mkdir(parents=True, exist_ok=True)
    got = 0
    for archive in new:
        tar_local = bundles_dir / archive
        sha_local = bundles_dir / (archive + ".sha256")
        ok = False
        for attempt in range(1, 3):
            try:
                cmd = scp_base(host) + [
                    f"ubuntu@{host['ip']}:{REMOTE}/outbox/{archive}",
                    f"ubuntu@{host['ip']}:{REMOTE}/outbox/{archive}.sha256",
                    str(bundles_dir) + os.sep,
                ]
                r = subprocess.run(cmd, capture_output=True, text=True, timeout=90)
                if r.returncode != 0:
                    raise RuntimeError(f"scp rc={r.returncode} {r.stderr.strip()[:160]}")
                expected = sha_local.read_text(encoding="utf8").split()[0].strip()
                actual = sha256_file(tar_local)
                if expected != actual:
                    raise RuntimeError(f"sha mismatch {actual} != {expected}")
                safe_extract(tar_local, local_dir)
                moved = relocate_stac(local_dir)
                ok = True
                break
            except Exception as e:
                log(f"{name} bundle {archive} attempt={attempt} error={type(e).__name__}: {e}")
                time.sleep(2)
        if ok:
            pulled.add(archive)
            got += 1
            log(f"{name} pulled {archive} bytes={tar_local.stat().st_size}")
            state[name] = sorted(pulled)
            save_state(state)
            remote_cleanup(host, archive)
    return got


def run_cycle(state, timeout=25):
    n = 0
    for host in HOSTS:
        n += sync_host(host, state, timeout)
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--loop", action="store_true")
    ap.add_argument("--interval", type=int, default=60)
    ap.add_argument("--once", action="store_true")
    args = ap.parse_args()
    state = load_state()
    if args.once:
        run_cycle(state)
        return
    if args.loop:
        pidfile = BASE / "logs" / "pull_incremental.pid"
        pidfile.write_text(str(os.getpid()), encoding="utf8")
        log(f"puller started pid={os.getpid()} interval={args.interval}s")
        while True:
            try:
                run_cycle(state)
            except Exception as e:
                log(f"cycle error {type(e).__name__}: {e}")
            time.sleep(args.interval)
    else:
        run_cycle(state)


if __name__ == "__main__":
    main()
