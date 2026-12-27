"""Monitor the current PASTIS run and take the first safe GPU handoff."""

import concurrent.futures
import hashlib
import subprocess
import time
import zipfile
from pathlib import Path

from handoff_g4_fold5 import TARGET_SESSION, handoff
from launch_g4 import HERE, RUN, checked, ssh


FOLDS = (2, 3, 4, 5)
FINAL = "$HOME/pastis-g4-official-20261215"
DELIVERY = HERE.parents[1] / "ForTy160k与PASTIS_交付_20261214"


def probe(index):
    fold = FOLDS[index]
    command = f'''cd ~/pastis-{RUN}-fold{fold} && {{
grep -E 'G4_(FOLD_COMPLETE|COMPLETE|HANDOFF_READY)' run.log | tail -3;
grep G4_PROGRESS run.log | tail -1;
if tmux has-session -t =pastis-g4-fold{fold} 2>/dev/null; then echo TRAIN_SESSION; fi;
if test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"; then echo GPU_IDLE; fi;
if test -s CACstar/last.pt; then echo CAC_CHECKPOINT; fi;
if test -s CACstar/receipt.json; then echo CAC_COMPLETE; fi;
if test -s ~/pastis-{RUN}-fold5-handoff/cache_stage.ready; then echo HANDOFF_CACHE_READY; fi;
}}'''
    return checked(ssh(index, command), f"probe Fold {fold}").decode()


def deliver():
    expected = checked(ssh(1, f'cat "{FINAL}/archive_s3_receipt.txt"'), "read final S3 receipt").decode().strip()
    package = checked(ssh(1, f'cat "{FINAL}/PASTIS_Table4_official.zip"'), "download final package")
    if hashlib.sha256(package).hexdigest() != expected.split()[0]:
        raise ValueError("Delivery SHA does not match the S3 receipt")
    target = DELIVERY / "PASTIS_Table4_官方五折终测与回执.zip"
    temp = target.with_suffix(".tmp")
    temp.write_bytes(package)
    with zipfile.ZipFile(temp) as archive:
        assert archive.testzip() is None
        print(archive.read("Table4_mean_sd.csv").decode(), flush=True)
    temp.replace(target)
    target.with_suffix(".sha256.txt").write_text(expected + "\n", encoding="utf-8")
    print(f"DELIVERED {target}", flush=True)


def monitor():
    migrated = False
    previous = None
    with concurrent.futures.ThreadPoolExecutor(max_workers=5) as workers:
        while True:
            pending = [workers.submit(probe, index) for index in range(4)]
            final = workers.submit(ssh, 1, f'cd "{FINAL}" && tail -5 official.log && '
                                           'if tmux has-session -t =pastis-g4-official 2>/dev/null; then echo OFFICIAL_SESSION; fi')
            status = []
            for index, future in enumerate(pending):
                try:
                    status.append(future.result())
                except (OSError, RuntimeError, subprocess.TimeoutExpired) as error:
                    status.append(f"Fold {FOLDS[index]} unavailable: {type(error).__name__}")
            try:
                official = checked(final.result(), "probe formal evaluation").decode()
            except (OSError, RuntimeError, subprocess.TimeoutExpired) as error:
                print(f"Temporary official-host connection failure: {error}", flush=True)
                time.sleep(40)
                continue
            if "TABLE4_S3_VERIFIED" in official:
                deliver()
                return
            if "OFFICIAL_SESSION" not in official:
                raise RuntimeError(f"Official queue stopped: {official}")
            if not migrated and "CAC_CHECKPOINT" in status[3] and "TRAIN_SESSION" in status[3]:
                free = [i for i in (1, 0, 2) if "G4_FOLD_COMPLETE" in status[i] and "GPU_IDLE" in status[i]
                        and "TRAIN_SESSION" not in status[i] and (i != 2 or "HANDOFF_CACHE_READY" in status[i])]
                if free:
                    handoff(free[0])
                    migrated = True
                    active = ssh(free[0], f'tmux has-session -t ={TARGET_SESSION} 2>/dev/null')
                    print(f"Handoff session present: {active.returncode == 0}", flush=True)
            important = tuple(tuple(line for line in row.splitlines() if "G4_FOLD_COMPLETE" in line or "unavailable" in line)
                              for row in status), tuple(official.splitlines())
            if important != previous:
                print("\n".join(row.strip() for row in status) + "\n" + official, flush=True)
                previous = important
            time.sleep(40)


if __name__ == "__main__":
    monitor()
