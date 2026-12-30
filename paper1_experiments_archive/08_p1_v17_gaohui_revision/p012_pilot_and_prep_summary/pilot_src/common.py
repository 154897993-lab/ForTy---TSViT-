#!/usr/bin/env python3
"""Shared utilities for P0-12 Stage A-1 pilot 00109 (stdlib only)."""
from __future__ import annotations

import base64
import contextlib
import csv
import fcntl
import gzip
import hashlib
import io
import json
import os
import pathlib
import tarfile
import time

R = pathlib.Path(os.environ.get("P012_R", "/opt/dlami/nvme/p012_00109"))
RUN_ID = os.environ.get("RUN_ID", "")
RUN = pathlib.Path(os.environ.get("P012_RUN", str(R / "runs" / RUN_ID) if RUN_ID else ""))


def utc_now():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def sha256_file(path, chunk=4 * 1024 * 1024):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def read_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def atomic_write_bytes(path, data):
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp.{os.getpid()}")
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def atomic_write_text(path, text):
    atomic_write_bytes(path, text.encode("utf-8"))


def atomic_write_json(path, obj, indent=2, sort_keys=False):
    atomic_write_text(path, json.dumps(obj, ensure_ascii=False, indent=indent, sort_keys=sort_keys) + "\n")


def append_jsonl(path, obj):
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False, sort_keys=True) + "\n")
        f.flush()
        os.fsync(f.fileno())


def config_hash():
    p = RUN / "work" / "config.json"
    if p.exists():
        return sha256_file(p)
    return ""


def collect_script_hashes():
    out = {}
    srcdir = R / "src"
    if srcdir.exists():
        for p in sorted(srcdir.glob("*.py")):
            out[str(p.relative_to(R)).replace("\\", "/")] = sha256_file(p)
    return out


def collect_input_hashes():
    out = {}
    for rel in ["inputs/manifest37.csv", "inputs/norm_stats.json", "inputs/expected_weights.csv",
                "inputs/dataset_info.json", "inputs/features.json"]:
        p = R / rel
        if p.exists() and p.is_file():
            out[rel] = sha256_file(p)
    return out


def _lock_file(path):
    f = open(path, "a+")
    fcntl.flock(f.fileno(), fcntl.LOCK_EX)
    return f


def emit_packet(step, files, record_count=0, completed_keys=None, next_cursor=None,
                notes="", extra=None, max_bytes=32 * 1024 * 1024):
    """Create outbox/<seq>.tar.gz + .ready with manifest.json and member hashes.

    Files may be absolute under R or relative to R. Members are stored relative
    to R. The packet is written to <seq>.part, fsynced, renamed to .tar.gz, then
    .ready (containing only lowercase 64-hex SHA256) is atomically published.
    """
    if not RUN_ID:
        raise RuntimeError("RUN_ID is empty")
    RUN.mkdir(parents=True, exist_ok=True)
    (RUN / "state").mkdir(exist_ok=True)
    (RUN / "outbox").mkdir(exist_ok=True)
    (RUN / "work").mkdir(exist_ok=True)
    lk = _lock_file(RUN / "state" / "seq.lock")
    try:
        counter_path = RUN / "state" / "seq_counter"
        seq_int = int(counter_path.read_text().strip()) if counter_path.exists() else 0
        # Also ensure never reuse an existing outbox sequence.
        while True:
            seq_int += 1
            seq = f"{seq_int:06d}"
            if not (RUN / "outbox" / f"{seq}.ready").exists() and not (RUN / "outbox" / f"{seq}.tar.gz").exists():
                break
        atomic_write_text(counter_path, f"{seq_int}\n")

        members = []
        resolved = []
        seen = set()
        for f in files:
            p = pathlib.Path(f)
            if not p.is_absolute():
                fs = str(f).replace("\\", "/")
                if fs.startswith("work/"):
                    p = RUN / fs
                else:
                    p = R / fs
            p = p.resolve()
            try:
                rel = str(p.relative_to(R.resolve())).replace("\\", "/")
            except ValueError as e:
                raise ValueError(f"file outside R: {p}") from e
            if rel in seen:
                continue
            if not p.exists() or not p.is_file():
                raise FileNotFoundError(p)
            seen.add(rel)
            resolved.append((rel, p))

        script_h = collect_script_hashes()
        input_h = collect_input_hashes()
        ch = config_hash()
        for rel, p in resolved:
            members.append({"path": rel, "bytes": p.stat().st_size, "sha256": sha256_file(p)})
        manifest = {
            "run_id": RUN_ID,
            "step": step,
            "seq": seq,
            "config_hash": ch,
            "script_hashes": script_h,
            "input_hashes": input_h,
            "members": members,
            "record_count": int(record_count),
            "completed_keys": list(completed_keys or []),
            "next_cursor": next_cursor,
            "created_utc": utc_now(),
            "notes": notes,
        }
        if extra:
            manifest.update(extra)
        manifest_bytes = (json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode("utf-8")

        part = RUN / "outbox" / f"{seq}.part"
        final_tgz = RUN / "outbox" / f"{seq}.tar.gz"
        ready_tmp = RUN / "outbox" / f"{seq}.ready.tmp"
        ready = RUN / "outbox" / f"{seq}.ready"
        with open(part, "wb") as raw:
            with gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as gz:
                with tarfile.open(fileobj=gz, mode="w") as tf:
                    ti = tarfile.TarInfo("manifest.json")
                    ti.size = len(manifest_bytes)
                    ti.mtime = 0
                    ti.mode = 0o644
                    tf.addfile(ti, io.BytesIO(manifest_bytes))
                    for rel, p in resolved:
                        ti = tarfile.TarInfo(rel)
                        ti.size = p.stat().st_size
                        ti.mtime = int(p.stat().st_mtime)
                        ti.mode = 0o644
                        with open(p, "rb") as fh:
                            tf.addfile(ti, fh)
            raw.flush()
            os.fsync(raw.fileno())
        size = part.stat().st_size
        if size > max_bytes:
            part.unlink()
            raise ValueError(f"packet {seq} is {size} bytes > limit {max_bytes}; split members")
        digest = sha256_file(part)
        os.replace(part, final_tgz)
        atomic_write_text(ready_tmp, digest)
        os.replace(ready_tmp, ready)
        rec = {"seq": seq, "step": step, "bytes": size, "sha256": digest,
               "n_members": len(members), "created_utc": manifest["created_utc"],
               "record_count": int(record_count)}
        append_jsonl(RUN / "state" / "packets.jsonl", rec)
        return rec
    finally:
        fcntl.flock(lk.fileno(), fcntl.LOCK_UN)
        lk.close()


def read_manifest_csv(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))
