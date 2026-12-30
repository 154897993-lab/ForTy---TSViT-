#!/usr/bin/env python3
"""Windows-side packet verifier: verify tar.gz hash/members/manifest, extract
safe payload to runs/<run_id>/packets/<seq>/payload, update verified_index.json.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import shutil
import tarfile
import time


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(4 * 1024 * 1024)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def safe_rel(name):
    if name.startswith("/") or ".." in pathlib.PurePosixPath(name).parts or "\\" in name:
        raise ValueError(f"unsafe member path: {name}")
    return name


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--packet", required=True)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--seq", required=True)
    args = ap.parse_args()
    packet = pathlib.Path(args.packet)
    run_dir = pathlib.Path(args.run_dir)
    seq = args.seq
    actual_packet_sha = sha256_file(packet)
    ready_file = packet.with_suffix("")  # not used
    # Extract safely to a temporary dir first.
    base = run_dir / "packets" / seq
    tmp = run_dir / "packets" / (seq + ".extract.tmp")
    payload_final = base / "payload"
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    with tarfile.open(packet, "r:gz") as tf:
        members = tf.getmembers()
        names = [m.name for m in members]
        if "manifest.json" not in names:
            raise ValueError("manifest.json missing")
        manifest = json.load(tf.extractfile("manifest.json"))
        if str(manifest.get("seq")) != seq:
            raise ValueError(f"manifest seq {manifest.get('seq')} != {seq}")
        listed = {m["path"]: m for m in manifest.get("members", [])}
        if set(listed) != set(n for n in names if n != "manifest.json"):
            raise ValueError("manifest member paths do not match archive members")
        for m in members:
            safe_rel(m.name)
            if not m.isfile():
                raise ValueError(f"non-regular member: {m.name}")
            dst = tmp / m.name
            dst.parent.mkdir(parents=True, exist_ok=True)
            with tf.extractfile(m) as src, open(dst, "wb") as out:
                shutil.copyfileobj(src, out, length=1024 * 1024)
    # Verify every member against manifest.
    for rel, spec in listed.items():
        p = tmp / rel
        if p.stat().st_size != int(spec["bytes"]):
            raise ValueError(f"size mismatch {rel}")
        if sha256_file(p) != spec["sha256"]:
            raise ValueError(f"sha256 mismatch {rel}")
    # Commit payload directory.
    if base.exists():
        shutil.rmtree(base)
    base.mkdir(parents=True)
    os.replace(tmp, payload_final)
    os.replace(tmp / "manifest.json", base / "manifest.json") if False else None
    # manifest was inside tmp; copy it before replace? tmp moved so copy from payload.
    shutil.copy2(payload_final / "manifest.json", base / "manifest.json")
    # Update verified index.
    idx_path = run_dir / "verified_index.json"
    idx = {}
    if idx_path.exists():
        idx = json.load(open(idx_path, encoding="utf-8"))
    idx[seq] = {
        "seq": seq,
        "step": manifest.get("step"),
        "packet_sha256": actual_packet_sha,
        "manifest_path": str((base / "manifest.json").relative_to(run_dir)).replace("\\", "/"),
        "payload_dir": str(payload_final.relative_to(run_dir)).replace("\\", "/"),
        "n_members": len(listed),
        "record_count": manifest.get("record_count"),
        "completed_keys": manifest.get("completed_keys", []),
        "next_cursor": manifest.get("next_cursor"),
        "members": manifest.get("members", []),
        "verified_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    tmp_idx = idx_path.with_suffix(".tmp")
    with open(tmp_idx, "w", encoding="utf-8") as f:
        json.dump(idx, f, ensure_ascii=False, indent=2, sort_keys=True)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_idx, idx_path)
    print(f"VERIFIED seq={seq} step={manifest.get('step')} members={len(listed)} sha256={actual_packet_sha}")


if __name__ == "__main__":
    main()
