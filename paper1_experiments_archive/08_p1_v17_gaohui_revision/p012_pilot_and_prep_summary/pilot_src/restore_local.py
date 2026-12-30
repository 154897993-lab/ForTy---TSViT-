#!/usr/bin/env python3
"""Restore the latest verified A-1 state locally from Windows-verified packets and
verify SHA256SUMS. Run after the pull loop has verified the final seal packet."""
import hashlib, json, os, pathlib, shutil, sys

L = pathlib.Path(r"D:\zzzzz\Chong\第二周\docs\final\p012_pilot_00109")
RUN_ID = (L / "run_id.txt").read_text().strip()
rd = L / "runs" / RUN_ID
restored = rd / "restored"
idx = json.loads((rd / "verified_index.json").read_text(encoding="utf-8"))
if restored.exists():
    shutil.rmtree(restored)
restored.mkdir(parents=True)
applied = []
for seq in sorted(idx):
    info = idx[seq]
    payload = rd / info["payload_dir"]
    for p in sorted(payload.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(payload)
        if rel.name == "manifest.json":
            continue
        dst = restored / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, dst)
    applied.append({"seq": seq, "step": info["step"], "packet_sha256": info["packet_sha256"]})

def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()

sums = restored / "runs" / RUN_ID / "work" / "SHA256SUMS"
bad = []
checked = 0
if sums.exists():
    for line in sums.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        h, rel = line.split("  ", 1)
        p = restored / rel
        if not p.exists():
            bad.append({"path": rel, "error": "missing"})
        elif sha(p) != h:
            bad.append({"path": rel, "error": "sha_mismatch"})
        checked += 1
report = {
    "run_id": RUN_ID,
    "n_packets_applied": len(applied),
    "last_seq": applied[-1]["seq"] if applied else None,
    "restored_dir": str(restored),
    "sha256sums_entries_checked": checked,
    "sha256sums_mismatches": bad,
    "status": "PASS" if checked > 0 and not bad else "FAIL",
    "applied_seqs": applied,
}
(rd / "local_restore_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
# copy handoff docs to L root for convenience
work = restored / "runs" / RUN_ID / "work"
for name in ["A1_RECEIPT.md", "a1_manifest.json", "SHA256SUMS", "gate.json", "cost.json", "coverage.json"]:
    if (work / name).exists():
        shutil.copy2(work / name, L / name)
print(json.dumps({k: report[k] for k in ["n_packets_applied", "last_seq", "sha256sums_entries_checked", "sha256sums_mismatches", "status"]}, ensure_ascii=False, indent=2))
