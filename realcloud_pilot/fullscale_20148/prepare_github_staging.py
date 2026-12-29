# -*- coding: utf-8 -*-
"""Package a clean, lightweight GitHub-push-ready bundle of `realcloud_pilot/`.

Excludes large binary `.npz` cutouts (~3.8 MB) and raw 3.6 MB `stac_2020_cache.json`
so the GitHub commit stays fast, auditable, and under ~4 MB while preserving ALL
scripts, CSV manifests, stats JSON, 8 comparison PNGs, PDF/MD reports, and SHA-256 checksums.
"""
from __future__ import annotations

import hashlib
import shutil
from pathlib import Path

PILOT_ROOT = Path(__file__).resolve().parents[1]
STAGE_ROOT = PILOT_ROOT / "github_push_pack" / "realcloud_pilot"

EXCLUDE_DIRS = {"__pycache__", "github_push_pack", "smoke_test_out"}
EXCLUDE_SUFFIXES = {".npz", ".pyc"}
EXCLUDE_NAMES = {"stac_2020_cache.json", "CHECKSUMS.sha256"}


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> None:
    if STAGE_ROOT.exists():
        shutil.rmtree(STAGE_ROOT)
    STAGE_ROOT.mkdir(parents=True, exist_ok=True)

    copied = []
    total_bytes = 0
    for src in sorted(PILOT_ROOT.rglob("*")):
        if not src.is_file():
            continue
        rel = src.relative_to(PILOT_ROOT)
        if any(part in EXCLUDE_DIRS for part in rel.parts):
            continue
        if src.suffix.lower() in EXCLUDE_SUFFIXES or src.name in EXCLUDE_NAMES:
            continue
        # Keep only 4-panel compare PNGs in downloads/ (skip redundant 3-panel previews in git pack)
        if rel.parts[0] == "downloads" and not src.name.startswith("compare_"):
            continue
        dst = STAGE_ROOT / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        copied.append(rel.as_posix())
        total_bytes += dst.stat().st_size

    # Write bundle-specific CHECKSUMS.sha256
    cs_lines = [f"{sha256_file(STAGE_ROOT / r)}  {r}" for r in sorted(copied)]
    (STAGE_ROOT / "CHECKSUMS.sha256").write_text("\n".join(cs_lines) + "\n", encoding="utf-8")

    print(f"Prepared GitHub staging bundle: {STAGE_ROOT}")
    print(f"Files: {len(copied)} (+ CHECKSUMS.sha256) | Total size: {total_bytes / 1024 / 1024:.2f} MB")
    print("\nCopy-paste commands to push to https://github.com/154897993-lab/ForTy---TSViT- :")
    print("  1) gh auth login -h github.com   # refresh expired local token")
    print("  2) git clone --depth 1 https://github.com/154897993-lab/ForTy---TSViT-.git ForTy_repo")
    print(f"  3) xcopy /E /I /Y \"{STAGE_ROOT}\" \"ForTy_repo\\realcloud_pilot\"")
    print("  4) cd ForTy_repo && git add realcloud_pilot && git commit -m \"feat(realcloud): add 20-patch pilot + fullscale 20148 pipeline & report\" && git push origin main")


if __name__ == "__main__":
    main()
