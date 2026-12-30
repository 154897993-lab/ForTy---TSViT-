"""Shared helpers for Phase 1 offline recalculation (stdlib + numpy only)."""
import csv
import gzip
import hashlib
import json
import math
import os
import sys
from pathlib import Path

import numpy as np

SCRIPTS_DIR = Path(__file__).resolve().parent
OUT_DIR = SCRIPTS_DIR.parent
ROOT = OUT_DIR.parents[2]           # D:\zzzzz\Chong\第二周
TABLES_DIR = OUT_DIR / "tables"
FIGURES_DIR = OUT_DIR / "figures"
CHECKS_DIR = OUT_DIR / "checks"

R = ROOT / "ForTy---TSViT-"
A0 = R / "paper1_experiments_archive"
B = A0 / "05_step3_160k_gaohui"
C = A0 / "06_external_comparison_v31"
D = A0 / "07_ruan_merged"
H = D / "04_论文数据与补证" / "P1_JAG_LaTeX_v16" / "data"
T = D / "07_ruan_transfer"
F = T / "data"
U = ROOT / "阮" / "第四批交付" / "P1_Ruan_Merged"
I = U / "03_历史实验" / "indexed"
V0 = B / "ruan_forty_and_pastis_handoff"
M = ROOT / "阮" / "第四批交付" / "v72-staging-20261130" / "manifests"

TEST_MANIFEST = I / "d2424f23b4b79a92_test_20148_manifest.csv"
VAL_MANIFEST = M / "validation_manifest.csv"
TRAIN_MANIFEST = M / "train_manifest.csv"


def ensure_dirs():
    for d in (TABLES_DIR, FIGURES_DIR, CHECKS_DIR):
        d.mkdir(parents=True, exist_ok=True)


def read_rows(path, gz=False):
    path = Path(path)
    opener = gzip.open if (gz or str(path).endswith(".gz")) else open
    with opener(path, "rt", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def read_matrix_csv(path):
    with open(path, "rt", encoding="utf-8-sig", newline="") as f:
        return list(csv.reader(f))


def sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def fmt_value(v):
    if v is None:
        return "NA"
    if isinstance(v, (bool, np.bool_)):
        return "1" if bool(v) else "0"
    if isinstance(v, (np.integer,)):
        return str(int(v))
    if isinstance(v, (int,)):
        return str(v)
    if isinstance(v, (float, np.floating)):
        x = float(v)
        if math.isnan(x):
            return "NA"
        if x == 0.0:
            return "0.0"
        return repr(x)
    return str(v)


def write_table(name, fieldnames, rows, subdir="tables"):
    ensure_dirs()
    out = OUT_DIR / subdir / name
    with open(out, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="raise")
        w.writeheader()
        for r in rows:
            w.writerow({k: fmt_value(r.get(k)) for k in fieldnames})
    return out


def load_source_index():
    rows = read_rows(U / "01_索引" / "文件来源.csv")
    return rows


class Checks:
    def __init__(self, task):
        self.task = task
        self.items = []
        self.data = {}

    def add(self, cid, ok, desc, measured=None, threshold=None):
        ok = bool(ok)
        item = {
            "id": cid,
            "description": desc,
            "status": "PASS" if ok else "FAIL",
            "measured": None if measured is None else measured,
            "threshold": None if threshold is None else threshold,
        }
        self.items.append(item)
        return ok

    def eq(self, cid, actual, expected, desc):
        ok = actual == expected
        return self.add(cid, ok, desc, {"actual": actual, "expected": expected})

    def close(self, cid, residual, threshold, desc, extra=None):
        ok = bool(np.isfinite(residual)) and abs(float(residual)) <= threshold
        m = {"residual": float(residual), "extra": extra}
        return self.add(cid, ok, desc, m, threshold)

    def info(self, key, value):
        self.data[key] = value

    def finish(self, filename):
        ensure_dirs()
        fails = [x for x in self.items if x["status"] != "PASS"]
        out = {
            "task": self.task,
            "n_checks": len(self.items),
            "n_pass": len(self.items) - len(fails),
            "n_fail": len(fails),
            "checks": self.items,
            "data": self.data,
        }
        p = CHECKS_DIR / filename
        with open(p, "w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False, indent=2)
        print(f"[{self.task}] {out['n_pass']}/{out['n_checks']} checks PASS -> {p}")
        if fails:
            for x in fails:
                print("  FAIL:", x["id"], x["description"], x["measured"])
            raise SystemExit(1)
        return out
