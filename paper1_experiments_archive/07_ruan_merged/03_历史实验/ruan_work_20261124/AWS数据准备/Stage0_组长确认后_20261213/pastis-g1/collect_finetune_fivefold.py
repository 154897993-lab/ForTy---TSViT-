"""Collect five SHA-verified Fold results, compute averages and pack a ZIP."""

import csv
import hashlib
import io
import json
import statistics
import subprocess
import sys
import time
import zipfile
from pathlib import Path


S3 = "s3://paper1-forty-20261125-7a4c/pastis"
NAME = "PASTIS_CACstar_五折温和训练_结果与S3回执.zip"
ASCII_NAME = "PASTIS_CACstar_finetune_fivefold.zip"


def download(uri):
    return subprocess.check_output(["aws", "s3", "cp", uri, "-", "--only-show-errors"], timeout=30)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def collect_fold(fold, expected, files):
    prefix = f"{S3}/cac-finetune-fold1-20261216" if fold == 1 else f"{S3}/cac-finetune-folds2-5-20261216/fold{fold}"
    if fold != 1:
        deadline = time.monotonic() + 1500
        while True:
            try:
                receipt = download(f"{prefix}/s3_receipt.txt")
                break
            except subprocess.CalledProcessError:
                if time.monotonic() >= deadline:
                    raise
                time.sleep(15)
    else:
        receipt = download(f"{prefix}/s3_receipt.txt")
    hashes = {uri: digest for digest, uri in (line.split() for line in receipt.decode().splitlines())}
    required = {f"{prefix}/{name}" for name in ("result.json", "baseline.json", "finetuned.pt")}
    if set(hashes) != required:
        raise ValueError(f"Missing or unexpected S3 receipts in Fold {fold}")
    for name in ("result.json", "baseline.json"):
        data = download(f"{prefix}/{name}")
        if sha(data) != hashes[f"{prefix}/{name}"]:
            raise ValueError(f"Receipt checksum differs for Fold {fold}/{name}")
        files[f"fold{fold}/{name}"] = data
    if sha(download(f"{prefix}/finetuned.pt")) != hashes[f"{prefix}/finetuned.pt"]:
        raise ValueError(f"Checkpoint readback differs for Fold {fold}")
    files[f"fold{fold}/s3_receipt.txt"] = receipt
    result = json.loads(files[f"fold{fold}/result.json"])
    baseline = json.loads(files[f"fold{fold}/baseline.json"])
    if (
        result["fold"] != fold or result["learning_rate"] != 1e-5 or result["batch_size"] != 2
        or result["test_accessed"] is not False or result["before"] != baseline["before"]
        or result["initial_epoch"] != expected["selected_epoch"]
        or result["initial_sha256"] != expected["checkpoint_sha256"]
        or result["checkpoint_sha256"] != hashes[f"{prefix}/finetuned.pt"]
        or result["train_manifest_sha256"] != expected["train_manifest_sha256"]
        or result["val_manifest_sha256"] != expected["val_manifest_sha256"]
        or result["normalization_sha256"] != expected["normalization_sha256"]
        or result["train_patches"] != expected["train_patches"] or result["val_patches"] != expected["val_patches"]
        or result["updates"] != (result["train_patches"] + 1) // 2
    ):
        raise ValueError(f"Protocol differs in Fold {fold}")
    row = {"fold": fold, "train_patches": result["train_patches"], "val_patches": result["val_patches"]}
    for view in ("clean", "cloud"):
        before = result["before"][view]["miou"] * 100
        after = result["after"][view]["miou"] * 100
        published = expected["selected_val"]["val"][view]["miou"] * 100
        delta = after - before
        if abs(delta - result["miou_delta_pp"][view]) > 1e-9:
            raise ValueError(f"Delta differs in Fold {fold}/{view}")
        row.update({
            f"{view}_previous_archive_pct": published, f"{view}_before_pct": before,
            f"{view}_after_pct": after, f"{view}_delta_pp": delta,
        })
    print(f"FOLD_COLLECTED {fold}", flush=True)
    return row


def main():
    expected = json.loads(Path("previous_validation.json").read_text())
    files = {"previous_validation.json": Path("previous_validation.json").read_bytes()}
    rows = [collect_fold(fold, expected[str(fold)], files) for fold in range(1, 6)]
    columns = tuple(rows[0])
    mean = {"fold": "mean"}
    sd = {"fold": "sample_sd"}
    for col in columns[1:]:
        values = [row[col] for row in rows]
        if col.endswith("patches"):
            mean[col] = sum(values)
        else:
            mean[col], sd[col] = statistics.mean(values), statistics.stdev(values)
    out = io.StringIO(newline="")
    writer = csv.DictWriter(out, fieldnames=columns)
    writer.writeheader()
    for row in [*rows, mean, sd]:
        writer.writerow({col: f"{val:.6f}" if isinstance(val, float) else val for col, val in row.items()})
    files["五折结果.csv"] = out.getvalue().encode("utf-8-sig")
    notes = """# PASTIS CAC* 五折温和训练

每折从对应的冻结 CAC* 权重开始，沿用原来的 U-TAE、数据划分、归一化及 CAC* 损失。学习率为 1e-5，AdamW 重新初始化，batch size 为 2，梯度范数上限为 1.0，加训一轮。

前后均在同一折验证集上计算作物类 mIoU。晴空为每季三日合成，真实云为原协议的每季单日有云视图。表中 before 为本次重测冻结权重的分数，previous_archive 为原训练回执中的交叉核对值。

五折 mIoU 为等权平均，差值用百分点，sample_sd 为五折间样本标准差。mean 行的地块数量填写各折数量之和，训练地块可能跨折重复。五份 S3 回执中的数据、权重已回读并逐个核对 SHA-256。

本轮为同折验证集对照，官方测试结果维持原表口径。
"""
    files["说明.md"] = notes.encode()
    output = Path(ASCII_NAME)
    temporary = output.with_suffix(".part")
    with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_DEFLATED) as bundle:
        for name, contents in files.items():
            bundle.writestr(name, contents)
    with zipfile.ZipFile(temporary) as bundle:
        if bundle.testzip() is not None:
            raise RuntimeError("ZIP integrity check failed")
    temporary.replace(output)
    uri = f"{S3}/cac-finetune-folds2-5-20261216/{output.name}"
    subprocess.run(["aws", "s3", "cp", str(output), uri, "--only-show-errors", "--checksum-algorithm", "SHA256"], check=True)
    digest = sha(output.read_bytes())
    if sha(download(uri)) != digest:
        raise ValueError("ZIP S3 checksum differs")
    Path("archive_receipt.txt").write_text(f"{digest}  {uri}\n", encoding="utf-8")
    subprocess.run(["aws", "s3", "cp", "archive_receipt.txt", f"{uri}.sha256.txt", "--only-show-errors"], check=True)
    if download(f"{uri}.sha256.txt") != Path("archive_receipt.txt").read_bytes():
        raise ValueError("ZIP receipt differs")
    print(out.getvalue(), flush=True)
    print("FIVE_FOLD_ZIP_S3_VERIFIED", digest, flush=True)


if __name__ == "__main__":
    main()
