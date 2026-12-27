"""Independent Fold 1 supplements; never write into the official run."""
import argparse
import json
import subprocess
import sys
import zipfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch.utils.data import DataLoader
from pastis_g4_official import TestPatches, evaluate, read, rows, scores, sha, write
from train_fold1_smoke import UTAE_COMMIT, build


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("single", "a"))
    ap.add_argument("--official", type=Path, required=True)
    ap.add_argument("--stage", type=Path, required=True)
    ap.add_argument("--sealed", type=Path, required=True)
    ap.add_argument("--utae", type=Path, required=True)
    args = ap.parse_args()
    args.metadata, args.cache = args.stage / "metadata", args.stage / "cache"
    seal = read(args.metadata / "test_manifest_lock.json")["files"]["fold1_test.csv"]
    data = TestPatches(args, 1, seal)
    expected = {int(row["patch_id"]): row["sha256"] for row in rows(args.metadata / "cache_sha256.csv")}
    assert all(sha(args.cache / f"{int(row['patch_id'])}.npz") == expected[int(row["patch_id"])] for row in data.rows)
    assert subprocess.check_output(["git", "-C", str(args.utae), "rev-parse", "HEAD"], text=True).strip() == UTAE_COMMIT
    sys.path.insert(0, str(args.utae))
    from src.backbones.utae import UTAE
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    device = torch.device("cuda:0")
    model = build(SimpleNamespace(seed=20261113, device=device), UTAE)
    if args.mode == "a":
        receipt = read(Path("A/receipt.json"))
        w = Path("A/best.pt")
        assert sha(w) == receipt["checkpoint_sha256"]
        state = torch.load(w, map_location="cpu", weights_only=True)
        assert state["epoch"] == receipt["selected_epoch"] and receipt["selection_metric"] == "clean validation crop mIoU only"
        model.load_state_dict(state["model"])
        result = evaluate(model.eval(), DataLoader(data, batch_size=4, num_workers=2, pin_memory=True))
        write(Path("A_test.json"), dict(test_manifest_sha256=seal["sha256"], patches=len(data), training=receipt, views=result))
        print("A_TEST_COMPLETE", json.dumps({k: v["miou"] for k, v in result.items()}), flush=True)
        return

    from compute_cloud_cover_proxy import ARCHIVE_BYTES, BUCKET, KEY, PATH_PATTERN, S3Seekable
    from prepare_pastis_stage0 import feature_image, read_proxy
    import boto3
    proxy_file = Path("cloud_cover_proxy.csv")
    audit = read(Path("cloud_cover_proxy_audit.json"))
    assert sha(proxy_file) == audit["csv_sha256"]
    assert read(args.metadata / "view_config.json")["cloud_proxy_sha256"] == audit["csv_sha256"]
    index = read_proxy(proxy_file)
    client = boto3.client("s3")
    raw_info = client.head_object(Bucket=BUCKET, Key=KEY)
    assert (raw_info["ContentLength"], raw_info["ETag"]) == (ARCHIVE_BYTES, audit["source_etag"])
    roster = {r["group"]: r for r in read(args.official / "frozen_weights.json") if r["fold"] == 1}
    models, previous = {}, {}
    for group, item in sorted(roster.items()):
        p = args.official / item["name"]
        w = p / "best.pt"
        assert sha(w) == item["best_sha256"]
        loaded = torch.load(w, map_location="cpu", weights_only=True)
        assert loaded["epoch"] == item["selected_epoch"]
        selected_model = build(SimpleNamespace(seed=20261113, device=device), UTAE)
        selected_model.load_state_dict(loaded["model"])
        models[group] = selected_model.eval()
        result = read(p / "test_result.json")
        assert result["checkpoint_sha256"] == item["best_sha256"] and result["test_manifest_sha256"] == seal["sha256"]
        previous[group] = result
    assert set(models) == {"CACstar", "DualSup"}
    acc = {g: torch.zeros(361, dtype=torch.int64, device=device) for g in models}
    ids = {int(row["patch_id"]) for row in data.rows}
    picks, xb, yb = [], [], []
    def infer():
        image = torch.as_tensor(np.stack(xb), device=device)
        target = torch.as_tensor(np.stack(yb), device=device)
        valid = target != 0
        pos = torch.arange(4, device=device).expand(len(xb), 4)
        with torch.inference_mode():
            for g, m in models.items():
                logits = m(image, batch_positions=pos)
                assert torch.isfinite(logits).all()
                acc[g] += torch.bincount((target * 19 + logits.argmax(1))[valid], minlength=361)
        xb.clear()
        yb.clear()
    with zipfile.ZipFile(S3Seekable(client, ARCHIVE_BYTES, audit["source_etag"])) as archive:
        members = [(m, int(match[1])) for m in archive.infolist() if (match := PATH_PATTERN.search(m.filename)) and int(match[1]) in ids]
        assert len(members) == len(ids) == len({pid for _, pid in members})
        for step, (member, pid) in enumerate(sorted(members, key=lambda t: t[0].header_offset), 1):
            with archive.open(member) as handle:
                frames = np.lib.format.read_array(handle, allow_pickle=False)
            indexed = index[pid]
            assert len(frames) == len(indexed) and all(t[3] == 5 for t in indexed)
            chosen = {}
            for i, date, ratio, _ in sorted(indexed, key=lambda v: (v[2], v[1], v[0])):
                chosen.setdefault(((int(date[4:6])-9)%12)//3, (i, date, ratio))
            image = np.zeros((4, 11, 128, 128), dtype=np.float32)
            with np.load(args.cache / f"{pid}.npz", allow_pickle=False) as cache:
                assert int(cache["patch_id"]) == pid and int(cache["fold"]) == 5
                present = cache["season_present"].astype(bool)
                assert set(np.flatnonzero(present)) == set(chosen)
                for season, (i, date, ratio) in chosen.items():
                    assert date == str(cache["clean_dates"][season, 0])
                    image[season] = feature_image(frames[i])
                target = cache["label"].astype(np.int64)
            image = (image-data.mean)/data.std
            image[~present] = 0
            assert np.isfinite(image).all()
            picks.append(dict(patch_id=pid, seasons=chosen))
            xb.append(image)
            yb.append(target)
            if len(xb) == 4 or step == len(ids):
                infer()
            if step % 50 == 0 or step == len(ids):
                print(f"SINGLE_PROGRESS {step}/{len(ids)}", flush=True)
    results = {}
    for group in models:
        cm = acc[group].cpu().numpy().reshape(19,19)
        orig = previous[group]["views"]
        for condition in ("clean", "cloud"):
            assert np.array_equal(cm.sum(1), np.asarray(orig[condition]["confusion"]).sum(1))
        one = dict(scores(cm), confusion=cm.tolist())
        metrics = {}
        for key in ("miou", "macro_f1"):
            c, s, d = (x[key] for x in (orig["clean"], one, orig["cloud"]))
            metrics[key] = dict(composite=c, single_clear=s, single_cloud=d,
                composite_to_single_drop_pp=100*(c-s), single_to_cloud_drop_pp=100*(s-d),
                cloud_retention_of_single=d/s if s else None)
        results[group] = dict(metrics=metrics, single_clear=one, frozen_weight=roster[group])
    write(Path("single_day_result.json"), dict(patches=len(ids), test_manifest_sha256=seal["sha256"],
        source_etag=audit["source_etag"], proxy_sha256=audit["csv_sha256"], groups=results, selected_frames=picks))
    print("SINGLE_COMPLETE", json.dumps({g: v["metrics"] for g,v in results.items()}), flush=True)


if __name__ == "__main__":
    main()
