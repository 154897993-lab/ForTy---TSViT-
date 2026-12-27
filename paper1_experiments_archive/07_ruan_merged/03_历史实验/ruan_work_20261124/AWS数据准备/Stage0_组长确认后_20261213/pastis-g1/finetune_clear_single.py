"""Compare frozen and fine-tuned CAC* on identical clear_single validation inputs."""
import json
import sys
import zipfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from compute_cloud_cover_proxy import PATH_PATTERN
from prepare_pastis_stage0 import feature_image, read_proxy
from train_fold1_full import atomic_json, class_scores, data_splits
from train_fold1_smoke import build, sha


@torch.inference_mode()
def main():
    fold, raw, utae = sys.argv[1:]
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    device = torch.device("cuda:0")
    args = SimpleNamespace(stage0=Path.cwd(), seed=20261113, steps=1, batch_size=2, device=device)
    _, data = data_splits(args)
    sys.path.insert(0, utae)
    from src.backbones.utae import UTAE

    receipt = json.loads(Path("result.json").read_text())
    assert receipt["fold"] == int(fold) and receipt["val_patches"] == len(data.rows)
    assert receipt["normalization_sha256"] == data.norm_sha
    manifest = sha(Path(f"metadata/fold{fold}_val.csv"))
    assert receipt["val_manifest_sha256"] == manifest
    models = {}
    for phase, filename, digest in (
        ("before", "frozen.pt", receipt["initial_sha256"]),
        ("after", "finetuned.pt", receipt["checkpoint_sha256"]),
    ):
        assert sha(Path(filename)) == digest
        model = build(args, UTAE)
        model.load_state_dict(torch.load(filename, map_location="cpu", weights_only=True)["model"])
        models[phase] = model.eval()
    index = read_proxy(Path("../cloud_cover_proxy.csv"))
    rows = {int(r["patch_id"]): int(r["fold"]) for r in data.rows}
    counts = {phase: torch.zeros(361, dtype=torch.int64, device=device) for phase in models}
    with zipfile.ZipFile(raw) as archive:
        members = [(m, int(match[1])) for m in archive.infolist()
                   if (match := PATH_PATTERN.search(m.filename)) and int(match[1]) in rows]
        assert len(members) == len(rows) == len({pid for _, pid in members})
        for n, (member, pid) in enumerate(sorted(members, key=lambda item: item[0].header_offset), 1):
            with archive.open(member) as reader:
                frames = np.lib.format.read_array(reader, allow_pickle=False)
            assert len(frames) == len(index[pid]) and all(row[3] == rows[pid] for row in index[pid])
            picked = {}
            for i, date, ratio, _ in sorted(index[pid], key=lambda row: (row[2], row[1], row[0])):
                picked.setdefault(((int(date[4:6])-9)%12)//3, (i, date))
            image = np.zeros((4, 11, 128, 128), dtype=np.float32)
            with np.load(data.cache / f"{pid}.npz", allow_pickle=False) as cache:
                assert int(cache["patch_id"]) == pid and int(cache["fold"]) == rows[pid]
                present = cache["season_present"].astype(bool)
                assert set(np.flatnonzero(present)) == set(picked)
                for season, (i, date) in picked.items():
                    assert date == str(cache["clean_dates"][season, 0])
                    image[season] = feature_image(frames[i])
                label = torch.as_tensor(cache["label"].astype(np.int64), device=device)
            image = (image - data.mean) / data.std
            image[~present] = 0
            assert np.isfinite(image).all()
            tensor = torch.as_tensor(image[None], device=device)
            valid = label != 0
            for phase, model in models.items():
                logits = model(tensor, batch_positions=torch.arange(4, device=device)[None])
                assert torch.isfinite(logits).all()
                counts[phase] += torch.bincount((label * 19 + logits.argmax(1)[0])[valid], minlength=361)
            if n % 100 == 0 or n == len(rows):
                print(f"SINGLE_PROGRESS fold={fold} {n}/{len(rows)}", flush=True)
    metrics = {phase: class_scores(cm.reshape(19, 19).cpu().double()) for phase, cm in counts.items()}
    assert all(m["pixels"] == receipt[phase]["clean"]["pixels"] for phase, m in metrics.items())
    atomic_json(dict(fold=int(fold), val_patches=len(rows), val_manifest_sha256=manifest,
                     initial_sha256=receipt["initial_sha256"], checkpoint_sha256=receipt["checkpoint_sha256"],
                     single=metrics, composite_and_cloud=receipt), Path("clear_single.json"))


if __name__ == "__main__":
    main()
