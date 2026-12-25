"""Single-model derived-setting timing for the Main-B retry preparation.

Purpose: measure one model (old B_ind seed 20261113 best) on the frozen
derived settings using the *same* frozen derived contract, scene rows,
degradation path, inference path, metric code and prediction saving as
evaluate_derived_shared_p2.py. The only change is the model list: it is
restricted to the single B_ind/20261113 snapshot, so the result is a
single-model timing record rather than the batch-of-five record.

Read-only with respect to frozen inputs; writes only under --out.
"""
import json
import sys
import time
import os
import time as _time
from pathlib import Path

import numpy as np
import torch

T = Path('/root/autodl-tmp/paper1_forty_unet/contracts/P2_formal_eval_20261118_v2')
sys.path.insert(0, str(T / 'code'))
from common import sha, read_csv, write_csv, save_json, checked_file
from contracts_v2 import read_contract, load_prepared, reject_duplicate_keys
from evaluate_v2 import configure_runtime, load_model
from scenes_v2 import load_masks, apply_scene
from metrics_v2 import REGIONS, NAMES, score_regions, summarize


def main():
    begin = time.perf_counter()
    os.nice(10)
    configure_runtime('cuda', 1)
    assert json.loads((T / 'evaluation_job_status.json').read_text())['status'] == 'COMPLETED', \
        'Main evaluation must have finished first (same precondition as original run)'
    cp = T / 'P2_derived_contract_FROZEN_20261118_v1.json'
    c, ch, manifest = read_contract(cp)
    plan = json.loads((T / 'evaluation_plan.json').read_text())
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(
        '/root/autodl-tmp/paper1_forty_unet/results/retry_mainB_timing_20261119_v1/derived_B_ind_seed20261113')
    assert not out.exists(), 'Never overwrite an existing timing output'
    source = checked_file(c['derived_scenes']['path'], c['derived_scenes']['sha256'])
    rows = read_csv(source)
    assert len(rows) == 7000
    settings = sorted({r['setting'] for r in rows})
    assert len(settings) == 7
    vals = [r for r in manifest if r['split'] == 'validation']
    ids = {int(r['sample_id']) for r in vals}
    keys = [(r['setting'], int(r['sample_id']), r['scene']) for r in rows]
    assert len(set(keys)) == 7000 and set(keys) == {(s, i, q) for s in settings for i in ids for q in ('S2', 'S3')}
    bykey = dict(zip(keys, rows))
    for setting in settings:
        for sid in ids:
            a, b = bykey[setting, sid, 'S2'], bykey[setting, sid, 'S3']
            assert a['stage'] == b['stage'] == c['stage'] and a['split'] == b['split'] == 'validation'
            assert a['variant'] == b['variant'] == 'additive'
            for key in ['pair_id', 'seasons', 'coverage_target', 'level', 'cloud_strength',
                        'haze_strength', 'seed', 'base_geometry_sha256']:
                assert a[key] == b[key], key
    index = {(int(r['sample_id']), r['split']): r for r in read_csv(c['data']['index'])}
    samples = {int(r['sample_id']): load_prepared(r, c['data']['prepared_root'], index) for r in vals}
    assets = {(r['setting'], int(r['sample_id']), r['scene']): load_masks(r, source) for r in rows}

    # Single-model restriction: B_ind / 20261113 only, exact snapshot from the frozen plan.
    items = [i for i in plan['ready'] if i['group'] == 'B_ind' and i['seed'] == 20261113]
    assert len(items) == 1
    models = {}
    saved_models = {}
    items_by_key = {}
    for item in items:
        net, saved, key = load_model(item['snapshot'], c, ch, 'cuda')
        assert sha(item['snapshot']) == item['sha256']
        models[key] = net
        saved_models[key] = saved
        items_by_key[key] = item
    reject_duplicate_keys(list(models))
    out.mkdir(parents=True)

    totals = {key: {s: {q: {r: np.zeros((9, 9), np.int64) for r in REGIONS} for q in ('S2', 'S3')}
                    for s in settings} for key in models}
    predictions = {key: [] for key in models}
    cache = {}
    actual_inferences = 0
    degradations = 0
    with torch.inference_mode():
        for n, row in enumerate(rows, 1):
            setting = row['setting']
            sid = int(row['sample_id'])
            scene = row['scene']
            binary, soft = assets[setting, sid, scene]
            x, y, _ = samples[sid]
            signature = (sid, row['soft_sha256'], row['seasons'], row['coverage_target'], row['level'],
                         row['cloud_strength'], row['haze_strength'], row['seed'])
            duplicate = signature in cache
            if not duplicate:
                affected = apply_scene(x, row, soft)
                degradations += 1
                tensor = torch.from_numpy(
                    np.ascontiguousarray(affected.transpose(0, 3, 1, 2).reshape(1, 40, 128, 128))).to('cuda')
                cache[signature] = {}
            for key, net in models.items():
                group, seed = key
                if duplicate:
                    pred = cache[signature][key]
                else:
                    logits = net(tensor)
                    assert tuple(logits.shape) == (1, 8, 128, 128) and bool(torch.isfinite(logits).all())
                    pred = (logits.argmax(1)[0].cpu().numpy() + 1).astype(np.uint8)
                    cache[signature][key] = pred
                    actual_inferences += 1
                cms = score_regions(pred, y, binary)
                assert np.array_equal(cms['whole'], cms['cloud'] + cms['noncloud'])
                for region in REGIONS:
                    totals[key][setting][scene][region] += cms[region]
                run = out / (group + '_seed' + str(seed))
                path = run / 'predictions' / setting / (str(sid) + '_' + scene + '.npz')
                path.parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(path, pred_raw=pred, sample_id=np.int64(sid), scene=scene,
                                    setting=setting, group=group, train_seed=np.int64(seed),
                                    mask_file_sha256=row['mask_file_sha256'], pair_id=row['pair_id'])
                predictions[key].append({'setting': setting, 'sample_id': sid, 'scene': scene,
                                         'prediction': path.relative_to(run).as_posix(), 'sha256': sha(path)})
            if n % 200 == 0:
                save_json(out / 'timing_status.json',
                          {'status': 'RUNNING', 'scene_rows_done': n, 'scene_rows_total': len(rows),
                           'models': len(models), 'prediction_rows_done': n * len(models),
                           'actual_inferences': actual_inferences, 'degradations': degradations,
                           'seconds': time.perf_counter() - begin})
    runs = []
    for key, item in items_by_key.items():
        assert sha(item['snapshot']) == item['sha256']
        group, seed = key
        run = out / (group + '_seed' + str(seed))
        metrics = []
        classes = []
        cm = {}
        for setting in settings:
            cm[setting] = {}
            for scene in ('S2', 'S3'):
                cm[setting][scene] = {}
                for region in REGIONS:
                    mat = totals[key][setting][scene][region]
                    v = summarize(mat)
                    cm[setting][scene][region] = mat.tolist()
                    metrics.append({'group': group, 'train_seed': seed, 'setting': setting, 'scene': scene,
                                    'region': region, 'n_samples': len(ids),
                                    **{k: v[k] for k in ['forest_macro_f1', 'planted_f1', 'macro_f1',
                                                         'miou', 'valid_classes', 'valid_pixels', 'na_reason']}})
                    for j, name in enumerate(NAMES):
                        classes.append({'group': group, 'train_seed': seed, 'setting': setting, 'scene': scene,
                                        'region': region, 'class_id': j + 1, 'class_name': name,
                                        'f1': v['f1'][j], 'iou': v['iou'][j], 'support': v['support'][j]})
        write_csv(run / 'scene_metrics.csv', metrics)
        write_csv(run / 'per_class.csv', classes)
        write_csv(run / 'prediction_manifest.csv', predictions[key])
        save_json(run / 'confusion_matrices.json', cm)
        save_json(run / 'provenance.json',
                  {'contract': str(cp), 'contract_sha256': ch, 'checkpoint': item['snapshot'],
                   'checkpoint_sha256': item['sha256'],
                   'training_provenance': saved_models[key]['provenance'],
                   'derived_manifest_sha256': sha(source), 'stage': c['stage'], 'group': group, 'seed': seed,
                   'predictions': len(predictions[key]),
                   'deduplication': 'same sample, frozen soft bytes and ALL engine parameters; same float32 input; batch-one unchanged',
                   'single_model_timing_restriction': 'models limited to B_ind/20261113; all other code paths identical',
                   'official_test_accessed': False,
                   'metrics_source_sha256': sha(T / 'code/metrics_v2.py'),
                   'driver_sha256': sha(Path(__file__))})
        runs.append({'group': group, 'seed': seed, 'directory': str(run), 'predictions': len(predictions[key])})
    result = {'status': 'PASS', 'contract_sha256': ch, 'runs': runs, 'settings': settings,
              'scene_rows': len(rows), 'actual_inferences': actual_inferences, 'degradations': degradations,
              'seconds': time.perf_counter() - begin, 'official_test_accessed': False,
              'single_model': 'B_ind/20261113'}
    save_json(out / 'completion.json', result)
    save_json(out / 'timing_status.json', {'status': 'COMPLETED', 'result': result})
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
