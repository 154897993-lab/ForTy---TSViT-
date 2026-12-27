"""Produce the locked S3 geometry at 80% without an inapplicable S2 mask."""
import numpy as np

import cloud_haze_v2 as cloud


def s3_masks(reflectance, sample_id, cloud_seed, coverage):
    height, width = reflectance.shape[1:3]
    if reflectance.shape != (4, height, width, 10) or height != width:
        raise ValueError("Expected four square 10-band seasons")
    pair_seed = cloud.derived_seed("eval_pair", int(cloud_seed), int(sample_id))
    season_rng = np.random.default_rng(cloud.derived_seed("eval_seasons", int(cloud_seed), int(sample_id)))
    a, b = sorted(map(int, season_rng.permutation(4)[:2]))
    first, second, iou = cloud.sample_paired_s2_s3_masks(
        seed=pair_seed, target_coverage=coverage, s2_max_iou=1.01,
        tile_size=height, canvas_size=max(cloud.DEFAULT_CANVAS_SIZE, 2 * height),
    )["S3"]
    masks = np.zeros((4, height, width), dtype=np.float32)
    masks[a], masks[b] = first, second
    return masks, iou

