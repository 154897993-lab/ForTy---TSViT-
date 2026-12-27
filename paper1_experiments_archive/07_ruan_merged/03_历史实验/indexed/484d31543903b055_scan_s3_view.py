"""Evaluate S3 at 80% without requiring an inapplicable S2 mask."""
import numpy as np
import cloud_haze_v2 as cloud

def s3_view(reflectance, sample_id, cloud_seed, coverage, alpha_op, obs_mask):
    """Return S3 reflectance, realized coverage by season, and the pair IoU."""
    h,w=reflectance.shape[1:3]
    if reflectance.shape != (4,h,w,10) or h != w:
        raise ValueError("Expected four square 10-band seasons")
    pair_seed=cloud.derived_seed("eval_pair",int(cloud_seed),int(sample_id))
    season_rng=np.random.default_rng(cloud.derived_seed("eval_seasons",int(cloud_seed),int(sample_id)))
    a,b=sorted(map(int,season_rng.permutation(4)[:2]))
    # The API always constructs the discarded S2 pair. Relax its acceptance
    # locally; the anchor seed, S3 RNG and S3 overlap threshold stay frozen.
    m1,m2,iou=cloud.sample_paired_s2_s3_masks(
        seed=pair_seed,target_coverage=coverage,s2_max_iou=1.01,
        tile_size=h,canvas_size=max(cloud.DEFAULT_CANVAS_SIZE,2*h),
    )["S3"]
    masks=np.zeros((4,h,w),dtype=np.float32)
    masks[a],masks[b]=m1,m2
    realized={s:float(cloud.binary_mask(masks[s]).mean()) for s in (a,b)}
    return cloud.mix_reflectance(reflectance,masks,alpha_op=alpha_op,obs_mask=obs_mask),realized,iou
