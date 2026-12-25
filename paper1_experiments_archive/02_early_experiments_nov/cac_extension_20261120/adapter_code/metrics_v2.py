"""Raw IDs 0..8, zero GT support -> JSON null, aggregate confusion first."""
import numpy as np

NAMES=('natural','planted','tree_crops','other_vegetation','built','water','ice','bare')
REGIONS=('whole','boundary','cloud','noncloud')

def confusion(pred,target,region=None):
    p=np.asarray(pred);y=np.asarray(target)
    if p.shape!=y.shape or p.ndim!=2:raise ValueError('Expected matching 2D raw ID arrays')
    if any(not np.issubdtype(a.dtype,np.integer) or np.any((a<0)|(a>8)) for a in [p,y]):raise ValueError('Raw IDs must be integers 0..8')
    keep=y!=0
    if region is not None:
        m=np.asarray(region)
        if m.shape!=y.shape or m.dtype!=np.bool_:raise ValueError('Region must be bool and match label shape')
        keep&=m
    return np.bincount(9*y[keep].astype(np.int64)+p[keep],minlength=81).reshape(9,9)

def summarize(cm):
    a=np.asarray(cm)
    if a.shape!=(9,9) or not np.isfinite(a).all() or (a<0).any() or not np.equal(a,np.floor(a)).all():raise ValueError('Invalid integer confusion counts')
    a=a.astype(np.int64).copy();a[0]=0
    tp=np.diag(a)[1:].astype(np.float64);support=a[1:].sum(1);predicted=a[:,1:].sum(0)
    present=support>0;f1=np.full(8,np.nan);iou=np.full(8,np.nan)
    f1[present]=2*tp[present]/(support[present]+predicted[present])
    iou[present]=tp[present]/(support[present]+predicted[present]-tp[present])
    finite_list=lambda v:[float(x) if np.isfinite(x) else None for x in v]
    forest=float(f1[:3].mean()) if present[:3].all() else None
    return {'f1':finite_list(f1),'iou':finite_list(iou),'support':support.tolist(),
            'valid_classes':int(present.sum()),'valid_class_ids':(np.where(present)[0]+1).tolist(),
            'valid_pixels':int(support.sum()),'macro_f1':float(f1[present].mean()) if present.any() else None,
            'miou':float(iou[present].mean()) if present.any() else None,
            'forest_macro_f1':forest,'forest_f1':forest,'planted_f1':float(f1[1]) if present[1] else None,
            'absent_class_policy':'zero_GT_support_is_null;macro_over_supported_classes;forest_requires_all_three',
            'na_reason':'empty_region' if not present.any() else ('forest_class_missing' if not present[:3].all() else None)}

def dilate(mask,radius=2):
    if not isinstance(radius,int) or isinstance(radius,bool) or radius<0:raise ValueError('Invalid radius')
    out=np.asarray(mask,dtype=bool).copy()
    for _ in range(radius):
        p=np.pad(out,1,constant_values=False);h,w=out.shape
        out=np.logical_or.reduce([p[i:i+h,j:j+w] for i in range(3) for j in range(3)])
    return out

def boundary_band(target,radius=2):
    y=np.asarray(target)
    if y.ndim!=2:raise ValueError('Expected 2D GT')
    valid=y!=0;edge=np.zeros(y.shape,bool)
    h=(y[:,1:]!=y[:,:-1])&valid[:,1:]&valid[:,:-1]
    v=(y[1:]!=y[:-1])&valid[1:]&valid[:-1]
    edge[:,1:]|=h;edge[:,:-1]|=h;edge[1:]|=v;edge[:-1]|=v
    return dilate(edge,radius)&~dilate(~valid,radius)&valid

def region_masks(target,season_masks):
    m=np.asarray(season_masks)
    if m.shape!=(4,*np.shape(target)) or m.dtype!=np.bool_:raise ValueError('Expected bool [4,H,W] season masks')
    cloud=m.any(axis=0)
    return {'whole':np.ones(np.shape(target),bool),'boundary':boundary_band(target),
            'cloud':cloud,'noncloud':~cloud}

def score_regions(pred,target,season_masks):
    return {name:confusion(pred,target,m) for name,m in region_masks(target,season_masks).items()}
