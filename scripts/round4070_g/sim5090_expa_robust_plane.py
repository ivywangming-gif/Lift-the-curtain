"""Observed frontal surface fit for fragmented proxy RGB-D masks.

No simulator state, material, label or task geometry is accepted. The original
plane tolerances remain; consensus rejects background/floor depth in a target
mask instead of fitting one least-squares plane through those outliers.
"""
import numpy as np


def visible_plane(depth,k,camera_to_robot,mask):
    good=np.asarray(mask,dtype=bool)&np.isfinite(depth)&(depth>.1)&(depth<8.)
    y,x=np.where(good)
    if len(x)<1500:return None
    take=np.linspace(0,len(x)-1,min(4000,len(x)),dtype=int)
    x=x[take];y=y[take];d=depth[y,x]
    p=np.c_[(x-k[0,2])*d/k[0,0],(y-k[1,2])*d/k[1,1],d]
    p=p@camera_to_robot[:3,:3].T+camera_to_robot[:3,3]
    rng=np.random.default_rng(5090);best=None
    for _ in range(128):
        a,b,c=p[rng.choice(len(p),3,replace=False)]
        normal=np.cross(b-a,c-a);length=np.linalg.norm(normal)
        if length<1e-6:continue
        normal/=length
        if abs(normal[0])<.8 or abs(normal[2])>.35:continue
        support=abs((p-a)@normal)<.025
        if best is None or support.sum()>best.sum():best=support
    if best is None:return None
    for _ in range(3):
        if best.sum()<1500:return None
        subset=p[best];center=np.median(subset,axis=0)
        _,singular,v=np.linalg.svd(subset-center,full_matrices=False);normal=v[-1]
        best=abs((p-center)@normal)<.025
    subset=p[best]
    if len(subset)<max(1500,.60*len(p)):return None
    center=np.median(subset,axis=0)
    _,singular,v=np.linalg.svd(subset-center,full_matrices=False);normal=v[-1]
    residual=abs((subset-center)@normal);p95=float(np.quantile(residual,.95))
    if singular[1]/np.sqrt(len(subset))<.04 or abs(normal[0])<.8 or abs(normal[2])>.35 or p95>.025:return None
    if normal@center>0:normal=-normal
    return dict(point=center,normal=normal,visible_samples=len(subset),residual_p95_m=p95,
                observed_mask_samples=len(p),consensus_fraction=float(len(subset)/len(p)),
                estimator='ONBOARD_MASK_DEPTH_FRONTAL_CONSENSUS_V1',truth_used=False)
