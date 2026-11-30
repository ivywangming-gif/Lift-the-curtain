"""Local visible RGB-D plane for frontal docking, without passage edges."""
import numpy as np

def visible_plane(depth,k,camera_to_robot,mask):
    good=mask & np.isfinite(depth) & (depth>.1) & (depth<8)
    y,x=np.where(good)
    if len(x)<1500:return None
    take=np.linspace(0,len(x)-1,min(4000,len(x)),dtype=int);x=x[take];y=y[take];d=depth[y,x]
    p=np.c_[(x-k[0,2])*d/k[0,0],(y-k[1,2])*d/k[1,1],d]
    p=p@camera_to_robot[:3,:3].T+camera_to_robot[:3,3]
    center=np.median(p,axis=0);_,s,v=np.linalg.svd(p-center,full_matrices=False);normal=v[-1]
    residual=abs((p-center)@normal);p95=float(np.quantile(residual,.95))
    if s[1]/np.sqrt(len(p))<.04 or abs(normal[0])<.8 or abs(normal[2])>.35 or p95>.025:return None
    if normal@center>0:normal=-normal
    return dict(point=center,normal=normal,visible_samples=len(p),residual_p95_m=p95)
