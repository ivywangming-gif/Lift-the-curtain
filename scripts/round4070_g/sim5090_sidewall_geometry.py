"""Native collision surface versus the constructed wall boxes; audit/safety only."""
import numpy as np
from scipy.spatial import ConvexHull
from scipy.optimize import linprog
from collision_clearance import _rotations
from audit_sim5090_cloth import world_aabb


def exact_wall_clearance(parts,pos,quat,plane,inner=.6):
    rotations,_=_rotations(quat,1e-4);minimum=np.inf;witness=None
    xmin,xmax=plane-.08,plane+.08
    for index,part in enumerate(parts):
        g=part['geometry'];b=part['body_index'];r=rotations[b];origin=pos[b]
        lo,hi=world_aabb(g['aabb'],r,origin)
        if hi[0]<xmin or lo[0]>xmax or hi[2]<0 or lo[2]>2.1:continue
        conservative=min(inner-hi[1],lo[1]+inner)
        if conservative>=.025:
            if conservative<minimum:minimum=conservative;witness=dict(part=index,method='POSITIVE_CONSERVATIVE_BOUND')
            continue
        if part['type']=='convex':
            vertices=np.asarray(part['vertices_body_m'])@r.T+origin
            hull=ConvexHull(vertices);a=hull.equations[:,:3];bound=-hull.equations[:,3]
            a=np.vstack((a,[[1,0,0],[-1,0,0],[0,0,1],[0,0,-1]]));bound=np.r_[bound,xmax,-xmin,2.1,0.]
            for sign in (-1,1):
                fit=linprog([0,sign,0],A_ub=a,b_ub=bound,bounds=[(None,None)]*3,method='highs')
                if fit.success:
                    clearance=inner+sign*fit.x[1]
                    if clearance<minimum:minimum=float(clearance);witness=dict(part=index,method='CLIPPED_NATIVE_CONVEX_HULL_LP',point_world_m=fit.x.tolist(),wall='right'if sign==1 else'left')
        elif part['type']=='sphere':
            center=r@np.asarray(part['center_body_m'])+origin;radius=part['radius_m']
            dx=max(xmin-center[0],0.,center[0]-xmax);dz=max(-center[2],0.,center[2]-2.1)
            radial=radius*radius-dx*dx-dz*dz
            if radial>=0:
                clearance=inner-abs(center[1])-np.sqrt(radial)
                if clearance<minimum:minimum=float(clearance);witness=dict(part=index,method='EXACT_CLIPPED_SPHERE')
        else:
            # A negative conservative analytic bound cannot certify clearance.
            if conservative<minimum:minimum=float(conservative);witness=dict(part=index,method='ANALYTIC_CONSERVATIVE_BOUND_NOT_EXACT')
    return minimum,witness
