"""Local visible RGB-D plane for frontal docking, without passage edges."""
import numpy as np

def controlled_initial_clearance(initialization,stand_off_m,plane_m,barrier_front_m=None):
    """Audit source native envelopes against the actual obstacle front, not its center.

    Used only for controlled simulation initialization, never deployment input.
    """
    source=initialization.get('offline_native_envelope_initial_clearance_m')
    if not source or 'chosen_stand_off_m' not in initialization:
        raise ValueError('CONTROLLED_INITIAL_NATIVE_ENVELOPE_EVIDENCE_REQUIRED')
    front=float(plane_m) if barrier_front_m is None else min(float(plane_m),float(barrier_front_m))
    offset=float(initialization['chosen_stand_off_m'])-float(stand_off_m)
    gaps={name:float(gap)-offset+(front-float(plane_m)) for name,gap in source.items()}
    if not np.isfinite(list(gaps.values())).all() or min(gaps.values())<.01:
        raise ValueError('CONTROLLED_INITIAL_NATIVE_ENVELOPE_NOT_CLEAR')
    return gaps


def tracked_plane_mask(depth,k,camera_to_robot,point_robot,normal_robot,*,max_residual_m=.025,min_samples=1500,
                       region_robot_to_frame=None,region_bounds_m=None):
    """Track the currently visible plane with depth and FK, without a new detector pass."""
    depth=np.asarray(depth,dtype=float);k=np.asarray(k,dtype=float)
    transform=np.asarray(camera_to_robot,dtype=float);point=np.asarray(point_robot,dtype=float)
    normal=np.asarray(normal_robot,dtype=float)
    if (depth.ndim!=2 or k.shape!=(3,3) or transform.shape!=(4,4) or point.shape!=(3,)
            or normal.shape!=(3,) or not np.isfinite(point).all() or not np.isfinite(normal).all()
            or np.linalg.norm(normal)<1.e-8 or not np.isfinite(max_residual_m) or max_residual_m<=0):
        return None
    good=np.isfinite(depth)&(depth>.1)&(depth<8.)
    y,x=np.where(good)
    if len(x)<min_samples:return None
    d=depth[y,x]
    camera_points=np.c_[(x-k[0,2])*d/k[0,0],(y-k[1,2])*d/k[1,1],d]
    robot_points=camera_points@transform[:3,:3].T+transform[:3,3]
    normal=normal/np.linalg.norm(normal)
    residual=np.abs((robot_points-point)@normal)
    accepted=residual<=max_residual_m
    if region_bounds_m is not None:
        bounds=np.asarray(region_bounds_m,dtype=float)
        frame=np.asarray(region_robot_to_frame,dtype=float)
        if bounds.shape!=(2,3) or frame.shape!=(4,4) or not np.isfinite(bounds).all() or not np.isfinite(frame).all():
            return None
        framed=robot_points@frame[:3,:3].T+frame[:3,3]
        # Restrict lateral/vertical support to the previously observed target.
        # The plane residual already bounds the normal/depth direction.
        accepted &= np.all((framed[:,1:]>=bounds[0,1:])&(framed[:,1:]<=bounds[1,1:]),axis=1)
    selected=np.zeros(depth.shape,dtype=bool)
    selected[y[accepted],x[accepted]]=True
    if int(selected.sum())<min_samples:return None
    return selected


def docking_stop_terms(speed_mps,measured_braking_m_at_nominal,nominal_speed_mps,*,
                       future_control_delay_s,uncertainty_margin_m,target_gap_m):
    """Compute future stop distance; observed odometry displacement is already propagated."""
    values=(speed_mps,measured_braking_m_at_nominal,nominal_speed_mps,
            future_control_delay_s,uncertainty_margin_m,target_gap_m)
    if not np.isfinite(values).all() or min(values)<0 or nominal_speed_mps<=0:
        raise ValueError('INVALID_DOCKING_STOP_INPUT')
    speed=float(speed_mps)
    braking=float(measured_braking_m_at_nominal)*(speed/float(nominal_speed_mps))**2
    delay=speed*float(future_control_delay_s)
    return dict(measured_braking_distance_m=braking,future_control_delay_distance_m=delay,
                uncertainty_margin_m=float(uncertainty_margin_m),target_gap_m=float(target_gap_m),
                stop_threshold_m=braking+delay+float(uncertainty_margin_m)+float(target_gap_m))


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
