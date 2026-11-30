"""Bounded encoder-FK retreat; no obstacle state or learned-policy change."""
import numpy as np
from scipy.spatial.transform import Rotation


def retreat_increment(kinematics,link,joints,names,offset,point_goal,rotation_goal):
    """Position/orientation DLS in metres/radians, one 20ms target update."""
    pose=kinematics.pose(link,joints);point=pose[:3,3]+pose[:3,:3]@offset
    jac=np.empty((6,len(names)));eps=1.e-4
    for j,name in enumerate(names):
        perturbed=dict(joints);perturbed[name]+=eps
        p=kinematics.pose(link,perturbed)
        jac[:3,j]=(p[:3,3]+p[:3,:3]@offset-point)/eps
        jac[3:,j]=.10*Rotation.from_matrix(p[:3,:3]@pose[:3,:3].T).as_rotvec()/eps
    error=np.r_[np.clip(point_goal-point,-.008,.008),
        .10*np.clip(Rotation.from_matrix(rotation_goal@pose[:3,:3].T).as_rotvec(),-.08,.08)]
    delta=jac.T@np.linalg.solve(jac@jac.T+.035**2*np.eye(6),error)
    # Maximum offset from current measured encoder state, not an integrated
    # joint target behind an obstacle. Final PD target slew is separately kept.
    return np.clip(delta,-.04,.04),point
