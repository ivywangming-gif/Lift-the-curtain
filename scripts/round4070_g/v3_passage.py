"""Opt-in odometry for a post-probe center passage. Uses only IMU and foot FK."""
import numpy as np
from scipy.spatial.transform import Rotation

# Centers of equal-radius foot spheres in both ankle roll frames, checked against the frozen morphology.
SOLE=np.array([[-.05,.025,-.03],[-.05,-.025,-.03],[.12,.03,-.03],[.12,-.03,-.03]])
REV='POST_PROBE_SOLE_ODOM_V1'

class PassageOdometry:
    def __init__(self,original):
        self.pose=original.pose.copy();self.last_yaw_rate=original.last_yaw_rate
        self.uncertainty_m=original.uncertainty_m;self.previous=None

    def update_proprioception(self,foot_poses,gyro,gravity,command,dt):
        feet=np.asarray(foot_poses,dtype=float);g=np.asarray(gravity,dtype=float)
        if feet.shape!=(2,4,4) or not all(np.isfinite(x).all() for x in (feet,gyro,g,command)) or dt<=0:
            raise ValueError('INVALID_PASSAGE_PROPRIOCEPTION')
        roll=np.arctan2(-g[1],-g[2]);pitch=np.arcsin(np.clip(g[0],-1,1))
        rate=(np.sin(roll)*gyro[1]+np.cos(roll)*gyro[2])/max(np.cos(pitch),.8)
        self.last_yaw_rate=float(rate)
        self.pose[:3,:3]=self.pose[:3,:3]@Rotation.from_euler('z',rate*dt).as_matrix()
        R=self.pose[:3,:3]@Rotation.from_euler('xyz',[roll,pitch,0.]).as_matrix()
        pts=((feet[:,:3,3][:,None]+SOLE@feet[:,:3,:3].transpose(0,2,1))@R.T).reshape(-1,3)
        if self.previous is not None:
            dz=lambda v:v[:,2]-v[:,2].min()
            w=np.exp(-np.maximum(dz(self.previous),dz(pts))/.003)
            shift=np.average(self.previous-pts,axis=0,weights=w)[:2]
            self.pose[:2,3]+=shift
            self.uncertainty_m+=.02*np.linalg.norm(shift)+.001*dt
        self.previous=pts
        return self.pose.copy()

def enable(skill):
    p=skill.protocol
    if not (p['passage_odometry']==REV and p['r2m_execution_mode']=='A1-Passage' and skill.core_probe_done
            and p['passage_side']=='center' and p['recovery_governor']=='COUPLED_V3' and skill.feedback_leg=='pass'):
        raise ValueError('POST_PROBE_PASSAGE_ONLY')
    if not isinstance(skill.odom,PassageOdometry):skill.odom=PassageOdometry(skill.odom)


def segment_error(error,heading):
    # Short lookahead prevents a distant along-track target diluting lateral corrections.
    forward=np.array([np.cos(heading),np.sin(heading)])
    return error-max(0.,float(error@forward)-.70)*forward
