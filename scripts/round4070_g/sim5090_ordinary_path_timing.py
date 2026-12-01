"""Time an existing FK path; no new spatial path or hidden scene inputs."""
import numpy as np
from scipy.spatial.transform import Rotation


class ReferencePathTiming:
    def __init__(self,path,kinematics,offsets,speed,joint_rate):
        self.path=np.asarray(path);self.speed=float(speed)
        points=[];rotations=[]
        for q in self.path:
            from lift_curtain.control.falcon_contract import OFFICIAL_POLICY_JOINT_ORDER
            joints=dict(zip(OFFICIAL_POLICY_JOINT_ORDER[15:],q));p=[];r=[]
            for h,side in enumerate(('left','right')):
                t=kinematics.pose(side+'_rubber_hand',joints)
                p.append(t[:3,3]+t[:3,:3]@offsets[h]);r.append(t[:3,:3])
            points.append(p);rotations.append(r)
        points=np.asarray(points);rotations=np.asarray(rotations)
        increments=np.linalg.norm(np.diff(points,axis=0),axis=-1).max(-1)
        # An explicit 12cm orientation weight adds rotational path cost.
        # This is a timing heuristic, NOT the full native hand radius or a
        # surface-speed bound; actual native vertices remain independently guarded.
        angles=np.array([[Rotation.from_matrix(rotations[i,h].T@rotations[i+1,h]).magnitude() for h in range(2)] for i in range(len(path)-1)])
        increments=np.maximum(increments,angles.max(-1)*.12)
        increments=np.maximum(increments,np.abs(np.diff(self.path,axis=0)).max(-1)*self.speed/joint_rate)
        self.arc=np.r_[0,np.cumsum(increments)];self.length=float(self.arc[-1])
        self.ramp=.2;self.duration=self.length/(self.speed*(1-self.ramp))

    def progress(self,elapsed,reverse=False):
        u=float(np.clip(elapsed/self.duration,0,1));r=self.ramp
        # Half-cosine velocity ramps: continuous acceleration, zero endpoint
        # velocity/acceleration, finite jerk. Peak path speed is the request.
        if u<r:s=(u-r/np.pi*np.sin(np.pi*u/r))/2/(1-r)
        elif u>1-r:
            v=1-u;s=1-(v-r/np.pi*np.sin(np.pi*v/r))/2/(1-r)
        else:s=(u-r/2)/(1-r)
        if reverse:s=1-s
        return float(np.interp(s*self.length,self.arc,np.linspace(0,1,len(self.path))))
