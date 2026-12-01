"""Legal robot-surface motion estimate from encoder FK, IMU gravity and odometry.

Uses only the robot's fixed hand collision model, not obstacle geometry, native
world pose or native velocities. Ground support and planar odometry remain
estimates. This limits reference progress; independent native protection stays.
"""
import numpy as np
from scipy.spatial.transform import Rotation


class HandSurfaceVelocity:
    def __init__(self, vertices):
        self.vertices=[np.asarray(v,dtype=float) for v in vertices]
        self.previous=None;self.filtered=None
        self.max_abs_x=np.zeros(2);self.max_norm=np.zeros(2)

    def update(self, poses, odometry, gravity, dt):
        g=np.asarray(gravity);roll=np.arctan2(-g[1],-g[2]);pitch=np.arcsin(np.clip(g[0],-1,1))
        yaw=np.arctan2(odometry[1,0],odometry[0,0]);rotation=Rotation.from_euler('xyz',[roll,pitch,yaw]).as_matrix()
        # FK support-height estimate supplies vertical base motion; no root truth.
        feet=np.array([poses[s+'_ankle_roll_link'][:3,3] for s in ('left','right')])
        base=np.array([odometry[0,3],odometry[1,3],-np.min((feet@rotation.T)[:,2])])
        points=[]
        for side,v in zip(('left','right'),self.vertices):
            hand=poses[side+'_rubber_hand'];local=v@hand[:3,:3].T+hand[:3,3]
            points.append(local@rotation.T+base)
        if self.previous is not None:
            velocity=[(p-old)/dt for p,old in zip(points,self.previous)]
            self.filtered=velocity if self.filtered is None else [.5*v+.5*old for v,old in zip(velocity,self.filtered)]
            self.max_abs_x=np.array([np.max(abs(v[:,0])) for v in self.filtered])
            self.max_norm=np.array([np.max(np.linalg.norm(v,axis=1)) for v in self.filtered])
        self.previous=points
        return self.max_abs_x,self.max_norm
