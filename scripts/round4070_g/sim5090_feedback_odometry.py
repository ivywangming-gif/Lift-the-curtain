"""Opt-in V37 gravity-aligned stationary-foot translation, no world-state inputs."""
import numpy as np
from scipy.spatial.transform import Rotation
from sim5090_ordinary_odometry import FootConstrainedOdometry

class GravityAlignedFootOdometry(FootConstrainedOdometry):
    def update_proprioception(self,foot_poses,gyro,gravity,command,dt):
        # FK positions are in the rotating pelvis frame. Parent translation
        # integration assumes a gravity-aligned frame; yaw alone cannot remove
        # roll/pitch-induced foot displacement when the robot balances/walks.
        g=np.asarray(gravity);roll=np.arctan2(-g[1],-g[2]);pitch=np.arcsin(np.clip(g[0],-1,1))
        tilt=Rotation.from_euler('xyz',[roll,pitch,0.]).as_matrix()
        aligned=np.asarray(foot_poses).copy()
        aligned[:,:3,:3]=tilt@aligned[:,:3,:3]
        aligned[:,:3,3]=aligned[:,:3,3]@tilt.T
        return super().update_proprioception(aligned,gyro,gravity,command,dt)
