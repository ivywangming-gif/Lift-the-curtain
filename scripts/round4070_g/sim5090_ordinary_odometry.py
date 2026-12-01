"""Ordinary-skill planar odometry: stationary feet constrain IMU yaw drift.

No native root pose or obstacle state is read. During commanded motion the
estimator uses IMU yaw integration with a bias estimate learned only from quiet,
double-foot FK support. Foot support/slip are estimates, not contact truth.
"""
import numpy as np
from lift_curtain.perception.rgbd_skill_targets import ProprioceptiveOdometry


class FootConstrainedOdometry(ProprioceptiveOdometry):
    def __init__(self):
        super().__init__()
        self.previous_rotations = None
        self.yaw_bias = 0.
        self.last_yaw_rate = 0.
        self.quiet_foot_constraint = False
        self.bias_calibration_s = 0.

    def update_proprioception(self, foot_poses, gyro, gravity, command, dt):
        poses = np.asarray(foot_poses, dtype=float)
        gyro = np.asarray(gyro, dtype=float)
        gravity = np.asarray(gravity, dtype=float)
        if (poses.shape != (2, 4, 4) or gyro.shape != (3,) or gravity.shape != (3,)
                or not all(np.isfinite(x).all() for x in (poses, gyro, gravity, command))):
            raise ValueError('INVALID_ORDINARY_ODOMETRY_INPUT')
        feet = poses[:, :3, 3]; rotations = poses[:, :3, :3]
        roll = np.arctan2(-gravity[1], -gravity[2])
        pitch = np.arcsin(np.clip(gravity[0], -1, 1))
        yaw_imu = (np.sin(roll)*gyro[1]+np.cos(roll)*gyro[2])/max(np.cos(pitch), .8)
        quiet = False; yaw_foot = 0.
        if self.previous_rotations is not None and self.previous_feet is not None:
            delta = self.previous_rotations @ np.swapaxes(rotations, -1, -2)
            angle = np.arctan2(delta[:, 1, 0], delta[:, 0, 0])
            speeds = np.linalg.norm(feet-self.previous_feet, axis=1)/dt
            both_low = np.ptp(feet[:, 2]) < .02 and np.ptp(self.previous_feet[:, 2]) < .02
            quiet = bool(np.max(np.abs(command)) < .003 and both_low
                         and np.max(speeds) < .04 and np.max(np.abs(angle))/dt < .10
                         and abs(angle[0]-angle[1])/dt < .04)
            yaw_foot = float(np.mean(angle)/dt)
        if quiet:
            rate = yaw_foot
            weight = 1-np.exp(-dt/1.0)
            self.yaw_bias += weight*(yaw_imu-yaw_foot-self.yaw_bias)
            self.bias_calibration_s += dt
        else:
            rate = yaw_imu-self.yaw_bias
        self.last_yaw_rate = float(rate)
        self.quiet_foot_constraint = quiet
        result = super().update(feet, rate, dt)
        self.previous_rotations = rotations.copy()
        return result


def settled_motion(velocity, yaw_rate, command):
    return bool(np.linalg.norm(velocity) < .025 and abs(yaw_rate) < .04
                and np.max(np.abs(command)) < .003)
