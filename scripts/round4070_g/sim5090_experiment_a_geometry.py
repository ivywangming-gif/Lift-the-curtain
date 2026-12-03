"""Near-field sensor plane for the registered, controlled center route.

This does not infer aperture edges or lateral clearance. Those are separately
audited for controlled initialization; autonomous far-field docking is separate.
No simulator pose, geometry, material, or class is accepted by this interface.
"""
import numpy as np
from scipy.spatial.transform import Rotation


def center_plane_map(frontal, odometry, gravity, step, frame_path):
    point = np.asarray(frontal['point'], dtype=float)
    normal = np.asarray(frontal['normal'], dtype=float)
    pose = np.asarray(odometry, dtype=float)
    g = np.asarray(gravity, dtype=float)
    if (not np.isfinite(np.r_[point, normal, g]).all()
            or np.linalg.norm(normal) < .9
            or frontal['visible_samples'] < 1500
            or frontal['residual_p95_m'] > .025):
        raise ValueError('INVALID_OBSERVED_CENTER_PLANE')
    tilt = Rotation.from_euler('xyz', [np.arctan2(-g[1], -g[2]),
                                     np.arcsin(np.clip(g[0], -1, 1)), 0.]).as_matrix()
    n = pose[:3, :3] @ tilt @ normal
    n /= np.linalg.norm(n)
    tangent = np.array([n[1], -n[0], 0.])
    tangent /= np.linalg.norm(tangent)
    return dict(point=(pose[:3, :3] @ tilt @ point + pose[:3, 3]).tolist(),
                normal=n.tolist(), tangent=tangent.tolist(), width_m=None,
                allowance_m=0., aperture_edges_observed=False,
                channel_policy='CONTROLLED_INITIAL_CENTER_ROUTE_NO_LATERAL_SELECTION',
                source_step=int(step), source_rgbd=str(frame_path),
                capture_odometry=pose.tolist(),
                source='Actual stationary onboard RGB-D frontal depth plane + encoder FK/IMU/foot odometry; aperture width not inferred')
