"""Read-only same-tick moving-scene recording and replay validation.

No step, reset, drive, collision, or label operations are permitted here.
PhysX actor transforms arrive as xyz/xyzw; the saved contract uses xyz/wxyz.
"""
import numpy as np


def moving_paths(binding):
    paths = list(binding.get("dynamic_body_paths", []))
    door = binding.get("door")
    if door:
        paths.append(door["door_path"])
    if len(paths) != len(set(paths)):
        raise ValueError("Duplicate moving scene actor path")
    return sorted(paths)


def actor_pose_wxyz(native_xyzw):
    pose = np.asarray(native_xyzw, dtype=float)
    if pose.shape != (1, 7) or not np.isfinite(pose).all():
        raise ValueError("Missing finite single-actor PhysX pose")
    result = pose[0, [0, 1, 2, 6, 3, 4, 5]].copy()
    if abs(np.linalg.norm(result[3:]) - 1.) > 1.e-4:
        raise ValueError("Invalid native scene actor quaternion")
    return result


def require_same_tick_replay(recording, expected_paths, steps, physics_times):
    paths = list(map(str, recording["paths"].tolist()))
    if paths != list(expected_paths):
        raise ValueError("Moving-scene actor inventory differs from source USD")
    ticks = np.asarray(recording["step"])
    times = np.asarray(recording["physics_time_s"])
    poses = np.asarray(recording["pose_world_xyz_wxyz"])
    if ticks.ndim != 1 or len(times) != len(ticks) or np.any(np.diff(ticks) <= 0):
        raise ValueError("Moving-scene timestamps are not unique and increasing")
    if poses.shape != (len(ticks), len(paths), 7) or not np.isfinite(poses).all():
        raise ValueError("Invalid synchronized moving-scene pose shape or values")
    if len(paths) and np.any(abs(np.linalg.norm(poses[:, :, 3:], axis=-1) - 1.) > 1.e-4):
        raise ValueError("Invalid recorded scene actor quaternion")
    ids = np.searchsorted(ticks, steps)
    if (np.any(ids >= len(ticks)) or not np.array_equal(ticks[ids], steps)
            or not np.allclose(times[ids], physics_times, rtol=0., atol=1.e-7)):
        raise ValueError("No exact same-tick moving-scene state for replay frame")
    return ids


def contact_sensor_peaks(history, names):
    # Zero samples means no observation, not a measured zero contact force.
    values = np.asarray(history, dtype=float)
    if not values.size:
        return {name: {"max_force_n": None, "nonzero_recorded_samples": 0,
                       "recorded_samples": 0, "sample_rate_hz": 50,
                       "measurement_status": "NO_SAMPLES"} for name in names}
    if values.ndim != 3 or values.shape[1:] != (len(names), 3):
        raise ValueError("Invalid body contact telemetry shape")
    force = np.linalg.norm(values, axis=-1)
    return {name: {"max_force_n": float(force[:, i].max(initial=0.)),
                   "nonzero_recorded_samples": int((force[:, i] > .05).sum()),
                   "recorded_samples": len(values), "sample_rate_hz": 50,
                   "measurement_status": "RECORDED"} for i, name in enumerate(names)}
