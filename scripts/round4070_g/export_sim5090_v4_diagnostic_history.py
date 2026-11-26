"""Export actual natural-motion causal histories; this does not assign outcomes.

The first DECISION is an exclusive boundary. Recorded independent follow-up,
STOP/retract and navigation never enter this input. The output is deliberately
separate from the frozen V2 and fixed-stance V3 supervised datasets.
"""
import argparse
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from run_sim5090_v1 import read, sha, write
from lift_curtain.control.falcon_contract import OFFICIAL_POLICY_JOINT_ORDER

PHASES = ("ARMS_EXTENDED", "CONTINUOUS_PROBE_AND_ADVANCE")


def make_observations(raw, indices, phases, estimated_surface_x):
    """Use only explicitly named legal arrays, sliced before any calculation."""
    names, groups, columns = [], [], []

    def add(data, labels, group):
        value = np.asarray(data, dtype=np.float32)
        if value.ndim == 1:
            value = value[:, None]
        if value.shape != (len(indices), len(labels)) or not np.isfinite(value).all():
            raise ValueError(f"Invalid input group {group}")
        columns.append(value)
        names.extend(labels)
        groups.extend([group] * len(labels))

    for field in ("q", "qdot", "q_cmd", "pd_effort_proxy"):
        for lo, hi, side in ((0, 15, "body"), (15, 22, "left"), (22, 29, "right")):
            add(raw[field][indices, lo:hi],
                [f"{field}/{joint}" for joint in OFFICIAL_POLICY_JOINT_ORDER[lo:hi]], side)
    # Keep q and q_cmd jointly available. Tracking error is a derived diagnostic,
    # not a separately measured torque or a physical causal attribution.
    for lo, hi, side in ((0, 15, "body"), (15, 22, "left"), (22, 29, "right")):
        add(raw["q_cmd"][indices, lo:hi] - raw["q"][indices, lo:hi],
            [f"tracking_error/{joint}" for joint in OFFICIAL_POLICY_JOINT_ORDER[lo:hi]], side)
    for hand, side in enumerate(("left", "right")):
        for field in ("hand_relative_root_world_m", "hand_vel", "hand_velocity_relative_base"):
            add(raw[field][indices, hand], [f"{side}/{field}/{axis}" for axis in "xyz"], side)
        # Approximate visible location is permitted; actual reset nodes, hidden
        # geometry, inflated AABB depth, native contacts and solver data are not.
        for field in ("hand_pos", "probe_command_world_m"):
            value = raw[field][indices, hand].copy()
            value[:, 0] -= estimated_surface_x
            add(value, [f"{side}/{field}_relative_visible_estimate/{axis}" for axis in "xyz"], side)
    root = raw["root"][indices]
    add(root[:, :3] - root[0, :3], [f"root_translation/{axis}" for axis in "xyz"], "body")
    add(root[:, 3:], [f"root_orientation_wxyz/{axis}" for axis in "wxyz"], "body")
    for field in ("base_ang_vel_b", "base_lin_vel_b", "projected_gravity_b"):
        add(raw[field][indices], [f"{field}/{axis}" for axis in "xyz"], "body")
    add(raw["base_velocity_command"][indices], [f"executed_base_command/{axis}" for axis in ("vx", "vy", "wz")], "action")
    add(np.column_stack([phases == phase for phase in PHASES]),
        [f"executed_action_phase/{phase}" for phase in PHASES], "action")
    return np.concatenate(columns, axis=1), names, groups


def export(run, target):
    if target.exists():
        raise FileExistsError("Diagnostic exports are append-only")
    summary = read(run / "summary.json")
    config = read(run / "run_config.json")
    if summary.get("schema") != "round4070-g.sim5090.g1-natural-continuous.v4":
        raise ValueError("Not a natural-motion V4 run")
    if summary.get("hard_stop") or summary.get("status") != "V4_MOTION_DIAGNOSTIC_PASS":
        raise ValueError("Retain failed motion raw, not as an eligible diagnostic history")
    events = summary["motion_phase_events"]
    start = next(event for event in events if event["phase"] == "ARMS_EXTENDED")
    cutoff = next(event for event in events if event["phase"] == "DECISION")
    dt = float(summary["physics_dt_s"])
    start_step, cutoff_step = (int(round(event["time_s"] / dt)) for event in (start, cutoff))
    with np.load(run / "synchronized_bilateral_diagnostic.npz", allow_pickle=False) as archive:
        raw = {key: archive[key] for key in archive.files}
    steps = read(run / "steps.json")
    if len(steps) != len(raw["step"]) or not np.array_equal(raw["step"], [row["step"] for row in steps]):
        raise ValueError("Raw and phase records do not match exact control steps")
    if not np.allclose([row["time_s"] for row in steps], raw["step"] * dt, rtol=0, atol=1e-8):
        raise ValueError("Control event clock cannot be mapped to recorded steps")
    indices = np.flatnonzero((raw["step"] >= start_step) & (raw["step"] < cutoff_step))
    phases = np.asarray([steps[index]["phase"] for index in indices])
    if len(indices) < 2 or not set(phases).issubset(PHASES) or np.any(np.diff(indices) != 1):
        raise ValueError("Incomplete or noncausal exploration prefix")
    actual_times = raw["physics_time_s"][indices]
    if not np.allclose(np.diff(actual_times), dt, atol=1e-6, rtol=0):
        raise ValueError("Unexpected native physics sampling interval")
    estimate = float(config["scene_plane_x_m"]) + float(config["surface_estimate_offset_m"])
    observations, names, groups = make_observations(raw, indices, phases, estimate)
    # A concrete leakage regression on this actual trial: overwrite all future
    # legal fields and all forbidden truth fields; the causal export must match.
    changed = dict(raw)
    legal_fields = ("q", "qdot", "q_cmd", "pd_effort_proxy", "hand_relative_root_world_m",
        "hand_vel", "hand_velocity_relative_base", "hand_pos", "probe_command_world_m",
        "root", "base_ang_vel_b", "base_lin_vel_b", "projected_gravity_b", "base_velocity_command")
    for field in legal_fields:
        changed[field] = raw[field].copy()
        changed[field][raw["step"] >= cutoff_step] = np.nan
    for field in ("hand_depth_from_surface_m", "hand_reference_depth_from_surface_m",
                  "hand_collider_front_x_world_m", "body_contact_force", "projected_joint_force"):
        changed[field] = np.full_like(raw[field], np.nan)
    check, _, _ = make_observations(changed, indices, phases, estimate)
    if not np.array_equal(observations, check):
        raise ValueError("Future/truth invariance check failed")
    target.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(target / "observations.npz", observations=observations,
        feature_names=np.asarray(names), feature_groups=np.asarray(groups),
        source_step=raw["step"][indices], timestamps=actual_times,
        time_from_extension_s=actual_times - actual_times[0], phase=phases,
        prediction_mask=np.ones(len(indices), dtype=bool))
    metadata = {"schema": "SIM5090_NATURAL_CAUSAL_DIAGNOSTIC_HISTORY_V1",
        "run_id": run.name, "raw_run": str(run.relative_to(ROOT)), "scene_id": config["scene_id"],
        "sample_count": len(indices), "feature_count": len(names), "physics_dt_s": dt,
        "start_inclusive_control_step": start_step, "cutoff_exclusive_control_step": cutoff_step,
        "control_event_start_time_s": start["time_s"], "control_event_cutoff_time_s": cutoff["time_s"],
        "actual_physics_start_time_s": float(actual_times[0]),
        "actual_physics_cutoff_boundary_time_s": float(raw["physics_time_s"][cutoff_step]),
        "clock_note": "Events use control step*dt; native physics includes startup. Match exact step, never nearest absolute event time.",
        "visible_obstacle_estimate_x_m": estimate,
        "labels": {"left": "LABEL_UNKNOWN", "right": "LABEL_UNKNOWN", "overall": "LABEL_UNKNOWN"},
        "outcome_supervision_eligible": False, "training_admitted": False,
        "split": "UNASSIGNED_INDEPENDENT_OUTCOMES_REQUIRED",
        "future_and_forbidden_truth_invariance_checked": True,
        "excluded_from_inputs": ["true surface", "cloth nodes/parameters", "hidden wall location",
            "native contact truth", "solver/resource metadata", "scene/configuration/seed IDs",
            "DECISION/STOP/retract", "future follow-up", "final outcome"],
        "source_sha256": {name: sha(run / name) for name in (
            "synchronized_bilateral_diagnostic.npz", "steps.json", "run_config.json", "summary.json")},
        "exporter_sha256": sha(__file__), "observations_sha256": sha(target / "observations.npz"),
        "scope": "Actual full synchronized extension/continuous exploration prefix, diagnostic only. No pass/block label inferred from motion, contact or detour success."}
    write(target / "metadata.json", metadata)
    return metadata


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = export(args.run.resolve(), args.output.resolve())
    print("NATURAL_CAUSAL_HISTORY", result["run_id"], result["sample_count"], result["feature_count"], flush=True)
