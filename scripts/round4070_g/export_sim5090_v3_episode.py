"""Export V3 causal proprioception/actions with independently audited outcomes."""
import argparse
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from run_sim5090_v1 import read, sha, write
from lift_curtain.control.falcon_contract import OFFICIAL_POLICY_JOINT_ORDER

PHASES = ("stand", "bilateral_prepose", "prepose_hold", "bilateral_bounded_probe",
    "coordinated_retract", "retract_return_hold", "bilateral_neutralize", "post_retract_stand", "HARD_STOP")
CONTRACT = {
    "id": "SIM5090_V3_CAUSAL_CONTINUOUS_PROPRIOCEPTION_V1",
    "sampling": "Actual 200 Hz physics timestamps; no interpolation or time warping",
    "inputs": "29 joint q/qdot/q_cmd/PD effort proxy; hand link FK, COM and transformed collider frontier; hand velocity; root-relative motion; base IMU state; executed Cartesian target and action phase",
    "excluded_inputs": ["labels", "material", "hidden geometry", "scene/configuration ID", "contact truth", "cloth nodes", "solver metadata", "future outcomes", "resource telemetry"],
    "prediction_mask": "Only actual bilateral_bounded_probe samples; STOP and retract samples are never available to earlier decisions",
    "depth_origin": "Fixed initial Native surface plane; body motion does not reset world depth",
    "training_admission": "Requires independently audited left/right outcomes and a frozen configuration-level V3 split"}


def _add(values, names, groups, data, feature_names, group):
    x = np.asarray(data, dtype=np.float32)
    if x.ndim == 1:
        x = x[:, None]
    if (x.ndim != 2 or x.shape[1] != len(feature_names)
            or (values and x.shape[0] != values[0].shape[0]) or not np.isfinite(x).all()):
        raise ValueError(f"Invalid V3 model input group: {group}")
    values.append(x)
    names.extend(feature_names)
    groups.extend([group] * len(feature_names))


def export(run: Path, target: Path, allow_unlabeled=False):
    summary = read(run / "summary.json")
    config = read(run / "run_config.json")
    if summary.get("schema") != "round4070-g.sim5090.g1-continuous.v3":
        raise ValueError("Run is not a V3 continuous probe")
    if summary.get("hard_stop"):
        raise ValueError("Hard-stop episodes are retained raw but are not exported as valid supervision")
    label_path = run / "episode_labels_paired_v1.json"
    labels = {"left": "LABEL_UNKNOWN", "right": "LABEL_UNKNOWN", "overall": "LABEL_UNKNOWN"}
    labels_audited = False
    if label_path.exists():
        evidence = read(label_path)
        labels.update(evidence.get("labels", {}))
        labels_audited = bool(evidence.get("source_hashes"))
    if not labels_audited and not allow_unlabeled:
        raise ValueError("No independent paired outcome audit; pass --allow-unlabeled for diagnostics only")
    paired_path = run / "paired_execution.json"
    paired = read(paired_path) if paired_path.exists() else {}
    branches = paired.get("branches", {})
    valid_sides = {side for side in ("left", "right")
        if not branches.get(side, {}).get("hard_stop")
        and branches.get(side, {}).get("settle_completed")
        and labels[side] in ("PASSABLE", "BLOCKED")}
    failed_sides_are_unknown = all(labels[side] == "LABEL_UNKNOWN" for side in ("left", "right")
        if branches.get(side, {}).get("hard_stop") or not branches.get(side, {}).get("settle_completed"))
    safe_stop_supervision = bool(
        summary.get("status") in ("OBSTACLE_CONTACT_TEST_INCOMPLETE", "FOLLOWUP_TECHNICAL_FAILURE")
        and not summary.get("hard_stop")
        and summary.get("retract_return_verified")
        and "post_retract_stand" in summary.get("phases", [])
        and set(branches) == {"left", "right"}
        and all(branch.get("hard_stop") != "GLOBAL_RESOURCE_LIMIT" for branch in branches.values())
        and valid_sides and failed_sides_are_unknown)
    if summary.get("status") != "MOTION_DIAGNOSTIC_PASS" and not safe_stop_supervision:
        raise ValueError("Physical motion gate failed or safe-stop paired outcomes are incomplete")
    if not summary.get("retract_return_verified"):
        raise ValueError("Verified bilateral retract is required for V3 supervision")
    if not safe_stop_supervision:
        safe_stop_basis = None
    elif summary.get("status") == "OBSTACLE_CONTACT_TEST_INCOMPLETE":
        if all(branches.get(side, {}).get("settle_completed") for side in ("left", "right")):
            safe_stop_basis = "Both paired actions settled and audited after verified retract; obstacle-contact gate remains incomplete"
        else:
            safe_stop_basis = "At least one settled branch has an audited outcome; failed or unsettled branch is masked UNKNOWN"
    else:
        safe_stop_basis = "Valid branch retained with failed/unknown opposite branch masked; probe and branch failures remain recorded"
    if target.exists():
        raise FileExistsError("V3 export paths are append-only")

    with np.load(run / "synchronized_bilateral_diagnostic.npz", allow_pickle=False) as archive:
        raw = {key: archive[key] for key in archive.files}
    steps = read(run / "steps.json")
    count = min(len(steps), len(raw["q"]))
    if count < 2:
        raise ValueError("Insufficient synchronized V3 telemetry")
    raw = {key: value[:count] for key, value in raw.items()}
    steps = steps[:count]
    times = np.asarray(raw["physics_time_s"], dtype=float)
    if not np.isfinite(times).all() or np.any(np.diff(times) <= 0.):
        raise ValueError("V3 timestamps must be strictly increasing")
    phases = np.asarray([sample["phase"] for sample in steps], dtype="U32")
    if not set(np.unique(phases)).issubset(set(PHASES)):
        raise ValueError("Unknown control phase in V3 telemetry")

    values, names, groups = [], [], []
    offsets = ((0, 15, "body"), (15, 22, "left"), (22, 29, "right"))
    for field, prefix in (("q", "q"), ("qdot", "qdot"), ("q_cmd", "q_cmd"),
                          ("pd_effort_proxy", "pd_effort_proxy")):
        for lo, hi, group in offsets:
            _add(values, names, groups, raw[field][:, lo:hi],
                [f"{prefix}/{joint}" for joint in OFFICIAL_POLICY_JOINT_ORDER[lo:hi]], group)
    plane = float(read(run / "probe_surface_contract.json")["initial_surface_plane_x_m"])
    for index, side in enumerate(("left", "right")):
        fk = raw["hand_pos"][:, index].copy()
        fk[:, 0] -= plane
        com = raw["hand_com_pos"][:, index].copy()
        com[:, 0] -= plane
        for data, prefix in ((fk, "hand_fk_surface"), (com, "hand_com_surface"),
            (raw["hand_vel"][:, index], "hand_velocity_world"),
            (raw["hand_relative_root_world_m"][:, index], "hand_relative_root_world")):
            _add(values, names, groups, data,
                [f"{side}/{prefix}/{axis}" for axis in "xyz"], side)
        _add(values, names, groups, raw["hand_depth_from_surface_m"][:, index],
            [f"{side}/collider_depth_from_surface_m"], side)
        _add(values, names, groups, raw["hand_collider_offset_world_x_m"][:, index],
            [f"{side}/collider_offset_world_x_m"], side)
        command = raw["probe_command_world_m"][:, index].copy()
        command[:, 0] -= plane
        _add(values, names, groups, command,
            [f"{side}/command_fk_surface/{axis}" for axis in "xyz"], side)
    root = raw["root"]
    _add(values, names, groups, root[:, :3], [f"root_position_world/{axis}" for axis in "xyz"], "body")
    _add(values, names, groups, root[:, 3:], [f"root_orientation_wxyz/{axis}" for axis in "wxyz"], "body")
    for field in ("base_ang_vel_b", "base_lin_vel_b", "projected_gravity_b"):
        _add(values, names, groups, raw[field], [f"{field}/{axis}" for axis in "xyz"], "body")
    phase_values = np.column_stack([phases == phase for phase in PHASES]).astype(np.float32)
    _add(values, names, groups, phase_values, [f"executed_action_phase/{phase}" for phase in PHASES], "action")
    observations = np.concatenate(values, axis=1)

    probe_mask = phases == "bilateral_bounded_probe"
    prediction_mask = probe_mask.copy()
    active = np.flatnonzero(probe_mask)
    if not len(active):
        raise ValueError("No continuous probe samples in raw V3 telemetry")
    time_from_probe = times - times[active[0]]
    root_xyz = root[:, :3]
    root_delta = root_xyz - root_xyz[active[0]]
    target = target.resolve()
    target.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(target / "observations.npz", observations=observations,
        validity=np.ones_like(observations, dtype=bool), timestamps=times,
        feature_names=np.asarray(names), feature_groups=np.asarray(groups),
        phase=phases, probe_mask=probe_mask, prediction_mask=prediction_mask,
        time_from_probe_s=time_from_probe, root_translation_from_probe_entry_m=root_delta)
    physical = read(run / "effective_scene.json") if (run / "effective_scene.json").exists() else {}
    metadata = {"schema": "round4070-g.sim5090.v3-episode.v1", "run_id": run.name,
        "raw_run": str(run.relative_to(ROOT)), "scene_id": config.get("scene_id"),
        "physical_configuration_id": physical.get("asset", {}).get("scene_config", {}).get("physical_config_id"),
        "seed": config["seed"], "labels": labels,
        "label_validity": {side: labels[side] in ("PASSABLE", "BLOCKED") for side in ("left", "right")},
        "independently_audited_labels": labels_audited,
        "outcome_supervision_eligible": bool(labels_audited and any(labels[s] in ("PASSABLE", "BLOCKED") for s in ("left", "right"))),
        "training_admitted": False,
        "training_admission_reason": "Requires a frozen physical-configuration split; this export is append-only supervision input",
        "probe_physics_gate_status": summary.get("status"),
        "probe_stop_reason": summary.get("coordinated_stop_reason"),
        "paired_branch_statuses": {side: {"hard_stop": branches.get(side, {}).get("hard_stop"),
            "settle_completed": branches.get(side, {}).get("settle_completed")} for side in ("left", "right")},
        "safe_stop_supervision_basis": safe_stop_basis,
        "contract": CONTRACT, "source_sha256": {"raw_npz": sha(run / "synchronized_bilateral_diagnostic.npz"),
            "steps": sha(run / "steps.json"), "run_config": sha(run / "run_config.json"),
            "summary": sha(run / "summary.json"), "native_usd": sha(run / "g1_safety_scene.usd")},
        "observation_sha256": sha(target / "observations.npz"),
        "sample_count": count, "probe_sample_count": int(probe_mask.sum()),
        "physics_dt_s": summary["physics_dt_s"], "observation_hz": 1. / summary["physics_dt_s"],
        "maximum_collider_depth_each_hand_m": summary.get("maximum_forward_depth_each_hand_m"),
        "split": "UNASSIGNED_CONFIGURATION_GROUP_SPLIT_REQUIRED",
        "model_inputs_contain_labels_or_scene_identity": False,
        "scope": "V3 native continuous exploration. Safe-stop supervision retains the incomplete contact-gate state; a successful probe does not imply passing labels or a calibrated adaptive-stop decision."}
    write(target / "metadata.json", metadata)
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--allow-unlabeled", action="store_true")
    args = parser.parse_args()
    result = export(args.run.resolve(), args.output.resolve(), args.allow_unlabeled)
    print("SIM5090_V3_EXPORT", result["run_id"], result["labels"], result["sample_count"], flush=True)


if __name__ == "__main__":
    main()
