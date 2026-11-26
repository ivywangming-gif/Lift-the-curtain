"""Recover an explicit first-decision state from an actual natural-motion run.

The frozen FALCON history is reconstructed using ONLY the actual causal prefix,
and every historical policy target must match. This is not a solver checkpoint:
an independent Kit process still has to restore and read back the state and
execute each candidate action. This file never assigns a traversability label.
"""
import argparse
from pathlib import Path
import shutil
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from run_sim5090_v1 import read, sha, write
from sim5090_g1_continuous_v3 import quaternion_matrix_wxyz
from lift_curtain.control.falcon_adapter import FalconAdapter, FalconAdapterConfig, RobotState, VelocityCommand
from lift_curtain.control.falcon_contract import EXPECTED_ONNX_SHA256, OFFICIAL_TO_ISAACLAB


def prepare(run, output):
    if output.exists():
        raise FileExistsError("Explicit outcome preparations are append-only")
    summary, config = read(run / "summary.json"), read(run / "run_config.json")
    if (summary.get("schema") != "round4070-g.sim5090.g1-natural-continuous.v4"
            or summary.get("status") != "V4_MOTION_DIAGNOSTIC_PASS" or summary.get("hard_stop")):
        raise ValueError("Preserve failed motion evidence separately; this preparation requires valid motion")
    effective = read(run / "effective_scene.json")
    spec = effective["asset"]["scene_config"]
    if spec.get("topology", {}).get("suspension", "STATIC") != "STATIC" or config["scene_id"].startswith(("BI_F_", "BI_G_")):
        raise ValueError("Moving supports/doors require additional explicit state; do not omit them")
    first_decision = next(e for e in summary["motion_phase_events"] if e["phase"] == "DECISION")
    cutoff = int(round(first_decision["time_s"] / summary["physics_dt_s"]))
    fields = ("step", "physics_time_s", "root", "base_lin_vel_b", "base_ang_vel_b", "projected_gravity_b",
        "q", "qdot", "base_velocity_command", "q_cmd", "body_pos", "body_quat")
    with np.load(run / "synchronized_bilateral_diagnostic.npz", allow_pickle=False) as raw:
        a = {key: raw[key] for key in fields}
    if not np.array_equal(a["step"], np.arange(len(a["step"]))) or not 1 <= cutoff < len(a["step"]):
        raise ValueError("Exact native/control-step boundary missing")
    if not np.allclose(np.diff(a["physics_time_s"][:cutoff+1]), .005, rtol=0, atol=1e-7):
        raise ValueError("Unexpected physical history clock")
    onnx = ROOT / "external_inputs/falcon/g1_29dof.onnx"
    if sha(onnx) != EXPECTED_ONNX_SHA256 or summary["onnx_sha256"] != EXPECTED_ONNX_SHA256:
        raise ValueError("Frozen FALCON bytes changed")
    adapter = FalconAdapter(FalconAdapterConfig(onnx_path=onnx))
    mapping = np.asarray(OFFICIAL_TO_ISAACLAB)
    maximum_error, evaluations = 0., 0
    # Future rows are deliberately never used to reconstruct control state.
    for i in range(0, cutoff, 4):
        state = RobotState(base_pos_w=a["root"][i, :3], base_quat_w=a["root"][i, 3:],
            base_lin_vel_b=a["base_lin_vel_b"][i], base_ang_vel_b=a["base_ang_vel_b"][i],
            projected_gravity_b=a["projected_gravity_b"][i], joint_pos=a["q"][i, mapping],
            joint_vel=a["qdot"][i, mapping], joint_effort=np.zeros(29, np.float32))
        vx, vy, wz = map(float, a["base_velocity_command"][i])
        command = VelocityCommand(vx=vx, vy=vy, wz=wz, walk_mode=bool(abs(vx)+abs(vy)+abs(wz)>1e-6))
        predicted = adapter.compute_target(state, command, a["q_cmd"][i, 15:])
        error = float(abs(predicted - a["q_cmd"][i, mapping]).max())
        maximum_error = max(maximum_error, error)
        evaluations += 1
        if error > 1e-6:
            raise ValueError(f"Actual FALCON history differs at control step {i}: {error} rad")
    rotation = quaternion_matrix_wxyz(a["root"][cutoff, 3:])
    snapshot = dict(q_isaac=a["q"][cutoff, mapping], qdot_isaac=a["qdot"][cutoff, mapping],
        root_state_w=np.r_[a["root"][cutoff], rotation @ a["base_lin_vel_b"][cutoff],
            rotation @ a["base_ang_vel_b"][cutoff]].astype(np.float32),
        body_pos=a["body_pos"][cutoff], body_quat=a["body_quat"][cutoff],
        previous_target_isaac=a["q_cmd"][cutoff-1, mapping],
        falcon_history_frames=adapter.history.frames, falcon_previous_action=adapter.previous_action,
        falcon_last_observation=adapter.last_observation, falcon_evaluation_count=adapter.evaluation_count,
        source_control_step=cutoff, source_physics_time_s=a["physics_time_s"][cutoff])
    sources = ["summary.json", "run_config.json", "effective_scene.json", "asset_evidence.json",
        "native_body_inventory.json", "synchronized_bilateral_diagnostic.npz", "g1_safety_scene.usd"]
    cloth_path = run / "synchronized_cloth_diagnostic.npz"
    if cloth_path.exists():
        with np.load(cloth_path, allow_pickle=False) as cloth:
            indices = np.flatnonzero(cloth["step"] == cutoff)
            if len(indices) != 1:
                raise ValueError("No same-tick actual cloth state at the first decision")
            j = int(indices[0])
            snapshot.update(cloth_positions=cloth["positions"][j], cloth_velocities=cloth["velocities"][j],
                cloth_reference_recorded_initial=cloth["positions"][0])
        sources.append(cloth_path.name)
    if not all(np.isfinite(value).all() for value in snapshot.values()):
        raise ValueError("Incomplete or nonfinite explicit state")
    output.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(output / "explicit_state.npz", **snapshot)
    shutil.copyfile(__file__, output / Path(__file__).name)
    result = dict(schema="SIM5090_NATURAL_EXPLICIT_OUTCOME_PREPARATION_V1", status="PREPARED_NOT_EXECUTED",
        source_run=str(run.relative_to(ROOT)), scene_id=config["scene_id"], first_decision_control_step=cutoff,
        actual_source_native_time_s=float(a["physics_time_s"][cutoff]),
        controller_evaluations_verified=evaluations, maximum_reconstructed_target_error_rad=maximum_error,
        explicit_state_sha256=sha(output / "explicit_state.npz"), preparer_sha256=sha(__file__),
        source_sha256={name: sha(run / name) for name in sources},
        root_state_convention="Isaac Lab 0.48 root_state_w: link pose plus COM velocities in world frame; rotated from recorded body-frame COM velocities",
        actual_candidate_actions_executed=0, formal_episodes=0, labels=dict(left="LABEL_UNKNOWN", right="LABEL_UNKNOWN"),
        scope="Causal controller prefix reconstructed exactly. Each future independent candidate action must reopen the source USD, restore/read back explicit state and execute physics with unchanged limits. Native solver warm starts, contact caches and internal RNG are not serialized or claimed identical.")
    write(output / "preparation.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    result = prepare(args.run.resolve(), args.output.resolve())
    print(result["scene_id"], result["status"], result["controller_evaluations_verified"], flush=True)
