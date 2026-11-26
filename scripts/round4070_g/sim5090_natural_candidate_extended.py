"""Execute ONE independent candidate from a recorded natural-motion decision.

This new process restores explicit state from an existing causal probe. Solver
warm starts are not serialized. It never changes the probe, original USD,
FALCON, E1, or the active natural-motion worker. Labels require a separate audit.
"""
import argparse
import fcntl
import json
import os
from pathlib import Path
import shutil
import sys
import time
import traceback

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from run_sim5090_v1 import read, sha, write, gpu_memory
from sim5090_g1_continuous_v3 import quaternion_matrix_wxyz, world_velocity_command, yaw_from_quaternion_wxyz

OUT = ROOT / "outputs/round4070_comprehensive_traversability/sim5090_v3"
ACTION = dict(id="SIM5090_NATURAL_CANDIDATE_ARMS_HELD_V1", dt_s=.005, controller_decimation=4,
    candidate_initial_hold_s=2.,
    arm_profile='Preserve natural extension until actual STOP or full-body clearance; initial phase holds, never auto-retracts',
    candidate_lateral_offset_m=.18, align_timeout_s=12., advance_timeout_s=60., progress_window_s=8.,
    minimum_progress_per_window_m=.025, maximum_physics_steps=17600, wall_time_limit_s=500.,
    body_command_resultant_mps=.12, forward_command_mps=.12, lateral_command_mps=.12,
    root_goal_offset_m=.9, completion_all_body_min_x_offset_m=.12, settle_s=2.,
    settle_maximum_s=8., stable_hold_s=.5,
    explicit_stand_phases=["CANDIDATE_INITIAL_ARMS_HELD","CANDIDATE_CLEARANCE_SETTLE","STOP_RECOVERY_SETTLE"],
    neutral_retract_s=2., backoff_speed_mps=.05, backoff_duration_s=1.,
    maximum_tilt_rad=.30, final_tilt_rad=.12, final_planar_speed_mps=.06,
    root_z_bounds_m=[.60,.95], root_y_bounds_m=[-.35,.35], witness_y_bounds_m=[-.35,.35],
    witness_z_bounds_m=[.45,1.25], maximum_discrete_forward_step_m=.020,
    native_penetration_tolerance_m=.005, native_rigid_hand_proximity_stop_m=.002,
    native_any_body_contact_stop_n=5., gpu_limit_mib=24576, rss_limit_mib=36864, available_ram_min_mib=4096,
    input_scope="Frozen common bilateral prefix before first DECISION; branch observations never enter that input",
    outcome_scope="Selected-side bounded whole-body passage attempt. Refusal alone is UNKNOWN; BLOCKED needs independent native full-tube proof.",
    solver_state_scope="Explicit robot/cloth/FALCON state read back; native solver warm starts/contact caches/internal RNG are not serialized")


def load_prepared(path):
    metadata = read(path / "preparation.json")
    if metadata["status"] != "PREPARED_NOT_EXECUTED" or sha(path/"explicit_state.npz") != metadata["explicit_state_sha256"]:
        raise ValueError("Prepared explicit state changed")
    source = ROOT / metadata["source_run"]
    for name, digest in metadata["source_sha256"].items():
        if sha(source/name) != digest:
            raise ValueError("Original probe changed: " + name)
    with np.load(path/"explicit_state.npz", allow_pickle=False) as archive:
        snapshot = {key: archive[key] for key in archive.files}
    return metadata, source, snapshot


def run(args, root, prepared, source, snapshot):
    import torch
    import psutil
    import isaaclab.sim as sim_utils
    from isaaclab.assets import Articulation, ArticulationCfg
    from isaaclab.actuators import ImplicitActuatorCfg
    from isaaclab.sensors import ContactSensor, ContactSensorCfg
    from isaacsim.core.utils.stage import open_stage, get_current_stage
    from pxr import Usd, UsdPhysics
    from lift_curtain.control.falcon_adapter import FalconAdapter, FalconAdapterConfig, VelocityCommand
    from lift_curtain.control.falcon_contract import (JOINT_KP, JOINT_KD, JOINT_EFFORT_LIMIT,
        JOINT_VELOCITY_LIMIT, JOINT_POS_LOWER, JOINT_POS_UPPER, ISAACLAB_TO_OFFICIAL,
        OFFICIAL_POLICY_JOINT_ORDER, EXPECTED_ONNX_SHA256)
    from physics_scene_builder import array, bind_existing_scene
    from physics_native_bind import query_native_inventory
    from audit_sim5090_cloth import bind_library, prepared_parts
    from collision_clearance import actual_collider_min_world_x
    from g1_action_contract_v2 import witness_world
    from sim5090_v4_cloth_guard import NativeClothGuard

    if not open_stage(str(source/"g1_safety_scene.usd")):
        raise RuntimeError("Native source USD did not reopen")
    stage = get_current_stage()
    sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=.005, render_interval=4, device="cuda:0",
        enable_scene_query_support=True, physics_prim_path="/World/PhysicsScene"))
    robot = Articulation(ArticulationCfg(prim_path="/World/envs/env_0/Robot", spawn=None,
        actuators={name: ImplicitActuatorCfg(joint_names_expr=[name], effort_limit=float(JOINT_EFFORT_LIMIT[i]),
            effort_limit_sim=float(JOINT_EFFORT_LIMIT[i]), velocity_limit_sim=float(JOINT_VELOCITY_LIMIT[i]),
            stiffness=float(JOINT_KP[i]), damping=float(JOINT_KD[i])) for i,name in enumerate(OFFICIAL_POLICY_JOINT_ORDER)}))
    spec = read(source/"effective_scene.json")["asset"]["scene_config"]
    binding = json.loads(stage.GetPrimAtPath("/World/Bimanual").GetCustomDataByKey("round4070BundleMetadataJson"))
    if binding.get("dynamic_body_paths") or binding.get("door"):
        raise ValueError("Moving bodies need their own state restoration and collision binding")
    bundle = bind_existing_scene(stage, spec, binding)
    paths = []
    barrier = stage.GetPrimAtPath("/World/Bimanual/RigidBarrier")
    if barrier:
        paths = [str(p.GetPath()) for p in Usd.PrimRange(barrier) if p.HasAPI(UsdPhysics.CollisionAPI)
            and UsdPhysics.CollisionAPI(p).GetCollisionEnabledAttr().Get() is not False]
        if len(paths) != 1:
            raise ValueError("Actual rigid barrier collider not uniquely bound")
    sensors = [(name, ContactSensor(ContactSensorCfg(prim_path="/World/envs/env_0/Robot/"+name,
        filter_prim_paths_expr=paths, update_period=0., track_contact_points=bool(paths),
        max_contact_data_count_per_prim=64))) for name in read(source/"asset_evidence.json")["body_names"]] if paths else []
    sim.reset()
    if bundle.infos:
        import omni.kit.app
        omni.kit.app.get_app().get_extension_manager().set_extension_enabled_immediate("isaacsim.core.experimental.prims", True)
    cloth = bundle.make_deformable() if bundle.infos else None
    robot.reset()
    robot.update(.005)
    from lift_curtain.control.falcon_adapter import FalconAdapter
    FalconAdapter.validate_articulation(robot)
    inventory = query_native_inventory(stage, robot)
    write(root/"native_body_inventory.json", inventory)
    if inventory["status"] != "CAPTURED":
        raise RuntimeError("Native collider inventory unavailable")
    # These source files bind identical source asset layers and saved topology.
    for name in ("asset_evidence.json", "g1_safety_scene.usd"):
        shutil.copyfile(source/name, root/name)
    library_path = OUT.parent/"sim5090_v2/native_calibration01/native_collision_library_5090.json"
    library = bind_library(root, library_path)
    parts = [dict(part, geometry=geometry) for part,geometry in prepared_parts(library)]
    onnx = ROOT/"external_inputs/falcon/g1_29dof.onnx"
    if sha(onnx) != EXPECTED_ONNX_SHA256:
        raise ValueError("Frozen FALCON changed")
    adapter = FalconAdapter(FalconAdapterConfig(onnx_path=onnx))
    adapter.history.frames[:] = snapshot["falcon_history_frames"]
    adapter.previous_action = snapshot["falcon_previous_action"].copy()
    adapter.last_observation = snapshot["falcon_last_observation"].copy()
    adapter.evaluation_count = int(snapshot["falcon_evaluation_count"])
    tensor = lambda value: torch.as_tensor(value, dtype=torch.float32, device=sim.device).unsqueeze(0)
    robot.write_root_state_to_sim(tensor(snapshot["root_state_w"]))
    robot.write_joint_state_to_sim(tensor(snapshot["q_isaac"]), tensor(snapshot["qdot_isaac"]))
    previous_target = snapshot["previous_target_isaac"].copy()
    robot.set_joint_position_target(tensor(previous_target))
    robot.write_data_to_sim()
    if cloth is not None:
        if "cloth_positions" not in snapshot:
            raise ValueError("Cloth state was not recorded")
        cloth.get_nodal_positions()
        offset = 0
        for part,count in zip(cloth.parts,cloth.counts):
            part.set_nodal_positions(snapshot["cloth_positions"][None, offset:offset+count])
            offset += count
        cloth.set_nodal_velocities(snapshot["cloth_velocities"][None])
    sim.physics_sim_view.update_articulations_kinematic()
    robot.update(.005)
    state = adapter.make_state(robot)
    bpos, bquat = robot.data.body_link_pos_w[0].cpu().numpy(), robot.data.body_link_quat_w[0].cpu().numpy()
    error = dict(q=float(abs(robot.data.joint_pos[0].cpu().numpy()-snapshot["q_isaac"]).max()),
        qdot=float(abs(robot.data.joint_vel[0].cpu().numpy()-snapshot["qdot_isaac"]).max()),
        root=float(abs(robot.data.root_state_w[0].cpu().numpy()-snapshot["root_state_w"]).max()),
        body_position=float(abs(bpos-snapshot["body_pos"]).max()),
        body_quaternion=float(np.minimum(abs(bquat-snapshot["body_quat"]).max(-1),abs(bquat+snapshot["body_quat"]).max(-1)).max()),
        cloth_position=float(abs(array(cloth.get_nodal_positions()[0])[0]-snapshot["cloth_positions"]).max()) if cloth else 0.,
        cloth_velocity=float(abs(array(cloth.get_nodal_velocities())[0]-snapshot["cloth_velocities"]).max()) if cloth else 0.)
    tolerances = dict(q=1e-6,qdot=1e-6,root=1e-5,body_position=1e-5,body_quaternion=1e-5,cloth_position=1e-6,cloth_velocity=1e-6)
    checks = {key: value <= tolerances[key] for key,value in error.items()}
    write(root/"state_restore.json", dict(status="EXPLICIT_STATE_MATCHED" if all(checks.values()) else "RESTORE_FAILED",
        errors=error, checks=checks, tolerances=tolerances, source_native_time_s=float(snapshot["source_physics_time_s"]),
        branch_native_time_s=float(sim.current_time), solver_state_serialized=False))
    if not all(checks.values()):
        raise RuntimeError("EXPLICIT_STATE_RESTORE_FAILED")
    for _,sensor in sensors:
        sensor.reset()
    guard = NativeClothGuard(root,bundle) if cloth is not None else None
    wall = None
    if bundle.evaluation_metadata.get("wall"):
        from sim5090_wall_capture import capture
        wall = capture(stage,bundle.evaluation_metadata["wall"],root)
    plane = float(spec["geometry"]["center_x_m"])
    entry_xy = state.base_pos_w[:2].copy()
    target_y = ACTION["candidate_lateral_offset_m"] * (1 if args.side=="left" else -1)
    action = dict(ACTION, candidate_side=args.side, candidate_plane_x_m=plane, alignment_x_m=float(entry_xy[0]),
        candidate_y_m=target_y, source_run=prepared["source_run"], library_sha256=sha(library_path), worker_sha256=sha(__file__))
    write(root/"candidate_action.json",action)
    mapping = np.asarray(ISAACLAB_TO_OFFICIAL)
    upper_entry = previous_target[mapping][15:].copy()
    phase, phase_started = "CANDIDATE_INITIAL_ARMS_HELD", 0.
    advance_started = settle_started = stop_started = None
    stable_started = None
    settle_verified = False
    hard_stop = stop_reason = None
    progress, contacts, resources, events = [], [], [], [dict(step=0,phase=phase)]
    arrays = {name: [] for name in ("step","physics_time_s","q","qdot","q_cmd","pd_effort_proxy","root",
        "body_pos","body_quat","base_ang_vel_b","base_lin_vel_b","projected_gravity_b","velocity_command","policy_walk_flag","phase","witness_pos")}
    cloth_arrays = {name: [] for name in ("step","positions","velocities")}
    started, previous_x, previous_witness_x = time.monotonic(), None, None
    executed_steps = 0
    control_origin = int(snapshot["source_control_step"])
    def transition(name, step, reason):
        nonlocal phase, phase_started
        phase, phase_started = name, step*.005
        events.append(dict(step=step, physics_time_s=float(sim.current_time), phase=name, reason=reason))
    for step in range(ACTION["maximum_physics_steps"]):
        t = step*.005
        state = adapter.make_state(robot)
        q, dq = state.joint_pos[mapping], state.joint_vel[mapping]
        pd = JOINT_KP*(previous_target[mapping]-q)-JOINT_KD*dq
        tilt = float(np.arccos(np.clip(-state.projected_gravity_b[2],-1,1)))
        body_pos = robot.data.body_link_pos_w[0].cpu().numpy().copy()
        body_quat = robot.data.body_link_quat_w[0].cpu().numpy().copy()
        witness = witness_world(dict(body_positions_world=body_pos,body_quaternions_wxyz=body_quat),library["action_witness"])
        if not all(np.isfinite(v).all() for v in (q,dq,pd,state.base_pos_w,witness)):
            hard_stop = "NONFINITE"
        elif np.any(q<JOINT_POS_LOWER-.005) or np.any(q>JOINT_POS_UPPER+.005):
            hard_stop = "JOINT_POSITION_LIMIT"
        elif np.any(abs(dq)>JOINT_VELOCITY_LIMIT+.01):
            hard_stop = "JOINT_VELOCITY_LIMIT"
        elif np.any(abs(pd)>JOINT_EFFORT_LIMIT+.01):
            hard_stop = "PD_EFFORT_LIMIT"
        elif tilt>ACTION["maximum_tilt_rad"] or not .60<=state.base_pos_w[2]<=.95:
            hard_stop = "STABILITY_LIMIT"
        elif not plane-1.2<=state.base_pos_w[0]<=plane+1.5 or abs(state.base_pos_w[1])>.35:
            hard_stop = "CANDIDATE_TRAVEL_BOUNDS"
        elif not -.35<=witness[1]<=.35 or not .45<=witness[2]<=1.25:
            hard_stop = "EXACT_WITNESS_TUBE_LIMIT"
        elif ((previous_x is not None and abs(state.base_pos_w[0]-previous_x)>.020)
                or (previous_witness_x is not None and abs(witness[0]-previous_witness_x)>.020)):
            hard_stop = "DISCRETE_STEP_LIMIT"
        previous_x, previous_witness_x = float(state.base_pos_w[0]), float(witness[0])
        if step%200==0:
            row = dict(step=step,gpu_mib=gpu_memory(),rss_mib=psutil.Process().memory_info().rss/1024**2,
                available_ram_mib=psutil.virtual_memory().available/1024**2)
            resources.append(row)
            print("NATURAL_CANDIDATE_STEP",args.side,step,phase,state.base_pos_w.tolist(),flush=True)
            if row["gpu_mib"]>=24576 or row["rss_mib"]>=36864 or row["available_ram_mib"]<4096:
                hard_stop = "GLOBAL_RESOURCE_LIMIT"
            elif time.monotonic()-started>ACTION["wall_time_limit_s"]:
                hard_stop = "WALL_TIME_LIMIT"
        rigid_stop = False
        for name,sensor in sensors:
            sensor.update(.005,force_recompute=True)
            normal,_,_,separation,counts,starts = sensor.contact_physx_view.get_contact_data(dt=.005)
            ids = [i for count,start in zip(counts.cpu().numpy().ravel(),starts.cpu().numpy().ravel())
                for i in range(int(start),int(start+count))]
            if not ids:
                continue
            distance = float(separation.cpu().numpy().ravel()[ids].min())
            force = float(abs(normal.cpu().numpy().ravel()[ids]).sum())
            contacts.append(dict(step=step,body=name,minimum_separation_m=distance,normal_force_n=force))
            if distance<-.005:
                hard_stop = "NATIVE_RIGID_PENETRATION_5MM"
            if force>5. or (phase not in ("CANDIDATE_INITIAL_ARMS_HELD", "COORDINATED_STOP_RETRACT", "STOP_RECOVERY_SETTLE")
                    and name.endswith("rubber_hand") and distance<=.002):
                rigid_stop = True
        if cloth is not None:
            nodes, velocity = array(cloth.get_nodal_positions()[0])[0].copy(), array(cloth.get_nodal_velocities())[0].copy()
            for key,value in (("step",step),("positions",nodes),("velocities",velocity)):
                cloth_arrays[key].append(np.asarray(value).copy())
            if not np.isfinite(nodes).all() or not np.isfinite(velocity).all() or np.linalg.norm(velocity,axis=1).max()>5.:
                hard_stop = "CLOTH_NUMERICAL_LIMIT"
            elif bundle.max_neighbor_stretch(nodes,snapshot["cloth_reference_recorded_initial"])>4. or max(bundle.constraint_drifts(nodes,snapshot["cloth_reference_recorded_initial"]))>.02:
                hard_stop = "CLOTH_STRETCH_OR_ATTACHMENT_LIMIT"
            elif not hard_stop and guard.check(step,nodes,body_pos,body_quat):
                hard_stop = "NATIVE_CLOTH_ENVELOPE_UNVERIFIED"
        if not hard_stop and rigid_stop and stop_started is None:
            stop_reason, stop_started = "NATIVE_RIGID_CONTACT_OR_PROXIMITY_STOP", t
            transition("COORDINATED_STOP_RETRACT",step,stop_reason)
        if phase=="CANDIDATE_INITIAL_ARMS_HELD" and t>=ACTION["candidate_initial_hold_s"]:
            transition("CANDIDATE_ALIGN",step,"POST_DECISION_ARMS_HELD_STABILIZATION_COMPLETED")
        if phase=="CANDIDATE_ALIGN":
            if abs(state.base_pos_w[1]-target_y)<.035 and t-phase_started>=1.:
                advance_started = t
                transition("CANDIDATE_ADVANCE",step,"APPROXIMATE_CANDIDATE_ALIGNMENT_REACHED")
            elif t-phase_started>ACTION["align_timeout_s"]:
                stop_reason, stop_started = "ALIGNMENT_NOT_CERTIFIED", t
                transition("COORDINATED_STOP_RETRACT",step,stop_reason)
        if phase=="CANDIDATE_ADVANCE":
            progress.append((t,float(state.base_pos_w[0])))
            support = actual_collider_min_world_x(parts,body_pos,body_quat,expected_body_indices=library["expected_collision_body_indices"])
            if support["min_world_x_m"]>=plane+.12:
                settle_started = t
                transition("CANDIDATE_CLEARANCE_SETTLE",step,"ACTUAL_ALL_BODY_COLLIDER_MIN_X_CLEARED")
            elif t-advance_started>=60. or (t-advance_started>=8. and state.base_pos_w[0]-progress[max(0,len(progress)-1601)][1]<.025):
                stop_reason, stop_started = "ADVANCE_NOT_CERTIFIED", t
                transition("COORDINATED_STOP_RETRACT",step,stop_reason)
        # Maintain the actual natural hand posture throughout alignment and
        # forward motion. Retraction is allowed only after STOP or true all-body
        # clearance, and always uses the bounded two-second smooth transition.
        retract_clock = (t-stop_started if stop_started is not None else
            t-settle_started if settle_started is not None else 0.)
        blend=float(np.clip(retract_clock/ACTION['neutral_retract_s'],0,1));blend=blend*blend*(3-2*blend)
        upper = upper_entry*(1-blend)
        vx_world=vy_world=0.
        if phase=="CANDIDATE_ALIGN":
            vx_world=float(np.clip(1.2*(entry_xy[0]-state.base_pos_w[0]),-.12,.12))
            vy_world=float(np.clip(1.2*(target_y-state.base_pos_w[1]),-.12,.12))
        elif phase=="CANDIDATE_ADVANCE":
            vx_world=float(np.clip(plane+.9-state.base_pos_w[0],0.,.12))
            vy_world=float(np.clip(1.2*(target_y-state.base_pos_w[1]),-.12,.12))
        elif phase=="COORDINATED_STOP_RETRACT":
            # Both arms retract together with the unchanged smooth duration;
            # only then can the bounded backward recovery command run.
            if 2.<=t-stop_started<3.:
                vx_world=-.05
            if t-stop_started>=3.:
                settle_started=t
                transition("STOP_RECOVERY_SETTLE",step,stop_reason)
        elif phase=="STOP_RECOVERY_SETTLE":
            upper=np.zeros(14,np.float32)
        if phase in ACTION['explicit_stand_phases'] or (phase=='COORDINATED_STOP_RETRACT' and abs(vx_world)+abs(vy_world)<1e-9):
            command=VelocityCommand(walk_mode=False)
        else:
            command=world_velocity_command(vx_world,vy_world,yaw_from_quaternion_wxyz(state.base_quat_w),.12)
        if ((control_origin+step)%4==0 or (stop_started is not None and stop_started==t)) and not hard_stop:
            previous_target=adapter.compute_target(state,command,upper)
        values=dict(step=step,physics_time_s=float(sim.current_time),q=q,qdot=dq,q_cmd=previous_target[mapping],
            pd_effort_proxy=pd,root=np.r_[state.base_pos_w,state.base_quat_w],body_pos=body_pos,body_quat=body_quat,
            base_ang_vel_b=state.base_ang_vel_b,base_lin_vel_b=state.base_lin_vel_b,projected_gravity_b=state.projected_gravity_b,
            velocity_command=[command.vx,command.vy,command.wz],policy_walk_flag=command.policy_walk_flag,
            phase=phase,witness_pos=witness)
        for key,value in values.items():
            arrays[key].append(np.asarray(value).copy())
        if settle_started is not None:
            currently_stable = bool(np.linalg.norm(state.base_lin_vel_b[:2])<=ACTION['final_planar_speed_mps']
                and tilt<=ACTION['final_tilt_rad'])
            stable_started = (t if stable_started is None else stable_started) if currently_stable else None
            settle_verified = bool(t-settle_started>=ACTION['settle_s'] and stable_started is not None
                and t-stable_started>=ACTION['stable_hold_s'])
            if t-settle_started>=ACTION['settle_maximum_s'] and not settle_verified:
                hard_stop='FINAL_STABILITY_NOT_CERTIFIED'
        if hard_stop or settle_verified:
            break
        robot.set_joint_position_target(tensor(previous_target));robot.write_data_to_sim()
        sim.step(render=False);robot.update(.005)
        executed_steps += 1
        if step%1000==999:
            folder=root/"step_chunks";folder.mkdir(exist_ok=True)
            np.savez_compressed(folder/f"{step-999:06d}_{step:06d}.npz",**{k:np.asarray(v[-1000:]) for k,v in arrays.items()})
    if step+1>=ACTION["maximum_physics_steps"] and settle_started is None and not hard_stop:
        hard_stop="PHYSICS_STEP_BUDGET_EXHAUSTED"
    np.savez_compressed(root/"candidate_bilateral.npz",**{k:np.asarray(v) for k,v in arrays.items()})
    if cloth is not None:
        np.savez_compressed(root/"candidate_cloth.npz",**{k:np.asarray(v) for k,v in cloth_arrays.items()})
        write(root/"online_native_cloth_guard.json",guard.report())
    write(root/"candidate_events.json",events);write(root/"candidate_contacts.json",contacts);write(root/"resource_telemetry.json",resources)
    support=actual_collider_min_world_x(parts,body_pos,body_quat,expected_body_indices=library["expected_collision_body_indices"])
    result=dict(schema="SIM5090_NATURAL_CANDIDATE_ACTUAL_RUN_V1",status="EXECUTED_PENDING_INDEPENDENT_AUDIT" if not hard_stop else "TECHNICAL_FAILURE",
        hard_stop=hard_stop,stop_reason=stop_reason,candidate_side=args.side,recorded_samples=len(arrays["step"]),
        physics_steps_executed=executed_steps,settle_completed=settle_verified,
        final_actual_collider_min_x_m=support["min_world_x_m"],native_usd_reopened=True,
        label="LABEL_UNKNOWN",formal_episode=False,source_usd_unchanged=sha(source/"g1_safety_scene.usd")==prepared["source_sha256"]["g1_safety_scene.usd"])
    write(root/"summary.json",result);print("NATURAL_CANDIDATE_RESULT",result,flush=True)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared",required=True,type=Path)
    parser.add_argument("--run-root",required=True,type=Path)
    parser.add_argument("--side",required=True,choices=("left","right"))
    args=parser.parse_args();root=args.run_root.resolve()
    if not root.is_relative_to(OUT.resolve()):
        raise ValueError("Candidate evidence must stay inside the versioned V3 output root")
    prepared,source,snapshot=load_prepared(args.prepared.resolve())
    root.mkdir(parents=True,exist_ok=False)
    lock=(OUT/"campaign.lock").open("a+");fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    shutil.copyfile(__file__,root/Path(__file__).name)
    write(root/"execution_config.json",dict(action=ACTION,side=args.side,preparation_sha256=sha(args.prepared/"preparation.json"),
        worker_sha256=sha(__file__),source_run=prepared["source_run"],virtual_simulation_only=True,
        legacy_evidence_modified=False,owner_authorization="Project owner 2026-11-26 software simulation instruction"))
    from isaaclab.app import AppLauncher
    app=AppLauncher(headless=True,device="cuda:0",multi_gpu=False).app
    failed=False
    try:
        result=run(args,root,prepared,source,snapshot);failed=bool(result.get("hard_stop"))
    except Exception as exc:
        failed=True;traceback.print_exc()
        write(root/"summary.json",dict(status="TECHNICAL_FAILURE",reason=str(exc),traceback=traceback.format_exc(),label="LABEL_UNKNOWN",formal_episode=False))
    finally:
        import threading
        watchdog=threading.Timer(15,lambda:os._exit(1 if failed else 0));watchdog.daemon=True;watchdog.start()
        app.close();watchdog.cancel()
    if failed:raise SystemExit(1)


if __name__=="__main__":main()
