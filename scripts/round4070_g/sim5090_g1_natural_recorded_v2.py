"""Versioned natural-motion recorder; controls and physical limits inherited.

No traversability labels or training samples are admitted by this diagnostic.
All actual steps, both hands, commands, body poses and limits are retained.
"""
from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path
import sys
import time
import traceback

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from run_sim5090_v1 import AUTHORIZATION, read, sha, write
from sim5090_scene_recording_v2 import actor_pose_wxyz, contact_sensor_peaks, moving_paths

V3_OUTPUT = ROOT / "outputs/round4070_comprehensive_traversability/sim5090_v3"
V3_AUTHORIZATION = {
    "source": "Project owner request in this session",
    "date": "2026-11-24",
    "scope": "SIM5090 V3 Isaac software physics, technically bounded virtual G1, continuous bilateral exploration and prospective learning comparison on RTX 5090",
    "virtual_simulation_only": True,
    "real_hardware_control_authorized": False,
    "legacy_V5_V6_pause_and_evidence_modified": False,
    "administrative_signatures_required_for_this_new_protocol": False}
V3_MACHINE_ADAPTER = "SIM5090_V3_MACHINE_ADAPTER_V2"
V3_ADVANCE_PROFILE = "SIM5090_V3_BIMANUAL_TRACK_AND_ADVANCE_V2"
V4_MOTION_PROFILE = "SIM5090_G1_NATURAL_CONTINUOUS_EXPLORATION_V4"
V4_ARM_PREP_LEAD_M = 0.45
V4_ARM_CARTESIAN_SPEED_LIMIT_MPS = 0.10
V4_VELOCITY_GUARD = {
    "id": "SIM5090_V4_WORLD_VELOCITY_GUARD_V3",
    "normal_world_x_mps": .20,
    "tangential_warning_world_yz_mps": .35,
    "resultant_mps": .50,
    "lateral_body_correction_command_mps": .12,
    "body_command_resultant_mps": .12,
    "scope": "New motion diagnostic only; replaces V4 V2's separate tangential stop with a recorded 0.35 m/s warning. "
             "Hard limits remain 0.20 m/s normal and 0.50 m/s resultant. Observed stable lateral gait swing is not arm advance. "
             "Frozen FALCON joint position, speed and effort caps are unchanged. Not a validation result."}
V4_AUTHORIZATION = {
    "source": "Project owner request in this session",
    "date": "2026-11-26",
    "scope": "Isaac software-only SIM5090 V4 natural bimanual reach, bounded continuous exploration, and PointGoal diagnostic",
    "virtual_simulation_only": True,
    "real_hardware_control_authorized": False,
    "legacy_V5_V6_pause_and_evidence_modified": False,
    "administrative_signatures_required_for_this_new_protocol": False}


def quaternion_matrix_wxyz(quaternion):
    w, x, y, z = np.asarray(quaternion, dtype=float)
    return np.array([[1. - 2. * (y*y + z*z), 2. * (x*y - z*w), 2. * (x*z + y*w)],
                     [2. * (x*y + z*w), 1. - 2. * (x*x + z*z), 2. * (y*z - x*w)],
                     [2. * (x*z - y*w), 2. * (y*z + x*w), 1. - 2. * (x*x + y*y)]])


def collider_forward_offset_world_x(link_quaternion_wxyz, hand_query):
    bounds = []
    for collider in hand_query["colliders"]:
        lo = np.asarray(collider["native_aabb_min"], dtype=float)
        hi = np.asarray(collider["native_aabb_max"], dtype=float)
        corners = np.asarray([[x, y, z] for x in (lo[0], hi[0])
            for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
        xyzw = np.asarray(collider["local_rotation"], dtype=float)
        local_rotation = quaternion_matrix_wxyz(np.r_[xyzw[3], xyzw[:3]])
        local_position = np.asarray(collider["local_position"], dtype=float)
        link_rotation = quaternion_matrix_wxyz(link_quaternion_wxyz)
        world = (corners @ local_rotation.T + local_position) @ link_rotation.T
        bounds.append(float(world[:, 0].max()))
    if not bounds:
        raise RuntimeError("Native hand collider bounds unavailable for world-depth enforcement")
    return max(bounds)


def convex_support_world_x(link_position_world, link_quaternion_wxyz, vertices_body_m):
    """Use verified cooked convex vertices instead of an inflated local AABB."""
    vertices = np.asarray(vertices_body_m, dtype=float)
    if vertices.ndim != 2 or vertices.shape[1] != 3 or not len(vertices):
        raise ValueError("Verified native hand convex vertices are required")
    rotation = quaternion_matrix_wxyz(link_quaternion_wxyz)
    return float((vertices @ rotation.T + np.asarray(link_position_world, dtype=float))[:, 0].max())


def yaw_from_quaternion_wxyz(quaternion):
    rotation = quaternion_matrix_wxyz(quaternion)
    return float(np.arctan2(rotation[1, 0], rotation[0, 0]))


def natural_upper_reference(preset):
    """Symmetric, bent-elbow references in the frozen official arm joint order."""
    shoulder, roll, elbow = {
        "natural_chest": (-.95, .20, .45),
        "natural_high": (-1.10, .20, .45),
        "natural_bent": (-1.10, .20, .65),
    }[preset]
    return np.asarray([shoulder, roll, 0., elbow, 0., 0., 0.,
                       shoulder, -roll, 0., elbow, 0., 0., 0.], dtype=np.float32)


def world_velocity_command(vx_world, vy_world, yaw, speed_limit):
    """Convert a bounded +X/+Y world target into FALCON's body-frame command."""
    from lift_curtain.control.falcon_adapter import VelocityCommand
    c, s = np.cos(yaw), np.sin(yaw)
    vx, vy = c * vx_world + s * vy_world, -s * vx_world + c * vy_world
    scale = max(1., float(np.hypot(vx, vy)) / speed_limit)
    vx, vy = vx / scale, vy / scale
    wz = float(np.clip(-yaw, -.30, .30))
    return VelocityCommand(vx=float(vx), vy=float(vy), wz=wz,
                           walk_mode=bool(abs(vx) + abs(vy) + abs(wz) > 1.e-6))


def obstacle_geometry(side):
    y = {"both": 0., "left": .15, "right": -.18}[side]
    return (.445, y, .85), (.05, .65 if side == "both" else .30, .50)


def run(args):
    import torch
    import isaaclab.sim as sim_utils
    from isaaclab.actuators import ImplicitActuatorCfg, IdealPDActuatorCfg
    from isaaclab.assets import Articulation, ArticulationCfg
    from isaaclab.sensors import ContactSensor, ContactSensorCfg
    from isaaclab.controllers import DifferentialIKController, DifferentialIKControllerCfg
    from isaaclab.utils.math import skew_symmetric_matrix
    from isaacsim.core.utils.stage import get_current_stage, save_stage
    from lift_curtain.control.falcon_adapter import FalconAdapter, FalconAdapterConfig, VelocityCommand
    from lift_curtain.control.falcon_contract import (
        DEFAULT_JOINT_POS, JOINT_KP, JOINT_KD, JOINT_EFFORT_LIMIT,
        JOINT_VELOCITY_LIMIT, JOINT_POS_LOWER, JOINT_POS_UPPER,
        OFFICIAL_POLICY_JOINT_ORDER, OFFICIAL_TO_ISAACLAB, ISAACLAB_TO_OFFICIAL,
        EXPECTED_ONNX_SHA256,
    )
    from pxr import Usd, UsdGeom, UsdPhysics, UsdUtils, UsdShade, PhysxSchema, PhysicsSchemaTools, Gf
    from omni.physx import get_physx_simulation_interface
    import carb.settings

    root = Path(args.run_root)
    rng = np.random.Generator(np.random.PCG64(args.seed))
    initial_positions = DEFAULT_JOINT_POS.copy()
    if args.seed:
        initial_positions += rng.uniform(-.002, .002, 29).astype(np.float32)
    asset = ROOT / "external_inputs/g1_5090_generated/g1_29dof_falcon_rubberhand.usd"
    onnx = ROOT / "external_inputs/falcon/g1_29dof.onnx"
    if sha(onnx) != EXPECTED_ONNX_SHA256:
        raise RuntimeError("FALCON checkpoint mismatch")
    sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=.005, render_interval=4, device="cuda:0", enable_scene_query_support=True,
                                                            physics_prim_path="/World/PhysicsScene"))
    sim_utils.GroundPlaneCfg().func("/World/Ground", sim_utils.GroundPlaneCfg())
    actuator_cfg = IdealPDActuatorCfg if args.actuator_mode == "explicit" else ImplicitActuatorCfg
    robot = Articulation(ArticulationCfg(
        prim_path="/World/envs/env_0/Robot",
        spawn=sim_utils.UsdFileCfg(usd_path=str(asset), activate_contact_sensors=True,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=False, retain_accelerations=True,
                max_depenetration_velocity=.5),
            articulation_props=sim_utils.ArticulationRootPropertiesCfg(fix_root_link=False,
                enabled_self_collisions=True, solver_position_iteration_count=8, solver_velocity_iteration_count=4)),
        init_state=ArticulationCfg.InitialStateCfg(pos=(
            float(args.initial_root_x if args.initial_root_x is not None else
                  args.scene_plane_x + args.surface_estimate_offset_m - args.start_distance_m)
            if args.motion_profile == "natural_continuous_v4" else 0.,
            args.initial_root_y if args.motion_profile == "natural_continuous_v4" else 0.,
            args.initial_root_z),
            joint_pos={n: float(initial_positions[i]) for i, n in enumerate(OFFICIAL_POLICY_JOINT_ORDER)},
            joint_vel={".*": 0.}),
        actuators={n: actuator_cfg(joint_names_expr=[n],
            effort_limit=float(JOINT_EFFORT_LIMIT[i]),
            effort_limit_sim=float(JOINT_EFFORT_LIMIT[i]), velocity_limit_sim=float(JOINT_VELOCITY_LIMIT[i]),
            stiffness=float(JOINT_KP[i]), damping=float(JOINT_KD[i]))
            for i, n in enumerate(OFFICIAL_POLICY_JOINT_ORDER)},
    ))
    stage = get_current_stage()
    cloth_bundle = None
    cloth = None
    cloth_positions = []
    cloth_velocities = []
    cloth_steps = []
    cloth_reference = None
    cloth_rows = []
    cloth_interaction_rows = []
    if args.scene_id:
        import copy
        from bimanual_dynamic_scene_builder import BimanualSceneComposer
        from physics_scene_builder import serialize_bundle
        original_asset_path = ROOT / "research/round4070_comprehensive_traversability/bimanual_v1_assets/scene_specs" / (args.scene_id + ".json")
        asset_path = Path(args.scene_config).resolve() if args.scene_config else original_asset_path
        scene_asset = copy.deepcopy(read(asset_path))
        if scene_asset.get("scene_id", args.scene_id) != args.scene_id:
            raise ValueError("Scene override must retain the original Scene ID")
        scene_asset["scene_config"]["geometry"]["center_x_m"] = args.scene_plane_x
        if not args.scene_config:
            scene_asset["scene_config"]["physical_config_id"] += "_SIM5090_G1_CONTINUOUS_V3"
        topology = scene_asset["scene_config"].setdefault("topology", {})
        topology_adaptation = None
        if topology.get("suspension") in ("MULTI_RINGS", "WHOLE_RAIL") and "rail_limit_m" not in topology:
            topology["rail_limit_m"] = 0.3
            topology_adaptation = {"field": "topology.rail_limit_m", "value_m": 0.3,
                "basis": "Existing BimanualSceneComposer optional-topology default"}
        UsdGeom.Xform.Define(stage, "/World/Bimanual")
        composed = BimanualSceneComposer().build_native(stage, scene_asset, prim_root="/World/Bimanual")
        cloth_bundle = composed["fabric_bundle"]
        binding = serialize_bundle(cloth_bundle, door=composed["door"], prim_root="/World/Bimanual")
        stage.GetPrimAtPath("/World/Bimanual").SetCustomDataByKey("round4070BundleMetadataJson", __import__("json").dumps(binding))
        write(root / "effective_scene.json", {"source_asset_sha256": sha(asset_path),
            "source_scene_spec_sha256": sha(original_asset_path), "asset": scene_asset,
            "adaptation": V3_MACHINE_ADAPTER, "source_scene_asset_unchanged": True,
            "topology_adapter": topology_adaptation,
            "physical_randomization_manifest": scene_asset.get("sim5090_v3_randomization"),
            "candidate_plane_x_m": args.scene_plane_x})
    carb.settings.get_settings().set("/physics/disableContactProcessing", False)
    if args.obstacle:
        obstacle_center, obstacle_size = obstacle_geometry(args.obstacle_side)
        obstacle_center = (args.obstacle_front_x + obstacle_size[0]/2., *obstacle_center[1:])
        cfg = sim_utils.CuboidCfg(size=obstacle_size,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True, disable_gravity=True),
            mass_props=sim_utils.MassPropertiesCfg(mass=1.),
            collision_props=sim_utils.CollisionPropertiesCfg(contact_offset=.002, rest_offset=0.))
        cfg.func("/World/SafetyObstacle", cfg, translation=obstacle_center)
    contact_path = "/World/SafetyObstacle" if args.obstacle else (
        "/World/Bimanual/RigidBarrier" if cloth_bundle is not None and cloth_bundle.evaluation_metadata.get("wall") else None)
    cloth_contact_paths = set() if cloth_bundle is None else {i.prim_path for i in cloth_bundle.infos}
    if contact_path and not args.obstacle:
        native_paths = [str(p.GetPath()) for p in Usd.PrimRange(stage.GetPrimAtPath(contact_path))
                        if p.HasAPI(UsdPhysics.CollisionAPI)
                        and UsdPhysics.CollisionAPI(p).GetCollisionEnabledAttr().Get() is not False]
        if len(native_paths) != 1:
            raise RuntimeError("Expected exactly one enabled native static wall collider")
        contact_path = native_paths[0]
    write(root / "rigid_contact_binding.json", {"filter_path": contact_path,
        "source": "Actual enabled CollisionAPI prim, not its Xform parent"})
    has_rigid_obstacle = contact_path is not None
    if args.motion_profile == "natural_continuous_v4" and args.scene_id and args.scene_id.startswith("BI_G_"):
        raise RuntimeError("UNBOUND_MOVING_DOOR_COLLIDER_GUARD: isolate this family until its actual contact views are bound")
    hand_sensors = [ContactSensor(ContactSensorCfg(
        prim_path="/World/envs/env_0/Robot/" + side + "_rubber_hand", update_period=0.,
        filter_prim_paths_expr=[contact_path] if has_rigid_obstacle else [],
        track_contact_points=has_rigid_obstacle, max_contact_data_count_per_prim=64))
        for side in ("left", "right")]
    sensor_by_name = dict(zip(("left_rubber_hand", "right_rubber_hand"), hand_sensors))
    body_sensors = []
    for prim in Usd.PrimRange(stage.GetPrimAtPath("/World/envs/env_0/Robot"), Usd.TraverseInstanceProxies()):
        if not prim.HasAPI(UsdPhysics.RigidBodyAPI):
            continue
        name = prim.GetName()
        sensor = sensor_by_name.get(name)
        if sensor is None:
            sensor = ContactSensor(ContactSensorCfg(prim_path=str(prim.GetPath()), update_period=0.,
                filter_prim_paths_expr=[contact_path] if has_rigid_obstacle else [],
                track_contact_points=has_rigid_obstacle, max_contact_data_count_per_prim=64))
        body_sensors.append((name, sensor))
    contacts = []
    clock = {"step": -1}
    def on_contact(headers, data):
        for header in headers:
            actors = [str(PhysicsSchemaTools.intToSdfPath(header.actor0)),
                      str(PhysicsSchemaTools.intToSdfPath(header.actor1))]
            values = [data[i] for i in range(header.contact_data_offset,
                                            header.contact_data_offset + header.num_contact_data)]
            contacts.append({"step": clock["step"], "actors": actors,
                "colliders": [str(PhysicsSchemaTools.intToSdfPath(header.collider0)),
                              str(PhysicsSchemaTools.intToSdfPath(header.collider1))],
                "separation_min_m": min((float(c.separation) for c in values), default=None),
                "impulse_ns": sum(float(np.linalg.norm(np.asarray(c.impulse))) for c in values),
                "deformable_contact": any(path == actor or actor.startswith(path + "/")
                    for path in cloth_contact_paths for actor in actors)})
    robot_prim = stage.GetPrimAtPath("/World/envs/env_0/Robot")
    articulation_roots = [prim for prim in Usd.PrimRange(robot_prim, Usd.TraverseInstanceProxies())
                          if prim.HasAPI(UsdPhysics.ArticulationRootAPI)]
    if len(articulation_roots) != 1:
        raise RuntimeError(f"Expected one G1 articulation-root prim, found {len(articulation_roots)}")
    articulation_root_prim = articulation_roots[0]
    root_contact_api = PhysxSchema.PhysxContactReportAPI.Apply(articulation_root_prim)
    root_contact_api.CreateThresholdAttr().Set(0.)
    body_contact_report_paths = []
    for prim in Usd.PrimRange(robot_prim, Usd.TraverseInstanceProxies()):
        if prim.HasAPI(UsdPhysics.RigidBodyAPI) and not prim.IsInstanceProxy():
            PhysxSchema.PhysxContactReportAPI.Apply(prim).CreateThresholdAttr(0.)
            body_contact_report_paths.append(str(prim.GetPath()))
    write(root / "contact_report_contract.json", {
        "id": "SIM5090_V3_CONTACT_REPORT_ARTICULATION_ROOT_V1",
        "reporting_prim": str(articulation_root_prim.GetPath()),
        "reporting_prim_has_articulation_root_api": articulation_root_prim.HasAPI(UsdPhysics.ArticulationRootAPI),
        "reporting_prim_threshold": root_contact_api.GetThresholdAttr().Get(),
        "rigid_body_reporting_paths": body_contact_report_paths,
        "ingest": "get_contact_report polled after every SimulationContext.step",
    })
    subscription = get_physx_simulation_interface().subscribe_contact_report_events(on_contact)
    sim.reset()
    if cloth_bundle is not None and cloth_bundle.infos:
        __import__("omni.kit.app", fromlist=["get_app"]).get_app().get_extension_manager().set_extension_enabled_immediate(
            "isaacsim.core.experimental.prims", True)
        cloth = cloth_bundle.make_deformable()
        from physics_scene_builder import array
        cloth_reference = array(cloth.get_nodal_positions()[0])[0].copy()
    surface_plane_x = float(args.obstacle_front_x if args.obstacle else args.scene_plane_x)
    native_surface_x = None
    if cloth_reference is not None:
        native_surface_x = {"minimum_m": float(np.min(cloth_reference[:, 0])),
            "median_m": float(np.median(cloth_reference[:, 0])),
            "maximum_m": float(np.max(cloth_reference[:, 0]))}
        surface_plane_x = native_surface_x["minimum_m"]
        if abs(surface_plane_x - args.scene_plane_x) > .05:
            raise RuntimeError("Native front surface is more than 50 mm from the versioned V3 scene plane")
    write(root / "probe_surface_contract.json", {
        "id": ("SIM5090_V4_HAND_LINK_FK_SURFACE_DEPTH_V1" if args.motion_profile == "natural_continuous_v4"
               else "SIM5090_V3_FIXED_WORLD_SURFACE_DEPTH_V2"),
        "forward_world_axis": "+x", "initial_surface_plane_x_m": surface_plane_x,
        "nominal_scene_plane_x_m": args.scene_plane_x if args.scene_id else None,
        "native_surface_x_range_m": native_surface_x,
        "surface_source": "Minimum x of reset Native USD deformable rest nodes (front-most surface)" if cloth_reference is not None else
            "Versioned scene front plane" if args.scene_id else "Native rigid obstacle front face",
        "maximum_native_collider_depth_behind_surface_m": args.probe_depth,
        "body_motion_resets_depth_origin": False,
        "depth_definition": ("left/right rubber-hand link-origin FK x minus fixed initial visible-surface x; +X is forward"
            if args.motion_profile == "natural_continuous_v4" else
            "maximum native hand collider AABB x - initial_surface_plane_x_m"),
        "collider_frontier": ("Native PhysX collider query retained for collision audit; AABB is not used for V4 action depth"
            if args.motion_profile == "natural_continuous_v4" else
            "Per-frame transformed native PhysX collider bounds; FK and COM are retained separately"),
        "action_surface_estimate_x_m": args.scene_plane_x + args.surface_estimate_offset_m,
        "surface_estimate_is_hidden_geometry_independent": True})
    robot.reset()
    robot.update(.005)
    FalconAdapter.validate_articulation(robot)
    from omni.physx import get_physx_property_query_interface
    native_hands = []
    for side in ("left", "right"):
        body_path = "/World/envs/env_0/Robot/" + side + "_rubber_hand"
        evidence = {"body_path": body_path, "finished": False, "colliders": [], "rigid_body": []}
        def finished():
            evidence["finished"] = True
        def collider(response):
            evidence["colliders"].append({"path": str(PhysicsSchemaTools.intToSdfPath(response.path_id)),
                "result": str(response.result), "volume_m3": float(response.volume),
                "local_position": list(response.local_pos), "local_rotation": list(response.local_rot),
                "native_aabb_min": list(response.aabb_local_min), "native_aabb_max": list(response.aabb_local_max)})
        def rigid(response):
            evidence["rigid_body"].append(str(response.result))
        get_physx_property_query_interface().query_prim(
            stage_id=UsdUtils.StageCache.Get().GetId(stage).ToLongInt(),
            prim_id=PhysicsSchemaTools.sdfPathToInt(body_path), timeout_ms=5000,
            finished_fn=finished, rigid_body_fn=rigid, collider_fn=collider)
        for _ in range(20):
            if evidence["finished"]:
                break
            __import__("omni.kit.app", fromlist=["get_app"]).get_app().update()
        native_hands.append(evidence)
    write(root / "native_hand_queries.json", native_hands)
    if not all(e["finished"] and e["colliders"] and all(c["volume_m3"] > 0. for c in e["colliders"]) for e in native_hands):
        raise RuntimeError("Native hand collider query incomplete")
    from physics_native_bind import query_native_inventory
    native_inventory = query_native_inventory(stage, robot)
    write(root / "native_body_inventory.json", native_inventory)
    if native_inventory["status"] != "CAPTURED":
        raise RuntimeError("Actual native body inventory incomplete")
    adapter = FalconAdapter(FalconAdapterConfig(onnx_path=onnx))
    hand_ids = [robot.body_names.index(side + "_rubber_hand") for side in ("left", "right")]
    official_to_isaac = np.asarray(OFFICIAL_TO_ISAACLAB)
    isaac_to_official = np.asarray(ISAACLAB_TO_OFFICIAL)
    arm_ids = [[robot.joint_names.index(n) for n in OFFICIAL_POLICY_JOINT_ORDER[start:start + 7]]
               for start in (15, 22)]
    pose = robot.data.default_root_state[:, :7].clone()
    robot.write_root_pose_to_sim(pose)
    robot.write_root_velocity_to_sim(torch.zeros((1, 6), device=sim.device))
    initial_q = torch.as_tensor(initial_positions[official_to_isaac], device=sim.device).unsqueeze(0)
    robot.write_joint_state_to_sim(initial_q, torch.zeros_like(initial_q))
    robot.set_joint_position_target(initial_q)
    robot.write_data_to_sim()
    sim.step(render=False)
    robot.update(.005)
    if args.zero_initial_cloth_velocity:
        if cloth is None:
            raise ValueError('Explicit cloth velocity initialization requires deformable surfaces')
        from physics_scene_builder import array
        before_velocity = array(cloth.get_nodal_velocities()).copy()
        before_positions = array(cloth.get_nodal_positions()[0]).copy()
        cloth.set_nodal_velocities(np.zeros_like(before_velocity))
        after_velocity = array(cloth.get_nodal_velocities()).copy()
        after_positions = array(cloth.get_nodal_positions()[0]).copy()
        if np.max(abs(after_velocity))>1e-7 or not np.array_equal(before_positions,after_positions):
            raise RuntimeError('Cloth initial velocity write/readback failed or changed geometry')
        np.savez_compressed(root/'cloth_initial_velocity_v1.npz',positions=before_positions,
            velocity_before=before_velocity,velocity_after=after_velocity)
        write(root/'cloth_initial_velocity_v1.json',dict(
            id='SIM5090_CLOTH_INITIAL_VELOCITY_V1',
            maximum_node_speed_before_mps=float(np.linalg.norm(before_velocity,axis=-1).max()),
            maximum_node_speed_after_mps=float(np.linalg.norm(after_velocity,axis=-1).max()),
            positions_unchanged=True,raw_sha256=sha(root/'cloth_initial_velocity_v1.npz'),
            scope='Explicit initial state before controlled step 0, after reset/query warmup. '
                'Same zero-velocity initialization used by the existing physics-only Builder worker. '
                'No runtime velocity clamping, changed limits or old-result relabeling.'))
    stage_layers = {str(Path(l.realPath)): sha(l.realPath) for l in stage.GetUsedLayers()
                    if l.realPath and Path(l.realPath).is_file()}
    colliders = []
    for prim in Usd.PrimRange(stage.GetPrimAtPath("/World/envs/env_0/Robot"), Usd.TraverseInstanceProxies()):
        if prim.HasAPI(UsdPhysics.CollisionAPI):
            colliders.append({"path": str(prim.GetPath()), "type": prim.GetTypeName(),
                              "enabled": UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get() is not False})
    write(root / "asset_evidence.json", {"usd_sha256": sha(asset), "layer_hashes": stage_layers,
          "onnx_sha256": sha(onnx), "body_names": robot.body_names, "joint_names": robot.joint_names,
          "contact_sensor_body_order": [n for n, _ in body_sensors],
          "colliders": colliders, "scope": "Native authored inventory; runtime contact evidence is stored separately."})
    usd_path = root / "g1_safety_scene.usd"
    save_stage(str(usd_path), save_and_reload_in_place=False)
    reopened = Usd.Stage.Open(str(usd_path))
    if reopened is None or not reopened.GetPrimAtPath("/World/envs/env_0/Robot").IsValid():
        raise RuntimeError("Saved Native USD did not reopen with the G1 articulation")
    native_parameter_readback = None
    if args.scene_config:
        binding = __import__("json").loads(
            reopened.GetPrimAtPath("/World/Bimanual").GetCustomDataByKey("round4070BundleMetadataJson"))
        expected = scene_asset["scene_config"]["physics"]
        attr_names = {"density_kg_m3": "density", "dynamic_friction": "dynamicFriction",
            "static_friction": "staticFriction", "bend_stiffness": "surfaceBendStiffness",
            "stretch_stiffness": "surfaceStretchStiffness", "thickness_m": "surfaceThickness"}
        surfaces = []
        for info in binding["infos"]:
            mesh = reopened.GetPrimAtPath(info["prim_path"])
            material, _ = UsdShade.MaterialBindingAPI(mesh).ComputeBoundMaterial("physics")
            if not mesh.IsA(UsdGeom.Mesh) or not material:
                raise RuntimeError("Randomized Native USD lost its mesh or bound PhysX material")
            actual = {key: material.GetPrim().GetAttribute("omniphysics:" + name).Get()
                for key, name in attr_names.items()}
            actual["damping"] = mesh.GetAttribute("omniphysics:vertexVelocityDamping").Get()
            actual["shear_stiffness"] = material.GetPrim().GetAttribute(
                "omniphysics:surfaceShearStiffness").Get()
            points = UsdGeom.Mesh(mesh).GetPointsAttr().Get()
            for key, value in actual.items():
                if value is None or not np.isclose(float(value), float(expected[key]), rtol=1e-6, atol=1e-8):
                    raise RuntimeError(f"Native USD physical parameter mismatch: {key}: {value} != {expected[key]}")
            surfaces.append({"mesh_path": info["prim_path"], "material_path": str(material.GetPath()),
                "actual_physx_parameters": actual, "vertex_count": len(points) if points is not None else 0})
        if not surfaces:
            raise RuntimeError("Randomized Native USD contains no surface mesh for parameter readback")
        native_parameter_readback = {"status": "NATIVE_PHYSX_PARAMETERS_MATCH",
            "source_config_sha256": sha(args.scene_config), "native_usd_sha256": sha(usd_path),
            "physical_config_id": scene_asset["scene_config"]["physical_config_id"],
            "surfaces": surfaces}
        write(root / "native_physics_parameter_readback.json", native_parameter_readback)
    write(root / "native_usd_reopen.json", {"status": "REOPENED", "path": str(usd_path),
        "sha256": sha(usd_path), "robot_prim_valid": True,
        "deformable_mesh_count": sum(1 for p in Usd.PrimRange(reopened.GetPrimAtPath("/World/Bimanual"))
            if p.GetTypeName() == "Mesh") if args.scene_id else 0})
    if args.followup_side and cloth_bundle is not None and cloth_bundle.evaluation_metadata.get("wall"):
        from sim5090_wall_capture import capture
        capture(stage,cloth_bundle.evaluation_metadata["wall"],root)
    upper = np.zeros(14, np.float32)
    prepose = np.tile(np.array([args.prepose_shoulder, 0., 0., args.prepose_elbow, 0., 0., 0.], np.float32), 2)
    samples = []
    arrays = {k: [] for k in ("q", "qdot", "q_cmd", "drive_effort", "projected_joint_force", "root",
                              "body_pos", "body_quat", "hand_pos", "hand_com_pos", "hand_vel",
                              "hand_velocity_native", "hand_velocity_relative_base",
                              "hand_depth_from_surface_m", "hand_collider_front_x_world_m",
                              "hand_collider_offset_world_x_m", "hand_relative_root_world_m", "probe_command_world_m",
                              "hand_reference_x_world_m", "hand_reference_depth_from_surface_m",
                              "body_contact_force", "step",
                              "pd_effort_proxy", "base_ang_vel_b", "base_lin_vel_b", "projected_gravity_b",
                              "base_velocity_command", "physics_time_s")}
    ik = DifferentialIKController(DifferentialIKControllerCfg(command_type="position", use_relative_mode=False,
        ik_method="dls", ik_params={"lambda_val": .05}), num_envs=2, device=sim.device)
    arm_command_velocity = np.zeros((2, 7), np.float32)
    jacobian_audit = []
    previous_hands = None
    initial_hands = None
    probe_entry_root = None
    initial_collider_front_x = None
    desired_hand_target = None
    safe_entry_upper = None
    retract_start = None
    retract_upper = None
    retract_entry_hands = None
    stop_reason = None
    stop_detail = None
    hard_stop = None
    peak_hand_speed_mps = np.zeros(2, dtype=float)
    peak_hand_native_speed_mps = np.zeros(2, dtype=float)
    peak_hand_relative_speed_mps = np.zeros(2, dtype=float)
    peak_arm_tracking_error_rad = 0.0
    angular_rate_over_limit_steps = 0
    resources = []
    tensor_contacts = []
    body_contacts = []
    body_contact_force = np.zeros((len(body_sensors), 3))
    previous_target = initial_q[0].cpu().numpy()
    command = VelocityCommand(walk_mode=False)
    actual_command = np.zeros(3, np.float32)
    started = time.monotonic()
    initial_root_y = float(args.initial_root_y)
    estimated_surface_x = float(args.scene_plane_x + args.surface_estimate_offset_m)
    v4_phase = "APPROACH"
    v4_phase_started = 0.
    v4_approach_target_x = estimated_surface_x - args.approach_standoff_m
    v4_hand_relative_body = None
    v4_extended_upper = None
    v4_probe_root = None
    v4_rigid_hand_contact = False
    v4_goal_started = None
    v4_goal_upper_entry = None
    v4_path_mode = None
    v4_navigation_retract_started = None
    v4_detour_entry_x = None
    v4_tangential_warning_steps = 0
    v4_detour_after_retract = False
    online_cloth_guard = None
    if args.motion_profile == "natural_continuous_v4" and cloth is not None:
        from sim5090_v4_cloth_guard import NativeClothGuard
        online_cloth_guard = NativeClothGuard(root, cloth_bundle)
    moving_binding = (__import__('json').loads(stage.GetPrimAtPath('/World/Bimanual').GetCustomDataByKey(
        'round4070BundleMetadataJson')) if args.scene_id else {})
    scene_actor_paths = moving_paths(moving_binding)
    scene_actor_views = [sim.physics_sim_view.create_rigid_body_view(path) for path in scene_actor_paths]
    if any(view.count != 1 for view in scene_actor_views):
        raise RuntimeError('Same-tick recording requires one actual PhysX actor per scene path')
    scene_steps, scene_times, scene_poses = [], [], []

    def save_scene_recording(path, lower_step=0):
        selected = np.flatnonzero(np.asarray(scene_steps) >= lower_step)
        poses = np.asarray(scene_poses, dtype=float).reshape((-1, len(scene_actor_paths), 7)) if scene_actor_paths else np.empty((len(scene_steps), 0, 7))
        np.savez_compressed(path, paths=np.asarray(scene_actor_paths, dtype='U512'),
            step=np.asarray(scene_steps, dtype=np.int64)[selected],
            physics_time_s=np.asarray(scene_times, dtype=float)[selected],
            pose_world_xyz_wxyz=poses[selected])
    v4_event_log = [{"time_s": 0., "control_time_s": 0., "control_step": 0,
                     "physics_time_s": float(sim.current_time), "phase": "APPROACH",
                     "start_distance_m": args.start_distance_m,
                     "estimated_surface_x_m": estimated_surface_x}]
    max_steps = args.max_physics_steps or (36000 if args.motion_profile == "natural_continuous_v4" else 7000)

    def set_v4_phase(name, now, reason=None):
        nonlocal v4_phase, v4_phase_started, v4_extended_upper
        nonlocal v4_navigation_retract_started, v4_detour_entry_x, v4_goal_upper_entry
        if name == "DECISION":
            v4_extended_upper = upper.copy()
        if name == "GOAL_REACHED":
            v4_goal_upper_entry = upper.copy()
        if name in ("DETOUR_LATERAL", "PASS_OR_DETOUR") and v4_phase in ("DECISION", "WITHDRAW_BEFORE_DETOUR"):
            v4_navigation_retract_started = now
            v4_detour_entry_x = float(state.base_pos_w[0])
            if v4_phase == "WITHDRAW_BEFORE_DETOUR":
                v4_extended_upper = upper.copy()
        if name == "CONTINUOUS_PROBE_AND_ADVANCE" and v4_phase == "ARMS_EXTENDED":
            arm_command_velocity.fill(0.)
        v4_phase, v4_phase_started = name, now
        row = {"time_s": float(now), "control_time_s": float(now), "control_step": int(step),
               "physics_time_s": float(sim.current_time), "phase": name}
        if reason:
            row["reason"] = reason
        v4_event_log.append(row)

    def v4_walk_to(target_xy, current_xy, yaw, speed_limit):
        delta = np.asarray(target_xy, dtype=float) - np.asarray(current_xy, dtype=float)
        limits = np.array([speed_limit, V4_VELOCITY_GUARD["lateral_body_correction_command_mps"]])
        world = np.clip(1.2 * delta, -limits, limits)
        norm = float(np.linalg.norm(world))
        total_limit = V4_VELOCITY_GUARD["body_command_resultant_mps"]
        if norm > total_limit:
            world *= total_limit / norm
        return world_velocity_command(world[0], world[1], yaw, total_limit)

    def update_cartesian_arms(target_hands, current_hands, current_upper, step):
        nonlocal arm_command_velocity
        jacobians = robot.root_physx_view.get_jacobians()
        full_jac = jacobians[0, hand_ids].clone()
        offset = robot.data.body_link_pos_w[0, hand_ids] - robot.data.body_com_pos_w[0, hand_ids]
        full_jac[:, :3] -= torch.bmm(skew_symmetric_matrix(offset), full_jac[:, 3:])
        jac = torch.stack([full_jac[h, :3, 6:][:, arm_ids[h]] for h in range(2)])
        if step % 200 == 0:
            generalized_velocity = torch.cat((robot.data.root_com_vel_w[0], robot.data.joint_vel[0]))
            predicted = full_jac[:, :3] @ generalized_velocity
            measured = robot.data.body_link_lin_vel_w[0, hand_ids]
            jacobian_audit.append({"step": step,
                "corrected_link_velocity_residual_mps": torch.linalg.norm(predicted-measured, dim=1).cpu().numpy().tolist()})
        hand_tensor = torch.as_tensor(current_hands, device=sim.device)
        cartesian_velocity = np.clip(2. * (target_hands-current_hands),
                                     -V4_ARM_CARTESIAN_SPEED_LIMIT_MPS,
                                     V4_ARM_CARTESIAN_SPEED_LIMIT_MPS)
        ik.set_command(hand_tensor + torch.as_tensor(cartesian_velocity*.02, dtype=torch.float32, device=sim.device),
                       ee_quat=robot.data.body_quat_w[0, hand_ids])
        delta = ik.compute(hand_tensor, robot.data.body_quat_w[0, hand_ids], jac,
                           torch.zeros((2, 7), device=sim.device)).cpu().numpy()
        requested = np.clip(delta/.02, -args.ik_joint_speed_limit_rps, args.ik_joint_speed_limit_rps)
        arm_command_velocity += np.clip(requested-arm_command_velocity, -.6*.02, .6*.02)
        return current_upper + (arm_command_velocity*.02).reshape(-1), float(np.linalg.norm(target_hands-current_hands, axis=1).max())

    for step in range(max_steps):
        immediate_stop_command = False
        t = step * .005
        clock["step"] = step
        if step % 200 == 0:
            print(f"G1_DIAGNOSTIC_STEP {step} time={t:.3f}", flush=True)
        if step % 200 == 0:
            from run_sim5090_v1 import gpu_memory
            import psutil
            sample = {"step": step, "gpu_mib": gpu_memory(),
                      "available_ram_mib": psutil.virtual_memory().available / 1024**2,
                      "rss_mib": psutil.Process().memory_info().rss / 1024**2}
            resources.append(sample)
            if sample["gpu_mib"] >= 24576 or sample["available_ram_mib"] < 4096 or sample["rss_mib"] >= 36864:
                hard_stop = "GLOBAL_RESOURCE_LIMIT"
                break
            if time.monotonic() - started > (args.wall_time_limit_s if args.motion_profile == "natural_continuous_v4" else 300.):
                hard_stop = "WALL_TIME_LIMIT"
                break
        state = adapter.make_state(robot)
        if args.motion_profile == "natural_continuous_v4" and step % 1000 == 0:
            print(f"V4_STATE phase={v4_phase} root_x={state.base_pos_w[0]:.3f} root_y={state.base_pos_w[1]:.3f}", flush=True)
        hand_coms = robot.data.body_com_pos_w[0, hand_ids].cpu().numpy().copy()
        hands = robot.data.body_link_pos_w[0, hand_ids].cpu().numpy().copy()
        hand_quaternions = robot.data.body_quat_w[0, hand_ids].cpu().numpy().copy()
        collider_offsets = (np.zeros(2, dtype=float) if args.motion_profile == "natural_continuous_v4"
            else np.asarray([collider_forward_offset_world_x(hand_quaternions[i], native_hands[i])
                for i in range(2)]))
        hand_collider_front_x = hands[:, 0] + collider_offsets
        hand_surface_depth = ((hands[:, 0] if args.motion_profile == "natural_continuous_v4"
                               else hand_collider_front_x) - surface_plane_x)
        desired = hands.copy()
        velocity = np.zeros((2, 3)) if previous_hands is None else (hands - previous_hands) / .005
        native_hand_velocity = robot.data.body_link_lin_vel_w[0, hand_ids].cpu().numpy().copy()
        peak_hand_speed_mps = np.maximum(peak_hand_speed_mps, np.linalg.norm(velocity, axis=1))
        if args.motion_profile == "natural_continuous_v4":
            base_rotation = quaternion_matrix_wxyz(state.base_quat_w)
            base_velocity_world = base_rotation @ state.base_lin_vel_b
            base_angular_velocity_world = base_rotation @ state.base_ang_vel_b
            relative_velocity = (native_hand_velocity - base_velocity_world[None, :]
                - np.cross(np.broadcast_to(base_angular_velocity_world, hands.shape),
                           hands-state.base_pos_w[None, :]))
        else:
            relative_velocity = native_hand_velocity.copy()
        peak_hand_native_speed_mps = np.maximum(peak_hand_native_speed_mps,
            np.linalg.norm(native_hand_velocity, axis=1))
        peak_hand_relative_speed_mps = np.maximum(peak_hand_relative_speed_mps,
            np.linalg.norm(relative_velocity, axis=1))
        previous_hands = hands.copy()
        q = state.joint_pos[isaac_to_official]
        qdot = state.joint_vel[isaac_to_official]
        actual_effort = robot.root_physx_view.get_dof_actuation_forces()[0].cpu().numpy()[isaac_to_official]
        projected = robot.root_physx_view.get_dof_projected_joint_forces()[0].cpu().numpy()[isaac_to_official]
        pd_effort = JOINT_KP * (previous_target[isaac_to_official] - q) - JOINT_KD * qdot
        if cloth is not None and (args.followup_side is not None or step % 4 == 0
                or (args.motion_profile == "natural_continuous_v4" and v4_phase != "APPROACH")):
            from physics_scene_builder import array
            nodes = array(cloth.get_nodal_positions()[0])[0].copy()
            node_velocity = array(cloth.get_nodal_velocities())[0].copy()
            stretch = cloth_bundle.max_neighbor_stretch(nodes, cloth_reference)
            drift = cloth_bundle.constraint_drifts(nodes, cloth_reference)
            row = {"step": step, "node_speed_mps": float(np.linalg.norm(node_velocity, axis=1).max()),
                   "stretch": stretch, "top_attachment_drift_m": float(drift[0]), "other_attachment_drift_m": float(drift[1])}
            cloth_rows.append(row)
            cloth_positions.append(nodes)
            cloth_velocities.append(node_velocity)
            cloth_steps.append(step)
            if args.motion_profile == "natural_continuous_v4":
                displacement = np.linalg.norm(nodes-cloth_reference, axis=1)
                hands_local = []
                for side, hand in enumerate(hands):
                    distance = np.linalg.norm(nodes-hand[None, :], axis=1)
                    local_nodes = (nodes-hand) @ quaternion_matrix_wxyz(hand_quaternions[side])
                    collider = native_hands[side]["colliders"][0]
                    lo, hi = np.asarray(collider["native_aabb_min"]), np.asarray(collider["native_aabb_max"])
                    bounds_distance = np.linalg.norm(np.maximum(np.maximum(lo-local_nodes, local_nodes-hi), 0.), axis=1)
                    near = bounds_distance <= .02
                    nearest = int(np.argmin(distance))
                    hands_local.append({"minimum_node_distance_m": float(distance[nearest]),
                        "nearest_node_displacement_m": float(displacement[nearest]),
                        "minimum_node_to_native_hand_bounds_m": float(bounds_distance.min()),
                        "maximum_displacement_near_native_hand_bounds_m": float(displacement[near].max(initial=0.)),
                        "maximum_displacement_within_80mm_m": float(displacement[distance <= .08].max(initial=0.)),
                        "maximum_node_speed_within_80mm_mps": float(
                            np.linalg.norm(node_velocity[distance <= .08], axis=1).max(initial=0.))})
                cloth_interaction_rows.append({"step": step, "hands": hands_local,
                    "neighborhood_scope": "20mm broad-phase neighborhood of native hand bounds, not an exact contact or force claim",
                    "interaction_candidate_each": [h["minimum_node_to_native_hand_bounds_m"] <= .02 and
                        h["maximum_displacement_near_native_hand_bounds_m"] > .01 for h in hands_local]})
                if v4_phase != "APPROACH":
                    failure = online_cloth_guard.check(step, nodes,
                        robot.data.body_link_pos_w[0].cpu().numpy(), robot.data.body_link_quat_w[0].cpu().numpy())
                    if failure:
                        hard_stop = "NATIVE_CLOTH_5MM_PENETRATION" if failure['status'] == 'ACTUAL_PENETRATION' else 'NATIVE_CLOTH_ENVELOPE_UNVERIFIED'
            if not np.isfinite(nodes).all() or not np.isfinite(node_velocity).all():
                hard_stop = "NONFINITE_CLOTH_STATE"
            elif row["node_speed_mps"] > 5. or stretch > 4. or max(drift) > .02:
                hard_stop = "CLOTH_NUMERICAL_OR_ATTACHMENT_LIMIT"
        tilt = float(np.arccos(np.clip(-state.projected_gravity_b[2], -1., 1.)))
        if not all(np.isfinite(x).all() for x in (q, qdot, actual_effort, projected, hands)):
            hard_stop = "NONFINITE_STATE"
        elif np.any(q < JOINT_POS_LOWER - .005) or np.any(q > JOINT_POS_UPPER + .005):
            hard_stop = "JOINT_POSITION_LIMIT"
        elif np.any(abs(qdot) > JOINT_VELOCITY_LIMIT + .01):
            hard_stop = "JOINT_VELOCITY_LIMIT"
        elif np.any(abs(actual_effort if args.actuator_mode == "explicit" else
                       pd_effort if args.effort_monitor == "pd-proxy" else projected) > JOINT_EFFORT_LIMIT + .01):
            hard_stop = "JOINT_ACTUATION_EFFORT_LIMIT"
        elif tilt > .30 or state.base_pos_w[2] < .60 or state.base_pos_w[2] > .95:
            hard_stop = "BASE_STABILITY_LIMIT"
        elif args.motion_profile == "natural_continuous_v4" and (
                abs(state.base_pos_w[1] - initial_root_y) >
                    (args.detour_lateral_m + .25 if v4_phase in
                        ("DETOUR_LATERAL", "DETOUR_FORWARD", "DETOUR_RETURN") else .15)
                or state.base_pos_w[0] > surface_plane_x + 2.5
                or state.base_pos_w[0] < args.scene_plane_x - args.start_distance_m - .25):
            hard_stop = "V4_DETOUR_WORKSPACE_LIMIT" if v4_phase in (
                "DETOUR_LATERAL", "DETOUR_FORWARD", "DETOUR_RETURN") else "V4_CROSS_TRACK_LIMIT"
        elif args.motion_profile != "natural_continuous_v4" and np.linalg.norm(state.base_pos_w[:2]) > .15:
            hard_stop = "BASE_DRIFT_LIMIT"
        if (args.motion_profile == "natural_continuous_v4"
                and v4_phase in ("ARMS_EXTENDED", "CONTINUOUS_PROBE_AND_ADVANCE")
                and t > 1.0 and np.linalg.norm(state.base_ang_vel_b) > 1.5):
            angular_rate_over_limit_steps += 1
        else:
            angular_rate_over_limit_steps = 0
        if angular_rate_over_limit_steps >= 10 and stop_reason is None and hard_stop is None:
            stop_reason = "BASE_ANGULAR_RATE_LIMIT"
            stop_detail = {"step": step, "phase": v4_phase,
                "base_angular_speed_rad_s": float(np.linalg.norm(state.base_ang_vel_b)),
                "limit_rad_s": 1.5, "continuous_duration_s": angular_rate_over_limit_steps * .005}
            set_v4_phase("DECISION", t, stop_reason)
        recent = [c for c in contacts if c["step"] == step - 1]
        obstacle_contacts = [c for c in recent if contact_path is not None and contact_path in c["actors"]]
        if args.motion_profile == "natural_continuous_v4":
            for contact in recent:
                if not contact.get("deformable_contact"):
                    continue
                robot_actors = [actor for actor in contact["actors"] if "/World/envs/env_0/Robot/" in actor]
                if robot_actors and not any(any(row["interaction_candidate_each"]) for row in cloth_interaction_rows) and any(not any(hand in actor for hand in ("left_rubber_hand", "right_rubber_hand"))
                                        for actor in robot_actors):
                    hard_stop = "UNEXPECTED_G1_BODY_CLOTH_CONTACT"
        for contact in recent:
            estimated_force = float(contact["impulse_ns"]) / .005
            if contact["deformable_contact"] and estimated_force >= .05:
                obstacle_contacts.append({"separation_min_m": contact["separation_min_m"],
                    "source": "PhysX deformable contact report", "estimated_force_n": estimated_force})
        if step % 4 == 0:
            for body_index, (name, sensor) in enumerate(body_sensors):
                sensor.update(.005, force_recompute=True)
                body_contact_force[body_index] = sensor.data.net_forces_w[0, 0].cpu().numpy()
                if not has_rigid_obstacle:
                    continue
                _, _, _, separations, counts, starts = sensor.contact_physx_view.get_contact_data(dt=.005)
                indices = [i for count, start in zip(counts.cpu().numpy().ravel(), starts.cpu().numpy().ravel())
                           for i in range(int(start), int(start + count))]
                if not indices:
                    continue
                separation = float(separations.cpu().numpy().reshape(-1)[indices].min())
                body_contacts.append({"step": step, "body": name, "minimum_separation_m": separation,
                                      "contact_points": len(indices)})
                if separation < -.005:
                    hard_stop = "NATIVE_BODY_OBSTACLE_PENETRATION_5MM"
                elif name not in ("left_rubber_hand", "right_rubber_hand"):
                    hard_stop = "UNEXPECTED_NONHAND_OBSTACLE_CONTACT"
        for side, sensor in enumerate(hand_sensors):
            sensor.update(.005, force_recompute=True)
            if has_rigid_obstacle:
                force = sensor.data.force_matrix_w.cpu().numpy().reshape(-1, 3).sum(0)
                normal_forces, points, _, separations, counts, starts = sensor.contact_physx_view.get_contact_data(dt=.005)
                indices = [i for count, start in zip(counts.cpu().numpy().ravel(), starts.cpu().numpy().ravel())
                           for i in range(int(start), int(start + count))]
                if indices:
                    separation = float(separations.cpu().numpy().reshape(-1)[indices].min())
                    normal_force = float(abs(normal_forces.cpu().numpy().reshape(-1)[indices]).sum())
                    if separation < -.005:
                        hard_stop = "NATIVE_HAND_OBSTACLE_PENETRATION_5MM"
                    entry = {"step": step, "hand": ("left", "right")[side], "force_w_n": force.tolist(),
                             "normal_force_sum_n": normal_force,
                             "minimum_separation_m": separation, "contact_points": len(indices),
                             "point_positions_w": points.cpu().numpy()[indices].tolist()}
                    tensor_contacts.append(entry)
                    if normal_force > .05 or np.linalg.norm(force) > .05:
                        obstacle_contacts.append({"separation_min_m": separation, "source": "PhysX RigidContactView"})
        if any(c["separation_min_m"] is not None and c["separation_min_m"] < -.005 for c in obstacle_contacts):
            hard_stop = "OBSTACLE_PENETRATION_5MM"
        if obstacle_contacts and t < 7. and args.motion_profile != "natural_continuous_v4":
            hard_stop = "UNEXPECTED_CONTACT_BEFORE_PROBE"
        rigid_hand_contacts = [c for c in obstacle_contacts
            if c.get("source") != "PhysX deformable contact report"]
        if args.motion_profile == "natural_continuous_v4" and has_rigid_obstacle and rigid_hand_contacts:
            v4_rigid_hand_contact = True
        if (args.motion_profile == "natural_continuous_v4" and not hard_stop and stop_reason is None
                and v4_phase in ("ARMS_EXTENDED", "CONTINUOUS_PROBE_AND_ADVANCE")
                and np.max(hand_surface_depth) >= -.05):
            normal_speed = np.abs(native_hand_velocity[:, 0])
            tangential_speed = np.linalg.norm(native_hand_velocity[:, 1:], axis=1)
            resultant_speed = np.linalg.norm(native_hand_velocity, axis=1)
            v4_tangential_warning_steps += int(tangential_speed.max() > V4_VELOCITY_GUARD["tangential_warning_world_yz_mps"])
            if (normal_speed.max() > V4_VELOCITY_GUARD["normal_world_x_mps"]
                    or resultant_speed.max() > V4_VELOCITY_GUARD["resultant_mps"]):
                stop_reason = "HAND_NEARFIELD_SPEED_LIMIT"
                stop_detail = {"step": step, "time_s": t, "phase": v4_phase,
                    "normal_world_x_each_mps": normal_speed.tolist(),
                    "tangential_world_yz_each_mps": tangential_speed.tolist(),
                    "resultant_each_mps": resultant_speed.tolist(),
                    "velocity_guard": V4_VELOCITY_GUARD}
                set_v4_phase("DECISION", t, stop_reason)
        if hard_stop:
            samples.append({"step": step, "time_s": t, "phase": "HARD_STOP", "reason": hard_stop,
                            "tilt_rad": tilt, "base_z_m": float(state.base_pos_w[2])})
            write(root / "hard_stop_state.json", {"step": step, "reason": hard_stop,
                "official_joint_order": OFFICIAL_POLICY_JOINT_ORDER,
                "q": q.tolist(), "qdot": qdot.tolist(), "projected_joint_force": projected.tolist(),
                "effort_limits": np.asarray(JOINT_EFFORT_LIMIT).tolist(),
                "drive_effort": actual_effort.tolist(), "hand_positions": hands.tolist(),
                "pd_effort_proxy": pd_effort.tolist(),
                "base_position": state.base_pos_w.tolist()})
            break
        if args.motion_profile == "natural_continuous_v4":
            yaw = yaw_from_quaternion_wxyz(state.base_quat_w)
            current_xy = state.base_pos_w[:2].copy()
            command = VelocityCommand(walk_mode=False)
            if v4_phase == "APPROACH":
                if state.base_pos_w[0] >= v4_approach_target_x - V4_ARM_PREP_LEAD_M:
                    set_v4_phase("STABILIZE", t, "APPROACH_ARM_PREPARATION_STANDOFF_REACHED")
                    command = v4_walk_to((v4_approach_target_x, initial_root_y), current_xy, yaw,
                                         args.continuous_speed_mps)
                else:
                    command = v4_walk_to((v4_approach_target_x, initial_root_y), current_xy, yaw,
                                         args.approach_speed_mps)
                upper = np.zeros(14, np.float32)
                if t > args.approach_timeout_s:
                    hard_stop = "APPROACH_TIMEOUT"
            elif v4_phase == "STABILIZE":
                upper = np.zeros(14, np.float32)
                command = v4_walk_to((v4_approach_target_x, initial_root_y), current_xy, yaw,
                                     args.continuous_speed_mps)
                if t - v4_phase_started >= args.stabilize_duration_s:
                    initial_hands = hands.copy()
                    probe_entry_root = state.base_pos_w.copy()
                    initial_collider_front_x = hand_collider_front_x.copy()
                    safe_entry_upper = upper.copy()
                    set_v4_phase("ARMS_EXTENDED", t, "BASE_STABLE_AT_APPROACH_STANDOFF")
            elif v4_phase == "ARMS_EXTENDED":
                command = v4_walk_to((v4_approach_target_x, initial_root_y), current_xy, yaw,
                                     args.continuous_speed_mps)
                if has_rigid_obstacle and v4_rigid_hand_contact:
                    set_v4_phase("DECISION", t, "RIGID_HAND_CONTACT_DURING_EXTENSION")
                    stop_reason = "NATIVE_RIGID_HAND_CONTACT_STOP"
                    retract_entry_hands = hands.copy()
                    retract_upper = previous_target[isaac_to_official][15:].copy()
                    retract_start = t
                elif args.v4_arm_reference != "cartesian":
                    # The upper-body reference is independent of exact cloth nodes or hidden walls.
                    elapsed = t - v4_phase_started
                    blend = float(np.clip(elapsed / 8., 0., 1.))
                    blend = blend*blend*(3.-2.*blend)
                    upper = natural_upper_reference(args.v4_arm_reference) * blend
                    tracking = float(np.max(np.abs(q[15:] - upper)))
                    peak_arm_tracking_error_rad = max(peak_arm_tracking_error_rad, tracking)
                    if tracking > .25:
                        stop_reason = "ARM_TRACKING_ERROR_LIMIT"
                        stop_detail = {"step": step, "phase": v4_phase, "error_rad": tracking}
                        set_v4_phase("DECISION", t, stop_reason)
                        command = VelocityCommand(walk_mode=False)
                    elif elapsed >= 8.:
                        if (np.min(hands[:, 2]) < .90
                                or np.min(hands[:, 0] - state.base_pos_w[0]) < .25):
                            stop_reason = "NATURAL_HAND_POSE_NOT_READY"
                            set_v4_phase("DECISION", t, stop_reason)
                            command = VelocityCommand(walk_mode=False)
                        else:
                            v4_extended_upper = upper.copy()
                            v4_hand_relative_body = ((hands-state.base_pos_w[None, :])
                                @ quaternion_matrix_wxyz(state.base_quat_w))
                            v4_probe_root = state.base_pos_w.copy()
                            initial_hands = hands.copy()
                            probe_entry_root = state.base_pos_w.copy()
                            safe_entry_upper = upper.copy()
                            set_v4_phase("CONTINUOUS_PROBE_AND_ADVANCE", t,
                                "NATURAL_BENT_ELBOW_REFERENCE_REACHED")
                else:
                    desired = hands.copy()
                    desired[:, 0] = estimated_surface_x - args.hand_target_standoff_m
                    desired[:, 2] = args.hand_target_height_m
                    desired_hand_target = desired.copy()
                    if step % 4 == 0:
                        upper, arm_error = update_cartesian_arms(desired, hands, upper, step)
                        tracking = float(np.max(np.abs(q[15:] - upper)))
                        peak_arm_tracking_error_rad = max(peak_arm_tracking_error_rad, tracking)
                        if tracking > .25:
                            stop_reason = "ARM_TRACKING_ERROR_LIMIT"
                            stop_detail = {"step": step, "phase": v4_phase, "error_rad": tracking}
                            set_v4_phase("DECISION", t, stop_reason)
                            retract_start, retract_upper = t, previous_target[isaac_to_official][15:].copy()
                            retract_entry_hands = hands.copy()
                            command = VelocityCommand(walk_mode=False)
                        elif arm_error <= args.hand_target_tolerance_m:
                            v4_hand_relative_body = ((hands-state.base_pos_w[None, :3])
                                @ quaternion_matrix_wxyz(state.base_quat_w))
                            v4_probe_root = state.base_pos_w.copy()
                            v4_extended_upper = upper.copy()
                            initial_hands = hands.copy()
                            probe_entry_root = state.base_pos_w.copy()
                            initial_collider_front_x = hand_collider_front_x.copy()
                            safe_entry_upper = upper.copy()
                            set_v4_phase("CONTINUOUS_PROBE_AND_ADVANCE", t, "BILATERAL_CARTESIAN_TARGET_REACHED")
                            command = v4_walk_to((v4_probe_root[0]+args.continuous_advance_limit_m,
                                                  v4_probe_root[1]), current_xy, yaw,
                                                 args.continuous_speed_mps)
                        elif t-v4_phase_started > args.arm_extension_timeout_s:
                            if arm_error <= args.partial_reach_continue_error_m:
                                v4_hand_relative_body = ((hands-state.base_pos_w[None, :3])
                                    @ quaternion_matrix_wxyz(state.base_quat_w))
                                v4_probe_root = state.base_pos_w.copy()
                                v4_extended_upper = upper.copy()
                                initial_hands = hands.copy()
                                probe_entry_root = state.base_pos_w.copy()
                                safe_entry_upper = upper.copy()
                                set_v4_phase("CONTINUOUS_PROBE_AND_ADVANCE", t,
                                    "BOUNDED_PARTIAL_REACH; CONTINUE WITHOUT AUTOMATIC RETRACT")
                                command = v4_walk_to((v4_probe_root[0]+args.continuous_advance_limit_m,
                                                      v4_probe_root[1]), current_xy, yaw,
                                                     args.continuous_speed_mps)
                            else:
                                set_v4_phase("DECISION", t, "ARM_TARGET_UNREACHABLE_WITHIN_BOUNDED_ENVELOPE")
                                stop_reason = "ARM_TARGET_NOT_REACHED"
            elif v4_phase == "CONTINUOUS_PROBE_AND_ADVANCE":
                hand_native_contact = bool(rigid_hand_contacts)
                if hand_native_contact and has_rigid_obstacle:
                    v4_rigid_hand_contact = True
                    set_v4_phase("DECISION", t, "NATIVE_RIGID_HAND_CONTACT")
                    stop_reason = "NATIVE_RIGID_HAND_CONTACT_STOP"
                    retract_entry_hands = hands.copy()
                    retract_upper = previous_target[isaac_to_official][15:].copy()
                    retract_start = t
                elif np.max(hand_surface_depth) >= args.nearfield_depth_limit_m:
                    set_v4_phase("DECISION", t, "FK_NEARFIELD_DEPTH_LIMIT")
                    stop_reason = "BOUNDED_NEARFIELD_DEPTH_STOP"
                    retract_entry_hands = hands.copy()
                    retract_upper = upper.copy()
                    retract_start = t
                elif (state.base_pos_w[0] - v4_probe_root[0] >= args.continuous_advance_limit_m
                      or t-v4_phase_started >= args.continuous_probe_duration_s):
                    set_v4_phase("DECISION", t, "BOUNDED_CONTINUOUS_EXPLORATION_COMPLETE")
                    stop_reason = "BOUNDED_CONTINUOUS_EXPLORATION_STOP"
                    retract_entry_hands = hands.copy()
                    retract_upper = upper.copy()
                    retract_start = t
                elif state.base_pos_w[0] >= estimated_surface_x - .25:
                    set_v4_phase("DECISION", t, "APPROXIMATE_BODY_STANDOFF_PROTECTION")
                    stop_reason = "BOUNDED_BODY_STANDOFF_CHECK"
                else:
                    local = v4_hand_relative_body @ quaternion_matrix_wxyz(state.base_quat_w).T
                    desired = local + state.base_pos_w[None, :3]
                    desired[:, 0] = np.minimum(desired[:, 0], estimated_surface_x+args.nearfield_depth_limit_m)
                    if args.v4_arm_reference != "cartesian":
                        # Keep a bent-elbow reference and use bounded IK corrections
                        # for lateral/vertical tracking while FALCON balances and walks.
                        desired[:, 1] = initial_root_y + np.array([.13, -.13])
                        desired[:, 2] = args.hand_target_height_m
                        if step % 4 == 0:
                            upper, _ = update_cartesian_arms(desired, hands, upper, step)
                            upper = np.clip(upper, v4_extended_upper-.20, v4_extended_upper+.20)
                    else:
                        upper = v4_extended_upper.copy()
                    desired_hand_target = desired.copy()
                    # Commands use only the approximate visible obstacle estimate.
                    forward_remaining = max(0., estimated_surface_x - np.max(hands[:, 0]))
                    body_speed = args.continuous_speed_mps
                    command = v4_walk_to((v4_probe_root[0]+args.continuous_advance_limit_m,
                                          v4_probe_root[1]), current_xy, yaw,
                                         max(.002, body_speed))
                    tracking = float(np.max(np.abs(q[15:] - upper)))
                    hand_speed_each = np.linalg.norm(native_hand_velocity, axis=1)
                    hand_relative_speed_each = np.linalg.norm(relative_velocity, axis=1)
                    peak_hand_speed_mps = np.maximum(peak_hand_speed_mps, hand_speed_each)
                    peak_arm_tracking_error_rad = max(peak_arm_tracking_error_rad, tracking)
                    peak_hand_relative_speed_mps = np.maximum(peak_hand_relative_speed_mps,
                        hand_relative_speed_each)
                    # Relative-base speed is retained for diagnosis.  During FALCON walking,
                    # omega x lever-arm is not an independent arm-speed limit.
                    if tracking > .25:
                        stop_reason = "ARM_TRACKING_ERROR_LIMIT"
                        stop_detail = {"step": step, "time_s": t, "phase": v4_phase,
                            "arm_tracking_max_rad": tracking, "hand_speed_each_mps": hand_speed_each.tolist(),
                            "hand_speed_relative_base_each_mps": hand_relative_speed_each.tolist(),
                            "velocity_guard": V4_VELOCITY_GUARD}
                        set_v4_phase("DECISION", t, stop_reason)
                        retract_start, retract_upper = t, previous_target[isaac_to_official][15:].copy()
                        retract_entry_hands = hands.copy()
                        command = VelocityCommand(walk_mode=False)
            elif v4_phase == "DECISION":
                upper = v4_extended_upper.copy() if v4_extended_upper is not None else upper.copy()
                if t-v4_phase_started >= args.decision_hold_s:
                    if v4_detour_after_retract:
                        v4_path_mode = "DETOUR"
                        set_v4_phase("SAFETY_RETRACT", t, stop_reason)
                    elif stop_reason in ("HAND_TRANSLATION_SPEED_LIMIT", "HAND_RELATIVE_SPEED_LIMIT",
                                       "HAND_NEARFIELD_SPEED_LIMIT", "ARM_TRACKING_ERROR_LIMIT",
                                       "ARM_TARGET_NOT_REACHED", "BASE_ANGULAR_RATE_LIMIT",
                                       "NATURAL_HAND_POSE_NOT_READY", "NOT_CERTIFIED_NO_INTERACTION"):
                        set_v4_phase("SAFETY_RETRACT", t, stop_reason)
                    else:
                        if v4_rigid_hand_contact:
                            v4_path_mode = "DETOUR"
                        elif cloth is None and not has_rigid_obstacle:
                            v4_path_mode = "PASSAGE_ATTEMPT"
                        elif cloth is not None and all(sum(row["interaction_candidate_each"][side]
                                for row in cloth_interaction_rows) >= 100 for side in range(2)):
                            v4_path_mode = "BOUNDED_DEFORMABLE_FOLLOWUP"
                            v4_event_log.append({"time_s": t, "control_time_s": t, "control_step": int(step),
                                "physics_time_s": float(sim.current_time), "phase": "INDEPENDENT_DIAGNOSTIC_FOLLOWUP",
                                "reason": "Bilateral local deformation observed; execute guarded follow-up to test outcome, not a PASSABLE declaration"})
                        else:
                            # A deformable scene may be traversed only after physical interaction
                            # and independent follow-up clearance, not by absence of rigid contact.
                            stop_reason = "NOT_CERTIFIED_NO_INTERACTION"
                            v4_detour_after_retract = True
                            set_v4_phase("SAFETY_RETRACT", t, stop_reason)
                    if v4_phase == "DECISION" and v4_path_mode == "DETOUR":
                        set_v4_phase("DETOUR_LATERAL", t, stop_reason)
                    elif v4_phase == "DECISION":
                        set_v4_phase("PASS_OR_DETOUR", t, "GUARDED_PHYSICAL_FOLLOWUP; NO TRAVERSABILITY LABEL INFERRED")
            elif v4_phase == "SAFETY_RETRACT":
                command = VelocityCommand(walk_mode=False)
                retract_blend = float(np.clip((t-v4_phase_started)/args.arm_retract_duration_s, 0., 1.))
                retract_blend = retract_blend*retract_blend*(3.-2.*retract_blend)
                upper = (v4_extended_upper if v4_extended_upper is not None else upper.copy()) * (1.-retract_blend)
                if t-v4_phase_started >= args.arm_retract_duration_s:
                    set_v4_phase("WITHDRAW_BEFORE_DETOUR" if v4_detour_after_retract else "V4_TERMINATED", t, stop_reason)
            elif v4_phase == "WITHDRAW_BEFORE_DETOUR":
                upper = np.zeros(14, np.float32)
                withdrawal_x = estimated_surface_x - .55
                command = v4_walk_to((withdrawal_x, initial_root_y), current_xy, yaw, args.continuous_speed_mps)
                if state.base_pos_w[0] <= withdrawal_x+.03:
                    set_v4_phase("DETOUR_LATERAL", t, "WITHDRAWN_WITH_HANDS_NEUTRAL; UNCERTIFIED_FOLLOWUP_BYPASS")
                elif t-v4_phase_started > 12.:
                    hard_stop = "V4_WITHDRAWAL_TIMEOUT"
            elif v4_phase == "V4_TERMINATED":
                command = VelocityCommand(walk_mode=False)
                upper = np.zeros(14, np.float32)
                if t-v4_phase_started >= .5:
                    break
            elif v4_phase in ("PASS_OR_DETOUR", "DETOUR_LATERAL", "DETOUR_FORWARD", "DETOUR_RETURN", "POINTGOAL"):
                if v4_path_mode == "BOUNDED_DEFORMABLE_FOLLOWUP":
                    upper = v4_extended_upper.copy()
                elif v4_extended_upper is not None:
                    retract_blend = float(np.clip((t-v4_navigation_retract_started)/args.arm_retract_duration_s, 0., 1.))
                    retract_blend = retract_blend*retract_blend*(3.-2.*retract_blend)
                    upper = v4_extended_upper*(1.-retract_blend)
                goal_x = estimated_surface_x + args.pointgoal_behind_m
                if (v4_phase == "POINTGOAL" and v4_path_mode == "BOUNDED_DEFORMABLE_FOLLOWUP"
                        and t-v4_phase_started >= 6.):
                    recent_root = np.asarray(arrays["root"][-1200:])
                    progress = float(state.base_pos_w[0]-recent_root[0, 0])
                    if progress < .03 or t-v4_phase_started >= 60.:
                        stop_reason = "FOLLOWUP_PROGRESS_NOT_CERTIFIED"
                        v4_detour_after_retract = True
                        stop_detail = {"step": step, "forward_progress_last_6s_m": progress,
                            "reason": "Bounded progress stop; not a BLOCKED label. Withdraw and bypass."}
                        set_v4_phase("DECISION", t, stop_reason)
                if v4_phase == "PASS_OR_DETOUR":
                    if v4_path_mode == "DETOUR":
                        set_v4_phase("DETOUR_LATERAL", t, "RIGID_HAND_CONTACT; CONTROLLED_BYPASS")
                    else:
                        set_v4_phase("POINTGOAL", t, "NO_RIGID_BARRIER_CONTACT")
                if v4_phase == "DETOUR_LATERAL":
                    target_y = initial_root_y + args.detour_lateral_m
                    command = v4_walk_to((v4_detour_entry_x, target_y), current_xy, yaw, args.pointgoal_speed_mps)
                    if abs(state.base_pos_w[1]-target_y) < .06:
                        set_v4_phase("DETOUR_FORWARD", t, "LATERAL_CLEARANCE_REACHED")
                elif v4_phase == "DETOUR_FORWARD":
                    target_y = initial_root_y + args.detour_lateral_m
                    command = v4_walk_to((goal_x, target_y), current_xy, yaw, args.pointgoal_speed_mps)
                    if state.base_pos_w[0] >= goal_x-.08:
                        set_v4_phase("DETOUR_RETURN", t, "BEHIND_OBSTACLE_POINTGOAL_REACHED")
                elif v4_phase == "DETOUR_RETURN":
                    command = v4_walk_to((goal_x, initial_root_y), current_xy, yaw, args.pointgoal_speed_mps)
                    if abs(state.base_pos_w[1]-initial_root_y) < .06:
                        set_v4_phase("GOAL_REACHED", t, "DETOUR_POINTGOAL_REACHED")
                elif v4_phase == "POINTGOAL":
                    command = v4_walk_to((goal_x, initial_root_y), current_xy, yaw, args.pointgoal_speed_mps)
                    if abs(state.base_pos_w[0]-goal_x) < .08 and abs(state.base_pos_w[1]-initial_root_y) < .08:
                        set_v4_phase("GOAL_REACHED", t, "PASSAGE_POINTGOAL_REACHED")
            elif v4_phase == "GOAL_REACHED":
                command = VelocityCommand(walk_mode=False)
                if v4_goal_started is None:
                    v4_goal_started = t
                a = float(np.clip((t-v4_goal_started)/args.arm_retract_duration_s, 0., 1.))
                a = a*a*(3.-2.*a)
                upper = v4_goal_upper_entry*(1.-a)
                if t-v4_goal_started >= args.arm_retract_duration_s+1.:
                    break
            phase = v4_phase
        elif t < 3.:
            phase = "stand"
        elif t < 6.:
            phase = "bilateral_prepose"
            a = (t - 3.) / 3.
            upper = prepose * (a * a * (3. - 2. * a))
        elif t < 7.:
            phase = "prepose_hold"
            upper = prepose.copy()
        else:
            if initial_hands is None:
                initial_hands = hands.copy()
                probe_entry_root = state.base_pos_w.copy()
                initial_collider_front_x = hand_collider_front_x.copy()
                safe_entry_upper = upper.copy()
            progress = hands[:, 0] - initial_hands[:, 0]
            surface_depth = hand_surface_depth
            depth_stop = min(args.probe_depth, .099)
            if retract_start is None and (obstacle_contacts or max(surface_depth) >= depth_stop
                    or t >= 7. + args.probe_time_limit_s):
                if any(c.get("source") == "PhysX deformable contact report" for c in obstacle_contacts):
                    stop_reason = "NATIVE_DEFORMABLE_CONTACT_STOP"
                elif obstacle_contacts:
                    stop_reason = "NATIVE_OBSTACLE_CONTACT_STOP"
                elif max(surface_depth) >= depth_stop:
                    stop_reason = "BOUNDED_DEPTH_STOP"
                else:
                    stop_reason = "PROBE_TIME_LIMIT_STOP"
                retract_start, retract_upper = t, previous_target[isaac_to_official][15:].copy()
                upper = retract_upper.copy()
                immediate_stop_command = True
                retract_entry_hands = hands.copy()
            if retract_start is None:
                phase = "bilateral_bounded_probe"
                command = VelocityCommand(walk_mode=False)
                advance_windows = ((.80, 1.60), (2.00, 2.80))
                advance_index = next((i for i, (lo, hi) in enumerate(advance_windows, 1)
                    if lo <= t - 7. < hi), None)
                root_advance = float(state.base_pos_w[0] - probe_entry_root[0]) if probe_entry_root is not None else 0.
                if (args.advance_during_probe and advance_index is not None
                        and root_advance < args.advance_max_distance_m):
                    lo, hi = advance_windows[advance_index - 1]
                    elapsed, remaining = t - 7. - lo, hi - (t - 7.)
                    ramp = float(np.clip(min(elapsed / .20, remaining / .20, 1.), 0., 1.))
                    command = VelocityCommand(vx=args.advance_speed_mps * ramp, walk_mode=True)
                    phase = f"bimanual_probe_advance_{advance_index}"
                if step % 4 == 0:
                    if args.probe_mode == "cartesian":
                        a = float(np.clip((t - 7.) / args.probe_duration_s, 0., 1.))
                        blend = a**3 * (10. - 15.*a + 6.*a*a)
                        blend_dot = (30.*a*a*(1.-a)**2/args.probe_duration_s) if a < 1. else 0.
                        desired = initial_hands.copy()
                        root_delta = (state.base_pos_w - probe_entry_root) if probe_entry_root is not None else np.zeros(3)
                        target_collider_front = initial_collider_front_x + (
                            surface_plane_x + args.probe_depth - initial_collider_front_x) * blend
                        if args.advance_during_probe:
                            target_collider_front += root_delta[0]
                        target_collider_front = np.minimum(target_collider_front,
                            surface_plane_x + min(args.probe_depth, .099))
                        desired[:, 0] = target_collider_front - collider_offsets
                        if args.advance_during_probe:
                            desired[:, 1:] += root_delta[None, 1:]
                        desired[:, 2] += args.probe_depth * args.probe_rise_ratio * blend
                        velocity_ref = 2. * (desired - hands)
                        velocity_ref[:, 0] += args.probe_depth * blend_dot
                        velocity_ref[:, 2] += args.probe_depth * args.probe_rise_ratio * blend_dot
                        desired_hand_target = desired.copy()
                        jacobians = robot.root_physx_view.get_jacobians()
                        full_jac = jacobians[0, hand_ids].clone()
                        offset = robot.data.body_link_pos_w[0, hand_ids] - robot.data.body_com_pos_w[0, hand_ids]
                        full_jac[:, :3] -= torch.bmm(skew_symmetric_matrix(offset), full_jac[:, 3:])
                        jac = torch.stack([full_jac[h, :3, 6:][:, arm_ids[h]] for h in range(2)])
                        if step % 200 == 0:
                            generalized_velocity = torch.cat((robot.data.root_com_vel_w[0], robot.data.joint_vel[0]))
                            predicted_com = jacobians[0, hand_ids, :3] @ generalized_velocity
                            predicted_link = full_jac[:, :3] @ generalized_velocity
                            measured_link = robot.data.body_link_lin_vel_w[0, hand_ids]
                            jacobian_audit.append({"step": step,
                                "link_minus_com_m": offset.cpu().numpy().tolist(),
                                "uncorrected_link_velocity_residual_mps": torch.linalg.norm(predicted_com-measured_link, dim=1).cpu().numpy().tolist(),
                                "corrected_link_velocity_residual_mps": torch.linalg.norm(predicted_link-measured_link, dim=1).cpu().numpy().tolist()})
                        hand_tensor = torch.as_tensor(hands, device=sim.device)
                        ik.set_command(hand_tensor + torch.as_tensor(velocity_ref*.02, dtype=torch.float32, device=sim.device),
                                       ee_quat=robot.data.body_quat_w[0, hand_ids])
                        delta = ik.compute(hand_tensor, robot.data.body_quat_w[0, hand_ids], jac,
                                           torch.zeros((2, 7), device=sim.device)).cpu().numpy()
                        requested_velocity = np.clip(delta/.02, -args.ik_joint_speed_limit_rps,
                                                    args.ik_joint_speed_limit_rps)
                        arm_command_velocity += np.clip(requested_velocity-arm_command_velocity, -.6*.02, .6*.02)
                        upper += (arm_command_velocity*.02).reshape(-1)
                    else:
                        a = float(np.clip((t - 7.) / 4., 0., 1.))
                        amount = .60 * a * a * (3. - 2. * a)
                        upper = safe_entry_upper.copy()
                        upper[[0, 7]] -= amount
                        upper[[3, 10]] += amount
                        desired_hand_target = hands.copy()
                tracking = float(np.max(np.abs(q[15:] - upper)))
                hand_speed_each = np.linalg.norm(velocity, axis=1)
                peak_hand_speed_mps = np.maximum(peak_hand_speed_mps, hand_speed_each)
                peak_arm_tracking_error_rad = max(peak_arm_tracking_error_rad, tracking)
                if tracking > .25 or np.max(hand_speed_each) > .30:
                    stop_reason = "ARM_TRACKING_ERROR_LIMIT" if tracking > .25 else "HAND_TRANSLATION_SPEED_LIMIT"
                    stop_detail = {"step": step, "time_s": t, "phase": phase,
                        "arm_tracking_max_rad": tracking, "arm_tracking_limit_rad": .25,
                        "hand_speed_each_mps": hand_speed_each.tolist(), "hand_speed_limit_mps": .30,
                        "hand_depth_each_m": surface_depth.tolist(),
                        "base_velocity_command_mps": [command.vx, command.vy, command.wz],
                        "monitor_rate_hz": 200}
                    retract_start, retract_upper = t, previous_target[isaac_to_official][15:].copy()
                    upper = retract_upper.copy()
                    immediate_stop_command = True
                    retract_entry_hands = hands.copy()
            else:
                command = VelocityCommand(walk_mode=False)
                elapsed = t - retract_start
                if elapsed < 4.:
                    phase = "coordinated_retract"
                    a = np.clip(elapsed / 4., 0., 1.)
                    upper = retract_upper + (safe_entry_upper - retract_upper) * (a * a * (3. - 2. * a))
                elif elapsed < 5.:
                    phase = "retract_return_hold"
                    upper = safe_entry_upper.copy()
                elif elapsed < 8.:
                    phase = "bilateral_neutralize"
                    a = np.clip((elapsed - 5.) / 3., 0., 1.)
                    upper = safe_entry_upper * (1. - a * a * (3. - 2. * a))
                else:
                    phase = "post_retract_stand"
                    upper = np.zeros(14, np.float32)
                    if elapsed > 9.:
                        break
            if max(hand_surface_depth) > args.probe_depth + .001 or np.any(abs(hands[:, 1]) > .65) or np.any((hands[:, 2] < .25) | (hands[:, 2] > 1.4)):
                hard_stop = "HAND_WORKSPACE_OR_DEPTH_LIMIT"
                break
        upper = np.clip(upper, JOINT_POS_LOWER[15:], JOINT_POS_UPPER[15:])
        if step % 4 == 0:
            target = adapter.compute_target(state, command, upper)
            if t < args.startup_ramp_seconds:
                a = t / args.startup_ramp_seconds
                blend = a * a * (3. - 2. * a)
                target = initial_q[0].cpu().numpy() + blend * (target - initial_q[0].cpu().numpy())
            previous_target = target
        else:
            target = previous_target.copy()
            if immediate_stop_command:
                # Stop forward reference motion without erasing load-supporting position error.
                official_target = target[isaac_to_official].copy()
                official_target[15:] = upper
                target = official_target[official_to_isaac]
                previous_target = target
        robot.set_joint_position_target(torch.as_tensor(target, device=sim.device).unsqueeze(0))
        robot.write_data_to_sim()
        actual_command[:] = (command.vx, command.vy, command.wz)
        probe_command_world = (desired_hand_target.copy()
            if (args.motion_profile == "natural_continuous_v4" or t >= 7.)
            and retract_start is None and args.probe_mode == "cartesian"
            and desired_hand_target is not None else hands.copy())
        for key, value in (("q", q), ("qdot", qdot), ("q_cmd", target[isaac_to_official]),
                           ("drive_effort", actual_effort), ("projected_joint_force", projected),
                           ("root", np.r_[state.base_pos_w, state.base_quat_w]),
                           ("body_pos", robot.data.body_pos_w[0].cpu().numpy()),
                           ("body_quat", robot.data.body_quat_w[0].cpu().numpy()),
                           ("hand_pos", hands), ("hand_com_pos", hand_coms), ("hand_vel", velocity),
                           ("hand_velocity_native", native_hand_velocity),
                           ("hand_velocity_relative_base", relative_velocity),
                           ("hand_depth_from_surface_m", hand_surface_depth),
                           ("hand_collider_front_x_world_m", hand_collider_front_x),
                           ("hand_collider_offset_world_x_m", collider_offsets),
                           ("hand_reference_x_world_m", hands[:, 0]),
                           ("hand_reference_depth_from_surface_m", hands[:, 0]-surface_plane_x),
                           ("hand_relative_root_world_m", hands - state.base_pos_w[None, :3]),
                           ("probe_command_world_m", probe_command_world),
                           ("body_contact_force", body_contact_force), ("step", np.asarray(step))):
            arrays[key].append(value.copy())
        for key, value in (("pd_effort_proxy", pd_effort), ("base_ang_vel_b", state.base_ang_vel_b),
                           ("base_lin_vel_b", state.base_lin_vel_b), ("projected_gravity_b", state.projected_gravity_b),
                           ("base_velocity_command", actual_command.copy()),
                           ("physics_time_s", np.asarray(sim.current_time))):
            arrays[key].append(value.copy())
        samples.append({"step": step, "time_s": t, "phase": phase, "tilt_rad": tilt,
                        "base_position_world_m": state.base_pos_w.tolist(),
                        "hand_link_fk_world_m": hands.tolist(),
                        "hand_collider_front_x_world_m": hand_collider_front_x.tolist(),
                        "hand_depth_from_initial_surface_m": hand_surface_depth.tolist(),
                        "base_z_m": float(state.base_pos_w[2]),
                        "hand_speed_each_mps": np.linalg.norm(velocity, axis=1).tolist(),
                        "upper_tracking_max_rad": float(np.max(abs(q[15:] - upper)))})
        if step % 20 == 0:
            # Read the same PRE-step native clock as robot/cloth samples. No app update or physics step.
            scene_steps.append(step)
            scene_times.append(float(sim.current_time))
            scene_poses.append([actor_pose_wxyz(view.get_transforms().detach().cpu().numpy())
                for view in scene_actor_views])
        sim.step(render=False)
        on_contact(*get_physx_simulation_interface().get_contact_report())
        robot.update(.005)
        if args.motion_profile == "natural_continuous_v4" and (step+1) % 1000 == 0:
            chunk = root / "step_chunks" / f"{step-999:06d}_{step:06d}.npz"
            chunk.parent.mkdir(exist_ok=True)
            np.savez_compressed(chunk, **{key: np.asarray(values[-1000:]) for key, values in arrays.items()})
            save_scene_recording(chunk.with_name(chunk.stem+'_scene.npz'), step-999)
            if cloth_steps:
                chunk_ids = np.flatnonzero(np.asarray(cloth_steps) >= step-999)
                np.savez_compressed(chunk.with_name(chunk.stem+'_cloth.npz'), step=np.asarray(cloth_steps)[chunk_ids],
                    positions=np.asarray(cloth_positions)[chunk_ids], velocities=np.asarray(cloth_velocities)[chunk_ids])
            write(root / "live_progress.json", {"status": "RUNNING", "completed_recorded_physics_steps": step+1,
                "simulation_time_s": float(sim.current_time), "phase": phase,
                "last_chunk": str(chunk.relative_to(root)), "source_snapshot_sha256": sha(
                    root / "source_snapshot" / Path(__file__).name),
                "recovery_scope": "Completed raw chunks are retained after a crash; restart uses a new attempt, never a fabricated resumed PhysX state"})
    save_scene_recording(root / 'synchronized_scene_rigid_diagnostic.npz')
    np.savez_compressed(root / "synchronized_bilateral_diagnostic.npz",
                        **{k: np.asarray(v) for k, v in arrays.items()})
    write(root / "steps.json", samples)
    write(root / "resource_telemetry.json", resources)
    write(root / "contact_events.json", contacts)
    write(root / "native_tensor_hand_contacts.json", tensor_contacts)
    write(root / "native_tensor_body_contacts.json", body_contacts)
    write(root / "jacobian_frame_audit.json", jacobian_audit)
    if cloth is not None:
        np.savez_compressed(root / "synchronized_cloth_diagnostic.npz", step=np.asarray(cloth_steps),
                            positions=np.asarray(cloth_positions), velocities=np.asarray(cloth_velocities))
        write(root / "cloth_checks.json", cloth_rows)
        if args.motion_profile == "natural_continuous_v4":
            write(root / "cloth_hand_interaction_diagnostic.json", cloth_interaction_rows)
            write(root / "online_native_cloth_guard.json", online_cloth_guard.report())
        write(root / "episode_labels.json", {"overall": "LABEL_UNKNOWN", "left": "LABEL_UNKNOWN", "right": "LABEL_UNKNOWN",
            "reason": "No independently executed clearance/traversal outcome yet; never inferred from scene name or loading",
            "learning_admitted": False})
    if not arrays['q']:
        summary = dict(schema='SIM5090_NATURAL_RECORDED_V2_ZERO_STEP_TERMINAL',
            status='V4_MOTION_INCOMPLETE', hard_stop=hard_stop,
            coordinated_stop_reason=stop_reason, actual_physics_steps=0,
            physics_dt_s=.005, scene_id=args.scene_id, pointgoal_completed=False,
            formal_episodes=0, formal_collection_admitted=False, traversability_label='LABEL_UNKNOWN',
            native_usd_reopen_status='REOPENED',
            source_sha256=sha(root/'source_snapshot'/Path(__file__).name),
            native_contact_sensor_force_peaks_by_body=contact_sensor_peaks([], [name for name, _ in body_sensors]),
            pending_technical_checks=['No controlled physics step completed; no motion/contact/label validation'],
            recording_revision='SIM5090_SAME_TICK_MOVING_SCENE_AND_ZERO_SAMPLE_V2')
        write(root/'summary.json', summary)
        return summary
    followup = None
    if args.followup_side is not None and not hard_stop and any(s["phase"] == "post_retract_stand" for s in samples):
        from sim5090_followup import execute
        followup = execute(sim, robot, adapter, args, root, previous_target,
            cloth=cloth, bundle=cloth_bundle, cloth_reference=cloth_reference,
            body_sensors=body_sensors,rigid_contact_path=contact_path)
    phases = sorted({s["phase"] for s in samples})
    v4_continuous_samples = sum(sample.get("phase") == "CONTINUOUS_PROBE_AND_ADVANCE" for sample in samples)
    v4_valid_stop_reasons = {"NATIVE_RIGID_HAND_CONTACT_STOP", "BOUNDED_NEARFIELD_DEPTH_STOP",
        "BOUNDED_CONTINUOUS_EXPLORATION_STOP", "BOUNDED_BODY_STANDOFF_CHECK", "FOLLOWUP_PROGRESS_NOT_CERTIFIED",
        "NOT_CERTIFIED_NO_INTERACTION"}
    v4_terminal = (not hard_stop and stop_reason in v4_valid_stop_reasons
        and (v4_continuous_samples >= 20 or v4_rigid_hand_contact)
        and any(event["phase"] == "GOAL_REACHED" for event in v4_event_log)
        and (v4_rigid_hand_contact or any(event["phase"] == "CONTINUOUS_PROBE_AND_ADVANCE" for event in v4_event_log)))
    summary = {"schema": ("round4070-g.sim5090.g1-natural-continuous.v4" if args.motion_profile == "natural_continuous_v4"
                           else "round4070-g.sim5090.g1-continuous.v3"),
        "owner_authorization": V4_AUTHORIZATION if args.motion_profile == "natural_continuous_v4" else V3_AUTHORIZATION,
        "status": (("V4_MOTION_DIAGNOSTIC_PASS" if v4_terminal else "V4_MOTION_INCOMPLETE")
            if args.motion_profile == "natural_continuous_v4" else
            "MOTION_DIAGNOSTIC_PASS" if not hard_stop and "post_retract_stand" in phases else "TECHNICAL_FAILURE"),
        "hard_stop": hard_stop, "coordinated_stop_reason": stop_reason,
        "coordinated_stop_detail": stop_detail, "phases": phases,
        "actual_physics_steps": len(arrays["q"]), "physics_dt_s": .005,
        "step_count_scope": "Recorded control-loop physics steps; reset warmup and one explicit initialization step are additional",
        "max_tilt_rad": max(s.get("tilt_rad", 0.) for s in samples),
        "formal_episodes": 0, "formal_collection_admitted": False,
        "pending_technical_checks": (["Verify deformable interaction against empty control and rigid probe regression",
            "Independent physical traversability labels before training admission"] if args.motion_profile == "natural_continuous_v4"
            else ["Native collider/contact/penetration certification in current asset",
                  "Obstacle-triggered STOP and actual bilateral retract verification"]),
        "source_sha256": sha(root / "source_snapshot" / Path(__file__).name), "onnx_sha256": sha(onnx), "asset_sha256": sha(asset),
        "native_usd_reopen_status": "REOPENED", "initial_surface_plane_x_m": surface_plane_x,
        "native_physics_parameter_readback_status": (native_parameter_readback or {}).get("status"),
        "probe_depth_reference": ("measured left/right rubber-hand link-origin FK x minus fixed initial surface x; native collider AABB excluded from V4 command/depth"
            if args.motion_profile == "natural_continuous_v4" else
            "fixed initial world surface plane to transformed native hand collider frontier; independent of torso motion"),
        "probe_time_limit_s": args.probe_time_limit_s, "probe_duration_s": args.probe_duration_s,
        "advance_during_probe": args.advance_during_probe,
        "advance_speed_mps": args.advance_speed_mps,
        "advance_max_distance_m": args.advance_max_distance_m,
        "deformable_contact_report_count": sum(c["deformable_contact"] for c in contacts),
        "native_contact_report_event_count": len(contacts),
        "native_contact_report_instrumentation": "SIM5090_V3_CONTACT_REPORT_ARTICULATION_ROOT_V1"}
    summary["native_body_count"] = native_inventory["body_count"]
    summary["native_shape_count"] = native_inventory["shape_count"]
    summary["native_body_obstacle_contact_samples"] = len(body_contacts)
    summary["contact_sampling_hz"] = {"hands": 200, "other_bodies": 50}
    summary['recording_revision'] = 'SIM5090_SAME_TICK_MOVING_SCENE_AND_ZERO_SAMPLE_V2'
    summary['scene_actor_recorded_paths'] = scene_actor_paths
    summary['scene_actor_sample_count'] = len(scene_steps)
    summary["native_contact_sensor_force_peaks_by_body"] = contact_sensor_peaks(
        arrays['body_contact_force'], [name for name, _ in body_sensors])
    summary["native_hand_contact_sensor_force_max_n"] = max(
        summary["native_contact_sensor_force_peaks_by_body"].get(side + "_rubber_hand", {}).get("max_force_n", 0.)
        for side in ("left", "right"))
    summary["obstacle_requested"] = args.obstacle
    summary["obstacle_side"] = args.obstacle_side
    summary["scene_id"] = args.scene_id
    summary["synchronized_scene_diagnostic"] = bool(cloth is not None)
    summary["native_obstacle_contact_count"] = sum("/World/SafetyObstacle" in c["actors"] for c in contacts)
    summary["native_deformable_contact_report_count"] = sum(bool(c["deformable_contact"]) for c in contacts)
    summary["native_tensor_hand_contact_samples"] = len(tensor_contacts)
    summary["mechanical_hand_contact_samples"] = int(sum(bool(c["normal_force_sum_n"] > .05 or np.linalg.norm(c["force_w_n"]) > .05) for c in tensor_contacts))
    summary["peak_hand_translation_speed_each_mps"] = peak_hand_speed_mps.tolist()
    summary["peak_hand_translation_speed_native_each_mps"] = peak_hand_native_speed_mps.tolist()
    summary["peak_hand_speed_relative_base_each_mps"] = peak_hand_relative_speed_mps.tolist()
    summary["peak_arm_tracking_error_rad"] = peak_arm_tracking_error_rad
    summary["peak_base_angular_speed_rad_s"] = float(np.linalg.norm(
        np.asarray(arrays["base_ang_vel_b"]), axis=1).max(initial=0.))
    if args.motion_profile == "natural_continuous_v4":
        root_states = np.asarray(arrays["root"])
        hand_positions = np.asarray(arrays["hand_pos"])
        phase_times = {}
        for event in v4_event_log:
            phase_times.setdefault(event["phase"], event["time_s"])
        step_phases = [sample["phase"] for sample in samples[:len(hand_positions)]]
        exploration_indices = np.flatnonzero(np.asarray(step_phases) == "CONTINUOUS_PROBE_AND_ADVANCE")
        hand_depths = np.asarray(arrays["hand_reference_depth_from_surface_m"])
        if len(exploration_indices):
            exploration_depth = hand_depths[exploration_indices]
            exploration_progress = hand_positions[exploration_indices[-1]]-hand_positions[exploration_indices[0]]
            summary["maximum_forward_depth_each_hand_m"] = exploration_depth.max(axis=0).tolist()
            summary["maximum_cartesian_hand_progress_during_exploration_each_m"] = exploration_progress[:, 0].tolist()
        else:
            summary["maximum_forward_depth_each_hand_m"] = None
            summary["maximum_cartesian_hand_progress_during_exploration_each_m"] = None
        summary.update({"motion_profile": V4_MOTION_PROFILE,
            "motion_profile_id": "SIM5090_G1_NATURAL_CONTINUOUS_EXPLORATION_V4",
            "motion_revision": "NATURAL_V4_2_BUDGETED_CONTINUATION_AND_UNCERTIFIED_BYPASS",
            "continuous_probe_duration_s": args.continuous_probe_duration_s,
            "motion_phase_events": v4_event_log,
            "motion_terminal_phase": samples[-1]["phase"] if samples else None,
            "path_result": ("DETOUR_POINTGOAL_REACHED" if "DETOUR_RETURN" in phase_times and v4_terminal else
                            "PASSAGE_POINTGOAL_REACHED" if v4_terminal else "NOT_COMPLETED"),
            "rigid_hand_contact_observed": v4_rigid_hand_contact,
            "scene_surface_estimate_x_m": estimated_surface_x,
            "scene_surface_estimate_offset_m": args.surface_estimate_offset_m,
            "actual_surface_x_used_for_safety_only_m": surface_plane_x,
            "approach_start_x_m": float(root_states[0, 0]) if len(root_states) else None,
            "approach_standoff_target_x_m": v4_approach_target_x,
            "approach_travel_m": (float(root_states[int(round(phase_times["STABILIZE"]/.005)), 0]-root_states[0, 0])
                if len(root_states) and "STABILIZE" in phase_times else 0.),
            "hand_reference": "rubber-hand link origin FK in fixed world +X",
            "hand_reference_forward_progress_each_m": ((hand_positions[exploration_indices[-1], :, 0]
                - hand_positions[exploration_indices[0], :, 0]).tolist() if len(exploration_indices) else None),
            "hand_fk_nearfield_max_depth_each_m": (hand_depths[exploration_indices].max(axis=0).tolist()
                if len(exploration_indices) else None),
            "max_hand_fk_x_entire_navigation_m": hand_positions[:, :, 0].max(axis=0).tolist() if len(hand_positions) else None,
            "root_forward_progress_m": float(root_states[-1, 0]-root_states[0, 0]) if len(root_states) else 0.,
            "root_lateral_progress_m": float(root_states[-1, 1]-root_states[0, 1]) if len(root_states) else 0.,
            "pointgoal_target_world_m": [estimated_surface_x+args.pointgoal_behind_m, initial_root_y],
            "pointgoal_completed": v4_terminal,
            "exploration_stop_reason": stop_reason,
            "arm_extension_timeout_s": args.arm_extension_timeout_s,
            "arm_cartesian_speed_limit_mps": V4_ARM_CARTESIAN_SPEED_LIMIT_MPS,
            "arm_reference_preset": args.v4_arm_reference,
            "continuous_hand_tracking": "Bounded 0.20-rad corrections around natural reference, IK command speed cap unchanged; estimated geometry only",
            "velocity_guard": V4_VELOCITY_GUARD,
            "tangential_warning_recorded_steps": v4_tangential_warning_steps,
            "legal_observation_start_time_s": phase_times.get("ARMS_EXTENDED"),
            "legal_observation_cutoff_time_s": phase_times.get("DECISION"),
            "event_clock": "time_s/control_time_s = control_step*dt; physics_time_s is actual native clock including startup",
            "legal_observation_start_control_step": next((event['control_step'] for event in v4_event_log if event['phase']=='ARMS_EXTENDED'), None),
            "legal_observation_cutoff_exclusive_control_step": next((event['control_step'] for event in v4_event_log if event['phase']=='DECISION'), None),
            "legal_observation_cutoff_native_physics_time_s": next((event['physics_time_s'] for event in v4_event_log if event['phase']=='DECISION'), None),
            "subsequent_navigation_is_independent_diagnostic_followup": True,
            "partial_reach_continuation_threshold_m": args.partial_reach_continue_error_m,
            "nearfield_sample_count": int(len(exploration_indices)),
            "continuous_phase_sample_count": int(v4_continuous_samples),
            "cloth_interaction_candidate_samples_each_hand": [
                int(sum(row["interaction_candidate_each"][side] for row in cloth_interaction_rows))
                for side in range(2)] if cloth_interaction_rows else None,
            "cloth_nearhand_max_displacement_within_80mm_m_each_hand": [
                max((row["hands"][side]["maximum_displacement_within_80mm_m"]
                     for row in cloth_interaction_rows), default=0.)
                for side in range(2)] if cloth_interaction_rows else None,
            "formal_episodes": 0, "formal_collection_admitted": False,
            "traversability_label": "LABEL_UNKNOWN",
            "body_motion_commands_recorded": True,
            "action_limits": {"approach_speed_mps": args.approach_speed_mps,
                "continuous_speed_mps": args.continuous_speed_mps,
                "pointgoal_speed_mps": args.pointgoal_speed_mps,
                "ik_joint_speed_limit_rps": args.ik_joint_speed_limit_rps,
                "nearfield_fk_limit_m": args.nearfield_depth_limit_m,
                "joint_position_velocity_effort_stability_and_native_penetration_guards": True}})
    if args.motion_profile != "natural_continuous_v4" and not hard_stop and has_rigid_obstacle and stop_reason != "NATIVE_OBSTACLE_CONTACT_STOP":
        summary["status"] = "OBSTACLE_CONTACT_TEST_INCOMPLETE"
    summary["drive_effort_query_zero_filled"] = not bool(np.any(arrays["drive_effort"]))
    summary["actuator_mode"] = args.actuator_mode
    summary["probe_mode"] = args.probe_mode
    if args.motion_profile == "natural_continuous_v4":
        summary["probe_mode"] = "natural_joint_reference_with_bounded_continuous_tracking" if args.v4_arm_reference != "cartesian" else "cartesian_v4"
        phase_array = np.asarray([sample["phase"] for sample in samples[:len(arrays["q"])]])
        retract_ids = np.flatnonzero(phase_array == "SAFETY_RETRACT")
        terminal_ids = np.flatnonzero(np.isin(phase_array, ("V4_TERMINATED", "WITHDRAW_BEFORE_DETOUR")))
        if len(retract_ids) and len(terminal_ids):
            a = int(retract_ids[0])
            b = next((int(index) for index in terminal_ids if index > a), None)
        else:
            b = None
        if b is not None:
            hand_history, root_history = np.asarray(arrays["hand_pos"]), np.asarray(arrays["root"])
            local_a = (hand_history[a]-root_history[a, :3]) @ quaternion_matrix_wxyz(root_history[a, 3:])
            local_b = (hand_history[b]-root_history[b, :3]) @ quaternion_matrix_wxyz(root_history[b, 3:])
            backward = local_a[:, 0]-local_b[:, 0]
            tracking_end = float(np.max(np.abs(np.asarray(arrays["q"])[b, 15:]-np.asarray(arrays["q_cmd"])[b, 15:])))
            summary["v4_actual_retract_body_local_backward_each_m"] = backward.tolist()
            summary["v4_terminal_upper_tracking_error_rad"] = tracking_end
            summary["v4_bounded_safety_retract_verified"] = bool(not hard_stop and np.min(backward) >= .05
                and tracking_end < .15 and np.max(np.abs(np.asarray(arrays["q_cmd"])[b, 15:])) < 1e-5)
    summary["nominal_probe_depth_m"] = args.probe_depth
    summary["initial_condition_seed"] = args.seed
    summary["effort_monitor"] = args.effort_monitor
    summary["effort_monitor_note"] = ("Unclipped instantaneous PD proxy against unchanged native motor caps; incoming link loads recorded separately and not misidentified as motor torque"
        if args.effort_monitor == "pd-proxy" else "Legacy conservative incoming-load stop; not an isolated drive torque measurement")
    summary["effort_monitor_source"] = ("Actual get_dof_actuation_forces with bounded IdealPD commands; projected incoming load retained separately"
        if args.actuator_mode == "explicit" else summary["effort_monitor_note"])
    if retract_start is not None:
        indices = [i for i, s in enumerate(samples[:len(arrays["hand_pos"])]) if s["phase"] == "retract_return_hold"]
        if indices:
            hand_positions = np.asarray(arrays["hand_pos"])
            root_states = np.asarray(arrays["root"])
            probe_indices = [i for i, sample in enumerate(samples[:len(hand_positions)])
                if sample["phase"] == "bilateral_bounded_probe" or sample["phase"].startswith("bimanual_probe_advance_")]
            if not probe_indices:
                raise RuntimeError("Retract return pose has no recorded probe-entry reference")
            entry_index, return_index = probe_indices[0], indices[-1]
            entry_rotation = quaternion_matrix_wxyz(root_states[entry_index, 3:7])
            return_rotation = quaternion_matrix_wxyz(root_states[return_index, 3:7])
            entry_local = (hand_positions[entry_index] - root_states[entry_index, :3]) @ entry_rotation
            return_local = (hand_positions[return_index] - root_states[return_index, :3]) @ return_rotation
            summary["retract_position_error_each_hand_m"] = np.linalg.norm(
                return_local - entry_local, axis=1).tolist()
            summary["retract_reference_frame"] = "torso-local hand pose at first probe sample"
            summary["actual_retract_backward_each_hand_m"] = (
                retract_entry_hands[:, 0] - np.asarray(arrays["hand_pos"])[indices[-1], :, 0]).tolist()
            summary["retract_return_verified"] = all(e <= .01 for e in summary["retract_position_error_each_hand_m"])
            if not summary["retract_return_verified"]:
                summary["status"] = "RETRACT_RETURN_FAILED"
    summary["technical_limits"] = {"max_hand_forward_m": .10, "nominal_probe_m": args.probe_depth,
        "max_tilt_rad": .30, "base_xy_drift_m": .15, "joint_limits": "frozen FALCON contract",
        "penetration_stop_m": .005, "obstacle_contact_stop": "both hands before next physics step",
        "mechanical_contact_force_threshold_n": .05,
        "collection_gate": "Requires actual native obstacle contact, bounded stop and verified retract; no signatures"}
    if args.motion_profile == "natural_continuous_v4":
        summary["technical_limits"].update(velocity_guard=V4_VELOCITY_GUARD,
            nearfield_depth_reference="Hand link FK x minus initial surface x; free-space extension is additional",
            collection_gate="Deformable interaction uses measured deformation, local native geometry, joint response and no-contact control; callback not required. Independent outcomes and frozen split still required.")
    if arrays["hand_pos"] and initial_hands is not None:
        positions = np.asarray(arrays["hand_pos"])
        depths = np.asarray(arrays["hand_depth_from_surface_m"])
        if args.motion_profile != "natural_continuous_v4":
            summary["maximum_forward_depth_each_hand_m"] = depths[int(7. / .005):].max(0).tolist()
        step_phases = [sample["phase"] for sample in samples[:len(positions)]]
        probe_indices = [i for i, phase in enumerate(step_phases)
            if phase == "bilateral_bounded_probe" or phase.startswith("bimanual_probe_advance_")]
        if probe_indices:
            first, last = probe_indices[0], probe_indices[-1]
            roots = np.asarray(arrays["root"])[:, :3]
            relative = np.asarray(arrays["hand_relative_root_world_m"])
            advance_indices = [i for i, phase in enumerate(step_phases)
                if phase.startswith("bimanual_probe_advance_")]
            summary["advance_profile"] = {
                "id": V3_ADVANCE_PROFILE if args.advance_during_probe else "FIXED_BASE_V3",
                "enabled": bool(args.advance_during_probe),
                "requested_pulses": 2 if args.advance_during_probe else 0,
                "recorded_advance_samples": len(advance_indices),
                "root_translation_during_probe_m": (roots[last] - roots[first]).tolist(),
                "root_forward_translation_during_probe_m": float(roots[last, 0] - roots[first, 0]),
                "hand_world_translation_each_m": (positions[last] - positions[first]).tolist(),
                "hand_relative_root_translation_each_m": (relative[last] - relative[first]).tolist(),
                "maximum_world_surface_depth_each_hand_m": depths[probe_indices].max(0).tolist(),
                "same_falcon_adapter_single_joint_target_writer": True,
                "actual_velocity_command_recorded": True,
                "command_speed_limit_mps": args.advance_speed_mps,
                "max_forward_distance_m": args.advance_max_distance_m,
                "ik_joint_speed_limit_rps": args.ik_joint_speed_limit_rps,
                "retract_reference": "pre-probe body-relative hand pose" if args.advance_during_probe else "pre-probe world hand pose",
            }
            if args.probe_mode == "cartesian":
                command_error = np.linalg.norm(
                    np.asarray(arrays["probe_command_world_m"])[probe_indices]
                    - positions[probe_indices], axis=2)
                summary["maximum_cartesian_tracking_error_each_hand_m"] = command_error.max(0).tolist()
    summary["bounded_obstacle_profile_pass"] = bool(has_rigid_obstacle and not hard_stop
        and stop_reason == "NATIVE_OBSTACLE_CONTACT_STOP" and summary["mechanical_hand_contact_samples"]
        and summary.get("retract_return_verified") and "post_retract_stand" in phases
        and (args.actuator_mode != "explicit" or not summary["drive_effort_query_zero_filled"]))
    if summary["bounded_obstacle_profile_pass"]:
        summary["pending_technical_checks"] = ["Scene-specific G1/deformable integration and synchronized contact monitoring",
                                               "Independent executed traversability/left-right labels before learning admission"]
    if followup is not None:
        summary["followup_status"] = followup["status"]
        summary["followup_hard_stop"] = followup["hard_stop"]
        if followup["hard_stop"]:
            summary["status"] = "FOLLOWUP_TECHNICAL_FAILURE"
    write(root / "summary.json", summary)
    print(summary, flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", required=True)
    parser.add_argument("--motion-profile", choices=("fixed_probe_v3", "natural_continuous_v4"), default="fixed_probe_v3")
    parser.add_argument("--obstacle", action="store_true")
    parser.add_argument("--obstacle-side", choices=("both", "left", "right"), default="both")
    parser.add_argument("--scene-id")
    parser.add_argument("--scene-config", help="Versioned per-configuration scene JSON retaining the original Scene ID")
    parser.add_argument("--advance-during-probe", action="store_true",
        help="Execute two bounded lower-body FALCON pulses while upper-body IK tracks the body-relative hands")
    parser.add_argument("--advance-speed-mps", type=float, default=.05)
    parser.add_argument("--advance-max-distance-m", type=float, default=.08)
    parser.add_argument("--ik-joint-speed-limit-rps", type=float, default=.25)
    parser.add_argument("--zero-initial-cloth-velocity",action="store_true")
    parser.add_argument("--followup-side", choices=("left", "right"))
    parser.add_argument("--initial-root-z", type=float, default=.80)
    parser.add_argument("--initial-root-x", type=float)
    parser.add_argument("--initial-root-y", type=float, default=0.)
    parser.add_argument("--start-distance-m", type=float, default=5.)
    parser.add_argument("--approach-standoff-m", type=float, default=.35)
    parser.add_argument("--approach-speed-mps", type=float, default=.12)
    parser.add_argument("--approach-timeout-s", type=float, default=120.)
    parser.add_argument("--wall-time-limit-s", type=float, default=480.)
    parser.add_argument("--stabilize-duration-s", type=float, default=1.)
    parser.add_argument("--hand-target-height-m", type=float, default=1.05)
    parser.add_argument("--v4-arm-reference", choices=("cartesian", "natural_chest", "natural_high", "natural_bent"),
                        default="natural_chest")
    parser.add_argument("--hand-target-standoff-m", type=float, default=.025)
    parser.add_argument("--hand-target-tolerance-m", type=float, default=.06)
    parser.add_argument("--partial-reach-continue-error-m", type=float, default=.10)
    parser.add_argument("--arm-extension-timeout-s", type=float, default=30.)
    parser.add_argument("--continuous-speed-mps", type=float, default=.04)
    parser.add_argument("--continuous-advance-limit-m", type=float, default=.45)
    parser.add_argument("--continuous-probe-duration-s", type=float, default=24.)
    parser.add_argument("--nearfield-depth-limit-m", type=float, default=.10)
    parser.add_argument("--decision-hold-s", type=float, default=1.)
    parser.add_argument("--arm-retract-duration-s", type=float, default=2.)
    parser.add_argument("--pointgoal-speed-mps", type=float, default=.12)
    parser.add_argument("--pointgoal-behind-m", type=float, default=2.)
    parser.add_argument("--detour-lateral-m", type=float, default=1.40)
    parser.add_argument("--surface-estimate-offset-m", type=float, default=0.)
    parser.add_argument("--max-physics-steps", type=int)
    parser.add_argument("--startup-ramp-seconds", type=float, default=0.)
    parser.add_argument("--actuator-mode", choices=("implicit", "explicit"), default="implicit")
    parser.add_argument("--probe-mode", choices=("legacy", "cartesian"), default="cartesian")
    parser.add_argument("--probe-depth", type=float, choices=(.04, .06, .08, .10), default=.10)
    parser.add_argument("--probe-duration-s", type=float, default=12.)
    parser.add_argument("--probe-time-limit-s", type=float, default=16.)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--effort-monitor", choices=("incoming-load", "pd-proxy"), default="incoming-load")
    parser.add_argument("--prepose-shoulder", type=float, default=-.10)
    parser.add_argument("--prepose-elbow", type=float, default=.60)
    parser.add_argument("--probe-rise-ratio", type=float, default=0.)
    parser.add_argument("--scene-plane-x", type=float, default=.40)
    parser.add_argument("--obstacle-front-x", type=float, default=.40)
    args = parser.parse_args()
    if args.followup_side and (args.probe_mode != "cartesian" or args.probe_depth != .10 or args.probe_rise_ratio != .8
            or args.effort_monitor != "pd-proxy"):
        raise ValueError("Follow-up pilot requires the actually validated 10cm Cartesian/rise=.8/PD-proxy probe")
    if args.obstacle and args.scene_id:
        raise ValueError("Use the isolated rigid obstacle or scene integration, separately")
    if not .74 <= args.initial_root_z <= .85:
        raise ValueError("Initial root height outside tested diagnostic envelope")
    if args.scene_config and not args.scene_id:
        raise ValueError("--scene-config requires the original --scene-id")
    if not 0. <= args.advance_speed_mps <= .12 or not .01 <= args.advance_max_distance_m <= .10:
        raise ValueError("FALCON probe-advance command exceeds its bounded smoke-test envelope")
    if not .02 <= args.ik_joint_speed_limit_rps <= .60:
        raise ValueError("IK joint velocity limit outside the bounded V3 diagnostic envelope")
    if not 0. <= args.startup_ramp_seconds <= 3.:
        raise ValueError("Startup ramp outside diagnostic envelope")
    if not -.60 <= args.prepose_shoulder <= 0. or not .30 <= args.prepose_elbow <= .80:
        raise ValueError("Prepose outside bounded diagnostic joint envelope")
    plane_min, plane_max = ((-.5, 20.) if args.motion_profile == "natural_continuous_v4" else (.12, .60))
    if not 0. <= args.probe_rise_ratio <= 1. or not plane_min <= args.scene_plane_x <= plane_max or not plane_min <= args.obstacle_front_x <= plane_max:
        raise ValueError("Candidate plane or rise outside bounded diagnostic envelope")
    if not 4. <= args.probe_duration_s <= 16. or not args.probe_duration_s <= args.probe_time_limit_s <= 18.:
        raise ValueError("V3 continuous probe timing outside the bounded runtime envelope")
    if args.motion_profile == "natural_continuous_v4":
        if (not 3. <= args.start_distance_m <= 6. or not .30 <= args.approach_standoff_m <= 1.15
                or not 0. < args.approach_speed_mps <= .12 or not 0. <= args.continuous_speed_mps <= .08
                or not .05 <= args.continuous_advance_limit_m <= .70
                or not 12. <= args.continuous_probe_duration_s <= 30.
                or not .02 <= args.nearfield_depth_limit_m <= .10
                or not 0. < args.pointgoal_speed_mps <= .12 or not 1.5 <= args.pointgoal_behind_m <= 2.5
                or not .8 <= args.detour_lateral_m <= 2.0 or not .75 <= args.hand_target_height_m <= 1.35
                or abs(args.surface_estimate_offset_m) > .15 or abs(args.initial_root_y) > .25
                or not 60. <= args.approach_timeout_s <= 150. or not 180. <= args.wall_time_limit_s <= 900.
                or (args.max_physics_steps is not None and not 4000 <= args.max_physics_steps <= 60000)):
            raise ValueError("V4 motion parameters exceed the bounded virtual-G1 envelope")
    root = Path(args.run_root)
    root.mkdir(parents=True, exist_ok=False)
    import fcntl
    V3_OUTPUT.mkdir(parents=True, exist_ok=True)
    lock = (V3_OUTPUT / "campaign.lock").open("a+")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    import shutil
    sources = [Path(__file__), ROOT / 'scripts/round4070_g/sim5090_scene_recording_v2.py', ROOT / "scripts/round4070_g/physics_native_bind.py",
               ROOT / "lift_curtain/control/falcon_adapter.py", ROOT / "lift_curtain/control/falcon_contract.py",
               ROOT / "scripts/round4070_g/bimanual_dynamic_scene_builder.py", ROOT / "scripts/round4070_g/physics_scene_builder.py"]
    if args.motion_profile == "natural_continuous_v4":
        sources.append(ROOT / "scripts/round4070_g/sim5090_v4_cloth_guard.py")
    if args.scene_config:
        sources.append(Path(args.scene_config).resolve())
    if args.followup_side:
        sources.extend(ROOT/"scripts/round4070_g"/n for n in ("sim5090_followup.py","audit_sim5090_cloth.py",
            "sim5090_wall_capture.py","physics_wall_evidence.py"))
    for source in sources:
        destination = root / "source_snapshot" / source.name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, destination)
    from run_sim5090_v1 import make_protocol
    center, size = obstacle_geometry(args.obstacle_side)
    center = (args.obstacle_front_x + size[0]/2., *center[1:])
    write(root / "run_config.json", {"motion_profile": V4_MOTION_PROFILE if args.motion_profile == "natural_continuous_v4" else "SIM5090_G1_FIXED_PROBE_V3",
        "obstacle": args.obstacle, "obstacle_side": args.obstacle_side,
        "scene_id": args.scene_id,
        "owner_authorization": V4_AUTHORIZATION if args.motion_profile == "natural_continuous_v4" else V3_AUTHORIZATION,
        "scene_config_path": str(Path(args.scene_config).resolve()) if args.scene_config else None,
        "scene_config_sha256": sha(args.scene_config) if args.scene_config else None,
        "zero_initial_cloth_velocity": args.zero_initial_cloth_velocity,
        "followup_side": args.followup_side,
        "initial_root_z_m": args.initial_root_z,
        "initial_root_xyz_m": [args.initial_root_x if args.initial_root_x is not None else
            args.scene_plane_x+args.surface_estimate_offset_m-args.start_distance_m, args.initial_root_y, args.initial_root_z],
        "start_distance_m": args.start_distance_m,
        "approach_standoff_m": args.approach_standoff_m,
        "approach_speed_mps": args.approach_speed_mps,
        "hand_target_height_m": args.hand_target_height_m,
        "arm_reference_preset": args.v4_arm_reference,
        "velocity_guard": V4_VELOCITY_GUARD if args.motion_profile == "natural_continuous_v4" else None,
        "hand_target_standoff_m": args.hand_target_standoff_m,
        "arm_extension_timeout_s": args.arm_extension_timeout_s,
        "arm_cartesian_speed_limit_mps": V4_ARM_CARTESIAN_SPEED_LIMIT_MPS,
        "partial_reach_continue_error_m": args.partial_reach_continue_error_m,
        "continuous_speed_mps": args.continuous_speed_mps,
        "continuous_probe_duration_s": args.continuous_probe_duration_s,
        "motion_revision": "NATURAL_V4_2_BUDGETED_CONTINUATION_AND_UNCERTIFIED_BYPASS" if args.motion_profile == "natural_continuous_v4" else None,
        "continuous_advance_limit_m": args.continuous_advance_limit_m,
        "nearfield_depth_limit_m": args.nearfield_depth_limit_m,
        "pointgoal_behind_m": args.pointgoal_behind_m,
        "pointgoal_speed_mps": args.pointgoal_speed_mps,
        "detour_lateral_m": args.detour_lateral_m,
        "surface_estimate_offset_m": args.surface_estimate_offset_m,
        "max_physics_steps": args.max_physics_steps,
        "startup_ramp_seconds": args.startup_ramp_seconds,
        "actuator_mode": args.actuator_mode,
        "probe_mode": args.probe_mode, "probe_depth_m": args.probe_depth, "seed": args.seed,
        "effort_monitor": args.effort_monitor,
        "prepose_shoulder_rad": args.prepose_shoulder, "prepose_elbow_rad": args.prepose_elbow,
        "probe_rise_ratio": args.probe_rise_ratio, "scene_plane_x_m": args.scene_plane_x,
        "cpu_thread_environment": {k: os.environ.get(k) for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")},
        "probe_duration_s": args.probe_duration_s, "probe_time_limit_s": args.probe_time_limit_s,
        "advance_during_probe": args.advance_during_probe,
        "advance_speed_mps": args.advance_speed_mps,
        "advance_max_distance_m": args.advance_max_distance_m,
        "ik_joint_speed_limit_rps": args.ik_joint_speed_limit_rps,
        "protocol": V4_MOTION_PROFILE if args.motion_profile == "natural_continuous_v4" else V3_ADVANCE_PROFILE if args.advance_during_probe else
            "SIM5090_G1_CONTINUOUS_V3 fixed-world-plane continuous probe; common exploration policy; no learned stop until prospective episode-level calibration",
        "obstacle_center_m": center, "obstacle_size_m": size, "obstacle_kinematic": True,
        "environment": make_protocol()["environment"], "source_sha256": {str(s): sha(s) for s in sources}})
    import faulthandler
    trace_handle = (root / "python_tracebacks.log").open("w")
    # Actual GDB evidence caught the periodic watchdog itself dereferencing a
    # null code object in PyCode_Addr2Line. Do not inspect live Python frames
    # asynchronously. Fatal current-thread diagnostics and the external bounded
    # runner timeout remain; physics/action/limits are inherited byte-for-byte.
    faulthandler.enable(file=trace_handle, all_threads=False)
    write(root / 'runtime_diagnostics_revision.json', {
        'id': 'SIM5090_NO_PERIODIC_ASYNC_STACK_DUMP_V1',
        'periodic_watchdog_enabled': False, 'fatal_current_thread_handler_enabled': True,
        'external_runner_timeout_retained': True,
        'actual_gdb_evidence': 'outputs/round4070_comprehensive_traversability/sim5090_v3/queues/v4_ordinary_cloth_sigbus_gdb_v1/native_debugger.log',
        'actual_gdb_sha256': '788b673cb21012709bcc7631450a49adcaada54758fe6043ce33a6c7a4bdd91b',
        'physics_action_and_true_joint_limits_changed': False})
    from isaaclab.app import AppLauncher
    app = AppLauncher(headless=True, device="cuda:0", multi_gpu=False).app
    failed = False
    try:
        result = run(args)
        failed = result["status"] not in ("MOTION_DIAGNOSTIC_PASS", "V4_MOTION_DIAGNOSTIC_PASS")
    except Exception as exc:
        failed = True
        traceback.print_exc()
        write(root / "summary.json", {"status": "TECHNICAL_FAILURE", "reason": str(exc),
                                      "traceback": traceback.format_exc(), "formal_episodes": 0})
        raise
    finally:
        import threading
        watchdog = threading.Timer(15, lambda: os._exit(1 if failed else 0))
        watchdog.daemon = True
        watchdog.start()
        app.close()
        watchdog.cancel()
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
