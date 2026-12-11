"""Paired Native PhysX cloth probe diagnostic; no robot, policy, or labels."""
from __future__ import annotations

import argparse
import csv
import fcntl
import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts/round4070_g")]

PRE = argparse.ArgumentParser(add_help=False)
PRE.add_argument("--run-root", type=Path, required=True)
PRE.add_argument("--seconds", type=float, default=3.0)
PRE.add_argument("--physics-dt-s", type=float, choices=(.005, .0025), default=.005)
PRE.add_argument("--no-wall-run", type=Path, required=True)
PRE.add_argument("--wall-run", type=Path, required=True)
PRE.add_argument("--wall-gap-m", type=float, default=.06)
PRE.add_argument("--probe-front-gap-m", type=float, default=.018)
PRE.add_argument("--probe-speed-mps", type=float, default=.12)
PRE.add_argument("--surface-rest-offset-m", type=float)
PRE.add_argument("--surface-contact-offset-m", type=float)
PRE.add_argument("--mesh-columns", type=int)
PRE.add_argument("--mesh-rows", type=int)
PRE.add_argument("--physx-solver-iterations", type=int)
ARGS, _ = PRE.parse_known_args()

from lift_curtain.experiments.stage_log import StageLogger  # noqa: E402

if ARGS.run_root.exists():
    raise FileExistsError(f"Never overwrite Native evidence: {ARGS.run_root}")
ARGS.run_root.mkdir(parents=True)
LOGGER = StageLogger(ARGS.run_root)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False,
                                     allow_nan=False) + "\n", encoding="utf-8")


def resource_snapshot():
    gpu = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,memory.total,memory.used,utilization.gpu",
         "--format=csv,noheader,nounits"], text=True, timeout=10).strip()
    import psutil
    mem = psutil.virtual_memory()
    disk = psutil.disk_usage(str(ROOT))
    return dict(gpu=gpu, gpu_used_mib=int(gpu.split(',')[2].strip()),
                free_ram_mib=int(mem.available // (1024 * 1024)),
                disk_free_gib=round(disk.free / (1024 ** 3), 2),
                process_rss_mib=int(psutil.Process().memory_info().rss // (1024 * 1024)))


def resources_exceeded(snapshot):
    return (snapshot['gpu_used_mib'] > 24576 or snapshot['process_rss_mib'] > 36864
            or snapshot['free_ram_mib'] < 4096 or snapshot['disk_free_gib'] < 80)


def normalized_scene(path, center_y, wall_gap_m=None):
    source = Path(path)
    if source.is_dir():
        source = source / "effective_scene.json"
    envelope = read_json(source)
    spec = envelope.get("asset", {}).get("scene_config")
    if spec is None:
        raise ValueError(f"SCENE_ASSET_MISSING:{path}")
    spec = json.loads(json.dumps(spec))
    spec["source_scene_id"] = spec["scene_id"]
    spec["geometry"]["center_y_m"] = center_y
    if spec.get("wall"):
        spec["wall"]["center_y_m"] = center_y
        if wall_gap_m is not None:
            spec["wall"]["wall_gap_m"] = float(wall_gap_m)
            spec["wall"]["initial_gap_m"] = float(wall_gap_m)
            spec["scene_id"] = f"MATCHED_WALL_GAP_{wall_gap_m:.12g}M"
    return spec


def main():
    import numpy as np
    import torch
    from isaaclab.app import AppLauncher

    # Keep the established single-Kit boundary while a standalone diagnostic runs.
    lock_paths = [
        ROOT / "outputs/round4070_comprehensive_traversability/sim5090_core_v1/coordinator.lock",
        ROOT / "outputs/round4070_comprehensive_traversability/sim5090_skills_v1/ordinary_skills_queue.lock",
    ]
    locks = []
    sim = None
    app = None
    rows = []
    try:
        for path in lock_paths:
            path.parent.mkdir(parents=True, exist_ok=True)
            handle = path.open("a+")
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            locks.append(handle)
        checkpoint = read_json(ROOT / "outputs/round4070_comprehensive_traversability/sim5090_skills_v1/ORDINARY_SKILLS_CHECKPOINT.json")
        if checkpoint.get("worker_pid") or checkpoint.get("current_job"):
            raise RuntimeError("NATIVE_KIT_QUEUE_NOT_IDLE")
        before = resource_snapshot()
        if resources_exceeded(before):
            raise RuntimeError("GLOBAL_RESOURCE_PREFLIGHT_FAILED")

        if not 0.0 < ARGS.wall_gap_m <= .2:
            raise ValueError("WALL_GAP_OUT_OF_DIAGNOSTIC_RANGE")
        if not .018 <= ARGS.probe_front_gap_m <= .5 or not 0 <= ARGS.probe_speed_mps <= .12:
            raise ValueError("DIAGNOSTIC_PROBE_RANGE")
        if (ARGS.surface_rest_offset_m is None) != (ARGS.surface_contact_offset_m is None):
            raise ValueError("EXPLICIT_OFFSETS_REQUIRE_BOTH_VALUES")
        if ARGS.surface_rest_offset_m is not None and not 0 <= ARGS.surface_rest_offset_m < ARGS.surface_contact_offset_m <= .03:
            raise ValueError("EXPLICIT_OFFSET_DIAGNOSTIC_RANGE")
        no_wall = normalized_scene(ARGS.no_wall_run, -1.5)
        wall6 = normalized_scene(ARGS.wall_run, 1.5, ARGS.wall_gap_m)
        if (ARGS.mesh_columns is None) != (ARGS.mesh_rows is None):
            raise ValueError('MESH_OVERRIDE_REQUIRES_ROWS_AND_COLUMNS')
        if ARGS.mesh_columns is not None and not (3<=ARGS.mesh_columns<=97 and 3<=ARGS.mesh_rows<=129):
            raise ValueError('MESH_OVERRIDE_OUTSIDE_DIAGNOSTIC_RANGE')
        for spec in (no_wall,wall6):
            if ARGS.mesh_columns is not None:
                spec['geometry'].update(columns=ARGS.mesh_columns,rows=ARGS.mesh_rows)
                spec['physics']['attachment_overlap_offset_m']=.01
            if ARGS.physx_solver_iterations is not None:
                spec['physics']['physx_solver_position_iterations']=ARGS.physx_solver_iterations
        for section in ("geometry", "physics", "topology", "sheets"):
            left = dict(no_wall.get(section, {}))
            right = dict(wall6.get(section, {}))
            if section == "geometry":
                left.pop("center_y_m", None)
                right.pop("center_y_m", None)
            if left != right:
                raise ValueError(f"MATCHED_SCENE_MISMATCH:{section}")
        if no_wall.get("wall") or not wall6.get("wall"):
            raise ValueError("EXPECTED_NO_WALL_AND_WALL6_PAIR")
        actual_gap = float(wall6["wall"].get("wall_gap_m", wall6["wall"].get("initial_gap_m")))
        if abs(actual_gap - ARGS.wall_gap_m) > 1e-9:
            raise ValueError("REQUESTED_WALL_GAP_NOT_APPLIED")

        registration = dict(
            schema="SIM5090_EXPA_MINIMAL_NATIVE_PROBE_V1",
            run_id=ARGS.run_root.name,
            owner_authorization="Current Experiment A physical modeling engineering request",
            scope="Matched surface-deformable no-wall versus requested wall gap; low-speed native rigid probe; no G1, FALCON, R2-M, labels, or training",
            scenes=[dict(case="no_wall", scene_id=no_wall["scene_id"], y_m=-1.5),
                    dict(case="wall", scene_id=wall6["scene_id"], source_scene_id=wall6["source_scene_id"], wall_gap_m=actual_gap, y_m=1.5)],
            sim_dt_s=ARGS.physics_dt_s, duration_s=float(ARGS.seconds), physics_only=True,
            probe_mass_kg=1.0, probe_initial_speed_mps=ARGS.probe_speed_mps,
            probe_initial_front_gap_m=ARGS.probe_front_gap_m,
            explicit_surface_rest_offset_m=ARGS.surface_rest_offset_m,
            explicit_surface_contact_offset_m=ARGS.surface_contact_offset_m,
            mesh_columns=no_wall['geometry']['columns'],mesh_rows=no_wall['geometry']['rows'],
            physx_solver_iterations_requested=ARGS.physx_solver_iterations,
            diagnostic_hypothesis='Hold material, dimensions, wall gap and probe impulse fixed; compare mesh/time-step response without robot or policy',
            physics_revision="ENGINEERING_OFFSET_SENSITIVITY_ONLY_NOT_SHARED_MODEL_CHANGE",
            no_artificial_contact_force=True, native_collision_enabled=True,
            native_queue_used_before=checkpoint.get("native_invocations_used"),
            formal_eligibility=False, resource_preflight=before,
        )
        write_json(ARGS.run_root / "REGISTRATION.json", registration)
        write_json(ARGS.run_root / "scene_specs.json", dict(no_wall=no_wall, wall=wall6))
        LOGGER.mark("BEFORE_APP", details=registration)

        parser = argparse.ArgumentParser(add_help=False)
        AppLauncher.add_app_launcher_args(parser)
        launch_args = parser.parse_args([])
        launch_args.headless = True
        launch_args.device = "cuda:0"
        app = AppLauncher(launch_args, multi_gpu=False).app
        LOGGER.mark("AFTER_APP", details=resource_snapshot())

        import isaaclab.sim as sim_utils
        from isaaclab.sim import SimulationContext, SimulationCfg
        from isaaclab.assets import RigidObject, RigidObjectCfg
        from isaacsim.core.utils.stage import get_current_stage
        import omni.kit.app
        from pxr import Gf, UsdGeom, UsdPhysics, PhysxSchema
        from physics_scene_builder import array, create_scene, read_wall_geometry

        torch.manual_seed(509041)
        np.random.seed(509041)
        random.seed(509041)
        sim = SimulationContext(SimulationCfg(dt=ARGS.physics_dt_s, render_interval=4, device="cuda:0"))
        ground = sim_utils.CuboidCfg(size=(8., 8., .10), collision_props=
                                     sim_utils.CollisionPropertiesCfg(contact_offset=.005, rest_offset=0.))
        ground.func("/World/defaultGroundPlane", ground, translation=(0., 0., -.05))
        stage = get_current_stage()
        UsdGeom.SetStageMetersPerUnit(stage, 1.)
        for prim in stage.Traverse():
            if prim.IsA(UsdPhysics.Scene):
                scene = UsdPhysics.Scene(prim)
                scene.CreateGravityDirectionAttr().Set(Gf.Vec3f(0, 0, -1))
                scene.CreateGravityMagnitudeAttr().Set(9.81)
        np.random.seed(509041)
        random.seed(509041)
        bundle_no = create_scene(stage, no_wall, prim_root="/World/NoWall")
        np.random.seed(509041)
        random.seed(509041)
        bundle_wall = create_scene(stage, wall6, prim_root="/World/Wall")
        if ARGS.surface_rest_offset_m is not None:
            for bundle in (bundle_no, bundle_wall):
                for info in bundle.infos:
                    api = PhysxSchema.PhysxCollisionAPI.Apply(stage.GetPrimAtPath(info.prim_path))
                    api.CreateRestOffsetAttr(ARGS.surface_rest_offset_m)
                    api.CreateContactOffsetAttr(ARGS.surface_contact_offset_m)
        parameters = []
        for prim in stage.Traverse():
            schemas = list(prim.GetAppliedSchemas())
            if not any(s in str(schemas) for s in ("Deformable", "Collision", "Material", "Scene", "Attachment")):
                continue
            attrs = {}
            for attr in prim.GetAttributes():
                if attr.GetName().startswith(("physics:", "physx", "omniphysics:")):
                    value = attr.Get()
                    attrs[attr.GetName()] = dict(value=str(value), authored=attr.HasAuthoredValueOpinion())
            if prim.HasAPI(UsdPhysics.CollisionAPI):
                api = PhysxSchema.PhysxCollisionAPI(prim)
                for key, attr in (("contact_offset", api.GetContactOffsetAttr()),
                                  ("rest_offset", api.GetRestOffsetAttr())):
                    attrs["schema_readback/" + key] = dict(
                        value=str(attr.Get()), authored=attr.HasAuthoredValueOpinion(),
                        api_applied=prim.HasAPI(PhysxSchema.PhysxCollisionAPI))
            parameters.append(dict(path=str(prim.GetPath()), schemas=schemas, attributes=attrs))
        write_json(ARGS.run_root / "NATIVE_PARAMETER_READBACK.json", parameters)
        probe_cfg = sim_utils.CuboidCfg(
            size=(.08, .08, .08),
            mass_props=sim_utils.MassPropertiesCfg(mass=1.0),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=True,
                                                          max_depenetration_velocity=.5),
            collision_props=sim_utils.CollisionPropertiesCfg(contact_offset=.005, rest_offset=0.))
        x0 = float(no_wall["geometry"]["center_x_m"]) - .04 - ARGS.probe_front_gap_m
        probes = [
            RigidObject(RigidObjectCfg(prim_path="/World/ProbeNoWall", spawn=probe_cfg,
                                       init_state=RigidObjectCfg.InitialStateCfg(pos=(x0, -1.5, 1.0)))),
            RigidObject(RigidObjectCfg(prim_path="/World/ProbeWall6", spawn=probe_cfg,
                                       init_state=RigidObjectCfg.InitialStateCfg(pos=(x0, 1.5, 1.0)))),
        ]
        LOGGER.mark("AFTER_SCENE", details={"scene_count": 2, "native_probe_count": len(probes)})
        physics_ticks = []
        sim.add_physics_callback("engineering_tick_audit", lambda dt: physics_ticks.append(float(dt)))
        sim.reset()
        reset_physics_ticks = len(physics_ticks)
        LOGGER.mark("AFTER_RESET", details={"physics_dt_s": ARGS.physics_dt_s})
        omni.kit.app.get_app().get_extension_manager().set_extension_enabled_immediate(
            "isaacsim.core.experimental.prims", True)
        deform_no = bundle_no.make_deformable()
        deform_wall = bundle_wall.make_deformable()
        for probe in probes:
            probe.reset()
            probe.update(ARGS.physics_dt_s)
            velocity = torch.tensor([[ARGS.probe_speed_mps, 0, 0, 0, 0, 0]], dtype=torch.float32, device=sim.device)
            probe.write_root_velocity_to_sim(velocity)

        initial_no = array(deform_no.get_nodal_positions()[0])[0].copy()
        initial_wall = array(deform_wall.get_nodal_positions()[0])[0].copy()
        initial_no_velocity = array(deform_no.get_nodal_velocities())[0].copy()
        initial_wall_velocity = array(deform_wall.get_nodal_velocities())[0].copy()
        rest_no = np.asarray(bundle_no.aggregate_info.rest_points, dtype=float)
        rest_wall = np.asarray(bundle_wall.aggregate_info.rest_points, dtype=float)
        rest_no_local = rest_no - np.array([0., -1.5, 0.])
        rest_wall_local = rest_wall - np.array([0., 1.5, 0.])
        rest_delta = float(np.max(np.abs(rest_no_local - rest_wall_local)))
        initial_no_local = initial_no - np.array([0., -1.5, 0.])
        initial_wall_local = initial_wall - np.array([0., 1.5, 0.])
        initial_mesh_delta = float(np.max(np.abs(initial_no_local - initial_wall_local)))
        np.savez_compressed(
            ARGS.run_root / "native_initial_states.npz",
            no_wall_nodes=initial_no, wall6_nodes=initial_wall,
            no_wall_node_velocity=initial_no_velocity,
            wall6_node_velocity=initial_wall_velocity,
            no_wall_rest_points=rest_no,
            wall6_rest_points=rest_wall,
        )
        if ARGS.run_root.joinpath("scene.usd").exists():
            raise FileExistsError("NATIVE_SCENE_EXPORT_ALREADY_EXISTS")
        stage.GetRootLayer().Export(str(ARGS.run_root / "scene.usd"))

        def sample(t, step):
            record = {"step": step, "time_s": t}
            for name, bundle, deform, probe in (
                ("no_wall", bundle_no, deform_no, probes[0]),
                ("wall", bundle_wall, deform_wall, probes[1]),
            ):
                positions = array(deform.get_nodal_positions()[0])[0].astype(float)
                velocities = array(deform.get_nodal_velocities())[0].astype(float)
                probe_pos = array(probe.data.root_pos_w)[0]
                probe_vel = array(probe.data.root_lin_vel_w)[0]
                rest = np.asarray(bundle.aggregate_info.rest_points, dtype=float)
                edges = np.asarray(bundle.edges, dtype=int)
                rest_len = np.linalg.norm(rest[edges[:, 0]] - rest[edges[:, 1]], axis=1)
                cur_len = np.linalg.norm(positions[edges[:, 0]] - positions[edges[:, 1]], axis=1)
                strain = cur_len / np.maximum(rest_len, 1e-9)
                top_drift, anchor_drift = bundle.constraint_drifts(positions, rest)
                record.update({
                    f"{name}_probe_x_m": float(probe_pos[0]),
                    f"{name}_probe_vx_mps": float(probe_vel[0]),
                    f"{name}_probe_front_to_nominal_plane_m": float(no_wall["geometry"]["center_x_m"] - (probe_pos[0] + .04)),
                    f"{name}_cloth_max_x_m": float(positions[:, 0].max()),
                    f"{name}_cloth_max_node_speed_mps": float(np.linalg.norm(velocities, axis=1).max()),
                    f"{name}_cloth_max_displacement_m": float(np.linalg.norm(positions - rest, axis=1).max()),
                    f"{name}_cloth_to_wall_surface_gap_m": None if not bundle.evaluation_metadata.get("wall") else float(bundle.evaluation_metadata["wall"]["collider_front_x_m"] - positions[:, 0].max()),
                    f"{name}_max_neighbor_stretch": float(strain.max()),
                    f"{name}_max_attachment_drift_m": float(max(top_drift, anchor_drift)),
                })
            rows.append(record)

        initial_speed = dict(
            no_wall=float(np.linalg.norm(array(deform_no.get_nodal_velocities())[0], axis=1).max()),
            wall=float(np.linalg.norm(array(deform_wall.get_nodal_velocities())[0], axis=1).max()),
        )
        count = int(round(float(ARGS.seconds) / ARGS.physics_dt_s))
        for step in range(count + 1):
            sample(step * ARGS.physics_dt_s, step)
            if step == count:
                break
            sim.step(render=False)
            for probe in probes:
                probe.update(ARGS.physics_dt_s)
            if step == 0:
                LOGGER.mark("FIRST_PHYSICS_STEP", details={"step": 1, "time_s": ARGS.physics_dt_s})
            if step % 100 == 0:
                current = resource_snapshot()
                if resources_exceeded(current):
                    raise RuntimeError("GLOBAL_RESOURCE_LIMIT")
                LOGGER.heartbeat(progress=step / count, details=dict(step=step, resources=current))

        fields = list(rows[0])
        with (ARGS.run_root / "paired_probe_telemetry.csv").open("x", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        final = rows[-1]
        wall_readback = read_wall_geometry(stage, bundle_wall.evaluation_metadata["wall"]["prim_path"])
        positions_no = array(deform_no.get_nodal_positions()[0])[0]
        positions_wall = array(deform_wall.get_nodal_positions()[0])[0]
        summary = dict(
            schema="SIM5090_EXPA_MINIMAL_NATIVE_PROBE_RESULT_V1",
            status="COMPLETED_NATIVE_PHYSX_DIAGNOSTIC",
            native_steps=count, physics_dt_s=ARGS.physics_dt_s, sampling_hz=1/ARGS.physics_dt_s,
            reset_physics_callback_count=reset_physics_ticks,
            total_physics_callback_count=len(physics_ticks),
            time_origin="First sample is post reset/activation, before explicit diagnostic stepping; not authored rest state",
            robot_instantiated=False, falcon_loaded=False, r2m_loaded=False,
            formal_labels_created=False, formal_eligible=False,
            native_collision_enabled=True, artificial_external_contact_force=False,
            no_wall_initial_max_node_speed_mps=initial_speed["no_wall"],
            wall_initial_max_node_speed_mps=initial_speed["wall"],
            probe_initial_speed_mps=ARGS.probe_speed_mps, probe_mass_kg=1.0,
            no_wall_probe_final_speed_x_mps=final["no_wall_probe_vx_mps"],
            wall_probe_final_speed_x_mps=final["wall_probe_vx_mps"],
            no_wall_probe_motion_m=float(final["no_wall_probe_x_m"] - x0),
            wall_probe_motion_m=float(final["wall_probe_x_m"] - x0),
            no_wall_cloth_max_displacement_m=final["no_wall_cloth_max_displacement_m"],
            wall_cloth_max_displacement_m=final["wall_cloth_max_displacement_m"],
            no_wall_cloth_final_positions_sha256=__import__("hashlib").sha256(np.ascontiguousarray(positions_no).tobytes()).hexdigest(),
            wall_cloth_final_positions_sha256=__import__("hashlib").sha256(np.ascontiguousarray(positions_wall).tobytes()).hexdigest(),
            wall_native_usd_readback=wall_readback,
            wall_builder= bundle_wall.evaluation_metadata["wall"],
            initial_mesh_positions_max_abs_delta_m=initial_mesh_delta,
            initial_mesh_positions_identical=bool(initial_mesh_delta <= 5e-6),
            builder_rest_points_max_abs_delta_m=rest_delta,
            builder_rest_points_identical=bool(rest_delta <= 1e-9),
            no_wall_initial_activation_max_displacement_m=float(np.linalg.norm(initial_no - rest_no, axis=1).max()),
            wall_initial_activation_max_displacement_m=float(np.linalg.norm(initial_wall - rest_wall, axis=1).max()),
            contact_callback_interpretation="No deformable contact callback required or claimed; response assessed from Native geometry and dynamics.",
            result_scope="Engineering smoke only; not an R2-M label, model score, calibrated material, or formal wall-distance generalization result.",
            resource_after=resource_snapshot(),
        )
        write_json(ARGS.run_root / "SUMMARY.json", summary)
        LOGGER.finalize(status="PASS", details={"scope": "engineering smoke only"})
        print("MINIMAL_NATIVE_RESULT", json.dumps(summary, ensure_ascii=False), flush=True)
    except Exception as exc:
        write_json(ARGS.run_root / "FAILURE.json", dict(error=f"{type(exc).__name__}: {exc}", rows=len(rows)))
        LOGGER.finalize(status="FAIL", details=dict(error=f"{type(exc).__name__}: {exc}", rows=len(rows)))
        raise
    finally:
        if sim is not None:
            sim._disable_app_control_on_stop_handle = True
        if app is not None:
            app.close()
        for handle in reversed(locks):
            handle.close()


if __name__ == "__main__":
    main()
