"""Render actual V5 same-tick states; no new physics or invented predictions."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys
import time
import traceback

import numpy as np

from run_sim5090_v1 import AUTHORIZATION, ROOT, read, sha, write

V3_OUTPUT = ROOT / "outputs/round4070_comprehensive_traversability/sim5090_v3"


def evaluation_caption(summary, step, last_step):
    events = summary.get("motion_phase_events", [])
    visible = [event for event in events if event.get("control_step", 0) <= step]
    terminal = [event["control_step"] for event in events
                if event.get("phase") in ("GOAL_REACHED", "V4_TERMINATED")]
    terminal_step = min(terminal) if terminal else last_step
    if step < terminal_step:
        reason = visible[-1].get("reason", "RECORDED_STATE") if visible else "RECORDED_STATE"
        return "Outcome pending | no trained V3 model prediction", "Recorded event=" + reason
    return (f'POSTHOC reference={summary.get("reference_outcome_pending_independent_audit")} | see independent audit',
            f'POSTHOC final={summary.get("status", "DIAGNOSTIC")} | stop={summary.get("coordinated_stop_reason", "none")}')


def capture(args, app):
    import cv2
    import omni.replicator.core as rep
    import omni.timeline
    import omni.kit.app
    omni.kit.app.get_app().get_extension_manager().set_extension_enabled_immediate("isaacsim.sensors.camera", True)
    from isaacsim.core.utils.stage import open_stage, get_current_stage
    from pxr import Gf, Usd, UsdGeom, UsdLux, UsdShade, Sdf

    source = Path(args.source).resolve()
    out = Path(args.output).resolve()
    summary = read(source / "summary.json")
    usd_path = source / ("g1_safety_scene.usd" if args.g1 else "scene.usd")
    initial_usd_sha = sha(usd_path)
    if not args.g1 and not summary.get("usd_saved_and_reopened"):
        raise RuntimeError("Source run has no verified native USD")
    if not args.g1 and initial_usd_sha != summary["usd_sha256"]:
        raise RuntimeError("Source USD hash mismatch")
    if not open_stage(str(usd_path)):
        raise RuntimeError("Native USD could not be opened")
    timeline = omni.timeline.get_timeline_interface()
    timeline.pause()
    before = timeline.get_current_time()
    stage = get_current_stage()
    binding = None
    scene_recording = None
    scene_path = source / 'synchronized_scene_rigid_diagnostic.npz'
    scene_sha = sha(scene_path) if scene_path.exists() else None
    scene_actor_paths = []
    if args.g1:
        from sim5090_scene_recording_v2 import moving_paths, require_same_tick_replay
        binding_text = stage.GetPrimAtPath('/World/Bimanual').GetCustomDataByKey('round4070BundleMetadataJson')
        binding = __import__('json').loads(binding_text) if binding_text else {}
        scene_actor_paths = moving_paths(binding)
        if scene_actor_paths:
            if args.followup or not scene_path.exists():
                raise RuntimeError('DYNAMIC_SUPPORT_REPLAY_STATE_MISSING: original same-tick actor history required')
            with np.load(scene_path, allow_pickle=False) as raw:
                scene_recording = {key: raw[key] for key in raw.files}
    cloth_snapshots = None
    cloth_path = source / ("followup_synchronized_cloth.npz" if args.followup else "synchronized_cloth_diagnostic.npz")
    cloth_sha = sha(cloth_path) if args.g1 and cloth_path.exists() else None
    if args.g1 and cloth_path.exists():
        binding = __import__("json").loads(stage.GetPrimAtPath("/World/Bimanual").GetCustomDataByKey("round4070BundleMetadataJson"))
        if (binding.get("dynamic_body_paths") or binding.get("door")) and scene_recording is None:
            raise RuntimeError(
                "DYNAMIC_SUPPORT_REPLAY_STATE_MISSING: this recorded robot/cloth replay has no "
                "same-tick moving support or door poses. Preserve the physics evidence; do not "
                "render frozen supports as the original moving scene.")
        with np.load(cloth_path, allow_pickle=False) as raw:
            cloth_snapshots = {k:raw[k] for k in ('step','positions')}
    light = UsdLux.DomeLight.Define(stage, "/World/DiagnosticLight")
    light.CreateIntensityAttr(1600.)
    if args.g1:
        snapshots_path = source / ("followup_synchronized_bilateral.npz" if args.followup else "synchronized_bilateral_diagnostic.npz")
        with np.load(snapshots_path, allow_pickle=False) as raw:
            snapshots = {k:raw[k] for k in ('q','step','body_pos','body_quat','physics_time_s','root') if k in raw.files}
        names = read(source / "asset_evidence.json")["body_names"]
        def material(name, color, opacity):
            result = UsdShade.Material.Define(stage, "/World/DiagnosticMaterials/" + name)
            shader = UsdShade.Shader.Define(stage, str(result.GetPath()) + "/Surface")
            shader.CreateIdAttr("UsdPreviewSurface")
            shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
            shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(.45)
            shader.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(opacity)
            result.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
            return result
        robot_material = material("Robot", (.25, .31, .35), 1.)
        hand_material = material("Hands", (.9, .3, .08), 1.)
        cloth_material = material("Cloth", (.1, .65, .8), 1.)
        wire_material = material("ClothWire", (.02, .45, .7), 1.)
        obstacle_material = material("Obstacle", (.15, .65, .4), .12)
        obstacle_wire_material = material("ObstacleWire", (.05, .5, .18), 1.)
        def curves(path, points, count, mat, width=.003):
            result = UsdGeom.BasisCurves.Define(stage, path)
            result.CreateTypeAttr(UsdGeom.Tokens.linear)
            result.CreateWrapAttr(UsdGeom.Tokens.nonperiodic)
            result.CreateCurveVertexCountsAttr([2]*count)
            result.CreateWidthsAttr([width])
            result.SetWidthsInterpolation(UsdGeom.Tokens.constant)
            result.CreatePointsAttr(points)
            UsdShade.MaterialBindingAPI.Apply(result.GetPrim()).Bind(mat)
            return result
        for path in ("/World/SafetyObstacle","/World/Bimanual/RigidBarrier"):
            obstacle = stage.GetPrimAtPath(path)
            if obstacle:
                UsdShade.MaterialBindingAPI.Apply(obstacle).Bind(obstacle_material, bindingStrength=UsdShade.Tokens.strongerThanDescendants)
                box = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_]).ComputeWorldBound(obstacle).ComputeAlignedRange()
                low, high = np.array(box.GetMin()), np.array(box.GetMax())
                corners = np.array([[high[j] if i & (1 << j) else low[j] for j in range(3)] for i in range(8)])
                edges = [(i,i^(1<<j)) for i in range(8) for j in range(3) if not i & (1<<j)]
                curves(path+'_DiagnosticBounds', [Gf.Vec3f(*map(float,p)) for p in corners[np.array(edges).ravel()]],
                    len(edges), obstacle_wire_material, .004)
        body_transforms = []
        for name in names:
            prim = stage.GetPrimAtPath("/World/envs/env_0/Robot/" + name)
            if not prim:
                raise RuntimeError("G1 replay body missing: " + name)
            xf = UsdGeom.Xformable(prim)
            UsdShade.MaterialBindingAPI.Apply(prim).Bind(hand_material if name.endswith("rubber_hand") else robot_material,
                bindingStrength=UsdShade.Tokens.strongerThanDescendants)
            xf.ClearXformOpOrder()
            body_transforms.append((prim, xf.AddTransformOp(opSuffix="diagnosticReplay")))
        selected = np.arange(0, len(snapshots["q"]), 20)
        source_times = snapshots["physics_time_s"].reshape(-1)
        selected = selected[(source_times[selected] >= args.start_time_s)
            & (source_times[selected] <= args.end_time_s)]
        if not len(selected):
            raise ValueError("No exact source samples in requested video time range")
        if summary.get('schema')=='round4070-g.sim5090.g1-natural.v5' and 'root' in snapshots:
            roots = snapshots["root"][:, :3]
            corridor_center_x = float((roots[:, 0].min()+roots[:, 0].max())/2.)
            surface_x = float(summary["initial_surface_plane_x_m"])
            views = {"front": ((surface_x+2.5, -.2, 1.6), (surface_x, 0., 1.0)),
                     "side": ((corridor_center_x, -3.5, 1.6), (corridor_center_x, 0., 1.0)),
                     "hand_closeup": ((surface_x-.7, -1.2, 1.65), (surface_x, 0., 1.0))}
        else:
            views = {"front": ((3.2, 0., 1.15), (.35, 0., .72)),
                     "side": ((.3, -3.2, 1.15), (.3, 0., .72)),
                     "hand_closeup": ((.95, -.8, 1.12), (.33, 0., .85))}
    else:
        binding = __import__("json").loads(stage.GetPrimAtPath("/World/Bimanual").GetCustomDataByKey("round4070BundleMetadataJson"))
        snapshots_path = source / "physics_snapshots.npz"
        snapshots = np.load(snapshots_path, allow_pickle=False)
        poses = snapshots["probe_time_pose"]
        nodes = snapshots["positions"]
        selected = np.flatnonzero((poses[:, 0] >= 5.) & (poses[:, 0] <= 20.))
        plan_path = ROOT / "research/round4070_comprehensive_traversability/bimanual_v1_assets/dynamic_scene_plans" / (summary["scene_id"] + ".json")
        asset_path = ROOT / str(read(plan_path)["source_scene_asset"]).replace("\\", "/")
        x = float(read(asset_path)["scene_config"]["geometry"]["center_x_m"])
        target = (x, 0., 1.)
        views = {"front": ((x - 3., 0., 1.25), target),
                 "side": ((x - .5, -3., 1.25), target),
                 "probe_closeup": ((x - .55, -.55, 1.1), (x, 0., .95))}
    cameras = {}
    camera_transforms = {}
    writers = {}
    stats = {}
    for name, (eye, look) in views.items():
        path = "/World/DiagnosticCamera_" + name
        camera = UsdGeom.Camera.Define(stage, path)
        camera.CreateFocalLengthAttr(18. if name == "side" and args.g1 else
                                     24. if name == "hand_closeup" or not args.g1 else 20.)
        camera.CreateClippingRangeAttr(Gf.Vec2f(.01, 100.))
        matrix = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*look), Gf.Vec3d(0, 0, 1)).GetInverse()
        camera_transform = UsdGeom.Xformable(camera).AddTransformOp()
        camera_transform.Set(matrix)
        camera_transforms[name] = camera_transform
        product = rep.create.render_product(path, (1280, 720))
        annotator = rep.AnnotatorRegistry.get_annotator("rgb")
        annotator.attach([product])
        cameras[name] = annotator
        writer = cv2.VideoWriter(str(out / (name + ".mp4")), cv2.VideoWriter_fourcc(*"mp4v"), 10., (1280, 720))
        if not writer.isOpened():
            raise RuntimeError("MP4 encoder failed: " + name)
        writers[name] = writer
        stats[name] = {"frames_written": 0, "black_frames": 0, "minimum_std": 255.}
    mesh_rows = []
    cloth_wires = []
    if not args.g1:
        proxy = UsdGeom.Cube.Define(stage, "/World/DiagnosticProbeReplay")
        proxy.CreateSizeAttr(.12)
        proxy.CreateDisplayColorAttr([(1., .3, .1)])
        probe_translate = proxy.AddTranslateOp()
        probe_orient = proxy.AddOrientOp()
    if binding is not None:
        offset = 0
        for info in binding["infos"]:
            mesh = UsdGeom.Mesh(stage.GetPrimAtPath(info["prim_path"]))
            mesh.CreateDisplayColorAttr([(.1, .65, .8)])
            mesh.CreateDoubleSidedAttr(True)
            if args.g1:
                # Render a visual-only copy of the recorded topology. Experimental
                # PhysX deformable prims can be invisible to RTX when paused.
                original = mesh
                mesh = UsdGeom.Mesh.Define(stage, '/World/DiagnosticClothSurface_'+str(len(mesh_rows)))
                mesh.CreateFaceVertexCountsAttr(original.GetFaceVertexCountsAttr().Get())
                mesh.CreateFaceVertexIndicesAttr(original.GetFaceVertexIndicesAttr().Get())
                mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
                mesh.CreateDoubleSidedAttr(True)
                mesh.CreatePurposeAttr(UsdGeom.Tokens.default_)
                original.MakeInvisible()
                UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(cloth_material,
                    bindingStrength=UsdShade.Tokens.strongerThanDescendants)
                faces = np.array(mesh.GetFaceVertexIndicesAttr().Get(), int).reshape(-1, 3)
                edges = np.sort(np.vstack([faces[:,[0,1]],faces[:,[1,2]],faces[:,[2,0]]]), axis=1)
                edges, counts = np.unique(edges, axis=0, return_counts=True)
                edges = edges[(counts==1)|(np.arange(len(edges))%6==0)]
                wire = curves('/World/DiagnosticClothWire_'+str(len(cloth_wires)),
                    [Gf.Vec3f(0,0,0)]*(2*len(edges)),len(edges),wire_material)
                cloth_wires.append((wire,offset,edges))
            inverse = np.linalg.inv(np.asarray(UsdGeom.XformCache().GetLocalToWorldTransform(mesh.GetPrim()), float).T)
            count = len(info["rest_points"])
            mesh_rows.append((mesh, offset, count, inverse))
            offset += count
    scene_transforms = []
    scene_frame_ids = None
    if scene_actor_paths:
        scene_frame_ids = require_same_tick_replay(scene_recording, scene_actor_paths,
            snapshots['step'][selected], snapshots['physics_time_s'][selected])
        for path in scene_actor_paths:
            prim = stage.GetPrimAtPath(path)
            if not prim or not prim.IsA(UsdGeom.Xformable):
                raise RuntimeError('Moving scene prim missing from source USD: '+path)
            xform = UsdGeom.Xformable(prim)
            xform.ClearXformOpOrder()
            scene_transforms.append((prim, xform.AddTransformOp()))
    step_rows = read(source / "steps.json") if args.g1 and (source / "steps.json").exists() else []
    step_by_id = {int(row["step"]): row for row in step_rows}
    for _ in range(10):
        app.update()
    started = time.monotonic()
    resources = []
    try:
        for frame_number, index in enumerate(selected):
            if (index - selected[0]) % 10 == 0:
                import psutil
                from run_sim5090_v1 import gpu_memory
                sample = {"source_index": int(index), "gpu_mib": gpu_memory(),
                          "available_ram_mib": psutil.virtual_memory().available / 1024**2,
                          "rss_mib": psutil.Process().memory_info().rss / 1024**2}
                resources.append(sample)
                if sample["gpu_mib"] >= 24576 or sample["available_ram_mib"] < 4096 or sample["rss_mib"] >= 36864 or time.monotonic() - started > args.render_time_limit_s:
                    raise RuntimeError("Video resource or time limit")
            if args.g1 and cloth_snapshots is not None:
                cloth_index = int(np.searchsorted(cloth_snapshots["step"], snapshots["step"][index]))
                if cloth_index >= len(cloth_snapshots["step"]) or cloth_snapshots["step"][cloth_index] != snapshots["step"][index]:
                    raise RuntimeError("No same-tick frozen cloth state for replay frame")
                frame_nodes = cloth_snapshots["positions"][cloth_index]
            elif not args.g1:
                frame_nodes = nodes[index]
            if scene_frame_ids is not None:
                for actor_index, (prim, operation) in enumerate(scene_transforms):
                    pose = scene_recording['pose_world_xyz_wxyz'][scene_frame_ids[frame_number], actor_index]
                    q = pose[3:] / np.linalg.norm(pose[3:])
                    world = Gf.Matrix4d().SetRotate(Gf.Quatd(float(q[0]), Gf.Vec3d(*map(float, q[1:]))))
                    world.SetTranslateOnly(Gf.Vec3d(*map(float, pose[:3])))
                    parent = UsdGeom.XformCache().GetLocalToWorldTransform(prim.GetParent())
                    operation.Set(world * parent.GetInverse())
            for mesh, offset, count, inverse in mesh_rows:
                local = (np.c_[frame_nodes[offset:offset + count], np.ones(count)] @ inverse.T)[:, :3]
                mesh.GetPointsAttr().Set([Gf.Vec3f(*map(float, point)) for point in local])
            for wire, offset, edges in cloth_wires:
                wire.GetPointsAttr().Set([Gf.Vec3f(*map(float,point)) for point in frame_nodes[offset+edges.ravel()]])
            if args.g1:
                for body_index, (prim, operation) in enumerate(body_transforms):
                    q = snapshots["body_quat"][index, body_index]
                    position = snapshots["body_pos"][index, body_index]
                    world = Gf.Matrix4d().SetRotate(Gf.Quatd(float(q[0]), Gf.Vec3d(*map(float, q[1:]))))
                    world.SetTranslateOnly(Gf.Vec3d(*map(float, position)))
                    parent = UsdGeom.XformCache().GetLocalToWorldTransform(prim.GetParent())
                    operation.Set(world * parent.GetInverse())
                hand_indices = [names.index(side+'_rubber_hand') for side in ('left','right')]
                target = snapshots['body_pos'][index,hand_indices].mean(axis=0)
                eye = target+np.asarray([-.45,-.75,.30])
                camera_transforms['hand_closeup'].Set(Gf.Matrix4d().SetLookAt(
                    Gf.Vec3d(*map(float,eye)),Gf.Vec3d(*map(float,target)),Gf.Vec3d(0,0,1)).GetInverse())
                if summary.get("motion_profile_id") == "SIM5090_G1_NATURAL_CONTINUOUS_EXPLORATION_V4":
                    base = snapshots['root'][index, :3]
                    focus = np.asarray([base[0]+.20, base[1], .95])
                    for view_name, displacement in (("side", (-.85, -3.5, .60)),
                                                      ("front", (2.7, -.2, .65))):
                        view_eye = focus + np.asarray(displacement)
                        camera_transforms[view_name].Set(Gf.Matrix4d().SetLookAt(
                            Gf.Vec3d(*map(float,view_eye)), Gf.Vec3d(*map(float,focus)),
                            Gf.Vec3d(0,0,1)).GetInverse())
            else:
                probe_translate.Set(Gf.Vec3d(*map(float, poses[index, 1:4])))
                probe_orient.Set(Gf.Quatf(float(poses[index, 4]), Gf.Vec3f(*map(float, poses[index, 5:8]))))
            # Render updates with a paused timeline avoid the orchestrator's
            # zero-delta frame scheduling loop in this Kit build.
            for _ in range(3):
                app.update()
            frames = {}
            for name, annotator in cameras.items():
                rgb = annotator.get_data()
                if rgb is not None and rgb.ndim == 3 and rgb.shape[2] == 4:
                    rgb = rgb[:, :, :3]
                if rgb is None or rgb.shape != (720, 1280, 3) or not np.isfinite(rgb).all():
                    raise RuntimeError(f"Missing RGB frame {name} at source index {index}")
                rgb = np.asarray(rgb)
                if rgb.dtype != np.uint8:
                    rgb = np.clip(rgb * (255. if rgb.max() <= 1. else 1.), 0., 255.).astype(np.uint8)
                rgb = np.ascontiguousarray(rgb).copy()
                raw_thumbnail = rgb[::8, ::8]
                if (float(np.mean(np.max(raw_thumbnail, axis=2) <= 2)) > .98
                        or float(raw_thumbnail.std()) < .5):
                    raise RuntimeError(f"Black or constant raw RGB {name} at source index {index}")
                if args.g1:
                    step_id = int(snapshots["step"][index])
                    row = step_by_id.get(step_id, {})
                    hands = [names.index("left_rubber_hand"), names.index("right_rubber_hand")]
                    positions = snapshots["body_pos"][index, hands]
                    timestamp = float(snapshots["physics_time_s"][index])
                    evaluation, recorded_event = evaluation_caption(summary, step_id, int(snapshots["step"][-1]))
                    hud = [f'{summary.get("scene_id", "scene")} | t={timestamp:.2f}s | {row.get("phase", "RECORDED_STATE")} ',
                           f'L FK x={positions[0,0]:.3f} y={positions[0,1]:.3f} z={positions[0,2]:.3f} m',
                           f'R FK x={positions[1,0]:.3f} y={positions[1,1]:.3f} z={positions[1,2]:.3f} m',
                           evaluation,
                           f'{source.name}',
                           recorded_event]
                    cv2.rectangle(rgb, (12, 8), (1268, 182), (20, 25, 30), -1)
                    for line_no, line in enumerate(hud):
                        cv2.putText(rgb, line, (24, 32+line_no*28), cv2.FONT_HERSHEY_SIMPLEX,
                                    .52 if line_no >= 4 else .65, (255, 255, 255), 1, cv2.LINE_AA)
                thumbnail = rgb[::8, ::8]
                black = float(np.mean(np.max(thumbnail, axis=2) <= 2)) > .98
                if black or float(thumbnail.std()) < .5:
                    raise RuntimeError(f"Black or constant RGB {name} at source index {index}")
                frames[name] = np.ascontiguousarray(rgb).copy()
            for name, rgb in frames.items():
                if stats[name]["frames_written"] == 0:
                    cv2.imwrite(str(out / (name + "_first.png")), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
                writers[name].write(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
                stats[name]["frames_written"] += 1
                stats[name]["minimum_std"] = min(stats[name]["minimum_std"], float(rgb[::8, ::8].std()))
            if (index - selected[0]) % 25 == 0:
                print(f"RGB_CAPTURE source_index={index} frames={stats['front']['frames_written']}", flush=True)
    finally:
        for writer in writers.values():
            writer.release()
    for name in cameras:
        import subprocess
        encoded = out / (name + '_h264.mp4')
        subprocess.run(['ffmpeg', '-nostdin', '-v', 'error', '-i', str(out/(name+'.mp4')),
            '-an', '-c:v', 'libx264', '-preset', 'fast', '-crf', '18', '-pix_fmt', 'yuv420p',
            '-fps_mode', 'passthrough', '-movflags', '+faststart', str(encoded)], check=True, timeout=120)
        encoded.replace(out/(name+'.mp4'))
        reader = cv2.VideoCapture(str(out / (name + ".mp4")))
        count = 0
        black = 0
        while True:
            ok, frame = reader.read()
            if not ok or frame is None:
                break
            count += 1
            thumbnail = frame[::8, ::8]
            black += int(float(np.mean(np.max(thumbnail, axis=2) <= 2)) > .98)
        reader.release()
        stats[name].update(decoded_frames=count, decoded_black_frames=black,
                           pass_decode=count == len(selected) and count > 0 and black == 0,
                           mp4_sha256=sha(out / (name + ".mp4")))
    report = {"schema": "round4070-g.sim5090.video-replay.v4", "owner_authorization": summary.get('owner_authorization', AUTHORIZATION),
        "status": "PASS" if all(s["pass_decode"] for s in stats.values()) else "FAIL",
        "views": stats, "source_run": source.name, "source_usd_sha256": initial_usd_sha,
        "source_usd_unchanged": sha(usd_path) == initial_usd_sha,
        "source_snapshots_sha256": sha(snapshots_path), "source_indices": selected.tolist(),
        "synchronized_cloth_replayed": cloth_snapshots is not None,
        "cloth_snapshots_sha256": cloth_sha,
        "cloth_snapshots_unchanged": sha(cloth_path) == cloth_sha if cloth_sha else None,
        "moving_scene_paths": scene_actor_paths,
        "moving_scene_snapshots_sha256": scene_sha,
        "moving_scene_same_tick_replayed": scene_recording is not None,
        "moving_scene_source_unchanged": sha(scene_path) == scene_sha if scene_sha else None,
        "recorded_phase": "candidate_followup" if args.followup else "recorded_source_phases",
        "annotation_revision": "SIM5090_CAUSAL_DISPLAY_UNTIL_TERMINAL_V1",
        "future_route_stop_and_final_status_hidden_before_terminal": True,
        "requested_time_range_s": [args.start_time_s, args.end_time_s],
        "actual_source_physics_times_s": snapshots["physics_time_s"][selected].tolist() if args.g1 and "physics_time_s" in snapshots else None,
        "fps": 10, "source_temporal_stride_steps": 20, "resolution": [1280, 720], "physics_steps_called": 0,
        "codec": "H.264/yuv420p, original 10Hz source samples, no interpolation",
        "render_time_limit_s": args.render_time_limit_s,
        "timeline_time_before": before, "timeline_time_after": timeline.get_current_time(),
        "resource_samples": resources, "source_sha256": sha(out / Path(__file__).name),
        "display_only_adaptations": "G1 gray body, orange hands, visual-only triangular surface copy with original topology and recorded world nodes plus sampled actual edges, native obstacle bounding-box edges and hand-following closeup camera; display copies have no physics API; saved source USD untouched" if args.g1 else "Probe and cloth diagnostic colors",
        "scope": "Recorded G1 body poses and same-tick cloth nodal states sampled at 10Hz; timestamps are source samples with no interpolation and no new physics/evaluation steps" if args.g1 else "Diagnostic native USD replay of recorded 10Hz snapshots; probe closeup, no G1 hands in this scene. Not a new physics or evaluation run."}
    if scene_sha and sha(scene_path) != scene_sha:
        report['status'] = 'FAIL_SOURCE_SCENE_HISTORY_CHANGED'
    if timeline.get_current_time() != before:
        report["status"] = "FAIL_TIMELINE_ADVANCED"
    write(out / "video_quality.json", report)
    print(report, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--g1", action="store_true")
    parser.add_argument("--followup", action="store_true")
    parser.add_argument("--start-time-s", type=float, default=0.)
    parser.add_argument("--end-time-s", type=float, default=1.e6)
    parser.add_argument("--render-time-limit-s", type=float, default=300.)
    args = parser.parse_args()
    if not 60. <= args.render_time_limit_s <= 900.:
        raise ValueError('Render budget outside the separately recorded 60-900 second range')
    if args.followup and not args.g1:
        raise ValueError('Follow-up replay requires actual G1 frozen state recordings')
    Path(args.output).mkdir(parents=True, exist_ok=False)
    import faulthandler
    trace_handle = (Path(args.output) / "python_tracebacks.log").open("w")
    faulthandler.enable(file=trace_handle, all_threads=False)
    import cv2
    import fcntl
    from run_sim5090_v1 import OUTPUT
    V3_OUTPUT.mkdir(parents=True, exist_ok=True)
    lock = (V3_OUTPUT / "campaign.lock").open("a+")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    import shutil
    shutil.copyfile(__file__, Path(args.output) / Path(__file__).name)
    shutil.copyfile(Path(__file__).with_name('sim5090_scene_recording_v2.py'),
        Path(args.output) / 'sim5090_scene_recording_v2.py')
    from isaaclab.app import AppLauncher
    app = AppLauncher(headless=True, enable_cameras=True, device="cuda:0", multi_gpu=False).app
    failed = False
    try:
        print("VIDEO_KIT_STARTED", flush=True)
        capture(args, app)
    except Exception:
        failed = True
        traceback.print_exc()
        out = Path(args.output)
        if out.is_dir():
            write(out / "video_failure.json", {"status": "FAIL", "traceback": traceback.format_exc()})
        raise
    finally:
        import threading
        watchdog = threading.Timer(15, lambda: os._exit(1 if failed else 0))
        watchdog.daemon = True
        watchdog.start()
        app.close()
        watchdog.cancel()


if __name__ == "__main__":
    main()
