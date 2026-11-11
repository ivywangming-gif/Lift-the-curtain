"""Render diagnostic RGB replay of recorded physics without stepping PhysX."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys
import time
import traceback

import numpy as np

from run_sim5090_v1 import AUTHORIZATION, ROOT, read, sha, write


def capture(args, app):
    import cv2
    import omni.replicator.core as rep
    import omni.timeline
    import omni.kit.app
    omni.kit.app.get_app().get_extension_manager().set_extension_enabled_immediate("isaacsim.sensors.camera", True)
    from isaacsim.core.utils.stage import open_stage, get_current_stage
    from pxr import Gf, UsdGeom, UsdLux, UsdShade, Sdf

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
    light = UsdLux.DomeLight.Define(stage, "/World/DiagnosticLight")
    light.CreateIntensityAttr(1600.)
    if args.g1:
        snapshots_path = source / "synchronized_bilateral_diagnostic.npz"
        snapshots = np.load(snapshots_path, allow_pickle=False)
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
        obstacle_material = material("Obstacle", (.15, .65, .4), .12)
        obstacle = stage.GetPrimAtPath("/World/SafetyObstacle")
        if obstacle:
            UsdShade.MaterialBindingAPI.Apply(obstacle).Bind(obstacle_material, bindingStrength=UsdShade.Tokens.strongerThanDescendants)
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
        views = {"front": ((2.5, 0., 1.15), (0., 0., .85)),
                 "side": ((.2, -2.5, 1.15), (0., 0., .85)),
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
    writers = {}
    stats = {}
    for name, (eye, look) in views.items():
        path = "/World/DiagnosticCamera_" + name
        camera = UsdGeom.Camera.Define(stage, path)
        camera.CreateFocalLengthAttr(24.)
        camera.CreateClippingRangeAttr(Gf.Vec2f(.01, 100.))
        matrix = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*look), Gf.Vec3d(0, 0, 1)).GetInverse()
        UsdGeom.Xformable(camera).AddTransformOp().Set(matrix)
        product = rep.create.render_product(path, (960, 720))
        annotator = rep.AnnotatorRegistry.get_annotator("rgb")
        annotator.attach([product])
        cameras[name] = annotator
        writer = cv2.VideoWriter(str(out / (name + ".mp4")), cv2.VideoWriter_fourcc(*"mp4v"), 10., (960, 720))
        if not writer.isOpened():
            raise RuntimeError("MP4 encoder failed: " + name)
        writers[name] = writer
        stats[name] = {"frames_written": 0, "black_frames": 0, "minimum_std": 255.}
    mesh_rows = []
    if not args.g1:
        proxy = UsdGeom.Cube.Define(stage, "/World/DiagnosticProbeReplay")
        proxy.CreateSizeAttr(.12)
        proxy.CreateDisplayColorAttr([(1., .3, .1)])
        probe_translate = proxy.AddTranslateOp()
        probe_orient = proxy.AddOrientOp()
        offset = 0
        for info in binding["infos"]:
            mesh = UsdGeom.Mesh(stage.GetPrimAtPath(info["prim_path"]))
            mesh.CreateDisplayColorAttr([(.1, .65, .8)])
            mesh.CreateDoubleSidedAttr(True)
            inverse = np.linalg.inv(np.asarray(UsdGeom.XformCache().GetLocalToWorldTransform(mesh.GetPrim()), float).T)
            count = len(info["rest_points"])
            mesh_rows.append((mesh, offset, count, inverse))
            offset += count
    for _ in range(10):
        app.update()
    started = time.monotonic()
    resources = []
    try:
        for index in selected:
            if (index - selected[0]) % 10 == 0:
                import psutil
                from run_sim5090_v1 import gpu_memory
                sample = {"source_index": int(index), "gpu_mib": gpu_memory(),
                          "available_ram_mib": psutil.virtual_memory().available / 1024**2,
                          "rss_mib": psutil.Process().memory_info().rss / 1024**2}
                resources.append(sample)
                if sample["gpu_mib"] >= 24576 or sample["available_ram_mib"] < 4096 or sample["rss_mib"] >= 36864 or time.monotonic() - started > 300.:
                    raise RuntimeError("Video resource or time limit")
            for mesh, offset, count, inverse in mesh_rows:
                local = (np.c_[nodes[index, offset:offset + count], np.ones(count)] @ inverse.T)[:, :3]
                mesh.GetPointsAttr().Set([Gf.Vec3f(*map(float, point)) for point in local])
            if args.g1:
                for body_index, (prim, operation) in enumerate(body_transforms):
                    q = snapshots["body_quat"][index, body_index]
                    position = snapshots["body_pos"][index, body_index]
                    world = Gf.Matrix4d().SetRotate(Gf.Quatd(float(q[0]), Gf.Vec3d(*map(float, q[1:]))))
                    world.SetTranslateOnly(Gf.Vec3d(*map(float, position)))
                    parent = UsdGeom.XformCache().GetLocalToWorldTransform(prim.GetParent())
                    operation.Set(world * parent.GetInverse())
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
                if rgb is None or rgb.shape != (720, 960, 3) or not np.isfinite(rgb).all():
                    raise RuntimeError(f"Missing RGB frame {name} at source index {index}")
                rgb = np.asarray(rgb)
                if rgb.dtype != np.uint8:
                    rgb = np.clip(rgb * (255. if rgb.max() <= 1. else 1.), 0., 255.).astype(np.uint8)
                black = float(np.mean(np.max(rgb, axis=2) <= 2)) > .98
                if black or float(rgb.std()) < .5:
                    raise RuntimeError(f"Black or constant RGB {name} at source index {index}")
                frames[name] = rgb
            for name, rgb in frames.items():
                if stats[name]["frames_written"] == 0:
                    cv2.imwrite(str(out / (name + "_first.png")), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
                writers[name].write(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
                stats[name]["frames_written"] += 1
                stats[name]["minimum_std"] = min(stats[name]["minimum_std"], float(rgb.std()))
            if (index - selected[0]) % 25 == 0:
                print(f"RGB_CAPTURE source_index={index} frames={stats['front']['frames_written']}", flush=True)
    finally:
        for writer in writers.values():
            writer.release()
    for name in cameras:
        reader = cv2.VideoCapture(str(out / (name + ".mp4")))
        count = 0
        black = 0
        while True:
            ok, frame = reader.read()
            if not ok:
                break
            count += 1
            black += int(float(np.mean(np.max(frame, axis=2) <= 2)) > .98)
        reader.release()
        stats[name].update(decoded_frames=count, decoded_black_frames=black,
                           pass_decode=count == len(selected) and count > 0 and black == 0,
                           mp4_sha256=sha(out / (name + ".mp4")))
    report = {"schema": "round4070-g.sim5090.video-replay.v1", "owner_authorization": AUTHORIZATION,
        "status": "PASS" if all(s["pass_decode"] for s in stats.values()) else "FAIL",
        "views": stats, "source_run": source.name, "source_usd_sha256": initial_usd_sha,
        "source_usd_unchanged": sha(usd_path) == initial_usd_sha,
        "source_snapshots_sha256": sha(snapshots_path), "source_indices": selected.tolist(),
        "fps": 10, "resolution": [960, 720], "physics_steps_called": 0,
        "timeline_time_before": before, "timeline_time_after": timeline.get_current_time(),
        "resource_samples": resources, "source_sha256": sha(__file__),
        "display_only_adaptations": "G1 gray body, orange hands and translucent obstacle to expose contact/retract; saved source USD untouched" if args.g1 else "Probe and cloth diagnostic colors",
        "scope": "Diagnostic G1 body-pose replay sampled at 10Hz; no new physics/evaluation steps" if args.g1 else "Diagnostic native USD replay of recorded 10Hz snapshots; probe closeup, no G1 hands in this scene. Not a new physics or evaluation run."}
    if timeline.get_current_time() != before:
        report["status"] = "FAIL_TIMELINE_ADVANCED"
    write(out / "video_quality.json", report)
    print(report, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--g1", action="store_true")
    args = parser.parse_args()
    Path(args.output).mkdir(parents=True, exist_ok=False)
    import faulthandler
    trace_handle = (Path(args.output) / "python_tracebacks.log").open("w")
    faulthandler.dump_traceback_later(30, repeat=True, file=trace_handle)
    import cv2
    import fcntl
    from run_sim5090_v1 import OUTPUT
    lock = (OUTPUT / "campaign.lock").open("a+")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    import shutil
    shutil.copyfile(__file__, Path(args.output) / Path(__file__).name)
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
