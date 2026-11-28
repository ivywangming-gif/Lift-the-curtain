"""Independent V4 typed-Native-readback recording queue; preserves frozen natural action and limits."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from run_sim5090_v1 import ROOT, read, sha, write

HERE = Path(__file__).resolve().parent
OUT = ROOT / "outputs/round4070_comprehensive_traversability/sim5090_v3"
MATRIX = ROOT / "research/round4070_comprehensive_traversability/BIMANUAL_V1_SCENE_MATRIX.csv"
OWNER_AUTHORIZATION = {
    "source": "Project owner request in this session", "date": "2026-11-26",
    "scope": "SIM5090 V3/V4 Isaac software physics, bounded virtual G1 motion and RTX 5090 research",
    "virtual_simulation_only": True, "real_hardware_control_authorized": False,
    "legacy_V5_V6_pause_and_evidence_modified": False,
    "administrative_signatures_required_for_this_new_protocol": False}


def builder_ready_scenes():
    with MATRIX.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    ready = []
    for row in rows:
        if row.get("dynamic_builder_status") != "BUILDER_READY":
            continue
        scene_id = row["bimanual_scene_id"]
        asset = ROOT / row["asset_path"].replace("\\", "/")
        if not asset.is_file():
            raise FileNotFoundError(f"Builder-ready scene asset missing: {scene_id}: {asset}")
        ready.append(scene_id)
    if len(ready) != 53 or len(set(ready)) != 53:
        raise RuntimeError(f"Expected 53 unique Builder-ready scenes, found {len(ready)}")
    return ready


def runtime_environment():
    environment = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    usd_root = Path(sys.prefix) / "lib/python3.11/site-packages/isaacsim/extscache/omni.usd.libs-1.0.1+69cbf6ad.lx64.r.cp311"
    environment["PYTHONPATH"] = ":".join((str(usd_root), str(HERE), str(ROOT), environment.get("PYTHONPATH", ""))).rstrip(":")
    environment["LD_LIBRARY_PATH"] = ":".join((str(Path(sys.prefix) / "lib"), str(usd_root / "bin"), environment.get("LD_LIBRARY_PATH", ""))).rstrip(":")
    return environment


def capture_natural_video(run_root, environment, logs_root, wall_limit):
    if not (run_root/'summary.json').exists() or not (run_root/'synchronized_bilateral_diagnostic.npz').exists():
        return {"status": "NO_RELIABLE_REPLAY_SOURCE"}
    renderer = HERE/'sim5090_video_replay_recorded_v2.py'
    target = OUT/'videos_v4'/(run_root.name+'_render'+sha(renderer)[:8])
    quality_path = target/'video_quality.json'
    if quality_path.exists():
        quality = read(quality_path)
        if (quality.get('status') == 'PASS'
                and quality.get('source_snapshots_sha256') == sha(run_root/'synchronized_bilateral_diagnostic.npz')
                and all((target/(view+'.mp4')).is_file() and sha(target/(view+'.mp4')) == stats.get('mp4_sha256')
                        for view, stats in quality.get('views', {}).items())):
            return {"status": "PASS", "path": str(target.relative_to(ROOT)), "quality_sha256": sha(quality_path)}
    if target.exists():
        target = target.with_name(target.name+'_attempt_'+str(time.time_ns()))
    target.parent.mkdir(exist_ok=True)
    command = [sys.executable, '-u', str(renderer), '--source', str(run_root), '--output', str(target),
               '--g1', '--render-time-limit-s', str(wall_limit)]
    log_path = logs_root/(target.name+'.video.log')
    try:
        with log_path.open('x') as log:
            result = subprocess.run(command, cwd=ROOT, env=environment, stdout=log, stderr=subprocess.STDOUT,
                                    timeout=wall_limit+180.)
        quality_path = target/'video_quality.json'
        quality = read(quality_path) if quality_path.exists() else {}
        return {"status": quality.get('status', 'FAILED_WITHOUT_QUALITY'), "return_code": result.returncode,
                "path": str(target.relative_to(ROOT)), "renderer_sha256": sha(renderer),
                "quality_sha256": sha(quality_path) if quality_path.exists() else None}
    except subprocess.TimeoutExpired:
        return {"status": "RENDER_TIMEOUT", "path": str(target.relative_to(ROOT))}


def paired_execution_ready(run_root):
    summary_path = run_root / "summary.json"
    execution_path = run_root / "paired_execution.json"
    if not summary_path.exists() or not execution_path.exists():
        return False
    summary = read(summary_path)
    if summary.get("hard_stop") or not summary.get("retract_return_verified"):
        return False
    if (summary.get("status") not in ("MOTION_DIAGNOSTIC_PASS", "OBSTACLE_CONTACT_TEST_INCOMPLETE",
                                       "FOLLOWUP_TECHNICAL_FAILURE")
            or "post_retract_stand" not in summary.get("phases", [])):
        return False
    if (summary.get("status") == "OBSTACLE_CONTACT_TEST_INCOMPLETE"
            and summary.get("coordinated_stop_reason") not in ("BLOCKED_OR_HAND_SPEED_STOP", "PROBE_TIME_LIMIT_STOP")):
        return False
    branches = read(execution_path).get("branches", {})
    return (set(branches) == {"left", "right"}
        and all(branch.get("hard_stop") != "GLOBAL_RESOURCE_LIMIT" for branch in branches.values())
        and any(not branch.get("hard_stop") and branch.get("settle_completed") for branch in branches.values()))


def finalize_paired(run_root, run_id, environment, logs_root):
    labels_path = run_root / "episode_labels_paired_v1.json"
    audit_code = 0
    if not labels_path.exists():
        audit_command = [sys.executable, str(HERE / "audit_sim5090_v3_paired_run.py"), "--run", str(run_root)]
        audit_log = logs_root / f"{run_id}.audit.log"
        with audit_log.open("x") as log:
            audit = subprocess.run(audit_command, cwd=ROOT, env=environment,
                stdout=log, stderr=subprocess.STDOUT, timeout=900)
        audit_code = audit.returncode
    labels = read(labels_path) if labels_path.exists() else {}
    dataset_root = OUT / "dataset_v3" / run_id
    export_code = None
    if labels.get("source_hashes") and not (dataset_root / "metadata.json").exists():
        export_command = [sys.executable, str(HERE / "export_sim5090_v3_episode.py"),
            "--run", str(run_root), "--output", str(dataset_root)]
        export_log = logs_root / f"{run_id}.export.log"
        with export_log.open("x") as log:
            result = subprocess.run(export_command, cwd=ROOT, env=environment,
                stdout=log, stderr=subprocess.STDOUT, timeout=300)
        export_code = result.returncode
    return {"audit_return_code": audit_code, "labels": labels.get("labels"),
        "fully_labeled": labels.get("fully_labeled_left_right_overall", False),
        "independent_outcome_audited": bool(labels.get("source_hashes")),
        "export_return_code": export_code,
        "dataset_exported": (dataset_root / "metadata.json").exists()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queue-name", default="v3_builder_ready_s1")
    parser.add_argument("--scenes", nargs="*", default=[])
    parser.add_argument("--seeds", nargs="+", type=int, default=[1])
    parser.add_argument("--mode", choices=("physics", "paired"), default="physics")
    parser.add_argument("--motion-profile", choices=("fixed_probe_v3", "natural_continuous_v4"), default="fixed_probe_v3")
    parser.add_argument("--advance-during-probe", action="store_true",
        help="Use the versioned two-pulse FALCON lower-body/upper-hand tracking smoke profile")
    parser.add_argument("--advance-speed-mps", type=float, default=.05)
    parser.add_argument("--advance-max-distance-m", type=float, default=.08)
    parser.add_argument("--ik-joint-speed-limit-rps", type=float, default=.25)
    parser.add_argument("--scene-config", type=Path,
        help="Hash-pinned per-configuration JSON override; requires exactly one original Scene ID")
    parser.add_argument("--max-jobs", type=int, default=0)
    parser.add_argument("--scene-plane-x", type=float, default=.40)
    parser.add_argument("--probe-duration-s", type=float, default=12.)
    parser.add_argument("--probe-time-limit-s", type=float, default=16.)
    parser.add_argument("--start-distance-m", type=float, default=5.)
    parser.add_argument("--approach-standoff-m", type=float, default=.35)
    parser.add_argument("--approach-speed-mps", type=float, default=.12)
    parser.add_argument("--approach-timeout-s", type=float, default=120.)
    parser.add_argument("--wall-time-limit-s", type=float, default=480.)
    parser.add_argument("--hand-target-height-m", type=float, default=1.05)
    parser.add_argument("--v4-arm-reference", choices=("cartesian", "natural_chest", "natural_high", "natural_bent"),
                        default="natural_chest")
    parser.add_argument("--hand-target-standoff-m", type=float, default=.025)
    parser.add_argument("--partial-reach-continue-error-m", type=float, default=.10)
    parser.add_argument("--continuous-speed-mps", type=float, default=.04)
    parser.add_argument("--continuous-probe-duration-s", type=float, default=24.)
    parser.add_argument("--continuous-advance-limit-m", type=float, default=.45)
    parser.add_argument("--pointgoal-speed-mps", type=float, default=.12)
    parser.add_argument("--pointgoal-behind-m", type=float, default=2.)
    parser.add_argument("--detour-lateral-m", type=float, default=1.40)
    parser.add_argument("--surface-estimate-offset-m", type=float, default=0.)
    parser.add_argument("--max-physics-steps", type=int, default=36000)
    parser.add_argument("--timeout-s", type=float, default=660.)
    parser.add_argument("--capture-v4-video", action="store_true",
                        help="Serial actual-state replay after each V4 diagnostic; no physics steps or labels added")
    parser.add_argument("--video-wall-limit-s", type=float, default=900.)
    parser.add_argument('--zero-initial-cloth-velocity', action='store_true',
        help='Explicit versioned initial state only; no runtime velocity clamping')
    args = parser.parse_args()
    if args.mode != 'physics' or args.motion_profile != 'natural_continuous_v4':
        raise ValueError('This separate recorder supports only natural physics diagnostics')
    if args.capture_v4_video and args.motion_profile != 'natural_continuous_v4':
        raise ValueError('Natural-action capture must explicitly select natural_continuous_v4')
    if not 60. <= args.video_wall_limit_s <= 900.:
        raise ValueError('Video budget must remain within 60-900 seconds')
    if Path(args.queue_name).name != args.queue_name:
        raise ValueError("Queue name must be a basename")
    available = builder_ready_scenes()
    scenes = args.scenes or available
    if not scenes or any(scene not in available for scene in scenes):
        raise ValueError("Requested scene is not one of the 53 Builder-ready matrix rows")
    scene_config_path = args.scene_config.resolve() if args.scene_config else None
    scene_config_sha = None
    if scene_config_path:
        if len(scenes) != 1:
            raise ValueError("A scene-config override is valid only for a one-scene queue")
        override = read(scene_config_path)
        if override.get("scene_id") != scenes[0]:
            raise ValueError("Scene-config override must retain the requested original Scene ID")
        scene_config_sha = sha(scene_config_path)
    if args.mode == "paired" and any(scene.startswith(("BI_F_", "BI_G_")) for scene in scenes):
        raise ValueError("Current explicit-state pairing excludes moving supports and doors")
    if args.motion_profile == "natural_continuous_v4" and args.mode != "physics":
        raise ValueError("V4 first-contact/path verification runs do not create paired training episodes")

    source_names = ("sim5090_g1_natural_recorded_v4.py", "sim5090_native_parameter_readback_v4.py", "sim5090_scene_recording_v2.py", "sim5090_g1_paired_v3.py",
        "sim5090_followup.py", "bimanual_dynamic_scene_builder.py", "physics_scene_builder.py",
        "physics_native_bind.py", "lift_curtain/control/falcon_adapter.py",
        "lift_curtain/control/falcon_contract.py", "audit_sim5090_paired_run.py",
        "audit_sim5090_paired_outcome.py", "audit_sim5090_cloth.py",
        "audit_sim5090_static_cloth.py", "audit_sim5090_v3_paired_run.py",
        "audit_sim5090_v3_paired_outcome.py", "export_sim5090_v3_episode.py", "sim5090_v4_cloth_guard.py")
    sources = {name: sha(ROOT / ("scripts/round4070_g/" + name) if name.endswith(".py")
        and not name.startswith("lift_curtain/") else ROOT / name) for name in source_names}
    if scene_config_path:
        sources["scene_config:" + str(scene_config_path.relative_to(ROOT))] = scene_config_sha
    runner_sha = sha(__file__)
    queue_root = OUT / "queues" / args.queue_name
    raw_root, logs_root = OUT / "raw", queue_root / "logs"
    queue_root.mkdir(parents=True, exist_ok=True)
    runner_snapshot = queue_root/('runner_'+runner_sha+'.py')
    if not runner_snapshot.exists():
        import shutil
        shutil.copyfile(__file__, runner_snapshot)
    raw_root.mkdir(parents=True, exist_ok=True)
    logs_root.mkdir(parents=True, exist_ok=True)
    state_path = queue_root / "state.json"
    prior = read(state_path) if state_path.exists() else {}
    completed = {row["run_id"]: row for row in prior.get("completed", [])}
    jobs = [(scene, seed) for seed in args.seeds for scene in scenes]
    execution_parameters = {key: str(value) if isinstance(value, Path) else value
        for key, value in vars(args).items()
        if key not in ("queue_name", "scenes", "seeds", "max_jobs", "timeout_s", "capture_v4_video", "video_wall_limit_s")}
    execution_parameters_sha256 = hashlib.sha256(json.dumps(execution_parameters,
        sort_keys=True, separators=(",", ":")).encode()).hexdigest()

    def run_id_for(scene, seed):
        config_suffix = f"_cfg{scene_config_sha[:8]}" if scene_config_sha else ""
        motion_suffix = (f"_naturalv4_d{round(args.start_distance_m*100):03d}"
            f"_h{round(args.hand_target_height_m*1000):04d}_e{round(args.approach_standoff_m*100):03d}"
            f"_a{round(args.approach_speed_mps*1000):03d}_p{round(args.pointgoal_speed_mps*1000):03d}"
            if args.motion_profile == "natural_continuous_v4" else
            f"_advancev2_s{round(args.advance_speed_mps * 1000):03d}"
            f"_d{round(args.advance_max_distance_m * 1000):03d}"
            f"_jv{round(args.ik_joint_speed_limit_rps * 1000):03d}" if args.advance_during_probe else
            f"_jv{round(args.ik_joint_speed_limit_rps * 1000):03d}")
        suffix = config_suffix + motion_suffix
        worker_revision = sources["sim5090_g1_natural_recorded_v4.py"][:8]
        parameter_suffix = f"_exec{execution_parameters_sha256[:8]}" if args.motion_profile == "natural_continuous_v4" else ""
        return f"{scene}_s{seed:04d}{suffix}_src{worker_revision}{parameter_suffix}"
    stop_requested = False

    def stop_after_current(*_):
        nonlocal stop_requested
        stop_requested = True

    signal.signal(signal.SIGINT, stop_after_current)
    signal.signal(signal.SIGTERM, stop_after_current)

    def checkpoint(status, active=None):
        write(state_path, {"schema": "SIM5090_V4_QUEUE_V1" if args.motion_profile == "natural_continuous_v4" else "SIM5090_V3_QUEUE_V1", "status": status,
            "queue_name": args.queue_name, "mode": args.mode, "active": active,
            "completed": list(completed.values()),
            "remaining": [run_id_for(scene, seed) for scene, seed in jobs
                if run_id_for(scene, seed) not in completed],
            "scenes": scenes, "seeds": args.seeds, "scene_plane_x_m": args.scene_plane_x,
            "advance_during_probe": args.advance_during_probe,
            "advance_speed_mps": args.advance_speed_mps,
            "advance_max_distance_m": args.advance_max_distance_m,
            "ik_joint_speed_limit_rps": args.ik_joint_speed_limit_rps,
            "scene_config_path": str(scene_config_path) if scene_config_path else None,
            "scene_config_sha256": scene_config_sha,
            "motion_profile": args.motion_profile,
            "start_distance_m": args.start_distance_m,
            "approach_standoff_m": args.approach_standoff_m,
            "approach_speed_mps": args.approach_speed_mps,
            "approach_timeout_s": args.approach_timeout_s,
            "wall_time_limit_s": args.wall_time_limit_s,
            "hand_target_height_m": args.hand_target_height_m,
            "arm_reference_preset": args.v4_arm_reference,
            "execution_parameters": execution_parameters,
            "execution_parameters_sha256": execution_parameters_sha256,
            "hand_target_standoff_m": args.hand_target_standoff_m,
            "partial_reach_continue_error_m": args.partial_reach_continue_error_m,
            "continuous_speed_mps": args.continuous_speed_mps,
            "continuous_probe_duration_s": args.continuous_probe_duration_s,
            "continuous_advance_limit_m": args.continuous_advance_limit_m,
            "pointgoal_speed_mps": args.pointgoal_speed_mps,
            "pointgoal_behind_m": args.pointgoal_behind_m,
            "detour_lateral_m": args.detour_lateral_m,
            "surface_estimate_offset_m": args.surface_estimate_offset_m,
            "max_physics_steps": args.max_physics_steps,
            "capture_v4_video": args.capture_v4_video,
            "video_wall_limit_s": args.video_wall_limit_s,
            "source_sha256": sources, "runner_sha256": runner_sha,
            "owner_authorization": OWNER_AUTHORIZATION,
            "actual_physics_samples_are_not_formal_labels": True,
            "formal_dataset_admission": False})

    launched = 0
    for scene, seed in jobs:
        run_id = run_id_for(scene, seed)
        if run_id in completed:
            if args.capture_v4_video and args.motion_profile == 'natural_continuous_v4':
                run_root = ROOT/completed[run_id].get('raw_path', str((raw_root/run_id).relative_to(ROOT)))
                checkpoint('RENDERING_ACTUAL_STATES', run_id)
                completed[run_id]['video'] = capture_natural_video(run_root, runtime_environment(), logs_root, args.video_wall_limit_s)
                checkpoint('CHECKPOINT', run_id)
            continue
        if stop_requested or (args.max_jobs and launched >= args.max_jobs):
            break
        current_sources = {name: sha(ROOT / ("scripts/round4070_g/" + name)
            if name.endswith(".py") and not name.startswith("lift_curtain/") else ROOT / name)
            for name in source_names}
        if scene_config_path:
            current_sources["scene_config:" + str(scene_config_path.relative_to(ROOT))] = sha(scene_config_path)
        if current_sources != sources or sha(__file__) != runner_sha:
            checkpoint("PINNED_SOURCE_CHANGED", run_id)
            raise RuntimeError("V3 source changed; checkpoint retained and no new run launched")
        run_root = raw_root / run_id
        environment = runtime_environment()
        if run_root.exists():
            if (run_root / "summary.json").exists():
                summary = read(run_root / "summary.json")
                completed[run_id] = {"run_id": run_id, "status": summary.get("status"),
                    "hard_stop": summary.get("hard_stop"), "formal_episode": False,
                    "resumed_from_existing_summary": True}
                if args.mode == "paired" and paired_execution_ready(run_root):
                    completed[run_id].update(finalize_paired(run_root, run_id, environment, logs_root))
                    print("SIM5090_V3_RESUMED_AUDIT", completed[run_id], flush=True)
                checkpoint("CHECKPOINT", run_id)
                continue
            run_root = raw_root / f"{run_id}_attempt_{int(time.time())}"
        worker = "sim5090_g1_paired_v3.py" if args.mode == "paired" else "sim5090_g1_natural_recorded_v4.py"
        command = [sys.executable, "-u", str(HERE / worker), "--run-root", str(run_root),
            "--scene-id", scene, "--scene-plane-x", str(args.scene_plane_x),
            "--probe-mode", "cartesian", "--probe-depth", ".10", "--probe-rise-ratio", ".8",
            "--probe-duration-s", str(args.probe_duration_s), "--probe-time-limit-s", str(args.probe_time_limit_s),
            "--effort-monitor", "pd-proxy", "--seed", str(seed)]
        if args.motion_profile == "natural_continuous_v4":
            command.extend(("--motion-profile", "natural_continuous_v4",
                "--start-distance-m", str(args.start_distance_m),
                "--approach-standoff-m", str(args.approach_standoff_m),
                "--approach-speed-mps", str(args.approach_speed_mps),
                "--approach-timeout-s", str(args.approach_timeout_s),
                "--wall-time-limit-s", str(args.wall_time_limit_s),
                "--hand-target-height-m", str(args.hand_target_height_m),
                "--v4-arm-reference", args.v4_arm_reference,
                "--hand-target-standoff-m", str(args.hand_target_standoff_m),
                "--partial-reach-continue-error-m", str(args.partial_reach_continue_error_m),
                "--continuous-speed-mps", str(args.continuous_speed_mps),
                "--continuous-probe-duration-s", str(args.continuous_probe_duration_s),
                "--continuous-advance-limit-m", str(args.continuous_advance_limit_m),
                "--pointgoal-speed-mps", str(args.pointgoal_speed_mps),
                "--pointgoal-behind-m", str(args.pointgoal_behind_m),
                "--detour-lateral-m", str(args.detour_lateral_m),
                "--surface-estimate-offset-m", str(args.surface_estimate_offset_m),
                "--max-physics-steps", str(args.max_physics_steps)))
        command.extend(("--advance-speed-mps", str(args.advance_speed_mps),
            "--advance-max-distance-m", str(args.advance_max_distance_m),
            "--ik-joint-speed-limit-rps", str(args.ik_joint_speed_limit_rps)))
        if args.zero_initial_cloth_velocity:
            command.append('--zero-initial-cloth-velocity')
        if scene_config_path:
            command.extend(("--scene-config", str(scene_config_path)))
        if args.advance_during_probe:
            command.append("--advance-during-probe")
        if args.mode == "paired":
            command.extend(("--followup-side", "left"))
        launch = {"run_id": run_id, "command": command, "mode": args.mode,
            "source_sha256": sources, "runner_sha256": runner_sha,
            "scene_asset_sha256": sha(ROOT / "research/round4070_comprehensive_traversability/bimanual_v1_assets/scene_specs" / f"{scene}.json"),
            "scene_config_path": str(scene_config_path) if scene_config_path else None,
            "scene_config_sha256": scene_config_sha}
        write(logs_root / f"{run_id}.launch.json", launch)
        checkpoint("RUNNING", run_id)
        log_path = logs_root / f"{run_id}.log"
        started = time.time()
        with log_path.open("x") as log:
            child = subprocess.Popen(command, cwd=ROOT, env=environment,
                stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            timed_out = False
            try:
                return_code = child.wait(timeout=args.timeout_s)
            except subprocess.TimeoutExpired:
                timed_out = True
                os.killpg(child.pid, signal.SIGTERM)
                try:
                    return_code = child.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    os.killpg(child.pid, signal.SIGKILL)
                    return_code = child.wait()
        summary_path = run_root / "summary.json"
        summary = read(summary_path) if summary_path.exists() else {}
        record = {"run_id": run_id, "raw_path": str(run_root.relative_to(ROOT)),
            "mode": args.mode, "return_code": return_code, "timed_out": timed_out,
            "wall_seconds": time.time() - started, "status": summary.get("status", "NO_SUMMARY"),
            "hard_stop": summary.get("hard_stop"), "stop_reason": summary.get("coordinated_stop_reason"),
            "physics_steps": summary.get("actual_physics_steps", 0),
            "maximum_depth_each_hand_m": summary.get("maximum_forward_depth_each_hand_m"),
            "retract_return_verified": summary.get("retract_return_verified", False),
            "native_usd_reopen_status": summary.get("native_usd_reopen_status"),
            "formal_episode": False}
        if args.mode == "paired" and paired_execution_ready(run_root):
            record.update(finalize_paired(run_root, run_id, environment, logs_root))
        completed[run_id] = record
        print("SIM5090_V3_RESULT", record, flush=True)
        checkpoint("CHECKPOINT", run_id)
        if args.capture_v4_video and args.motion_profile == 'natural_continuous_v4' and record['hard_stop'] != 'GLOBAL_RESOURCE_LIMIT':
            checkpoint('RENDERING_ACTUAL_STATES', run_id)
            record['video'] = capture_natural_video(run_root, environment, logs_root, args.video_wall_limit_s)
            print('SIM5090_V4_VIDEO', run_id, record['video'], flush=True)
            checkpoint('CHECKPOINT', run_id)
        launched += 1
        if record["hard_stop"] == "GLOBAL_RESOURCE_LIMIT":
            break
    final_status = "QUEUE_COMPLETE" if all(run_id_for(scene, seed) in completed for scene, seed in jobs) else "CHECKPOINT_NOT_COMPLETE"
    checkpoint(final_status)
    print("SIM5090_V3_QUEUE_STATE", str(state_path), final_status, flush=True)


if __name__ == "__main__":
    main()
