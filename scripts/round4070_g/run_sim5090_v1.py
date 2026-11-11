"""Independent, resumable software simulation campaign authorized by the owner.

This entry point does not execute the paused V5/V6 queues. Existing builders
and the Stage 2A physics implementation are reused with separate run evidence.
"""
from __future__ import annotations

import argparse
import copy
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[2]
REPORT = ROOT / "research/round4070_comprehensive_traversability"
OUTPUT = ROOT / "outputs/round4070_comprehensive_traversability/sim5090_v1"
PYTHON = Path("/home/ivy/miniconda3/envs/falcon_isaaclab/bin/python")
BASE = REPORT / "BIMANUAL_STAGE2A_5090_EXECUTION_PLAN_20261111.json"
AUTHORIZATION = {
    "source": "project owner instruction in this session, 2026-11-11",
    "scope": "Isaac software physics, technically validated virtual G1, synchronized data and existing method comparison on RTX 5090",
    "administrative_signatures_required": False,
    "legacy_pause_files_required_for_new_simulation": False,
    "legacy_records_and_paused_queues_unchanged": True,
    "hardware_control_authorized": False,
}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w") as handle:
        json.dump(value, handle, indent=2, allow_nan=False)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)


def make_protocol(scene_repairs=False):
    import importlib.metadata
    import platform
    base = read(BASE)
    return {
        "schema": "round4070-g.sim5090.protocol.v1",
        "owner_authorization": AUTHORIZATION,
        "physics_implementation": "bimanual_stage2_kit_physics_worker_5090.run_worker",
        "scene_repairs": bool(scene_repairs),
        "native_adapter_changes": ["Inspect actual descendant ground colliders and low-level attachments",
            "Explicitly bind existing /World/PhysicsScene and enable contact reporting",
            "Use PhysX 107.3 two-argument standard contact callbacks",
            "Stop the affected run on sampled internal penetration",
            "Author empty-control root and mark contact check not applicable",
            "Door-only 0.02m floor clearance for panel and joint world anchor; frozen scene file unchanged"],
        "base_plan_sha256": sha(BASE),
        "environment": {"os": platform.platform(), "python": sys.version,
            "executable": sys.executable,
            "packages": {n: importlib.metadata.version(n) for n in ("isaacsim", "isaaclab", "torch", "numpy")},
            "gpu": subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
                                  capture_output=True, text=True, check=True).stdout.strip()},
        "acceptance_contract": {
            **copy.deepcopy(base["acceptance_contract"]),
            "reset": {"node_max_error_m": 0.001, "probe_max_error_m": 0.001,
                      "door_angle_max_error_rad": 0.001},
        },
        "resources": {"gpu_stop_mib": 24576, "system_available_min_mib": 4096,
                      "process_tree_rss_stop_mib": 36864, "wall_seconds_per_run": 600,
                      "max_output_gib": 50, "concurrent_kit": 1},
        "status_semantics": {
            "PHYSICS_STABLE_V1": "All applicable runtime, collision, contact, release, stability and reset checks pass for three recorded initial-condition perturbations; material proxy remains uncalibrated.",
            "RUN_CHECKS_PASS": "One actual complete run passes the technical checks; not a traversability label or G1 admission.",
            "rng_limit": "No verified internal PhysX RNG seed; deformable numerical nondeterminism remains. Old PHYSICS_VALID labels are unchanged.",
        },
        "source_sha256": {name: sha(ROOT / "scripts/round4070_g" / name) for name in (
            "run_sim5090_v1.py", "sim5090_native_adapter.py", "bimanual_stage2_kit_physics_worker_5090.py",
            "bimanual_dynamic_scene_builder.py", "physics_scene_builder.py",
            *(("sim5090_scene_repairs.py",) if scene_repairs else ()))},
    }


def scene_rows(selection):
    base = read(BASE)
    if selection == "pilot":
        return base["run_matrix"][:1]
    if selection == "representatives":
        return base["run_matrix"]
    from bimanual_dynamic_scene_builder import BimanualSceneComposer

    representatives = {r["scene_id"]: r for r in base["run_matrix"]}
    rows = list(representatives.values())
    for path in sorted((REPORT / "bimanual_v1_assets/dynamic_scene_plans").glob("*.json")):
        plan = read(path)
        if plan["scene_id"] in representatives or plan.get("status") == "NOT_BUILT":
            continue
        asset = ROOT / str(plan["source_scene_asset"]).replace("\\", "/")
        composed = BimanualSceneComposer().compose(read(asset))
        if composed.get("status") == "NOT_BUILT":
            continue
        rows.append({"scene_id": plan["scene_id"],
                     "physical_config_id": read(asset)["scene_config"]["physical_config_id"],
                     "plan_path": path.relative_to(ROOT).as_posix(), "plan_sha256": sha(path)})
    return rows


def physics_key(protocol):
    names = ("bimanual_stage2_kit_physics_worker_5090.py", "sim5090_native_adapter.py",
             "bimanual_dynamic_scene_builder.py", "physics_scene_builder.py")
    return {"acceptance": protocol["acceptance_contract"],
            "physics_sources": {n: protocol["source_sha256"].get(n) for n in names},
            "scene_repairs_source": protocol["source_sha256"].get("sim5090_scene_repairs.py"),
            "environment": protocol.get("environment")}


def worker(args):
    import bimanual_stage2_kit_physics_worker_5090 as implementation
    from isaaclab.app import AppLauncher

    protocol_path = Path(args.protocol)
    protocol = read(protocol_path)
    for name, expected in protocol["source_sha256"].items():
        if sha(ROOT / "scripts/round4070_g" / name) != expected:
            raise RuntimeError("Assigned simulation source changed: " + name)
    plan_path = ROOT / args.plan
    plan = read(plan_path)
    asset_path = ROOT / str(plan["source_scene_asset"]).replace("\\", "/")
    run_root = Path(args.run_root)
    invocation = read(run_root / "invocation.json")
    if sha(plan_path) != invocation["plan_sha256"] or sha(asset_path) != invocation["scene_asset_sha256"]:
        raise RuntimeError("Assigned plan or scene asset changed before Kit startup")
    app = AppLauncher(headless=True, device="cuda:0", multi_gpu=False).app
    from sim5090_native_adapter import install
    install(implementation)
    implementation.MASTER_PLAN = protocol_path
    implementation.SCHEMA = "round4070-g.sim5090.run.v1"
    context = {
        "master": protocol, "scene_plan": plan, "asset": read(asset_path),
        "scene": read(asset_path)["scene_config"],
        "row": {"physical_config_id": read(asset_path)["scene_config"]["physical_config_id"]},
        "run_root": run_root, "usd_path": run_root / "scene.usd",
        "door_contract": read(implementation.DOOR_CONTRACT),
        "door_contract_sha256": sha(implementation.DOOR_CONTRACT),
    }
    adaptations = []
    if protocol.get("scene_repairs"):
        from sim5090_scene_repairs import install as install_repairs, adapt_context
        install_repairs(implementation)
        adaptations = adapt_context(context)
    args.scene_asset = asset_path
    args.plan = plan_path
    args.author_usd = True
    args.expected_usd_sha256 = ""
    failed = False
    try:
        summary = implementation.run_worker(args, context)
        checks = summary.get("physics_checks", {})
        summary["new_protocol_status"] = (
            "RUN_CHECKS_PASS" if summary.get("runtime_valid") and checks
            and all(checks.values()) and all(summary.get("door_checks", {}).values())
            and summary.get("usd_file_immutable_during_physics")
            and summary.get("seeded_initial_conditions_verified") else "TECHNICAL_FAILURE")
        summary["failed_technical_checks"] = [name for name, passed in {
            **checks, **summary.get("door_checks", {})}.items() if not passed]
        if summary["new_protocol_status"] == "TECHNICAL_FAILURE" and not summary.get("failure_reason"):
            summary["failure_reason"] = ",".join(summary["failed_technical_checks"]) or "RUNTIME_EVIDENCE_INCOMPLETE"
        summary["owner_authorization"] = AUTHORIZATION
        summary["protocol_sha256"] = sha(protocol_path)
        summary["scene_plan_sha256"] = sha(plan_path)
        summary["scene_asset_sha256"] = sha(asset_path)
        summary["effective_scene_adaptations"] = adaptations
        summary["contact_report_source"] = "PhysX standard two-argument contact callbacks and explicit get_contact_report polling"
        summary["effective_physical_configuration_sha256"] = hashlib.sha256(
            json.dumps({"scene": context["scene"], "adaptations": adaptations,
                        "adapter": protocol["source_sha256"]["sim5090_native_adapter.py"],
                        "repairs": protocol["source_sha256"].get("sim5090_scene_repairs.py")}, sort_keys=True).encode()).hexdigest()
        summary["legacy_physics_valid_label_retained"] = summary.get("physics_valid", False)
        write(run_root / "summary.json", summary)
        print("SIM5090_RESULT " + json.dumps({k: summary.get(k) for k in (
            "run_id", "new_protocol_status", "failure_reason", "failure_category", "physics_checks")}), flush=True)
    except Exception:
        failed = True
        traceback.print_exc()
        raise
    finally:
        # Some Kit plugins hang on shutdown; completed evidence is flushed first.
        import threading
        watchdog = threading.Timer(15, lambda: os._exit(1 if failed else 0))
        watchdog.daemon = True
        watchdog.start()
        app.close()
        watchdog.cancel()
    return 0


def gpu_memory():
    result = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                            capture_output=True, text=True, check=True, timeout=5)
    return float(result.stdout.splitlines()[0])


def terminate(process):
    os.killpg(process.pid, signal.SIGTERM)
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.wait()


def execute(args):
    import psutil

    OUTPUT.mkdir(parents=True, exist_ok=True)
    lock = (OUTPUT / "campaign.lock").open("a+")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    other_kit = [p.pid for p in psutil.process_iter(["cmdline"])
                 if p.pid != os.getpid() and any("kit/kit" in c or "--worker" == c and
                    "run_sim5090_v1.py" in " ".join(p.info["cmdline"] or [])
                    for c in (p.info["cmdline"] or []))]
    if other_kit:
        raise RuntimeError(f"Kit already running: {other_kit}")
    protocol = make_protocol(args.scene_repairs)
    protocol_id = hashlib.sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest()[:12]
    protocol_path = OUTPUT / "protocols" / f"{protocol_id}.json"
    if not protocol_path.exists():
        write(protocol_path, protocol)
    import shutil
    for name, expected in protocol["source_sha256"].items():
        destination = OUTPUT / "source_snapshots" / expected / name
        if not destination.exists():
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / "scripts/round4070_g" / name, destination)
        if sha(destination) != expected:
            raise RuntimeError("Archived execution source mismatch: " + name)
    seeds = [4070701] if args.scenes == "pilot" or args.seeds == 1 else [4070701, 4070702, 4070703]
    rows = scene_rows(args.scenes)
    if args.scene_id:
        rows = [r for r in rows if r["scene_id"] == args.scene_id]
        if not rows:
            raise ValueError("Requested scene is not Builder-ready in this selection")
    equivalent_protocols = {sha(p) for p in (OUTPUT / "protocols").glob("*.json")
                            if physics_key(read(p)) == physics_key(protocol)}
    state = {"protocol": str(protocol_path), "owner_authorization": AUTHORIZATION,
             "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
             "runs": [], "scene_status": {}, "g1_episodes": 0, "models_trained": 0,
             "equivalent_physics_protocols": sorted(equivalent_protocols), "requested_scene_count": len(rows)}
    graceful_stop = []
    for signum in (signal.SIGINT, signal.SIGTERM):
        signal.signal(signum, lambda number, frame: graceful_stop.append(number))
    global_stop = None
    for row in rows:
        asset_path = ROOT / str(read(ROOT / row["plan_path"])["source_scene_asset"]).replace("\\", "/")
        asset_sha = sha(asset_path)
        scene_passes = []
        for seed in seeds:
            run_key = f"{row['scene_id']}_s{seed}"
            attempts = sorted((OUTPUT / "runs").glob(run_key + "_*/summary.json"))
            matching = [p for p in attempts if read(p).get("protocol_sha256") in equivalent_protocols
                        and read(p).get("scene_plan_sha256") == sha(ROOT / row["plan_path"])
                        and read(p).get("scene_asset_sha256") == asset_sha]
            if matching and (not args.retry_failed or read(matching[-1]).get("new_protocol_status") == "RUN_CHECKS_PASS"):
                result = read(matching[-1])
                state["runs"].append({"run_id": result["run_id"], "summary": str(matching[-1]), "resumed": True,
                                      "status": result["new_protocol_status"]})
                scene_passes.append(result["new_protocol_status"] == "RUN_CHECKS_PASS")
                if not scene_passes[-1]:
                    break
                continue
            run_id = run_key + "_" + time.strftime("%Y%m%dT%H%M%S", time.gmtime())
            run_root = OUTPUT / "runs" / run_id
            run_root.mkdir(parents=True, exist_ok=False)
            command = [str(PYTHON), "-u", str(Path(__file__).resolve()), "--worker", "--protocol", str(protocol_path),
                       "--plan", row["plan_path"], "--scene-id", row["scene_id"], "--seed", str(seed),
                       "--run-id", run_id, "--run-root", str(run_root)]
            write(run_root / "invocation.json", {"command": command, "protocol_sha256": sha(protocol_path),
                                                 "scene_asset_sha256": asset_sha,
                                                 "plan_sha256": sha(ROOT / row["plan_path"])})
            state.update(status="RUNNING", active_run=run_id)
            write(OUTPUT / "state.json", state)
            print("START " + run_id, flush=True)
            start = time.monotonic()
            monitor = []
            reason = None
            with (run_root / "kit.log").open("w") as log:
                process = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                           env={**os.environ, "CUDA_VISIBLE_DEVICES": "0", "PYTHONUNBUFFERED": "1"},
                                           start_new_session=True)
                while process.poll() is None:
                    try:
                        parent = psutil.Process(process.pid)
                        rss = sum(p.memory_info().rss for p in [parent] + parent.children(recursive=True)
                                  if p.is_running()) / 1024**2
                        available = psutil.virtual_memory().available / 1024**2
                        gpu = gpu_memory()
                        monitor.append({"elapsed_s": time.monotonic() - start, "rss_mib": rss,
                                        "available_ram_mib": available, "gpu_mib": gpu})
                        limits = protocol["resources"]
                        if gpu >= limits["gpu_stop_mib"] or available < limits["system_available_min_mib"] or rss >= limits["process_tree_rss_stop_mib"]:
                            reason = "GLOBAL_RESOURCE_STOP"
                        elif time.monotonic() - start > limits["wall_seconds_per_run"]:
                            reason = "RUN_TIMEOUT"
                        elif step_size(OUTPUT) > limits["max_output_gib"] * 1024**3:
                            reason = "GLOBAL_OUTPUT_BUDGET_STOP"
                    except psutil.NoSuchProcess:
                        break
                    except Exception as exc:
                        reason = "RESOURCE_MONITOR_ERROR: " + str(exc)
                    if reason:
                        terminate(process)
                        break
                    time.sleep(1)
                process.wait()
            write(run_root / "supervisor_resources.json", monitor)
            summary_path = run_root / "summary.json"
            if summary_path.exists():
                result = read(summary_path)
            else:
                result = {"run_id": run_id, "scene_id": row["scene_id"], "seed": seed,
                          "new_protocol_status": "TECHNICAL_FAILURE",
                          "failure_reason": reason or f"WORKER_EXIT_{process.returncode}",
                          "scene_asset_sha256": asset_sha, "scene_plan_sha256": sha(ROOT / row["plan_path"]),
                          "protocol_sha256": sha(protocol_path)}
                write(summary_path, result)
            if reason:
                result["supervisor_failure"] = reason
                result["new_protocol_status"] = "TECHNICAL_FAILURE"
                write(summary_path, result)
            passed = result.get("new_protocol_status") == "RUN_CHECKS_PASS"
            scene_passes.append(passed)
            state["runs"].append({"run_id": run_id, "summary": str(summary_path),
                                  "status": result["new_protocol_status"]})
            print("END " + run_id + " " + result["new_protocol_status"] + " " + str(result.get("failure_reason")), flush=True)
            if reason and (reason.startswith("GLOBAL") or reason.startswith("RESOURCE_MONITOR")):
                global_stop = reason
                break
            if not passed:
                break
            if graceful_stop:
                break
        state["scene_status"][row["scene_id"]] = (
            "PHYSICS_STABLE_V1" if len(scene_passes) == 3 and all(scene_passes)
            else "PILOT_CHECKS_PASS" if all(scene_passes) and scene_passes else "TECHNICAL_FAILURE")
        write(OUTPUT / "state.json", state)
        if global_stop or graceful_stop:
            break
    state.update(status="STOPPED_RESOURCE" if global_stop else "CHECKPOINTED" if graceful_stop else "QUEUE_COMPLETE", active_run=None,
                 global_stop=global_stop, completed_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    write(OUTPUT / "state.json", state)
    print(json.dumps(state["scene_status"], indent=2), flush=True)
    return 0


def step_size(root):
    return sum(p.stat().st_size for p in root.rglob("*") if p.is_file())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenes", choices=("pilot", "representatives", "all"), default="pilot")
    parser.add_argument("--retry-failed", action="store_true")
    parser.add_argument("--scene-repairs", action="store_true",
                        help="Versioned plan-derived rail limit and USD float32 door verification")
    parser.add_argument("--seeds", type=int, choices=(1, 3), default=3)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    for name in ("protocol", "plan", "scene-id", "run-id", "run-root"):
        parser.add_argument("--" + name)
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()
    return worker(args) if args.worker else execute(args)


if __name__ == "__main__":
    raise SystemExit(main())
