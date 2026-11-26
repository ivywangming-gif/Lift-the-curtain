"""Continue the real natural-motion scene coverage after the active regressions.

This serial continuation invokes the existing hash-pinned runner. It does not
assign labels, repeat fixed-stance trials, or change any physics source.
"""
import argparse
import csv
from datetime import datetime, timezone
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import time

from run_sim5090_v1 import ROOT, read, sha, write

OUT = ROOT / "outputs/round4070_comprehensive_traversability/sim5090_v3"
MATRIX = ROOT / "research/round4070_comprehensive_traversability/BIMANUAL_V1_SCENE_MATRIX.csv"
RUNNER = ROOT / "scripts/round4070_g/run_sim5090_v3_queue.py"


def source_matches(primary):
    for name, digest in primary["source_sha256"].items():
        source = ROOT / name if name.startswith("lift_curtain/") else RUNNER.parent / name
        if not source.exists() or sha(source) != digest:
            return False
    return sha(RUNNER) == primary["runner_sha256"]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--after-queue", default="v4_natural_progressstop_representative7")
    parser.add_argument("--queue-name", default="v4_natural_remaining_static_and_cloth49")
    parser.add_argument("--control-recovery-queue", required=True)
    parser.add_argument("--cloth-recovery-queue", required=True)
    parser.add_argument("--supersedes-increment", required=True)
    args = parser.parse_args(argv)
    primary_path = OUT / "queues" / args.after_queue / "state.json"
    primary = read(primary_path)
    if primary.get("motion_profile") != "natural_continuous_v4" or primary.get("mode") != "physics":
        raise ValueError("Continuation requires the actual natural-motion physics queue")
    if not source_matches(primary):
        raise ValueError("Pinned active source changed; preserve state rather than mix motion versions")
    with MATRIX.open(encoding="utf-8-sig", newline="") as stream:
        matrix = [row for row in csv.DictReader(stream) if row.get("category") != "LEGACY_REFERENCE"]
    if len(matrix) != 56:
        raise ValueError("The original 56-scene matrix must be retained")
    ready = [row["bimanual_scene_id"] for row in matrix if row.get("dynamic_builder_status") == "BUILDER_READY"]
    # The current worker binds static walls but not moving door contact views.
    # Running these as empty space would bypass a real technical protection.
    door_quarantine = [scene for scene in ready if scene.startswith("BI_G_")]
    scenes = [scene for scene in ready if scene not in primary["scenes"] and scene not in door_quarantine]
    if len(scenes) != 42:
        raise ValueError(f"Expected 42 remaining non-door conditions, got {len(scenes)}")
    priority = ["BI_B_WALL_04CM", "BI_B_WALL_06CM", "BI_C_RIGHT_EDGE_FIXED",
        "BI_C_THREE_MISSING_BOTTOM_LEFT", "BI_C_THREE_MISSING_BOTTOM_RIGHT", "BI_C_FOUR_CORNERS",
        "BI_E_DOUBLE_CENTER_OPENING", "BI_E_LEFT_OPEN", "BI_E_RIGHT_OPEN",
        "BI_E_PVC_INDEPENDENT_PROXY", "BI_E_PVC_OVERLAP_PROXY", "BI_E_OPEN_MESH_PROXY"]
    rank = {scene: index for index, scene in enumerate(priority)}
    original_rank = {scene: index for index, scene in enumerate(scenes)}
    scenes.sort(key=lambda scene: (rank.get(scene, len(priority)), original_rank[scene]))
    folder = OUT / "continuations" / args.queue_name
    folder.mkdir(parents=True, exist_ok=True)
    snapshot = folder / ("source_" + sha(__file__) + ".py")
    if not snapshot.exists():
        shutil.copyfile(__file__, snapshot)
    recovery_path = OUT / 'queues' / args.control_recovery_queue / 'state.json'
    recovery = read(recovery_path)
    if recovery['status'] != 'QUEUE_COMPLETE' or not source_matches(recovery):
        raise ValueError('Actual recovery control is incomplete or has different source')
    cloth_path = OUT / 'queues' / args.cloth_recovery_queue / 'state.json'
    cloth_recovery = read(cloth_path)
    if cloth_recovery['status'] != 'QUEUE_COMPLETE' or not source_matches(cloth_recovery):
        raise ValueError('Native-debug control is incomplete or has different source')
    prior_folder = OUT / 'continuations' / args.supersedes_increment
    prior_budget_path = prior_folder / 'budget_registration_v1.json'
    prior_budget = read(prior_budget_path)
    prior_queue = OUT / 'queues' / args.supersedes_increment / 'state.json'
    if prior_queue.exists() and read(prior_queue).get('completed'):
        raise ValueError('Cannot supersede an increment with spent physics launches')
    parameters = dict(primary['execution_parameters'])
    parameters['continuous_speed_mps'] = recovery['continuous_speed_mps']
    command = [sys.executable, "-u", str(RUNNER), "--queue-name", args.queue_name,
        "--scenes", *scenes, "--seeds", "1", "--max-jobs", str(len(scenes))]
    for key, value in parameters.items():
        if value is None or value is False:
            continue
        command.append("--" + key.replace("_", "-"))
        if value is not True:
            command.append(str(value))
    command.extend(("--timeout-s", "1100", "--capture-v4-video", "--video-wall-limit-s", "900"))
    registration = {"schema": "SIM5090_NATURAL_COVERAGE_INCREMENT_V1",
        "owner_authorization": primary["owner_authorization"], "after_queue": args.after_queue,
        "new_queue": args.queue_name, "scene_count": len(scenes), "scenes": scenes,
        "seeds_per_scene": 1, "maximum_new_physics_launches": len(scenes),
        "maximum_new_recorded_physics_steps": len(scenes) * primary["max_physics_steps"],
        "per_launch_physics_wall_limit_s": primary["wall_time_limit_s"],
        "per_launch_video_wall_limit_s": 900, "video_and_physics_are_serial": True,
        "legacy_V5_V6_ledgers_reset": False, "formal_supervised_labels_authorized_by_this_file": False,
        "door_quarantine": {scene: "Actual moving-door collider protection is not bound by this worker" for scene in door_quarantine},
        "material_missing": [row["bimanual_scene_id"] for row in matrix if row["bimanual_scene_id"] not in ready],
        "matrix_sha256": sha(MATRIX), "worker_sources": primary["source_sha256"],
        "runner_sha256": primary["runner_sha256"], "continuation_source_sha256": sha(snapshot),
        "exact_command": shlex.join(command),
        "control_recovery": dict(queue=args.control_recovery_queue, state_sha256=sha(recovery_path),
            scope='Actual lower-body command reduced for hand normal-speed protection; true joint/hand limits unchanged'),
        "cloth_recovery": dict(queue=args.cloth_recovery_queue, state_sha256=sha(cloth_path),
            scope='Isolated actual Native crash reproduction with intercepted signal and inferior exit recorded separately'),
        "superseded_unspent_increment": dict(name=args.supersedes_increment,
            budget_sha256=sha(prior_budget_path), unspent_launch_slots=prior_budget['maximum_new_physics_launches'],
            actual_launches_spent=0, new_launch_slots_added=0)}
    budget_path = folder / "budget_registration_v1.json"
    if budget_path.exists() and read(budget_path) != registration:
        raise ValueError("Existing increment differs; do not silently reset or extend it")
    if not budget_path.exists():
        write(budget_path, registration)

    def checkpoint(status, **values):
        write(folder / "state.json", {"schema": "SIM5090_NATURAL_COVERAGE_CONTINUATION_V1",
            "status": status, "time_utc": datetime.now(timezone.utc).isoformat(),
            "budget_sha256": sha(budget_path), "exact_resume_command": shlex.join([
                sys.executable, str(Path(__file__).resolve()), "--after-queue", args.after_queue,
                "--queue-name", args.queue_name, '--control-recovery-queue', args.control_recovery_queue,
                '--cloth-recovery-queue', args.cloth_recovery_queue,
                '--supersedes-increment', args.supersedes_increment]), **values})
        print("NATURAL_COVERAGE_CONTINUATION", status, values, flush=True)

    previous = None
    while True:
        state = read(primary_path)
        if not source_matches(primary) or sha(MATRIX) != registration["matrix_sha256"]:
            checkpoint("PINNED_SOURCE_CHANGED")
            return
        if any(row.get("hard_stop") == "GLOBAL_RESOURCE_LIMIT" for row in state.get("completed", [])):
            checkpoint("GLOBAL_RESOURCE_STOP_IN_PRECEDING_QUEUE")
            return
        if state["status"] == "QUEUE_COMPLETE":
            break
        if state["status"] in ("PINNED_SOURCE_CHANGED", "CHECKPOINT_NOT_COMPLETE"):
            checkpoint("PRECEDING_QUEUE_REQUIRES_TECHNICAL_RECOVERY", preceding_status=state["status"])
            return
        if time.time() - primary_path.stat().st_mtime > 1800:
            checkpoint("PRECEDING_QUEUE_STALE_CHECKPOINT_RETAINED", preceding_status=state["status"])
            return
        marker = state["status"], state.get("active"), len(state.get("completed", []))
        if marker != previous:
            checkpoint("WAITING_FOR_SERIAL_REPRESENTATIVE_QUEUE", preceding_status=marker[0], active=marker[1], completed=marker[2])
            previous = marker
        time.sleep(10)
    required_controls = ("BI_A01_BASIC_CLOTH", "BI_A02_RIGID_BOARD", "BI_A03_EMPTY_CONTROL")
    for scene in required_controls:
        source = (recovery if scene == 'BI_A03_EMPTY_CONTROL' else
            cloth_recovery if scene == 'BI_A01_BASIC_CLOTH' else state)
        rows = [row for row in source["completed"] if row["run_id"].startswith(scene + "_s")]
        if len(rows) != 1:
            raise ValueError("Missing or duplicate actual control regression")
        summary = read(ROOT / rows[0]["raw_path"] / "summary.json")
        if summary.get("hard_stop") or not summary.get("pointgoal_completed"):
            checkpoint("CONTROL_MOTION_TECHNICAL_FAILURE", scene=scene, summary_status=summary.get("status"))
            return
    if shutil.disk_usage(OUT).free < 150 * 1024**3:
        checkpoint("INSUFFICIENT_DISK_SPACE_FOR_RECORDED_COVERAGE")
        return
    checkpoint("RUNNING_EXISTING_PHYSICS_QUEUE", command=shlex.join(command))
    with (folder / "actual_queue.log").open("a", encoding="utf-8") as log:
        result = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
    subprocess.run([sys.executable, str(RUNNER.parent / "checkpoint_sim5090_v3_progress.py")], cwd=ROOT, check=True)
    queue_path = OUT / "queues" / args.queue_name / "state.json"
    result_state = read(queue_path) if queue_path.exists() else {}
    checkpoint("COVERAGE_QUEUE_FINISHED" if result.returncode == 0 else "TECHNICAL_FAILURE_CHECKPOINT_RETAINED",
        return_code=result.returncode, actual_queue_status=result_state.get("status"),
        completed=len(result_state.get("completed", [])), remaining=result_state.get("remaining", []),
        research_complete=False, supervision_and_learning_complete=False)


if __name__ == "__main__":
    main()
