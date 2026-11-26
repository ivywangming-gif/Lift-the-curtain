"""Capture one isolated heavy-curtain native backtrace, then continue coverage."""
from pathlib import Path
import argparse
import os
import signal
import subprocess
import sys
import time

import continue_sim5090_natural_motion_coverage as coverage
from run_sim5090_v1 import ROOT, read, sha, write
from run_sim5090_v3_queue import runtime_environment


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--after-queue', default='v4_2_budget24_representatives')
    parser.add_argument('--coverage-queue-name', default='v4_2_natural_remaining_static_and_cloth49')
    args = parser.parse_args()
    if any(Path(value).name != value for value in (args.after_queue, args.coverage_queue_name)):
        raise ValueError('Queue names must be basenames')
    out = coverage.OUT
    primary_path = out / 'queues' / args.after_queue / 'state.json'
    primary = read(primary_path)
    folder = out / ('queues/v4_heavy_gdb_' + args.after_queue)
    folder.mkdir(parents=True, exist_ok=True)
    import shutil
    snapshot = folder / ("source_" + sha(__file__) + ".py")
    if not snapshot.exists():
        shutil.copyfile(__file__, snapshot)
    original_id = next(row["run_id"] for row in primary["completed"] if row["run_id"].startswith("BI_D_DENSITY_HIGH_s"))
    launch_path = primary_path.parent / "logs" / (original_id + ".launch.json")
    launch = read(launch_path)
    run_id = original_id + "_gdb_reproduction_v1"
    raw = out / "raw" / run_id
    command = launch["command"].copy()
    command[command.index("--run-root") + 1] = str(raw)
    gdb = ["/usr/bin/gdb", "--batch", "-ex", "set pagination off", "-ex", "set confirm off",
        "-ex", "handle SIGSEGV stop print nopass", "-ex", "run",
        "-ex", "thread apply all bt 12", "-ex", "quit", "--args", *command]
    registration = {"schema": "SIM5090_ONE_NATIVE_CRASH_REPRODUCTION_INCREMENT_V1",
        "owner_authorization": primary["owner_authorization"], "maximum_new_launches": 1,
        "maximum_recorded_physics_steps": primary["max_physics_steps"],
        "physics_wall_limit_s": primary["wall_time_limit_s"], "external_timeout_s": 1100,
        "original_launch_sha256": sha(launch_path), "debugger_command": gdb,
        "source_sha256": sha(snapshot), "legacy_ledgers_reset": False,
        "formal_dataset_admission": False,
        "scope": "Isolated reproduction of actual -11 crash; a debugger return code is not a physics validity result"}
    budget = folder / "budget_registration_v1.json"
    if budget.exists() and read(budget) != registration:
        raise ValueError("Crash diagnostic increment changed")
    if not budget.exists():
        write(budget, registration)

    def state(status, completed=None, **extra):
        write(folder / "state.json", {"queue_name": folder.name, "status": status,
            "mode": "physics", "completed": completed or [], "remaining": [] if completed else [run_id],
            "budget_sha256": sha(budget), "research_complete": False,
            "exact_resume_command": [sys.executable, str(Path(__file__).resolve()),
                '--after-queue', args.after_queue, '--coverage-queue-name', args.coverage_queue_name], **extra})
        print("NATIVE_CRASH_DIAGNOSTIC", status, flush=True)

    previous_result = folder / "actual_result_v1.json"
    state("WAITING_FOR_SERIAL_REPRESENTATIVE_QUEUE",
        completed=[read(previous_result)] if previous_result.exists() else None)
    while True:
        preceding = read(primary_path)
        if not coverage.source_matches(primary):
            state("PINNED_SOURCE_CHANGED")
            return
        if any(row.get("hard_stop") == "GLOBAL_RESOURCE_LIMIT" for row in preceding.get("completed", [])):
            state("GLOBAL_RESOURCE_STOP")
            return
        if preceding["status"] == "QUEUE_COMPLETE":
            break
        if preceding["status"] in ("PINNED_SOURCE_CHANGED", "CHECKPOINT_NOT_COMPLETE") or time.time()-primary_path.stat().st_mtime > 1800:
            state("PRECEDING_QUEUE_REQUIRES_TECHNICAL_RECOVERY")
            return
        time.sleep(10)
    if not read(folder / "state.json").get("completed") and not raw.exists():
        state("RUNNING_ISOLATED_GDB_REPRODUCTION", active=run_id)
        timed_out = False
        log_path = folder / "native_debugger.log"
        with log_path.open("x") as log:
            child = subprocess.Popen(gdb, cwd=ROOT, env=runtime_environment(),
                stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            try:
                debugger_code = child.wait(timeout=1100)
            except subprocess.TimeoutExpired:
                timed_out = True
                import psutil
                for descendant in psutil.Process(child.pid).children(recursive=True):
                    try:
                        descendant.kill()
                    except psutil.NoSuchProcess:
                        pass
                os.killpg(child.pid, signal.SIGKILL)
                debugger_code = child.wait()
        text = log_path.read_text(errors="replace")
        caught_segv = "received signal SIGSEGV" in text
        summary = read(raw / "summary.json") if (raw / "summary.json").exists() else {}
        record = {"run_id": run_id, "raw_path": str(raw.relative_to(ROOT)), "mode": "physics",
            "return_code": debugger_code, "debugger_return_code": debugger_code,
            "native_sigsegv_caught": caught_segv, "timed_out": timed_out,
            "inferior_exit_code": None,
            "signal_scope": "Debugger intercepted signal before delivery; this is not an inferred -11 inferior exit status",
            "status": summary.get("status", "NATIVE_SIGSEGV_CAUGHT" if caught_segv else "NO_SUMMARY"),
            "hard_stop": summary.get("hard_stop"), "physics_steps": summary.get("actual_physics_steps"),
            "debugger_log_sha256": sha(log_path), "formal_episode": False}
        state("DIAGNOSTIC_FINISHED", completed=[record])
        write(folder / "actual_result_v1.json", record)
    elif raw.exists() and not previous_result.exists():
        state("INTERRUPTED_DIAGNOSTIC_RETAINED_NO_BUDGET_RESET")
    if previous_result.exists() and read(previous_result).get('hard_stop') == 'GLOBAL_RESOURCE_LIMIT':
        state('GLOBAL_RESOURCE_STOP', completed=[read(previous_result)])
        return
    coverage.main(['--after-queue', args.after_queue, '--queue-name', args.coverage_queue_name])


if __name__ == "__main__":
    main()
