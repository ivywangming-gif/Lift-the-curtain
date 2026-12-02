"""Finite, persistent ordinary-curtain queue (CPU-only until explicit execution).

Registration is explicit; importing this module and --help/--status do no work.
Input: a JSON job list or {"jobs": [...]}. Example job (paths relative to ROOT):
  {"id": "ordinary_reach_01", "ordinary_test": "reach",
   "standing_protocol": "outputs/.../ordinary_protocol_v1.json"}
Other tests: virtual_approach, dock, side, pass. Existing worker options such as
initial_pose, scene_config, rgbd_config and foundation_bank may be supplied.
Optional requires_acceptance: [{"id": "ordinary_reach_01", "field": "retract"}]
reads ONLY ordinary_skill_result.json["acceptance"]["retract"] is True;
omit field for a boolean acceptance. No dependencies are implicit. In particular
controlled cloth/controlled pass jobs can proceed independently of RGB-D docking.
controlled_initialization=true records that provenance; it is not navigation proof.

Future use, with the falcon_isaaclab Python (nothing starts on registration):
  python THIS.py --manifest jobs.json --register --reason 'ordinary skills v1'
  python THIS.py --manifest <printed-versioned-manifest> --max-jobs 24
  python THIS.py --manifest <printed-versioned-manifest> --recover --max-jobs 24
  python THIS.py --status
Repair registration: fresh IDs, --register --reason ... --repair-reason 'problem;
implemented fix; intended recheck'. The first such registration releases the
eight-call reserve ONCE. Initial registration grants 24 calls, even for one job.

For persistence use a separate user service, e.g. systemd-run --user
--unit=sim5090-ordinary-skills --property=KillMode=process
--property=TimeoutStopSec=1900 /absolute/env/bin/python /absolute/THIS.py
--manifest /absolute/registered.json --max-jobs 24. Restart=no is the default;
restart a stopped campaign explicitly with --recover. SIGTERM/SIGINT stop at a
task boundary. The original seven-hour deadline survives recovery.

Worker contract (implemented separately): the common sim5090_falcon_skills.py
CLI accepts --task ordinary_skills --ordinary-test TEST --standing-protocol PATH;
--preflight-only validates ordinary inputs/imports and returns PREFLIGHT_OK_NO_KIT
BEFORE acquiring campaign.lock, creating run-root, or importing/starting Kit.
Actual execution owns OUT.parent/sim5090_v3/campaign.lock (as the common worker
already does); the scheduler never holds that lock across worker launch.
Publish ordinary_progress.json containing physics_steps (native_physics_steps
is also supported), and ordinary_skill_result.json containing acceptance
(bool, or named boolean fields). Summary/final_physics_state provide final steps.
Use the original frozen ONNX, eval mode, unchanged independent physical guards.
No PPO, rendering, supervision collection or administrative capability gates here.
"""
from __future__ import annotations

import argparse
import ast
from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time


ROOT = Path(__file__).resolve().parents[2]
HERE = ROOT / "scripts/round4070_g"
OUT = ROOT / "outputs/round4070_comprehensive_traversability/sim5090_skills_v1"
SCHEMA = "SIM5090_ORDINARY_SKILLS_QUEUE_V1"
ONNX_SHA256 = "8ac8f51875b878a79d9b5782e702b66572697e204ed262e2002b55631f3105d0"
INITIAL_GRANT, REPAIR_GRANT = 24, 8
WALL_S, WORKER_S, GRACE_S = 7 * 3600, 1830, 10
HEARTBEAT_S = 5
TESTS = {"reach", "virtual_approach", "dock", "side", "pass", "locomotion", "workflow"}
PATH_OPTIONS = {"standing_protocol", "initial_pose", "scene_config", "rgbd_config",
                "foundation_bank", "foundation_criteria"}
VALUE_OPTIONS = PATH_OPTIONS | {
    "num_envs", "height", "episode_s", "perturbation_n", "seed", "side",
    "swept_width_m", "robot_mass_scale", "solver_position_iterations",
    "solver_velocity_iterations", "sim_velocity_scale", "physics_dt",
    "command_speed_scale", "cloth_stand_off_m", "arm_task", "upper_target_rate",
    "upper_tracking_weight", "upper_residual_bound", "foundation_level",
    "foundation_contact", "diagnostic_revision", "motion_profile",
    "hand_speed_penalty", "normal_hand_speed_penalty", "velocity_tracking_weight",
    "velocity_tracking_scale", "upper_anchor_coef", "force_profile_offset",
}
FLAG_OPTIONS = {"record", "record_200hz", "disable_periodic_stack_dump",
                "official_upper_residual", "goal_feedback", "goal_integral_feedback"}
METADATA = {"id", "mode", "task", "ordinary_test", "requires_acceptance",
            "controlled_initialization", "description", "fixed_height"}


def now():
    return datetime.now(timezone.utc).isoformat()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False,
                                     separators=(",", ":")).encode()).hexdigest()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write(path, value):
    """Atomic and durable, including the directory entry, across runner death."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=path.name + ".", dir=path.parent)
    try:
        with os.fdopen(fd, "w") as handle:
            json.dump(value, handle, indent=2, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


@contextmanager
def queue_lock():
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "ordinary_skills_queue.lock").open("a+") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def path_value(value):
    path = Path(value)
    return (ROOT / path).resolve() if not path.is_absolute() else path.resolve()


def normalize_jobs(jobs):
    if not isinstance(jobs, list) or not jobs:
        raise ValueError("A nonempty manifest job list is required")
    result = []
    for source in jobs:
        job = dict(source)
        unknown = set(job) - VALUE_OPTIONS - FLAG_OPTIONS - METADATA
        if unknown:
            raise ValueError(f"Unsupported worker/job options: {sorted(unknown)}")
        name = job.get("id", "")
        if (not isinstance(name, str) or not name or len(name) > 120
                or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for c in name)):
            raise ValueError("Job id must be a simple unique filename")
        if job.get("ordinary_test") not in TESTS:
            raise ValueError(f"{name}: ordinary_test must be one of {sorted(TESTS)}")
        if job.get("mode", "eval") != "eval" or job.get("task", "ordinary_skills") != "ordinary_skills":
            raise ValueError("Original ONNX ordinary_skills eval only; no checkpoint or PPO")
        job.update(mode="eval", task="ordinary_skills")
        for key, value in {"num_envs": 1, "height": .77, "record_200hz": True,
                           "official_upper_residual": True, "perturbation_n": 0,
                           "physics_dt": .005, "disable_periodic_stack_dump": True}.items():
            job.setdefault(key, value)
        if job["ordinary_test"] in {"reach", "pass"}:
            job.setdefault("cloth_stand_off_m", .42)
        if job["num_envs"] != 1 or job["height"] != .77 or job["record_200hz"] is not True:
            raise ValueError("Ordinary campaign uses one robot, 0.77m command, raw 200Hz recording")
        if job["official_upper_residual"] is not True or job["perturbation_n"] != 0 or job["physics_dt"] != .005:
            raise ValueError("Original official residual, no perturbations, 200Hz physics required")
        if job.get("fixed_height", True) is not True:
            raise ValueError("Fixed height command is required")
        for key in FLAG_OPTIONS | {"controlled_initialization"}:
            if key in job and not isinstance(job[key], bool):
                raise ValueError(f"{name}: {key} must be boolean")
        if not job.get("standing_protocol"):
            raise ValueError(f"{name}: standing_protocol required")
        for key in PATH_OPTIONS & job.keys():
            if job[key] is None or str(job[key]).lower() in {"none", "null", ""}:
                raise ValueError(f"{name}: omit absent path options; never pass literal None")
            job[key] = str(path_value(job[key]))
        requirements = job.setdefault("requires_acceptance", [])
        if not isinstance(requirements, list):
            raise ValueError("requires_acceptance must be a list")
        for req in requirements:
            if (not isinstance(req, dict) or not {"id"} <= req.keys()
                    or set(req) - {"id", "field"} or req["id"] == name
                    or ("field" in req and not isinstance(req["field"], str))):
                raise ValueError(f"{name}: invalid acceptance dependency")
        result.append(job)
    ids = [j["id"] for j in result]
    if len(ids) != len(set(ids)):
        raise ValueError("NEVER_REPLAY_ID: duplicate job id")
    by_id = {j["id"]: j for j in result}
    visiting, visited = set(), set()

    def visit(name):
        if name in visiting:
            raise ValueError("Cyclic acceptance dependencies")
        if name in visited:
            return
        visiting.add(name)
        for req in by_id[name]["requires_acceptance"]:
            if req["id"] not in by_id:
                raise ValueError(f"Unknown ordinary dependency: {req['id']}")
            visit(req["id"])
        visiting.remove(name)
        visited.add(name)

    for name in ids:
        visit(name)
    return result


def source_files():
    """Current worker/common local Python closure; never copy an old snapshot."""
    pending = [HERE / name for name in ("sim5090_falcon_skills.py",
               "sim5090_ordinary_skills.py", "run_sim5090_v3_queue.py", Path(__file__).name)]
    pending += list(HERE.glob("sim5090_falcon_*.py"))
    pending += list(HERE.glob("sim5090_standing_*.py"))
    pending += list(HERE.glob("sim5090_rgbd_*.py"))
    found = set()
    while pending:
        path = pending.pop().resolve()
        if path in found:
            continue
        tree = ast.parse(path.read_text(), filename=str(path))
        found.add(path)
        names = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names.extend(n.name for n in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                names.append(node.module)
                names.extend(node.module + "." + n.name for n in node.names)
            elif (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                  and node.func.attr == "import_module" and node.args
                  and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str)):
                names.append(node.args[0].value)
        for name in names:
            for base in (HERE, ROOT, path.parent):
                target = base.joinpath(*name.split("."))
                candidates = [target.with_suffix(".py"), target / "__init__.py"]
                candidates += [p / "__init__.py" for p in target.parents if p.is_relative_to(ROOT)]
                pending.extend(p for p in candidates if p.is_file() and p.is_relative_to(ROOT))
    return sorted(found)


def input_hashes(jobs):
    paths = {Path(j[k]) for j in jobs for k in PATH_OPTIONS & j.keys()}
    return {str(p): sha(p) for p in sorted(paths)}


def versions():
    return sorted((p for p in OUT.glob("ordinary_skill_queue_v*.json")
                   if p.stem.rsplit("_v", 1)[-1].isdigit()),
                  key=lambda p: int(p.stem.rsplit("_v", 1)[-1]))


def finish_registration():
    """Replay only a metadata transaction, never a worker attempt."""
    journal = OUT / "ORDINARY_SKILLS_REGISTRATION_PENDING.json"
    if not journal.exists():
        return
    tx = read(journal)
    ledger_path = OUT / "budget_ledger.json"
    current = read(ledger_path)
    if digest(current) == tx["ledger_before_digest"]:
        write(ledger_path, tx["ledger_after"])
    elif digest(current) != digest(tx["ledger_after"]):
        raise RuntimeError("Registration transaction conflicts with newer ledger; evidence preserved")
    target = Path(tx["manifest_path"])
    if target.exists() and read(target) != tx["manifest"]:
        raise RuntimeError("Existing versioned ordinary manifest differs")
    write(target, tx["manifest"])
    journal.unlink()


def register(manifest_jobs, reason, *, repair_reason=None, continuation_hours=None, rolling=False):
    """Explicit metadata-only append. Initial grant=24, optional repair grant=8 once.

    manifest_jobs contains NEW IDs only; existing ordinary jobs are carried into
    the next version. A repair reason describes the technical problem and fix.
    This function is deliberately never called by run_queue().
    """
    if not isinstance(reason, str) or not reason.strip():
        raise ValueError("Registration reason required")
    if repair_reason is not None and (not isinstance(repair_reason, str) or not repair_reason.strip()):
        raise ValueError("Conditional repair requires an explicit technical reason")
    if continuation_hours is not None and not 1<=continuation_hours<=7:
        raise ValueError('Explicit continuation window must be between one and seven hours')
    if not isinstance(manifest_jobs, list) or (not manifest_jobs and continuation_hours is None and repair_reason is None):
        raise ValueError("Register a nonempty list of NEW job IDs")
    with queue_lock():
        finish_registration()
        prior_paths = versions()
        prior = read(prior_paths[-1]) if prior_paths else None
        rolling=bool(rolling or (prior and prior.get('execution_policy',{}).get('mode')=='OWNER_ROLLING_20261201'))
        if not manifest_jobs and repair_reason and (prior is None or all(sha(p)==prior['sources'].get(p.relative_to(ROOT).as_posix()) for p in source_files())):
            raise ValueError('Source-only repair requires changed execution source and prior manifest')
        if continuation_hours is not None and prior is None:
            raise ValueError('Continuation requires preserved prior manifest and checkpoint')
        if repair_reason and prior is None:
            raise ValueError("Register the initial 24-call allocation before any conditional repair")
        old_jobs = prior["jobs"] if prior else []
        jobs = normalize_jobs(old_jobs + manifest_jobs)
        old_ids = {j["id"] for j in old_jobs}
        if any(j["id"] in old_ids or (OUT / "queue" / j["id"]).exists()
               or (OUT / "ordinary_skills_queue" / j["id"]).exists() for j in manifest_jobs):
            raise ValueError("NEVER_REPLAY_ID: already registered or existing run")
        ledger_path = OUT / "budget_ledger.json"
        ledger = read(ledger_path)
        last = ledger["events"][-1]
        if not prior and (last["new_total_native_invocations"], last["new_total_training_updates"],
                          last["used_training_updates_before_increment"]) != (186, 1472, 1418):
            raise ValueError("Expected preserved legacy baseline 186 native / 1472 PPO, 1418 used")
        reserve_released = bool((prior and prior["repair_reserve_released"]) or repair_reason)
        grant = INITIAL_GRANT if not prior else REPAIR_GRANT if repair_reason and not prior["repair_reserve_released"] else 0
        allowance = prior['native_allocation'] if prior else INITIAL_GRANT
        allowance=max(allowance,INITIAL_GRANT + (REPAIR_GRANT if reserve_released else 0))
        # Disposed dependency skips used no Native invocation. Preserve those
        # IDs while assigning their unused capacity to explicit repair tasks.
        checkpoint=safe_read(OUT/'ORDINARY_SKILLS_CHECKPOINT.json')
        disposed={r['id'] for r in checkpoint.get('completed',[])}
        used=checkpoint.get('native_invocations_used',0)
        pending=sum(j['id'] not in disposed for j in jobs)
        projected=used+pending+1  # One representative Native renderer reserved.
        if rolling:
            # Owner 2026-12-01: capacity follows concrete implemented task IDs,
            # never resets historical use and has no fixed campaign deadline.
            expanded=max(allowance,projected)
            grant+=expanded-allowance
            allowance=expanded
        if projected > allowance:
            raise ValueError(f"Finite allocation {allowance}: used {used} + pending {pending} + render1 = {projected}")
        model = ROOT / "external_inputs/falcon/g1_29dof.onnx"
        if sha(model) != ONNX_SHA256:
            raise ValueError("Frozen original ONNX hash mismatch")
        files = source_files()  # Requires the new worker to actually exist.
        inputs = input_hashes(jobs)
        version = prior["version"] + 1 if prior else 1
        snapshot = Path(tempfile.mkdtemp(prefix=f"ordinary_skill_sources_v{version}_", dir=OUT))
        sources = {}
        for live in files:
            relative = live.relative_to(ROOT).as_posix()
            saved = snapshot / relative
            saved.parent.mkdir(parents=True, exist_ok=True)
            saved.write_bytes(live.read_bytes())
            sources[relative] = sha(saved)
        event = dict(version=last["version"] + 1, utc=now(),
            additional_native_invocations=grant,
            new_total_native_invocations=last["new_total_native_invocations"] + grant,
            additional_training_updates=0, new_total_training_updates=last["new_total_training_updates"],
            used_native_invocations_before_increment=max(last["used_native_invocations_before_increment"],
                len(list(OUT.rglob("run_config.json"))) + len(list(OUT.glob("render_baseline_*.log")))),
            used_training_updates_before_increment=last["used_training_updates_before_increment"],
            historical_usage_note="Legacy events retained; ordinary attempt usage is in ORDINARY_SKILLS_CHECKPOINT.json",
            queue_family="ordinary_skills", ordinary_version=version,
            ordinary_native_allocation=allowance, repair_reason=repair_reason,
            invocation_accounting=dict(used_physics=used,pending_physics=pending,reserved_renderer=1,projected_native_calls=projected,disposed_task_ids=len(disposed)),
            authorization="Owner ordinary-curtain finite 24 + conditional 8 technical repair calls", reason=reason)
        if rolling:event['authorization']='2026-12-01 owner explicitly authorized rolling ordinary-curtain simulation/targeted training; no fixed32-call or short-window stop'
        window=None
        if continuation_hours is not None:
            if not checkpoint or time.time()<checkpoint['deadline_epoch'] or checkpoint.get('current_job'):
                raise ValueError('Continuation requires expired original window and no in-flight task')
            window=dict(prior_deadline_epoch=checkpoint['deadline_epoch'],start_epoch=time.time(),duration_hours=continuation_hours,authorization='Owner continue after interrupted ordinary-skills session',reason=reason)
            window['deadline_epoch']=window['start_epoch']+continuation_hours*3600
            event['continuation_window']=window
        manifest = dict(schema=SCHEMA, version=version, registered_utc=now(), reason=reason,
            repair_reason=repair_reason, repair_reserve_released=reserve_released,
            native_allocation=allowance, legacy_baseline=dict(native_ceiling=186,
                training_ceiling=1472, training_used=1418), budget_event=event,
            parent_manifest_sha256=sha(prior_paths[-1]) if prior else None,
            source_snapshot=str(snapshot), sources=sources, inputs=inputs,
            frozen_onnx=dict(path=str(model), sha256=ONNX_SHA256), jobs=jobs,
            wall_s=WALL_S, worker_wall_s=WORKER_S,
            resource_limits=dict(gpu_mib=24576, rss_mib=36864, available_ram_mib=4096, disk_gib=80))
        if window is not None:manifest['continuation_window']=window
        if rolling:manifest['execution_policy']=dict(mode='OWNER_ROLLING_20261201',fixed_campaign_deadline=False,capacity_for_registered_tasks_only=True,authorization=event['authorization'])
        after = dict(ledger, events=ledger["events"] + [event])
        target = OUT / f"ordinary_skill_queue_v{version}.json"
        write(OUT / "ORDINARY_SKILLS_REGISTRATION_PENDING.json", dict(manifest_path=str(target),
              manifest=manifest, ledger_before_digest=digest(ledger), ledger_after=after))
        finish_registration()
        return dict(manifest, manifest_path=str(target))


def validate_manifest(path):
    manifest = read(path)
    if manifest.get("schema") != SCHEMA:
        raise ValueError("Use an explicitly registered ordinary manifest, not a legacy skill queue")
    registered = OUT / f"ordinary_skill_queue_v{manifest['version']}.json"
    if not registered.is_file() or sha(registered) != sha(path):
        raise ValueError("Manifest differs from the immutable registered version")
    normalize_jobs(manifest["jobs"])
    if manifest["budget_event"] not in read(OUT / "budget_ledger.json")["events"]:
        raise ValueError("Ordinary allocation event absent from preserved ledger")
    rolling=manifest.get('execution_policy',{}).get('mode')=='OWNER_ROLLING_20261201'
    expected = manifest['budget_event']['ordinary_native_allocation'] if rolling else INITIAL_GRANT + (REPAIR_GRANT if manifest["repair_reserve_released"] else 0)
    accounting=manifest['budget_event'].get('invocation_accounting')
    projected=(accounting['used_physics']+accounting['pending_physics']+accounting['reserved_renderer']) if accounting else len(manifest['jobs'])
    if manifest["native_allocation"] != expected or projected > expected:
        raise ValueError("Invalid finite ordinary allocation")
    return manifest


def validate_hashes(manifest, job):
    snapshot = Path(manifest["source_snapshot"])
    for relative, expected in manifest["sources"].items():
        # Validate live code that will really execute, AND its evidence snapshot.
        for path in (ROOT / relative, snapshot / relative):
            if not path.is_file() or sha(path) != expected:
                raise ValueError(f"SOURCE_HASH_MISMATCH: {path}")
    model = manifest["frozen_onnx"]
    if model["sha256"] != ONNX_SHA256 or sha(model["path"]) != ONNX_SHA256:
        raise ValueError("FROZEN_ONNX_HASH_MISMATCH")
    for key in PATH_OPTIONS & job.keys():
        path = job[key]
        if path not in manifest["inputs"] or sha(path) != manifest["inputs"][path]:
            raise ValueError(f"INPUT_HASH_MISMATCH: {path}")


def command(job, run):
    argv = [sys.executable, "-u", str(HERE / "sim5090_falcon_skills.py"),
            "--mode", "eval", "--task", "ordinary_skills", "--ordinary-test", job["ordinary_test"],
            "--run-root", str(run), "--fixed-height", "--wall-limit-s", "1800"]
    for key in sorted(VALUE_OPTIONS & job.keys()):
        argv.extend(("--" + key.replace("_", "-"), str(job[key])))
    for key in sorted(FLAG_OPTIONS):
        if job.get(key):
            argv.append("--" + key.replace("_", "-"))
    return argv


def runtime_environment():
    # Exact common worker environment, including USD libraries and thread caps.
    from run_sim5090_v3_queue import runtime_environment as common_environment
    return common_environment()


def resources(worker_pid=None):
    """Only called by explicit execution, never registration/status/import."""
    import psutil
    import shutil
    gpu = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used",
        "--format=csv,noheader,nounits"], text=True, timeout=10)
    procs = {os.getpid(): psutil.Process()}
    if worker_pid:
        try:
            worker = psutil.Process(worker_pid)
            procs.update({p.pid: p for p in [worker] + worker.children(recursive=True)})
        except psutil.NoSuchProcess:
            pass
    rss = 0
    for proc in procs.values():
        try:
            rss += proc.memory_info().rss
        except psutil.NoSuchProcess:
            pass
    current = dict(gpu_mib=int(gpu.strip().splitlines()[0]), rss_mib=rss / 1024**2,
                   available_ram_mib=psutil.virtual_memory().available / 1024**2,
                   disk_gib=shutil.disk_usage(ROOT).free / 1024**3)
    if (current["gpu_mib"] > 24576 or current["rss_mib"] > 36864
            or current["available_ram_mib"] < 4096 or current["disk_gib"] < 80):
        raise RuntimeError("GLOBAL_RESOURCE_LIMIT: " + json.dumps(current))
    return current


def kit_available():
    # Only a probe. The common worker is the authoritative holder of this lock.
    path = OUT.parent / "sim5090_v3/campaign.lock"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return False
    return True


def safe_read(path):
    try:
        value = read(path)
        return value if isinstance(value, dict) else {}
    except (OSError, ValueError):
        return {}


def progress(run):
    observed, paths = [], []
    for name in ("ordinary_skill_progress.json", "ordinary_progress.json", "progress.json", "state.json",
                 "final_physics_state.json", "summary.json", "ordinary_skill_result.json"):
        path = run / name
        record = safe_read(path)
        steps = record.get("native_physics_steps", record.get("physics_steps", record.get("native_steps")))
        if isinstance(steps, int) and not isinstance(steps, bool) and steps >= 0:
            observed.append(steps)
            paths.append(str(path))
    return dict(native_physics_steps=max(observed, default=0), step_evidence=paths)


def identity(pid):
    try:
        fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
        if fields[0] == "Z":
            return None
        return dict(pid=pid, start_ticks=fields[19],
                    boot_id=Path("/proc/sys/kernel/random/boot_id").read_text().strip())
    except (OSError, IndexError):
        return None


def matches_worker(pid, run):
    try:
        args = Path(f"/proc/{pid}/cmdline").read_bytes().decode().split("\0")
        return str(run) in args and str(HERE / "sim5090_falcon_skills.py") in args and identity(pid) is not None
    except OSError:
        return False


def find_worker(attempt):
    """Also closes the Popen-before-checkpoint crash window; no arbitrary PID adoption."""
    token = attempt.get("worker_identity")
    if token and identity(token["pid"]) == token and matches_worker(token["pid"], Path(attempt["run"])):
        return token
    matches = [identity(int(p.name)) for p in Path("/proc").iterdir()
               if p.name.isdigit() and matches_worker(int(p.name), Path(attempt["run"]))]
    if len(matches) > 1:
        raise RuntimeError("Multiple workers for one attempt; preserve state without replay")
    return matches[0] if matches else None


def dependency_state(job, completed):
    done = {r["id"]: r for r in completed}
    waiting = False
    for req in job["requires_acceptance"]:
        row = done.get(req["id"])
        if row is None:
            waiting = True
            continue
        if row["status"] not in ("COMPLETED", "TASK_INCOMPLETE") or (row["status"] == "TASK_INCOMPLETE" and "field" not in req):
            return "FAILED"
        result_path = OUT / "ordinary_skills_queue" / req["id"] / "ordinary_skill_result.json"
        actual = safe_read(result_path)
        if not actual or sha(result_path) != row.get("result_sha256"):
            return "FAILED"
        accepted = actual.get("acceptance")
        if "field" in req:
            accepted = accepted.get(req["field"]) if isinstance(accepted, dict) else None
        if accepted is not True:
            return "FAILED"
    return "WAITING" if waiting else "READY"


def execution_digest(manifest, job):
    # Exclude id/seed, so merely renaming a broken attempt cannot reset a fuse.
    return digest(dict(sources=manifest["sources"], inputs={j: manifest["inputs"][job[j]]
                       for j in PATH_OPTIONS & job.keys()}, test=job["ordinary_test"]))


def classify_ordinary_result(job, attempt, observed, actual, summary, failure):
    """Separate native protection, incomplete capability, and execution errors."""
    physical = actual.get("physical_error")
    failures = actual.get("failures") or summary.get("failures")
    if physical or failures:
        reasons = [str(physical)] if physical else []
        if isinstance(failures, list):
            reasons += [str(row.get("technical_failure") or row.get("reason") or row)
                        if isinstance(row, dict) else str(row) for row in failures]
        elif failures:
            reasons.append(f"native control failure count: {failures}")
        return "PHYSICAL_PROTECTION_STOP", "; ".join(dict.fromkeys(reasons))
    if attempt.get("stop_reason") or failure or attempt.get("returncode") not in (None, 0):
        reason = attempt.get("stop_reason") or failure.get("reason") or f"worker returncode={attempt.get('returncode')}"
        return "TECHNICAL_FAILURE", reason
    if observed["native_physics_steps"] <= 0 or not actual:
        return "TECHNICAL_FAILURE", "Missing actual physics steps or ordinary result"
    if actual.get("technical_error"):
        return "TASK_INCOMPLETE", str(actual["technical_error"])
    if actual.get("phase") != "complete":
        return "TASK_INCOMPLETE", f"terminal phase={actual.get('phase')!r}; complete phase not reached"
    if summary and summary.get("status") != "COMPLETED":
        return "TASK_INCOMPLETE", f"worker summary status={summary.get('status')!r}"
    # Unrelated false fields (e.g. passage on an empty reach) are not required.
    required = {
        "reach": ("full_return", "ordinary_probe" if job.get("foundation_contact") == "normal" else "reach"),
        "virtual_approach": ("virtual_approach",),
        "dock": ("docking",), "side": ("side",), "pass": ("safe_advance" if job.get('foundation_contact')=='empty' else "passage",),
        "locomotion": ("locomotion",), "workflow": ("docking","side","passage"),
    }[job["ordinary_test"]]
    protocol=read(job['standing_protocol'])if job.get('standing_protocol')else{}
    if protocol.get('core_protocol')=='CORE_V1':
        # Core uses a normal-gait approach, not the legacy workflow's docking
        # acceptance object. Completed execution is distinct from a reference
        # label; the independent dataset auditor still certifies P/B/U.
        required=('full_return','passage')if protocol['core_role']=='reference_pass'else('full_return',)
    acceptance = actual.get("acceptance")
    if isinstance(acceptance, dict):
        missing = [key for key in required if acceptance.get(key) is not True]
        if missing:
            return "TASK_INCOMPLETE", "ACCEPTANCE_NOT_MET: " + ", ".join(missing)
    elif acceptance is not True:
        return "TASK_INCOMPLETE", "Task acceptance is absent or false"
    return "COMPLETED", None


def run_queue(manifest_path, *, max_jobs=None, recover=False):
    statepath = OUT / "ORDINARY_SKILLS_CHECKPOINT.json"
    with queue_lock():
        manifest = validate_manifest(manifest_path)
        state = read(statepath) if statepath.exists() else None
        if state is not None and not recover:
            raise ValueError("Checkpoint exists: use --recover explicitly; no automatic replay/reset")
        if state is None and recover:
            raise ValueError("No ordinary checkpoint to recover")
        window=manifest.get('continuation_window')
        if state is not None and recover and window and state['deadline_epoch']==window['prior_deadline_epoch']:
            state.setdefault('deadline_history',[]).append(dict(deadline_epoch=state['deadline_epoch'],continued_by_manifest=str(manifest_path),window=window))
            state['deadline_epoch']=window['deadline_epoch']
        if state is None:
            state = dict(schema="SIM5090_ORDINARY_SKILLS_CHECKPOINT_V1", started_utc=now(),
                         deadline_epoch=time.time() + WALL_S, completed=[], attempts=[],
                         current_job=None, worker_pid=None, native_physics_steps=0)
        previous = {j["id"]: j for j in state.get("manifest_jobs", [])}
        current = {j["id"]: j for j in manifest["jobs"]}
        if any(current.get(k) != v for k, v in previous.items()):
            raise ValueError("Recovery cannot remove/revise previously registered IDs")
        state.update(manifest=str(Path(manifest_path).resolve()), manifest_sha256=sha(manifest_path),
                     manifest_jobs=manifest["jobs"], native_allocation=manifest["native_allocation"])
        rolling=manifest.get('execution_policy',{}).get('mode')=='OWNER_ROLLING_20261201'
        state['execution_policy']=manifest.get('execution_policy',{})
        def window_exceeded():
            return not rolling and time.time()+WORKER_S+GRACE_S>state['deadline_epoch']
        stopped = False

        def stop(signum, frame):
            nonlocal stopped
            stopped = True

        old_handlers = {sig: signal.signal(sig, stop) for sig in (signal.SIGTERM, signal.SIGINT)}

        def save(status, **extra):
            state.update(status=status, runner_pid=os.getpid(), heartbeat_utc=now(), **extra)
            disposed = {r["id"] for r in state["completed"]}
            state["remaining_jobs"] = [j["id"] for j in manifest["jobs"] if j["id"] not in disposed]
            state["native_invocations_used"] = sum(a.get("native_charged", False) for a in state["attempts"])
            state["research_complete"] = False
            write(statepath, state)

        def dispose(job, status, reason, **extra):
            state["completed"].append(dict(id=job["id"], status=status, reason=reason, utc=now(), **extra))
            save("TASK_BOUNDARY", current_job=None, worker_pid=None, native_physics_steps=0)

        def monitor(attempt, child=None):
            run = Path(attempt["run"])
            token = attempt.get("worker_identity")
            while token and identity(token["pid"]) == token:
                if child is not None and child.poll() is not None:
                    break
                observed = progress(run)
                if (run / "run_config.json").exists() or observed["native_physics_steps"] > 0:
                    attempt["native_charged"] = True
                reason = None
                try:
                    state["resources"] = resources(token["pid"])
                except Exception as exc:
                    reason = str(exc)
                elapsed = time.time() - attempt["started_epoch"]
                if reason or elapsed >= WORKER_S:
                    attempt.setdefault("stop_reason", reason or "WORKER_1830S_TIMEOUT")
                    attempt.setdefault("terminate_epoch", time.time())
                    sig = signal.SIGKILL if time.time() - attempt["terminate_epoch"] >= GRACE_S else signal.SIGTERM
                    # Worker owns a fresh process group, including any native children.
                    if identity(token["pid"]) == token:
                        try:
                            os.killpg(token["pid"], sig)
                        except ProcessLookupError:
                            pass
                save("STOPPING_WORKER" if attempt.get("stop_reason") else "RUNNING",
                     current_job=attempt["id"], worker_pid=token["pid"], **observed)
                time.sleep(HEARTBEAT_S)
            if child is not None:
                attempt["returncode"] = child.wait()
            observed = progress(run)
            attempt.update(**observed, finished_utc=now(), status="FINISHED")
            attempt["native_charged"] = bool(attempt.get("native_charged") or (run / "run_config.json").exists()
                                              or observed["native_physics_steps"] > 0)
            actual = safe_read(run / "ordinary_skill_result.json")
            failure = safe_read(run / "failure.json")
            job = current[attempt["id"]]
            summary = safe_read(run / "summary.json")
            status, reason = classify_ordinary_result(job, attempt, observed, actual, summary, failure)
            # Persist the fuse in the SAME write as disposition. A crash between
            # two writes must not lose a zero-step failure and launch the next ID.
            if observed["native_physics_steps"] == 0:
                state["zero_step_circuit"] = dict(manifest_sha256=attempt.get("manifest_sha256", state["manifest_sha256"]),
                    execution_digest=attempt["execution_digest"], failed_job=job["id"], reason=reason)
            dispose(job, status, reason, **observed, returncode=attempt.get("returncode"),
                    acceptance=actual.get("acceptance"), physical_error=actual.get("physical_error"),
                    failures=actual.get("failures"), technical_error=actual.get("technical_error"),
                    terminal_phase=actual.get("phase"),
                    result_sha256=sha(run / "ordinary_skill_result.json") if actual else None,
                    controlled_initialization=job.get("controlled_initialization", False))
            if observed["native_physics_steps"] == 0:
                save("ZERO_STEP_CIRCUIT_BREAKER", current_job=None, worker_pid=None)
                return False
            if attempt.get("stop_reason", "").startswith("GLOBAL_RESOURCE_LIMIT"):
                save("GLOBAL_RESOURCE_STOP", current_job=None, worker_pid=None)
                return False
            return True

        try:
            save("RECOVERING" if recover else "STARTING")
            disposed = {r["id"] for r in state["completed"]}
            for attempt in state["attempts"]:
                if attempt["id"] in disposed:
                    continue
                token = find_worker(attempt)
                if token:
                    attempt["worker_identity"] = token
                elif attempt.get("status") == "PREPARED":
                    # A runner may die after Popen but before recording its PID.
                    # With no live worker/raw evidence, keep this ID isolated.
                    attempt["returncode"] = -1
                if not monitor(attempt):
                    return
            circuit = state.get("zero_step_circuit")
            if circuit:
                failed = current[circuit["failed_job"]]
                if (not manifest.get("repair_reason") or state["manifest_sha256"] == circuit["manifest_sha256"]
                        or execution_digest(manifest, failed) == circuit["execution_digest"]):
                    save("ZERO_STEP_CIRCUIT_BREAKER", current_job=None, worker_pid=None)
                    return
                state["zero_step_circuit_history"] = state.get("zero_step_circuit_history", []) + [state.pop("zero_step_circuit")]
            admitted = 0
            while True:
                pending = [j for j in manifest["jobs"] if j["id"] not in {r["id"] for r in state["completed"]}]
                if not pending:
                    save("PAUSED_AT_JOB_BOUNDARY" if stopped else "FINITE_QUEUE_ENDED", current_job=None, worker_pid=None,
                         boundary_stop_requested=bool(stopped))
                    return
                if stopped or (max_jobs is not None and admitted >= max_jobs):
                    save("PAUSED_AT_JOB_BOUNDARY", current_job=None, worker_pid=None,
                         boundary_stop_requested=bool(stopped))
                    return
                if window_exceeded():
                    save("WALLTIME_BOUNDARY", current_job=None, worker_pid=None)
                    return
                for job in pending:
                    dependency = dependency_state(job, state["completed"])
                    if dependency == "FAILED":
                        dispose(job, "DEPENDENCY_NOT_ACCEPTED", "Explicit ordinary acceptance prerequisite failed", native_physics_steps=0)
                        break
                    if dependency == "READY":
                        break
                else:
                    raise RuntimeError("Unresolvable ordinary dependency graph")
                if dependency == "FAILED":
                    continue
                run = OUT / "ordinary_skills_queue" / job["id"]
                if run.exists():
                    # Never overwrite raw evidence, even after checkpoint loss.
                    state["attempts"].append(dict(id=job["id"], status="ISOLATED_EXISTING_RUN",
                        run=str(run), native_charged=True, execution_digest=execution_digest(manifest, job)))
                    dispose(job, "ISOLATED_EXISTING_RUN", "Existing run preserved; no replay", **progress(run))
                    continue
                if state["native_invocations_used"] >= manifest["native_allocation"]-1:
                    save("NATIVE_BUDGET_EXHAUSTED", current_job=None, worker_pid=None)
                    return
                if not kit_available():
                    save("WAITING_CAMPAIGN_LOCK", current_job=None, worker_pid=None)
                    time.sleep(HEARTBEAT_S)
                    continue
                fingerprint = execution_digest(manifest, job)
                if fingerprint in state.get("preflight_failures", {}):
                    dispose(job, "PREFLIGHT_FAILURE_NOT_REPEATED", state["preflight_failures"][fingerprint],
                            native_physics_steps=0, native_charged=False)
                    continue
                argv = command(job, run)
                try:
                    save("PREFLIGHT", current_job=job["id"], worker_pid=None, native_physics_steps=0)
                    validate_hashes(manifest, job)
                    state["resources"] = resources()
                    check = subprocess.run(argv + ["--preflight-only"], cwd=ROOT, env=runtime_environment(),
                                           capture_output=True, text=True, timeout=90)
                    report = dict(returncode=check.returncode, stdout=check.stdout[-6000:],
                                  stderr=check.stderr[-6000:], kit_started=False, utc=now())
                    write(OUT / "ordinary_skills_preflight" / (job["id"] + ".json"), report)
                    if check.returncode or "PREFLIGHT_OK_NO_KIT" not in check.stdout:
                        raise ValueError("CPU_PREFLIGHT_FAILED: " + (check.stderr or check.stdout)[-3000:])
                    # The preflight process could have raced a source/config edit.
                    validate_hashes(manifest, job)
                except Exception as exc:
                    reason = f"{type(exc).__name__}: {exc}"
                    state.setdefault("preflight_failures", {})[fingerprint] = reason
                    dispose(job, "PREFLIGHT_FAILED", reason, native_physics_steps=0, native_charged=False)
                    if any(marker in reason for marker in ("HASH_MISMATCH", "GLOBAL_RESOURCE_LIMIT",
                           "invalid choice:", "unrecognized arguments:", "ModuleNotFoundError", "ImportError")):
                        save("PREFLIGHT_STOP_NO_NATIVE_CHARGE", current_job=None, worker_pid=None)
                        return
                    continue
                if stopped or window_exceeded():
                    continue  # Recheck at the boundary, never launch after SIGTERM.
                if not kit_available():
                    continue
                attempt = dict(id=job["id"], run=str(run), argv=argv, status="PREPARED",
                    started_epoch=time.time(), utc=now(), native_charged=False,
                    execution_digest=fingerprint, manifest=state["manifest"], manifest_sha256=state["manifest_sha256"])
                state["attempts"].append(attempt)
                save("PREPARED", current_job=job["id"], worker_pid=None)
                log = OUT / "ordinary_skills_logs" / (job["id"] + ".log")
                log.parent.mkdir(parents=True, exist_ok=True)
                try:
                    with log.open("x") as handle:
                        child = subprocess.Popen(argv, cwd=ROOT, env=runtime_environment(), stdout=handle,
                                                 stderr=subprocess.STDOUT, start_new_session=True)
                    attempt.update(status="RUNNING", worker_identity=identity(child.pid), log=str(log))
                    save("RUNNING", current_job=job["id"], worker_pid=child.pid)
                except OSError as exc:
                    attempt.update(returncode=-1, stop_reason=f"POPEN_FAILED: {exc}")
                    child = None
                admitted += 1
                if not monitor(attempt, child):
                    return
        finally:
            for sig, handler in old_handlers.items():
                signal.signal(sig, handler)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manifest", type=Path, help="JSON jobs to register, or registered ordinary manifest to execute")
    parser.add_argument("--max-jobs", type=int, help="Maximum worker attempts in this invocation (allocation/deadline also apply)")
    parser.add_argument("--recover", action="store_true", help="Explicit recovery; retain IDs, usage and original seven-hour deadline")
    parser.add_argument("--status", action="store_true", help="Read ordinary checkpoint only")
    parser.add_argument("--register", action="store_true", help="Explicit metadata-only registration; never starts Kit")
    parser.add_argument("--reason")
    parser.add_argument("--repair-reason", help="Explicit technical problem and implemented fix; releases at most eight extra calls once")
    parser.add_argument('--continuation-hours',type=float,help='Explicit versioned window after prior deadline expired; never changes invocation or PPO allowance')
    parser.add_argument('--rolling',action='store_true',help='Owner20261201 rolling policy; append exact registered capacity and preserve prior usage/deadlines as history')
    args = parser.parse_args()
    if args.status:
        path = OUT / "ORDINARY_SKILLS_CHECKPOINT.json"
        print(json.dumps(read(path) if path.exists() else {"status": "NOT_STARTED"}, indent=2))
        return
    if not args.manifest:
        parser.error("--manifest required")
    if args.max_jobs is not None and args.max_jobs < 1:
        parser.error("--max-jobs must be positive")
    if args.register:
        if not args.reason or args.recover:
            parser.error("--register needs --reason and cannot be combined with --recover")
        payload = read(args.manifest)
        jobs = payload["jobs"] if isinstance(payload, dict) else payload
        print(register(jobs, args.reason, repair_reason=args.repair_reason,continuation_hours=args.continuation_hours,rolling=args.rolling)["manifest_path"])
    else:
        if args.reason or args.repair_reason or args.continuation_hours is not None:
            parser.error("Reasons apply only to explicit --register")
        run_queue(args.manifest, max_jobs=args.max_jobs, recover=args.recover)


if __name__ == "__main__":
    main()
