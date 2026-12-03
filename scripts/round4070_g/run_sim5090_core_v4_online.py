"""Register and run a matched Core V4 online development comparison."""
from __future__ import annotations

import argparse
import copy
import fcntl
import json
from pathlib import Path

from run_sim5090_core_research import OUT, queue, preflight
from run_sim5090_core_v4 import V, prepare, register, run_group
from run_sim5090_v1 import read, sha, write


GROUP = "online_dev_wall6_early_blocked_v2"
MARKER = V / (GROUP + "_registration.json")
TRAINING_POINTER = V / "LATEST_TRAINING.json"


def training_identity():
    pointer = read(TRAINING_POINTER)
    training_dir = Path(pointer["output"])
    manifest_path = training_dir / "frozen_training_manifest.json"
    results_path = training_dir / "results.json"
    manifest = read(manifest_path)
    results = read(results_path)
    if sha(results_path) != pointer["results_sha256"]:
        raise ValueError("LATEST_TRAINING_RESULTS_HASH_MISMATCH")
    if manifest["cohort_sha256"] != pointer["cohort_sha256"]:
        raise ValueError("LATEST_TRAINING_COHORT_HASH_MISMATCH")
    return training_dir, manifest_path, results_path, manifest, results


def controller_spec(name, kind, method, identity):
    training_dir, manifest_path, results_path, manifest, results = identity
    spec = dict(
        comparison_name=name,
        kind=kind,
        method=method,
        status="EARLY_BLOCKED_DEVELOPMENT",
        block_probability_threshold=.10,
        budget_pass_probability_threshold=.50,
        persistence_updates=3,
        early_block_enabled=kind != "FIXED_BUDGET",
        online_module_sha256=sha(Path(__file__).with_name("sim5090_core_v4_online.py")),
        probe_worker_sha256=sha(Path(__file__).with_name("sim5090_core_probe.py")),
    )
    if kind in ("E1", "E2"):
        from sim5090_core_rules import DEFAULT

        spec.update(
            rules_sha256=sha(Path(__file__).with_name("sim5090_core_rules.py")),
            rule_settings=DEFAULT,
            feature_names=manifest["feature_names"],
            feature_groups=manifest["feature_groups"],
            window_s=0.0 if kind == "E1" else .3,
        )
        return spec

    fits = [row for row in results["selected"]
            if row["method"] == method and int(row["seed"]) == 50900]
    if len(fits) != 1:
        raise ValueError("FROZEN_ONLINE_FIT_NOT_UNIQUE:" + method)
    fit = fits[0]
    spec.update(
        seed=50900,
        training_dir=str(training_dir),
        training_manifest_sha256=sha(manifest_path),
        training_results_sha256=sha(results_path),
        cohort_sha256=manifest["cohort_sha256"],
        checkpoint_sha256=fit["checkpoint_sha256"],
    )
    return spec


def build_pairs():
    identity = training_identity()
    base_job, base_item = prepare(
        "BI_B_WALL_06CM", .04, mass=.252, width=1.28, role="probe", seed=7364,
        split="train", tag="online_dev_v2", family="v4_development_matched252", quality="q06_h80")
    methods = (
        ("R1-Online-Threshold", "R1", "R1"),
        ("R2-Online-Threshold", "R2", "R2"),
        ("R2-Fixed-Budget", "FIXED_BUDGET", "R2"),
    )
    pairs = []
    for display, kind, method in methods:
        task_id = base_job["id"] + "_" + display.lower().replace("-", "_")
        protocol_path = V / "protocols" / (task_id + ".json")
        protocol = read(base_job["standing_protocol"])
        protocol["core_online_controller"] = controller_spec(display, kind, method, identity)
        protocol["core_protocol_data_version"] = "CORE_V4_ONLINE_EARLY_BLOCKED_DEV_V1"
        protocol["core_v4_online_revision"] = "CORE_V4_ONLINE_EARLY_BLOCKED_DEV_V1"
        protocol["core_v4_unified_reference_protocol"] = "CORE_V4_RGBD_DIRECT_RIGHT_V1"
        protocol["passage_side"] = "right"
        write(protocol_path, protocol)

        job = copy.deepcopy(base_job)
        job.update(id=task_id, standing_protocol=str(protocol_path), record=True, record_200hz=True)
        item = copy.deepcopy(base_item)
        item.update(
            id=task_id,
            name=display,
            protocol=str(protocol_path),
            run=str(Path(base_item["run"]).parent / task_id),
            protocol_revision="CORE_V4_ONLINE_EARLY_BLOCKED_DEV_V1",
            acquisition_contract="CORE_V4_ONLINE_EARLY_BLOCKED_DEV_V1",
            formal_eligible=False,
            online_comparison=display,
            shared_physical_config_id=base_item["physical_config_id"],
            shared_initial_seed=7364,
            source_checkpoint_sha256=protocol["core_online_controller"].get("checkpoint_sha256"),
        )
        pairs.append((job, item))
    return pairs


def execute(register_only=False, preflight_only=False):
    pairs = build_pairs()
    if preflight_only:
        resource_state = queue.resources()
        checks = []
        for job, item in pairs:
            preflight(job)
            checks.append(dict(id=job["id"], status="PREFLIGHT_OK_NO_KIT"))
        write(V / (GROUP + "_preflight.json"), dict(
            schema="CORE_V4_ONLINE_PREFLIGHT_V1", resources=resource_state,
            tasks=checks, checkpoints_pinned=True, early_pass_disabled=True,
            formal_evaluation=False))
        return

    lock_path = V / "coordinator.lock"
    with lock_path.open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        registration = register(GROUP, pairs)
        if register_only:
            return
        run_group(GROUP, pairs)
        write(V / (GROUP + "_completion.json"), dict(
            schema="CORE_V4_ONLINE_GROUP_CHECKPOINT", registration=registration,
            task_ids=[job["id"] for job, _ in pairs], research_complete=False,
            status="ALL_REGISTERED_METHODS_DISPOSED"))


def retire_v1_unstarted():
    """Dispose stale, never-started IDs after the v1 result-serialization defect."""
    marker = V / "online_dev_wall6_early_blocked_v1_retirement.json"
    if marker.exists():
        return read(marker)
    prior = read(V / "online_dev_wall6_early_blocked_v1_registration.json")
    checkpoint_path = queue.OUT / "ORDINARY_SKILLS_CHECKPOINT.json"
    with queue.queue_lock():
        state = read(checkpoint_path)
        if state.get("current_job") or state.get("worker_pid"):
            raise RuntimeError("RETIREMENT_REQUIRES_NATIVE_TASK_BOUNDARY")
        completed = {row["id"] for row in state.get("completed", [])}
        retired = []
        for task_id in prior["ids"]:
            if task_id in completed:
                continue
            run_dir = queue.OUT / "ordinary_skills_queue" / task_id
            if run_dir.exists() and any(run_dir.iterdir()):
                raise RuntimeError("UNSTARTED_TASK_HAS_NATIVE_OUTPUTS:" + task_id)
            state.setdefault("completed", []).append(dict(
                id=task_id,
                status="CANCELLED_BEFORE_NATIVE",
                reason="The v1 online source snapshot omitted Path import; preserve ID and replace only after versioned serialization repair.",
                utc=queue.now(), native_physics_steps=0, native_charged=False,
            ))
            completed.add(task_id)
            retired.append(task_id)
        remaining = [job["id"] for job in state.get("manifest_jobs", []) if job["id"] not in completed]
        state.update(status="PAUSED_AT_JOB_BOUNDARY", current_job=None, worker_pid=None,
                     native_physics_steps=0, remaining_jobs=remaining, research_complete=False)
        queue.write(checkpoint_path, state)
    result = dict(schema="CORE_V4_ONLINE_V1_RETIREMENT", retired_ids=retired,
                  already_disposed_ids=[task_id for task_id in prior["ids"] if task_id not in retired],
                  native_calls_charged=0, old_run_data_preserved=True, source_reason="PATH_IMPORT_MISSING")
    write(marker, result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--register-only", action="store_true")
    parser.add_argument("--retire-v1-unstarted", action="store_true")
    parser.add_argument("--run", action="store_true")
    args = parser.parse_args()
    if sum((args.preflight, args.register_only, args.retire_v1_unstarted, args.run)) != 1:
        parser.error("Select exactly one operation")
    if args.retire_v1_unstarted:
        print(json.dumps(retire_v1_unstarted(), indent=2))
    else:
        execute(register_only=args.register_only, preflight_only=args.preflight)
