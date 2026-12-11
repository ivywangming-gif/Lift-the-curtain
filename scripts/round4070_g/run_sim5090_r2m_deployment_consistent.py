"""R2-M deployment-consistent physical revalidation queue.

This queue is append-only and deliberately separate from the historical R2-M
and A1 root-cause queues.  Simulator geometry is retained for PhysX and
retrospective audits, but the online motion path is restricted to the existing
FALCON actuator limits plus proprioceptive/action feedback.
"""
from __future__ import annotations

import copy
import fcntl
import os
import sys
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts/round4070_g")]

from run_sim5090_expa_r5 import (  # noqa: E402
    D, V, BASE, read, write, sha, immutable, queue, catalog, done, build,
    heartbeat,
)
from sim5090_r2m_final import register_dr  # noqa: E402

REV = "R2M_DEPLOYMENT_CONSISTENT_V1_PATCH2"
OUT = D / "r2m_final_v1" / "R2M_DEPLOYMENT_CONSISTENT_PATCH2_20261210"
REQUEST = Path("/home/ivy/.codex/attachments/50faf02f-b196-455a-896e-7e6769e8d800/Pasted text.txt")


def checkpoint(status, **kwargs):
    write(OUT / "CHECKPOINT.json", dict(
        schema="SIM5090_R2M_DEPLOYMENT_CONSISTENT_CHECKPOINT_V1",
        utc=queue.now(), status=status, coordinator_pid=os.getpid(),
        revision=REV, old_protocols_untouched=True,
        old_rgbd_queue_not_resumed=True, **kwargs,
    ))


def prepare(row, *, revision=REV, out_dir=OUT, protocol_overrides=None):
    row = copy.deepcopy(row)
    row.update(mode="controlled", execution_revision=revision)
    register_dr(row)
    job, item = build(row)

    authored_offset = .003 * (int(row.get("index", 0)) % 3)
    if authored_offset:
        job["cloth_stand_off_m"] = float(job["cloth_stand_off_m"] - authored_offset)

    source_protocol = read(job["standing_protocol"])
    protocol = copy.deepcopy(source_protocol)
    for key in (
        "core_dock_stand_off_m", "docking_offset_m", "visible_start_extra_m",
        "visible_start_revision", "rgbd_dock_closure_revision",
        "standing_retreat_response_revision", "quality_dock_offset_m",
        "quality_stance_response", "quality_visible_start_extra_m",
        "core_gate_revision", "core_speed_diagnostic_tail_s",
        "experiment_a_fast_mode", "core_online_controller",
        "core_alignment_revision", "experiment_a_controlled_alignment",
        "core_precontact_encoder_trim", "core_alignment_position_closure",
        "core_heading_legal_calibration", "core_heading_diagnostic_segments",
    ):
        protocol.pop(key, None)
    protocol.update(
        core_protocol_data_version=revision,
        r2m_execution_mode="A1-Probe",
        deployment_consistent_online_v1=True,
        privileged_geometry_diagnostic_only=True,
        privileged_geometry_may_be_used_for=(
            "physics_construction", "initialization_validity", "offline_evaluation",
            "diagnostic_visualization", "independent_reference_labels"),
        privileged_geometry_forbidden_from=(
            "online_commands", "governor", "hold", "retract", "termination",
            "decision", "budget", "passage_control"),
        native_physx_collision_enabled=True,
        native_joint_velocity_effort_fall_nan_guards_retained=True,
        r2m_initialization_mode="CONTROLLED_PROPRIOCEPTIVE_START_NO_RGBD_OFFSET",
        r2m_removed_build_index_offset_m=authored_offset,
        r2m_deployment_contract=(
            "RGB-D/proprioception/action history only for online control; "
            "native geometry guard is append-only diagnostic"),
        r2m_response_envelope_revision="R2M_FREE_RESPONSE_ENVELOPE_V2",
        hand_surface_speed_gate_revision="DIAGNOSTIC_ONLY_DEPLOYMENT_CONSISTENT_V1",
        hand_surface_legacy_thresholds=dict(world_x_mps=.20, surface_norm_mps=.50),
        old_protocols_not_pooled=True,
    )
    if protocol_overrides:
        protocol.update(copy.deepcopy(protocol_overrides))
    prefix = 'r2m_deploy_consistent' if revision == REV else revision.lower()
    name = f"{prefix}_{row['split']}_{row['scene']}_{queue.digest([row, revision])[:20]}"
    protocol_path = out_dir / "protocols" / f"{name}.json"
    if protocol_path.exists() and read(protocol_path) != protocol:
        previous = read(protocol_path)
        protocol_digest = queue.digest(protocol)
        changed = sorted(k for k in set(previous) | set(protocol)
                         if previous.get(k) != protocol.get(k))
        conflict_path = out_dir / "protocol_conflicts" / f"{name}_{protocol_digest[:12]}.json"
        immutable(conflict_path, dict(schema="R2M_PROTOCOL_IDENTITY_CONFLICT_V1",
            base_path=str(protocol_path), base_sha256=sha(protocol_path),
            versioned_path=str(out_dir / "protocols" / f"{name}_p{protocol_digest[:12]}.json"),
            versioned_content_digest=protocol_digest, changed_fields=changed,
            changed_values={k: dict(previous=previous.get(k), versioned=protocol.get(k)) for k in changed}))
        name = f"{name}_p{protocol_digest[:12]}"
        protocol_path = out_dir / "protocols" / f"{name}.json"
    immutable(protocol_path, protocol)
    job.update(
        id=name, standing_protocol=str(protocol_path),
        controlled_initialization=True,
        cloth_stand_off_m=float(job["cloth_stand_off_m"]),
    )
    item.update(
        id=name, run=str(BASE / "ordinary_skills_queue" / name),
        protocol=str(protocol_path), protocol_revision=revision,
        acquisition_contract=revision, repair_revision=revision,
        initialization_adapter="R2M_DEPLOYMENT_CONSISTENT_CONTROLLED_PROPRIO",
        r2m_deployment_consistent=True,
        r2m_a1_removed_build_index_offset_m=authored_offset,
        r2m_a1_no_rgbd_far_start=True,
        protocol_sha256=sha(protocol_path),
        old_protocols_not_pooled=True,
    )
    return job, item


def register_and_run(job, item):
    if item["id"] in done():
        return "ALREADY_COMPLETED"
    from run_sim5090_expa_r5 import preflight, validate_partitions
    current = catalog()
    if item["id"] not in {x["id"] for x in current}:
        preflight(job)
        validate_partitions(current + [item], read)
        registration = queue.register(
            [job],
            f"R2-M deployment-consistent physical revalidation; owner {REQUEST}",
            repair_reason=(
                "Remove privileged envelope/cloth truth from online motion control; "
                "retain PhysX and native actuator protections"),
            rolling=True,
        )
        current.append(item)
        write(D / "CATALOG.json", dict(jobs=current))
        immutable(OUT / "registrations" / f"{item['id']}.json",
                  dict(manifest_path=registration["manifest_path"], revision=REV))
    else:
        registration = read(OUT / "registrations" / f"{item['id']}.json")
    checkpoint("RUNNING_NATIVE_PHYSICS", task=item["id"], scene=item["scene_family"])
    queue.run_queue(registration.get("manifest_path", registration.get("manifest")),
                    recover=True, max_jobs=1)
    return "COMPLETED_OR_RECORDED"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "protocols").mkdir(exist_ok=True)
    (OUT / "registrations").mkdir(exist_ok=True)
    if os.environ.get("R2M_DEPLOYMENT_CONSISTENT_RUNTIME") != "1":
        env = queue.runtime_environment()
        env["R2M_DEPLOYMENT_CONSISTENT_RUNTIME"] = "1"
        os.execve(sys.executable, [sys.executable, "-u", __file__], env)
    with (V / "coordinator.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with queue.queue_lock():
            old = read(BASE / "ORDINARY_SKILLS_CHECKPOINT.json")
            if old.get("worker_pid") or old.get("current_job"):
                raise RuntimeError("SINGLE_KIT_IDLE_BOUNDARY_REQUIRED")
            old["boundary_stop_requested"] = False
            write(BASE / "ORDINARY_SKILLS_CHECKPOINT.json", old)
        threading.Thread(target=heartbeat, daemon=True).start()
        immutable(OUT / "OWNER_REQUEST.json", dict(
            request_path=str(REQUEST), request_sha256=sha(REQUEST), revision=REV,
            no_PPO=True, no_model_training=True, old_data_preserved=True,
            no_old_queue_resume=True,
        ))
        source = [x for x in catalog()
                  if x.get("method") == "REFERENCE" and x.get("split") == "train"]
        rows = []
        for scene in ("S1", "S2", "S3", "S4", "S5", "S6"):
            candidate = next(x for x in source if x.get("scene_family") == scene)
            row = copy.deepcopy(candidate["r5_design"])
            row.update(mode="controlled", execution_revision=REV)
            rows.append(row)
        immutable(OUT / "REGISTRATION.json", dict(
            schema="SIM5090_R2M_DEPLOYMENT_CONSISTENT_REGISTRATION_V1",
            revision=REV,
            tasks=[dict(scene=r["scene"], split=r["split"], mode="controlled") for r in rows],
            execution_mode="A1-Probe",
            online_privileged_geometry_disabled=True,
            native_physx_collision_retained=True,
            old_rgbd_queue_not_resumed=True,
            no_retraining=True,
        ))
        results = []
        for row in rows:
            job, item = prepare(row)
            results.append(dict(item=item, status=register_and_run(job, item)))
            write(OUT / "PROGRESS.json", dict(utc=queue.now(), revision=REV,
                completed=results, next_scene=rows[len(results)]["scene"] if len(results) < len(rows) else None))
        checkpoint("NATIVE_PHYSICAL_REVALIDATION_FINISHED", tasks=results,
                   next="deployment data-flow audit and R2-M online pair")


if __name__ == "__main__":
    main()
