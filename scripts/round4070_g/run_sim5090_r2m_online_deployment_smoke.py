"""Bind the existing R2-M checkpoint to the deployment-consistent protocol.

This is an integration smoke queue after physical revalidation.  The model
checkpoint is historical and therefore explicitly marked uncalibrated for the
new exploration protocol.  No result from this queue is pooled into the old
cohort or presented as final model performance.
"""
from __future__ import annotations

import copy
import fcntl
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts/round4070_g")]

from run_sim5090_expa_r5 import D, V, BASE, catalog, done, immutable, queue, read, sha, write  # noqa: E402
from run_sim5090_r2m_deployment_consistent import OUT as PHYSICS_OUT, REV as PHYSICS_REV, prepare  # noqa: E402
from sim5090_r2m_final import sensor_spec  # noqa: E402

REV = "R2M_DEPLOYMENT_CONSISTENT_ONLINE_SMOKE_V4"
OUT = D / "r2m_final_v1" / "R2M_ONLINE_DEPLOYMENT_PATCH2_V4_20261210"
LATEST = D / "r2m_final_v1" / "LATEST_DEPLOYMENT.json"


def checkpoint(status, **kwargs):
    write(OUT / "CHECKPOINT.json", dict(
        schema="SIM5090_R2M_ONLINE_DEPLOYMENT_SMOKE_CHECKPOINT_V1",
        utc=queue.now(), status=status, revision=REV,
        historical_model_uncalibrated=True, old_protocols_untouched=True,
        **kwargs,
    ))


def model_spec(item):
    deployment = read(LATEST)
    training = Path(deployment["training_dir"])
    manifest_path = training / "frozen_training_manifest.json"
    results_path = training / "results.json"
    manifest = read(manifest_path)
    selected = [row for row in read(results_path)["selected"]
                if row["method"] == "R2-M" and int(row["seed"]) == int(deployment["seed"])]
    if len(selected) != 1:
        raise RuntimeError("R2M_FROZEN_CHECKPOINT_NOT_UNIQUE")
    fit = selected[0]
    checkpoint_path = Path(fit["checkpoint"])
    policy = read(deployment["policy_path"])["selected"]["R2-M"]
    return dict(
        kind="R2-M", method="R2-M", comparison_name="R2-M",
        seed=int(deployment["seed"]),
        model_implementation="EXPA_R5_FINAL_TWO_CANDIDATES_V1",
        training_dir=str(training), training_manifest_sha256=sha(manifest_path),
        training_results_sha256=sha(results_path), cohort_sha256=manifest["cohort_sha256"],
        checkpoint_sha256=sha(checkpoint_path),
        block_probability_threshold=float(policy["block_threshold"]),
        budget_pass_probability_threshold=.50, persistence_updates=3,
        minimum_decision_s=.5, early_block_enabled=True,
        early_pass_enabled=False, decision_source_schema="R2M_DEPLOYMENT_CONSISTENT_V1",
        status="DEPLOYMENT_CONSISTENT_ONLINE_UNCALIBRATED_AFTER_PROTOCOL_CHANGE",
        sensor_stream=sensor_spec(item),
        input_adapter_sha256=sha(ROOT / "scripts/round4070_g/sim5090_r2m_sensor_stream.py"),
        online_module_sha256=sha(ROOT / "scripts/round4070_g/sim5090_core_v4_online.py"),
        probe_worker_sha256=sha(ROOT / "scripts/round4070_g/sim5090_core_probe.py"),
        source_deployment=str(LATEST), source_training_manifest=str(manifest_path),
        old_protocols_not_pooled=True,
    )


def prepare_online(row):
    row = copy.deepcopy(row)
    # Make a new immutable task identity.  The physical reference task and its
    # protocol are never edited to attach a model after the fact.
    row["online_smoke_variant"] = REV
    job, item = prepare(row)
    base_protocol = read(job["standing_protocol"])
    protocol = copy.deepcopy(base_protocol)
    protocol.update(
        core_protocol_data_version=REV,
        r2m_execution_mode="A1-Passage",
        goal_behind_visible_plane_m=3.0,
        deployment_consistent_online_v1=True,
        privileged_geometry_diagnostic_only=True,
        r2m_online_binding_revision=REV,
        r2m_online_calibration_status="REQUIRED_BEFORE_FORMAL_METRICS",
        r2m_online_controller=model_spec(item),
        core_online_controller=model_spec(item),
        old_protocols_not_pooled=True,
    )
    name = f"r2m_deploy_online_smoke_{row['scene']}_{queue.digest([row, REV])[:20]}"
    path = OUT / "protocols" / f"{name}.json"
    # The visible-plane goal is carried by the immutable standing protocol and
    # consumed by the navigation controller. Keep the queue job schema closed;
    # do not add an unsupported worker option just to duplicate that value.
    protocol["pass_forward_distance_m"] = float(job["cloth_stand_off_m"])+3.0
    immutable(path, protocol)
    job.update(id=name, standing_protocol=str(path))
    item.update(
        id=name, run=str(BASE / "ordinary_skills_queue" / name), protocol=str(path),
        protocol_revision=REV, acquisition_contract=REV, repair_revision=REV,
        method="R2-M", role="online", source_independent_reference=item["id"],
        r2m_deployment_consistent=True, historical_model_uncalibrated=True,
        old_protocols_not_pooled=True,
    )
    return job, item


def register_and_run(job, item):
    from run_sim5090_expa_r5 import preflight, validate_partitions
    current = catalog()
    if item["id"] in done():
        return
    if item["id"] not in {entry["id"] for entry in current}:
        preflight(job)
        validate_partitions(current + [item], read)
        registration = queue.register(
            [job], "R2-M deployment-consistent online smoke; historical model explicitly uncalibrated",
            repair_reason="Bind legal proprio/action stream after privileged geometry gate removal",
            rolling=True,
        )
        current.append(item)
        write(D / "CATALOG.json", dict(jobs=current))
        immutable(OUT / "registrations" / f"{item['id']}.json",
                  dict(manifest_path=registration["manifest_path"], revision=REV,
                       source_physical_revalidation=str(PHYSICS_OUT)))
    else:
        registration = read(OUT / "registrations" / f"{item['id']}.json")
    checkpoint("RUNNING_R2M_ONLINE_SMOKE", task=item["id"], scene=item["scene_family"])
    queue.run_queue(registration.get("manifest_path", registration.get("manifest")),
                    recover=True, max_jobs=1)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "protocols").mkdir(exist_ok=True)
    (OUT / "registrations").mkdir(exist_ok=True)
    if os.environ.get("R2M_ONLINE_DEPLOYMENT_RUNTIME") != "1":
        env = queue.runtime_environment()
        env["R2M_ONLINE_DEPLOYMENT_RUNTIME"] = "1"
        os.execve(sys.executable, [sys.executable, "-u", __file__], env)
    with (V / "coordinator.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with queue.queue_lock():
            old = read(BASE / "ORDINARY_SKILLS_CHECKPOINT.json")
            if old.get("worker_pid") or old.get("current_job"):
                raise RuntimeError("SINGLE_KIT_IDLE_BOUNDARY_REQUIRED")
            old["boundary_stop_requested"] = False
            write(BASE / "ORDINARY_SKILLS_CHECKPOINT.json", old)
        checkpoint("REGISTERING_R2M_ONLINE_SMOKE")
        source = read(PHYSICS_OUT / "PROGRESS.json")["completed"]
        selected = []
        for scene in ("S1", "S2", "S6"):
            entry = next(entry for entry in source if entry["item"]["scene_family"] == scene)
            selected.append(copy.deepcopy(entry["item"]["r5_design"]))
        immutable(OUT / "REGISTRATION.json", dict(
            schema="SIM5090_R2M_ONLINE_DEPLOYMENT_SMOKE_REGISTRATION_V1",
            revision=REV, source_physical_revalidation=str(PHYSICS_OUT),
            tasks=[dict(scene=row["scene"], split=row["split"]) for row in selected],
            historical_checkpoint=str(LATEST),
            historical_model_uncalibrated=True,
            formal_metrics_forbidden=True,
            native_physx_collision_retained=True,
        ))
        results = []
        for row in selected:
            existing = next((entry for entry in catalog()
                             if entry.get("role") == "online"
                             and entry.get("method") == "R2-M"
                             and entry.get("scene_family") == row["scene"]
                             and entry.get("protocol_revision") == REV), None)
            if existing is not None:
                item = existing
                registration = read(OUT / "registrations" / f"{item['id']}.json")
                manifest = read(registration["manifest_path"])
                job = next(job for job in manifest["jobs"] if job["id"] == item["id"])
            else:
                job, item = prepare_online(row)
            register_and_run(job, item)
            results.append(dict(id=item["id"], scene=item["scene_family"], run=item["run"], protocol=item["protocol"]))
            write(OUT / "PROGRESS.json", dict(utc=queue.now(), revision=REV, completed=results,
                                                next_scene=None))
        checkpoint("R2M_ONLINE_SMOKE_FINISHED", tasks=results,
                   next="recalibrate R2-M on new-protocol labeled cohort before formal metrics")


if __name__ == "__main__":
    main()
