"""Run the isolated R2-M A1 controlled-proprioceptive revalidation queue.

This entry point creates new append-only jobs. It does not resume the old RGB-D
docking queue and it does not alter old trial files, labels, or checkpoints.
"""
from __future__ import annotations

import copy
import fcntl
import json
import os
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts/round4070_g")]

from run_sim5090_expa_r5 import (  # noqa: E402
    D, V, BASE, read, write, sha, immutable, queue, catalog, done, build, run_task, heartbeat,
)
from sim5090_r2m_final import register_dr  # noqa: E402

REV = "R2M_A1_CONTROLLED_PROPRIO_V1"
OUT = D / "r2m_final_v1" / "R2M_ROOT_CAUSE_REPAIR_20261210"
REQUEST = Path("/home/ivy/.codex/attachments/f23f4ec0-b950-41cf-a550-397f0ef9cf55/Pasted text.txt")


def checkpoint(phase, **kwargs):
    write(OUT / "A1_CHECKPOINT.json", dict(
        schema="SIM5090_R2M_A1_CONTROLLED_CHECKPOINT_V1",
        utc=queue.now(), status="FINISHED" if phase.endswith("FINISHED") else "RUNNING", phase=phase, coordinator_pid=os.getpid(),
        old_protocols_untouched=True, old_rgbd_queue_not_resumed=True, **kwargs,
    ))


def prepare(row):
    row = copy.deepcopy(row)
    row["mode"] = "controlled"
    row["execution_revision"] = REV
    register_dr(row)
    j, item = build(row)

    # build() uses a small per-index authored offset. Remove that offset only
    # in this new protocol so the A1 comparison isolates the controlled start.
    authored_offset = .003 * (int(row.get("index", 0)) % 3)
    if authored_offset:
        j["cloth_stand_off_m"] = float(j["cloth_stand_off_m"] - authored_offset)

    source_protocol = read(j["standing_protocol"])
    protocol = copy.deepcopy(source_protocol)
    for key in (
        "core_dock_stand_off_m", "docking_offset_m", "visible_start_extra_m",
        "visible_start_revision", "rgbd_dock_closure_revision",
        "standing_retreat_response_revision", "quality_dock_offset_m",
        "quality_stance_response", "quality_visible_start_extra_m",
    ):
        protocol.pop(key, None)
    protocol.update(
        core_protocol_data_version=REV,
        core_rgbd_approach=False,
        docking_geometry_truth_input=False,
        r2m_initialization_mode="CONTROLLED_PROPRIOCEPTIVE_START_NO_RGBD_OFFSET",
        r2m_removed_build_index_offset_m=authored_offset,
        r2m_a1_contract="No RGB-D or FAR55 authored start; no geometry truth control input",
        r2m_response_envelope_revision="R2M_FREE_RESPONSE_ENVELOPE_V2",
        old_protocols_not_pooled=True,
    )
    name = f"r2m_a1_controlled_{row['split']}_{row['scene']}_{queue.digest([row, REV])[:20]}"
    protocol_path = OUT / "protocols" / f"{name}.json"
    immutable(protocol_path, protocol)
    j.update(
        id=name,
        standing_protocol=str(protocol_path),
        controlled_initialization=True,
        cloth_stand_off_m=float(j["cloth_stand_off_m"]),
    )
    item.update(
        id=name,
        run=str(BASE / "ordinary_skills_queue" / name),
        protocol=str(protocol_path),
        protocol_revision=REV,
        acquisition_contract=REV,
        repair_revision=REV,
        initialization_adapter="R2M_A1_CONTROLLED_PROPRIO",
        r2m_a1_removed_build_index_offset_m=authored_offset,
        r2m_a1_no_rgbd_far_start=True,
        old_protocols_not_pooled=True,
    )
    return j, item


def registered_run(j, item):
    existing = {x["id"] for x in catalog()}
    if item["id"] not in existing:
        from run_sim5090_expa_r5 import preflight, validate_partitions
        preflight(j)
        validate_partitions(catalog() + [item], read)
        registration = queue.register(
            [j],
            f"R2-M A1 controlled proprioceptive root-cause revalidation; owner {REQUEST}",
            repair_reason="Decouple controlled A1 from RGB-D/FAR55 authored starts; protections unchanged",
            rolling=True,
        )
        current = catalog()
        current.append(item)
        write(D / "CATALOG.json", dict(jobs=current))
        immutable(D / "registrations" / f"{item['id']}.json", dict(manifest_path=registration["manifest_path"], revision=REV))
    else:
        registration = read(D / "registrations" / f"{item['id']}.json")
    return registration


def run_one(j, item):
    if item["id"] in done():
        return "ALREADY_COMPLETED"
    registration = registered_run(j, item)
    checkpoint("RUNNING_A1_NATIVE_PHYSICS", task=item["id"], scene=item["scene_family"])
    queue.run_queue(registration.get("manifest_path", registration.get("manifest")), recover=True, max_jobs=1)
    return "COMPLETED_OR_RECORDED"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    if os.environ.get("R2M_A1_RUNTIME_INITIALIZED") != "1":
        env = queue.runtime_environment()
        env["R2M_A1_RUNTIME_INITIALIZED"] = "1"
        os.execve(sys.executable, [sys.executable, "-u", __file__], env)
    with (V / "coordinator.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with queue.queue_lock():
            old = read(BASE / "ORDINARY_SKILLS_CHECKPOINT.json")
            if old.get("worker_pid") or old.get("current_job"):
                raise RuntimeError("LIVE_OLD_WORKER_MUST_FINISH")
            old["boundary_stop_requested"] = False
            write(BASE / "ORDINARY_SKILLS_CHECKPOINT.json", old)
        threading.Thread(target=heartbeat, daemon=True).start()
        immutable(OUT / "A1_OWNER_REQUEST.json", dict(
            request_path=str(REQUEST), request_sha256=sha(REQUEST), revision=REV,
            no_PPO=True, no_model_training=True, old_data_preserved=True,
        ))
        source = [x for x in catalog() if x.get("method") == "REFERENCE" and x.get("split") == "train"]
        rows = []
        for scene in ("S1", "S6"):
            candidate = next(x for x in source if x.get("scene_family") == scene)
            row = copy.deepcopy(candidate["r5_design"])
            row["mode"] = "controlled"
            row["execution_revision"] = REV
            rows.append(row)
        manifest = OUT / "A1_REGISTRATION.json"
        if not manifest.exists():
            immutable(manifest, dict(
                schema="SIM5090_R2M_A1_CONTROLLED_PROPRIO_REGISTRATION_V1",
                revision=REV, tasks=[dict(scene=r["scene"], split=r["split"], mode="controlled") for r in rows],
                no_rgbd_authored_start=True, no_far55_extra_start=True,
                old_rgbd_queue_not_resumed=True, no_retraining=True,
            ))
        items = []
        for row in rows:
            j, item = prepare(row)
            items.append(item)
            run_one(j, item)
        checkpoint("A1_NATIVE_REVALIDATION_FINISHED", tasks=items, next="quality review before any cohort or calibration")


if __name__ == "__main__":
    main()
