"""Engineering-only physical-model and retract checks for Experiment A.

This append-only queue never creates formal labels or restarts model training.
"""
from __future__ import annotations

import copy
import fcntl
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts/round4070_g")]

import run_sim5090_expa_r5 as expa  # noqa: E402
import run_sim5090_r2m_deployment_consistent as deployment  # noqa: E402
from run_sim5090_core_v4_experiment_a import V, BASE, queue  # noqa: E402

REV = "R2M_EXPA_PHYSICAL_MODELING_INFRA_PATCH3"
OUT = deployment.OUT.parent / "PHYSICAL_MODELING_INFRA_PATCH3_20261211"


def immutable(path, value):
    path = Path(path)
    if path.exists():
        if expa.read(path) != value:
            raise ValueError("IMMUTABLE_PATCH3_ARTIFACT:" + str(path))
        return
    expa.write(path, value)


def source_row(scene):
    rows = [x for x in expa.catalog()
            if x.get("scene_family") == scene and x.get("split") == "train"
            and x.get("method") == "REFERENCE"]
    if not rows:
        raise ValueError("NO_EXISTING_R5_REFERENCE_ROW:" + scene)
    return copy.deepcopy(rows[0]["r5_design"])


def build_deployment_task(scene, *, forced_retract_s=None, revision=REV):
    row = source_row(scene)
    overrides = dict(engineering_physical_modeling_patch3=True,
                     formal_eligible=False, no_reference_label=True,
                     no_model_training=True)
    if scene in ("S7", "S8", "S9"):
        overrides["engineering_material_smoke"] = True
    if forced_retract_s is not None:
        overrides["engineering_forced_retract_after_s"] = float(forced_retract_s)
        overrides["engineering_retract_trigger_scope"] = "same_elapsed_time_after_probe_start_for_matched_controls"
    job, item = deployment.prepare(row, revision=revision, out_dir=OUT,
                                   protocol_overrides=overrides)
    item.update(formal_eligible=False, engineering_smoke=True,
                engineering_group="matched_retract" if forced_retract_s is not None else "scene_probe",
                no_reference_label=True)
    return job, item


def build_empty_control(base_job, base_item):
    job, item = copy.deepcopy(base_job), copy.deepcopy(base_item)
    asset = expa.read(job["scene_config"])
    spec = asset["scene_config"]
    spec["scene_id"] = "BI_A03_EMPTY_CONTROL"
    spec["geometry"]["kind"] = "empty"
    spec["wall"] = None
    spec.pop("physical_config_id", None)
    cfg_id = queue.digest(spec)[:16]
    spec["physical_config_id"] = cfg_id
    asset["scene_id"] = "BI_A03_EMPTY_CONTROL"
    asset["physical_config_id"] = cfg_id
    cfg_path = OUT / "scene_configs" / f"S0_EMPTY_{cfg_id}.json"
    immutable(cfg_path, asset)

    name = f"{REV.lower()}_train_EMPTY_{queue.digest([cfg_id, item['id']])[:16]}"
    old_protocol = expa.read(job["standing_protocol"])
    protocol_path = OUT / "protocols" / f"{name}.json"
    immutable(protocol_path, old_protocol)
    job.update(id=name, scene_config=str(cfg_path), standing_protocol=str(protocol_path))
    item.update(id=name, run=str(BASE / "ordinary_skills_queue" / name),
                scene_id="BI_A03_EMPTY_CONTROL", scene_family="S0_EMPTY_CONTROL",
                physical_config_id=cfg_id, physical_family="PATCH3_EMPTY_CONTROL",
                protocol=str(protocol_path), formal_eligible=False,
                engineering_group="matched_retract", no_reference_label=True)
    return job, item


def task_group(group):
    tasks = []
    if group in ('offsets', 'offsets_full'):
        scenes = ('S1', 'S6') if group == 'offsets' else ('S1', 'S4', 'S5', 'S6')
        for scene in scenes:
            job,item=build_deployment_task(scene,
                forced_retract_s=1.52 if group == 'offsets' else None,
                revision=REV+'_EXPLICIT_OFFSETS_V1'+('_FULL' if group == 'offsets_full' else ''))
            asset=expa.read(job['scene_config'])
            physics=asset['scene_config']['physics']
            rest=float(physics['thickness_m'])/2
            physics.update(surface_rest_offset_m=rest,surface_contact_offset_m=rest+.005)
            cfg_id=queue.digest(asset['scene_config'])[:16]
            asset['physical_config_id']=cfg_id
            asset['scene_config']['physical_config_id']=cfg_id
            cfg_path=OUT/'scene_configs'/f'{scene}_EXPLICIT_SURFACE_OFFSETS_{cfg_id}.json'
            immutable(cfg_path,asset)
            protocol=expa.read(job['standing_protocol'])
            protocol.update(core_role='probe',r2m_execution_mode='A1-Probe',
                physics_model_revision='ENGINEERING_EXPLICIT_SURFACE_OFFSETS_V1',
                no_reference_label=True,formal_eligible=False)
            name=f'{REV.lower()}_{scene}_offsets_{queue.digest([cfg_id,protocol])[:16]}'
            protocol_path=OUT/'protocols'/f'{name}.json'
            immutable(protocol_path,protocol)
            job.update(id=name,scene_config=str(cfg_path),standing_protocol=str(protocol_path))
            item.update(id=name,run=str(BASE/'ordinary_skills_queue'/name),
                scene_config=str(cfg_path),protocol=str(protocol_path),physical_config_id=cfg_id,
                engineering_group='explicit_surface_offsets_retract' if group == 'offsets' else 'explicit_surface_offsets_full',formal_eligible=False)
            tasks.append((job,item))
    if group in ("retract", "all"):
        s1 = build_deployment_task("S1", forced_retract_s=1.52)
        tasks.append(s1)
        tasks.append(build_deployment_task("S6", forced_retract_s=1.52))
    if group in ("materials", "all"):
        for scene in ("S7", "S8", "S9"):
            tasks.append(build_deployment_task(scene))
    if group == "gap":
        job, item = build_deployment_task("S5")
        asset = expa.read(job["scene_config"])
        wall = asset["scene_config"].get("wall")
        if not wall:
            raise ValueError("CONTINUOUS_GAP_SMOKE_REQUIRES_WALL")
        wall.pop("initial_gap_m", None)
        wall["wall_gap_m"] = 0.037
        asset["physical_config_id"] = queue.digest(asset["scene_config"])[:16]
        asset["scene_config"]["physical_config_id"] = asset["physical_config_id"]
        cfg_path = OUT / "scene_configs" / f"S5_GAP_037MM_{asset['physical_config_id']}.json"
        immutable(cfg_path, asset)
        name = f"{REV.lower()}_train_S5_GAP_037MM_{queue.digest([item['id'], 0.037])[:12]}"
        protocol = expa.read(job["standing_protocol"])
        protocol.update(wall_gap_parameter_revision="CONTINUOUS_WALL_GAP_M_V1",
                        requested_wall_gap_m=0.037, formal_eligible=False,
                        no_reference_label=True)
        protocol_path = OUT / "protocols" / f"{name}.json"
        immutable(protocol_path, protocol)
        job.update(id=name, scene_config=str(cfg_path), standing_protocol=str(protocol_path))
        item.update(id=name, run=str(BASE / "ordinary_skills_queue" / name),
                    scene_config=str(cfg_path), protocol=str(protocol_path),
                    physical_config_id=asset["physical_config_id"],
                    engineering_group="continuous_gap_build_readback",
                    requested_wall_gap_m=0.037, formal_eligible=False,
                    no_reference_label=True)
        tasks.append((job, item))
    for _, item in tasks:
        item['protocol_sha256'] = expa.sha(item['protocol'])
    return tasks


def execute(group):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "protocols").mkdir(exist_ok=True)
    (OUT / "registrations").mkdir(exist_ok=True)
    jobs_items = task_group(group)
    if not jobs_items:
        raise ValueError("EMPTY_ENGINEERING_TASK_GROUP")
    jobs = [j for j, _ in jobs_items]
    items = [i for _, i in jobs_items]
    for job in jobs:
        expa.preflight(job)
    with (V / "coordinator.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        state = expa.read(BASE / "ORDINARY_SKILLS_CHECKPOINT.json")
        if state.get("worker_pid") or state.get("current_job"):
            raise RuntimeError("PATCH3_REQUIRES_IDLE_KIT_BOUNDARY")
        saved_registration = OUT / f"REGISTRATION_{group.upper()}.json"
        if saved_registration.exists():
            saved = expa.read(saved_registration)
            reg_path = Path(saved['manifest'])
            if expa.sha(reg_path) != saved['manifest_sha256']:
                raise ValueError('PATCH3_REGISTERED_MANIFEST_HASH_MISMATCH')
            # Historical registrations keep their original bytes, including
            # parent-protocol hashes; actual immutable paths remain authoritative.
            identity_keys = ('id', 'run', 'protocol', 'physical_config_id')
            identities = lambda rows: sorted(tuple(row.get(k) for k in identity_keys) for row in rows)
            if saved.get('schema') != REV or saved.get('group') != group or identities(saved['tasks']) != identities(items):
                raise ValueError('PATCH3_REGISTERED_GROUP_IDENTITY_MISMATCH')
        else:
            registration = queue.register(
                jobs,
                f"{REV} {group}: Native engineering validation only; formal collection/training paused",
                repair_reason=(
                    "Repair the prior PATCH3 empty-control preparation fault; retain the zero-step record, "
                    "use supported cloth-only/no-wall and material scene builders, and continue native physics audit"),
                rolling=True,
            )
            reg_path = Path(registration["manifest_path"])
            immutable(saved_registration, dict(
                schema=REV, group=group, utc=queue.now(), manifest=str(reg_path),
                manifest_sha256=expa.sha(reg_path), tasks=items,
                formal_collection=False, model_training=False,
                owner_authorization="Current Experiment A engineering-validation request",
                parent_ledger_version=registration["version"] - 1,
                new_native_allocation=registration["budget_event"]["additional_native_invocations"],
            ))
        completed = {x["id"] for x in state.get("completed", [])}
        target_ids = {j["id"] for j in jobs}
        while not target_ids.issubset(completed):
            queue.run_queue(reg_path, recover=True, max_jobs=1)
            state = expa.read(BASE / "ORDINARY_SKILLS_CHECKPOINT.json")
            completed = {x["id"] for x in state.get("completed", [])}
            write_progress = dict(
                schema=REV, group=group, utc=queue.now(), queue_status=state.get("status"),
                worker_pid=state.get("worker_pid"), current_job=state.get("current_job"),
                tasks=[x for x in state.get("completed", []) if x["id"] in target_ids],
                remaining=sorted(target_ids - completed),
                native_invocations_used=state.get("native_invocations_used"),
                native_allocation=state.get("native_allocation"),
                research_complete=False,
            )
            expa.write(OUT / f"PROGRESS_{group.upper()}.json", write_progress)
            if state.get("status") in ("ZERO_STEP_CIRCUIT_BREAKER", "GLOBAL_RESOURCE_STOP",
                                       "PREFLIGHT_STOP_NO_NATIVE_CHARGE", "NATIVE_BUDGET_EXHAUSTED",
                                       "GLOBAL_RESOURCE_LIMIT"):
                break
        expa.write(OUT / f"CHECKPOINT_{group.upper()}.json", dict(
            schema=REV, group=group, utc=queue.now(), queue_status=state.get("status"),
            tasks=[x for x in state.get("completed", []) if x["id"] in target_ids],
            remaining=sorted(target_ids - completed), worker_pid=state.get("worker_pid"),
            current_job=state.get("current_job"), formal_collection=False,
            model_training=False, native_invocations_used=state.get("native_invocations_used"),
            native_allocation=state.get("native_allocation"),
        ))
        return state


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--group", choices=("retract", "materials", "gap", "offsets", "offsets_full", "all"), required=True)
    args = parser.parse_args()
    execute(args.group)
