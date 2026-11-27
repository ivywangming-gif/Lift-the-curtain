"""Collect real, single-factor physical variants with immediate paired outcomes.

Reuse the validated continuous action, recorder, Builder and independent
auditors. This is an append-only execution increment, not a new scene matrix.
"""
from datetime import datetime, timezone
import copy
import fcntl
import hashlib
import json
from pathlib import Path
import shlex
import subprocess
import sys

from run_sim5090_v1 import ROOT, read, sha, write
from run_sim5090_v3_queue import runtime_environment
from audit_sim5090_native_wall_stop_certificate import certify

HERE = Path(__file__).resolve().parent
OUT = ROOT/'outputs/round4070_comprehensive_traversability/sim5090_v3'
FOLDER = OUT/'continuations/v4_16_natural_density_increment'
SCENES = (
    'BI_E_OPEN_MESH_PROXY', 'BI_B_WALL_06CM', 'BI_E_PVC_WIDTH_VARIANT',
    'BI_C_LEFT_EDGE_FIXED', 'BI_C_RIGHT_EDGE_FIXED', 'BI_A01_BASIC_CLOTH',
    'BI_D_DENSITY_HIGH', 'BI_B_WALL_02CM', 'BI_B_WALL_08CM', 'BI_D_DAMPING_HIGH')
# Assigned before launching any new configuration. Confirmation remains held
# out from all exploratory model/threshold selection.
SPLITS = (
    ('train', 'train'), ('train', 'calibration'), ('train', 'train'),
    ('train', 'validation'), ('train', 'calibration'), ('train', 'test'),
    ('train', 'confirmation'), ('train', 'confirmation'),
    ('validation', 'test'), ('validation', 'calibration'))


def canonical(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True,
        separators=(',', ':')).encode()).hexdigest()


def design():
    values = []
    for scene, splits in zip(SCENES, SPLITS):
        source = ROOT/'research/round4070_comprehensive_traversability/bimanual_v1_assets/scene_specs'/(scene+'.json')
        original = read(source)
        for index, scale in enumerate((.9, 1.1)):
            variant = copy.deepcopy(original)
            spec = variant['scene_config']
            before = float(spec['physics']['density_kg_m3'])
            spec['physics']['density_kg_m3'] = before*scale
            # Group by actual physical fields, excluding IDs/seeds/methods.
            effective = copy.deepcopy(spec)
            effective['geometry']['center_x_m'] = 5.4
            identity = canonical({k: effective[k] for k in
                ('geometry', 'physics', 'topology', 'sheets', 'wall') if k in effective})
            config_id = 'SIM5090_NATURAL_DENSITY_'+identity[:20]
            spec['physical_config_id'] = variant['physical_config_id'] = config_id
            variant['sim5090_v3_randomization'] = dict(
                schema='SIM5090_NATURAL_SINGLE_FACTOR_PHYSICAL_CONFIG_V1',
                source_scene_spec=str(source.relative_to(ROOT)),
                source_scene_spec_sha256=sha(source), physical_config_id=config_id,
                native_fields_modified=['physics.density_kg_m3'],
                density_before_kg_m3=before, density_after_kg_m3=before*scale,
                density_multiplier=scale, physical_configuration_group_sha256=identity,
                initial_condition_repeats_are_not_independent_physics_configs=True,
                nominal_surface_estimate_error_m=0.,
                visual_error_randomization_not_yet_validated=True,
                physics_validation_status='GENERATED_NOT_PHYSICS_VALID')
            config = FOLDER/'configs'/(config_id+'.json')
            if config.exists():
                if read(config) != variant:
                    raise ValueError('Immutable physical configuration changed')
            else:
                write(config, variant)
            values.append(dict(scene_id=scene, config_path=str(config.relative_to(ROOT)),
                config_sha256=sha(config), physical_config_id=config_id,
                physical_configuration_group_sha256=identity,
                density_multiplier=scale, frozen_split=splits[index]))
    if len({row['physical_configuration_group_sha256'] for row in values}) != 20:
        raise ValueError('Physical duplicates in proposed configurations')
    return values


def supplement_wall(child, name):
    rows = []
    for row in child.get('cohort', []):
        labels, paths = dict(row['labels']), {}
        for side, relative in row['actual_candidate_branches'].items():
            branch = ROOT/relative
            if not (branch/'g_wall_collision_evidence.json').exists():
                continue
            path = branch/'candidate_wall_stop_certificate_v1.json'
            try:
                result = read(path) if path.exists() else certify(branch)
            except (ValueError, KeyError, FileNotFoundError):
                continue
            if result['status'] != 'BLOCKED':
                continue
            if not path.exists():
                write(path, result)
            labels[side] = 'BLOCKED'
            paths[side] = str(path.relative_to(ROOT))
        if not paths:
            continue
        known = all(labels[side] in ('PASSABLE', 'BLOCKED') for side in ('left', 'right'))
        healthy = all(any(attempt['run_root'] == row['actual_candidate_branches'][side]
            and attempt['actual_return_code'] == 0 and not attempt.get('timed_out')
            for attempt in child.get('completed', [])) for side in ('left', 'right'))
        labels['overall'] = ('PASSABLE' if 'PASSABLE' in (labels['left'], labels['right'])
            else 'BLOCKED' if known else 'LABEL_UNKNOWN')
        rows.append(dict(row, labels=labels, new_certificates=paths,
            fully_labeled_bimanual=known, outcome_supervision_eligible=known and healthy,
            label_evidence_revision='SIM5090_NATIVE_GLOBAL_WALL_STOP_CERTIFICATE_V1'))
    if rows:
        path = OUT/'continuations'/(name+'_wall_certificates')/'state.json'
        payload = dict(schema='SIM5090_NATURAL_OUTCOME_REGRESSION_STATE_V1',
            status='ACTUAL_SUPPLEMENTAL_WALL_CERTIFICATES', completed=[], cohort=rows,
            extra_physics_launches=0, research_complete=False)
        if not path.exists():
            write(path, payload)


def main():
    FOLDER.mkdir(parents=True, exist_ok=True)
    lock = (FOLDER/'orchestration.lock').open('a+')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    configs = design()
    old = read(OUT/'queues/v4_12_forward_stance_remaining42/state.json')
    if old['status'] != 'QUEUE_COMPLETE':
        raise ValueError('Existing scene coverage has not returned')
    prior = read(OUT/'continuations/v4_13_natural_supervision/state.json')
    repair = read(OUT/'continuations/v4_15_same_tick_recording_repair/state.json')
    if prior['status'] != 'INITIAL_SUPERVISION_BATCH_RETURNED_2120_AND_TRAINING_NOT_COMPLETE' or repair['status'] != 'RECORDING_BATCH_RETURNED_RESEARCH_NOT_COMPLETE':
        raise ValueError('Preceding actual branches/recording regressions still active')
    source_paths = [Path(__file__), HERE/'run_sim5090_recorded_queue_v2.py',
        HERE/'sim5090_g1_natural_recorded_v2.py', HERE/'sim5090_scene_recording_v2.py',
        HERE/'sim5090_video_replay_recorded_v2.py', HERE/'run_sim5090_extended_followups.py',
        HERE/'sim5090_natural_candidate_extended.py', HERE/'audit_sim5090_natural_candidate_extended.py',
        HERE/'prepare_sim5090_natural_outcome_state.py', HERE/'bimanual_dynamic_scene_builder.py',
        HERE/'physics_scene_builder.py', HERE/'audit_sim5090_cloth.py',
        HERE/'sim5090_v4_cloth_guard.py', HERE/'export_sim5090_v4_diagnostic_history.py',
        HERE/'sim5090_wall_capture.py', HERE/'audit_sim5090_native_wall_stop_certificate.py',
        ROOT/'lift_curtain/control/falcon_contract.py', ROOT/'lift_curtain/control/falcon_adapter.py',
        ROOT/'external_inputs/falcon/g1_29dof.onnx']
    sources = {str(p.relative_to(ROOT)): sha(p) for p in source_paths}
    jobs = [dict(config, seed=seed) for config in configs for seed in (21, 22)]
    resume = shlex.join([sys.executable, str(Path(__file__).resolve())])
    registration = dict(schema='SIM5090_NATURAL_PHYSICAL_INCREMENT_V1',
        owner_authorization=old['owner_authorization'], virtual_simulation_only=True,
        legacy_ledgers_reset=False, previous_increment_balances_unchanged=True,
        maximum_new_main_launches=40, maximum_new_candidate_launches=80,
        maximum_new_physics_launches=120, maximum_new_physics_steps=3808000,
        maximum_main_steps=60000, maximum_candidate_steps=17600,
        maximum_main_wall_s=900, maximum_candidate_wall_s=500,
        concurrent_kit=1, gpu_stop_mib=24576, rss_stop_mib=36864, available_ram_min_mib=4096,
        physical_configs=configs, initial_condition_seeds=[21, 22],
        seeds_scope='Initial conditions only, not independently controlled internal PhysX RNG.',
        source_sha256=sources, frozen_motion_parameters=old['execution_parameters'],
        capture_video_first_repeat_per_configuration=True,
        frozen_split_scope='Assign full physical groups before outcomes; no test/confirmation prediction or threshold tuning during collection.',
        learning_admission='Independent executed left/right audits plus main/prefix physics and matching Native parameter readback; UNKNOWN remains unknown.',
        exact_resume_command=resume)
    budget = FOLDER/'budget_registration_v1.json'
    if budget.exists() and read(budget) != registration:
        raise ValueError('Do not reset or silently revise the execution increment')
    if not budget.exists():
        write(budget, registration)
    path = FOLDER/'state.json'
    completed = read(path).get('completed', []) if path.exists() else []

    def checkpoint(status, **extra):
        write(path, dict(schema='SIM5090_NATURAL_DENSITY_EXECUTION_V1', status=status,
            time_utc=datetime.now(timezone.utc).isoformat(), budget_sha256=sha(budget),
            completed=completed, remaining=[j for j in jobs if not any(
                r['physical_config_id'] == j['physical_config_id'] and r['seed'] == j['seed']
                for r in completed)], exact_resume_command=resume, research_complete=False, **extra))
        print(status, extra, flush=True)

    environment = runtime_environment()
    for index, job in enumerate(jobs):
        if any(r['physical_config_id'] == job['physical_config_id'] and r['seed'] == job['seed'] for r in completed):
            continue
        if any(sha(ROOT/name) != digest for name, digest in sources.items()):
            checkpoint('PINNED_SOURCE_CHANGED'); return
        if sha(ROOT/job['config_path']) != job['config_sha256']:
            checkpoint('PHYSICAL_CONFIG_CHANGED'); return
        name = f'v4_16_density_{index:03d}_{job["physical_config_id"][-8:]}_s{job["seed"]}'
        argv = [sys.executable, '-u', str(HERE/'run_sim5090_recorded_queue_v2.py'),
            '--queue-name', name, '--scenes', job['scene_id'], '--seeds', str(job['seed']), '--max-jobs', '1']
        for key, value in old['execution_parameters'].items():
            if key == 'scene_config' or value is None or value is False:
                continue
            argv.append('--'+key.replace('_', '-'))
            if value is not True:
                argv.append(str(value))
        argv += ['--scene-config', str(ROOT/job['config_path']), '--timeout-s', '1100']
        if job['seed'] == 21:
            argv += ['--capture-v4-video', '--video-wall-limit-s', '900']
        checkpoint('RUNNING_ACTUAL_DENSITY_CONFIGURATION', job=job, command=shlex.join(argv))
        with (FOLDER/(name+'.log')).open('a') as log:
            code = subprocess.run(argv, cwd=ROOT, env=environment, stdout=log, stderr=subprocess.STDOUT).returncode
        queue_path = OUT/'queues'/name/'state.json'
        main_result = read(queue_path) if queue_path.exists() else {}
        if main_result.get('status') != 'QUEUE_COMPLETE':
            checkpoint('EXECUTOR_RECOVERY_REQUIRED', job=job, actual_return_code=code); return
        attempt = main_result['completed'][0]
        if attempt.get('hard_stop') == 'GLOBAL_RESOURCE_LIMIT':
            checkpoint('GLOBAL_RESOURCE_STOP', job=job); return
        child_name = name+'_outcomes'
        child_path = OUT/'continuations'/child_name/'state.json'
        if attempt.get('status') == 'V4_MOTION_DIAGNOSTIC_PASS' and not attempt.get('hard_stop'):
            summary = read(ROOT/attempt['raw_path']/'summary.json')
            spec = read(ROOT/attempt['raw_path']/'effective_scene.json')['asset']['scene_config']
            contact = all(v >= 100 for v in summary.get('cloth_interaction_candidate_samples_each_hand', [0, 0]))
            if spec.get('wall') or contact:
                argv = [sys.executable, '-u', str(HERE/'run_sim5090_extended_followups.py'),
                    '--source-queue', name, '--queue-name', child_name, '--scenes', job['scene_id'], '--max-new-launches', '2']
                checkpoint('RUNNING_ACTUAL_LEFT_RIGHT_OUTCOMES', job=job, command=shlex.join(argv))
                with (FOLDER/(name+'.outcomes.log')).open('a') as log:
                    subprocess.run(argv, cwd=ROOT, env=environment, stdout=log, stderr=subprocess.STDOUT)
                if child_path.exists():
                    child = read(child_path)
                    if child.get('status') == 'GLOBAL_RESOURCE_STOP':
                        checkpoint('GLOBAL_RESOURCE_STOP', job=job); return
                    supplement_wall(child, child_name)
        completed.append(dict(job, main_queue=name, main_status=attempt.get('status'),
            main_physics_steps=attempt.get('physics_steps'), hard_stop=attempt.get('hard_stop'),
            child_state=str(child_path.relative_to(ROOT)) if child_path.exists() else None))
        checkpoint('ACTUAL_CONFIGURATION_REPEAT_RECORDED', job=job)
        subprocess.run([sys.executable, str(HERE/'checkpoint_sim5090_v3_progress.py')],
            cwd=ROOT, env=environment, check=True)
    checkpoint('DENSITY_INCREMENT_RETURNED_RESEARCH_NOT_COMPLETE')


if __name__ == '__main__':
    main()
