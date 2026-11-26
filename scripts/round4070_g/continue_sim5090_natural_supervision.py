"""Continue actual candidate supervision after the active scene-coverage queue.

Every child uses the existing actual arms-held worker and independent auditor.
Technical failures are isolated, and a finished diagnostic batch never ends
the research or manufactures labels. No raw trial or historical audit is edited.
"""
from datetime import datetime, timezone
import fcntl
from pathlib import Path
import shlex
import subprocess
import sys
import time

from run_sim5090_v1 import ROOT, read, sha, write
from run_sim5090_v3_queue import runtime_environment
from sim5090_natural_candidate_extended import ACTION
from audit_sim5090_native_wall_stop_certificate import certify

HERE = Path(__file__).resolve().parent
OUT = ROOT / 'outputs/round4070_comprehensive_traversability/sim5090_v3'
SOURCE_QUEUE = 'v4_12_forward_stance_remaining42'
FOLDER = OUT / 'continuations/v4_13_natural_supervision'


def main():
    FOLDER.mkdir(parents=True, exist_ok=True)
    lock = (FOLDER/'orchestration.lock').open('a+')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    parent_budget = OUT/'continuations/v4_12_validated_parameter_repair/budget_registration_v1.json'
    parent = read(parent_budget)
    scenes = parent['original_scene_scope']
    if len(scenes) != 42 or len(set(scenes)) != 42:
        raise ValueError('Preserve the existing 42-scene scope')
    sources = {str(p.relative_to(ROOT)): sha(p) for p in (
        Path(__file__), HERE/'run_sim5090_extended_followups.py',
        HERE/'sim5090_natural_candidate_extended.py', HERE/'audit_sim5090_natural_candidate_extended.py',
        HERE/'prepare_sim5090_natural_outcome_state.py', HERE/'sim5090_wall_capture.py',
        HERE/'audit_sim5090_native_wall_stop_certificate.py')}
    resume = shlex.join([sys.executable, str(Path(__file__).resolve())])
    registration = dict(schema='SIM5090_NATURAL_SUPERVISION_INCREMENT_V1',
        maximum_new_physics_launches=84, maximum_new_physics_steps=84*ACTION['maximum_physics_steps'],
        maximum_per_branch_physics_wall_s=500, per_branch_external_timeout_s=650,
        source_queue=SOURCE_QUEUE, scenes=scenes, source_sha256=sources,
        source_motion_increment_sha256=sha(parent_budget), legacy_ledgers_reset=False,
        accounting='84 is the aggregate reservation; per-scene two-branch registrations are suballocations, not additional budget. Actual raw paths are counted once.',
        transferred_unspent_reservation_sha256=sha(OUT/'continuations/v4_10_natural_supervision/budget_registration_v2.json'),
        previous_reservation_actual_launches=0, net_additional_physics_launches=0,
        owner_authorization=parent['owner_authorization'], virtual_simulation_only=True,
        exact_resume_command=resume)
    budget = FOLDER/'budget_registration_v2.json'
    if budget.exists() and read(budget) != registration:
        raise ValueError('Supervision increment changed')
    if not budget.exists():
        write(budget, registration)
    state_path = FOLDER/'state.json'
    prior = read(state_path) if state_path.exists() else {}
    completed = prior.get('completed_scenes', [])

    def checkpoint(status, **extra):
        write(state_path, dict(schema='SIM5090_NATURAL_SUPERVISION_CONTINUATION_V1',
            status=status, time_utc=datetime.now(timezone.utc).isoformat(),
            budget_sha256=sha(budget), completed_scenes=completed,
            exact_resume_command=resume, research_complete=False, **extra))
        print('NATURAL_SUPERVISION', status, extra, flush=True)

    checkpoint('WAITING_FOR_ACTUAL_SCENE_COVERAGE')
    queue_path = OUT/'queues'/SOURCE_QUEUE/'state.json'
    while True:
        if any(sha(ROOT/name) != digest for name, digest in sources.items()):
            checkpoint('PINNED_SOURCE_CHANGED'); return
        if queue_path.exists():
            queue = read(queue_path)
            if any(row.get('hard_stop') == 'GLOBAL_RESOURCE_LIMIT' for row in queue.get('completed', [])):
                checkpoint('GLOBAL_RESOURCE_STOP'); return
            if queue['status'] == 'QUEUE_COMPLETE':
                break
            if queue['status'] in ('PINNED_SOURCE_CHANGED', 'CHECKPOINT_NOT_COMPLETE'):
                checkpoint('SCENE_EXECUTOR_RECOVERY_REQUIRED'); return
        time.sleep(10)

    environment = runtime_environment()
    for scene in scenes:
        if any(row['scene_id'] == scene for row in completed):
            continue
        attempt = next((row for row in queue['completed'] if row['run_id'].startswith(scene+'_s')), None)
        if not attempt or attempt.get('hard_stop') or attempt.get('status') != 'V4_MOTION_DIAGNOSTIC_PASS':
            completed.append(dict(scene_id=scene, status='ISOLATED_NO_HEALTHY_MOTION_SOURCE'))
            checkpoint('SCENE_ISOLATED', scene=scene); continue
        run = ROOT/attempt['raw_path']
        summary = read(run/'summary.json')
        spec = read(run/'effective_scene.json')['asset']['scene_config']
        bilateral_interaction = all(value >= 100 for value in summary.get('cloth_interaction_candidate_samples_each_hand', [0, 0]))
        if spec.get('geometry', {}).get('kind') == 'surface' and not spec.get('wall') and not bilateral_interaction:
            completed.append(dict(scene_id=scene, status='ISOLATED_CONTACT_NOT_ESTABLISHED'))
            checkpoint('SCENE_ISOLATED', scene=scene); continue
        if any(sha(ROOT/name) != digest for name, digest in sources.items()):
            checkpoint('PINNED_SOURCE_CHANGED'); return
        child_name = 'v4_10_held_'+scene.lower()
        command = [sys.executable, '-u', str(HERE/'run_sim5090_extended_followups.py'),
            '--source-queue', SOURCE_QUEUE, '--queue-name', child_name,
            '--scenes', scene, '--max-new-launches', '2']
        checkpoint('RUNNING_ACTUAL_LEFT_RIGHT_OUTCOMES', scene=scene, command=shlex.join(command))
        with (FOLDER/(scene+'.actual.log')).open('a') as log:
            code = subprocess.run(command, cwd=ROOT, env=environment, stdout=log, stderr=subprocess.STDOUT).returncode
        child_path = OUT/'continuations'/child_name/'state.json'
        child = read(child_path) if child_path.exists() else {}
        if child.get('status') == 'GLOBAL_RESOURCE_STOP':
            checkpoint('GLOBAL_RESOURCE_STOP'); return
        certificates = []
        # This adds a new certificate only for actual healthy static-wall STOPs.
        # Original branch audit status and all original raw bytes remain intact.
        for row in child.get('cohort', []):
            if not spec.get('wall'):
                continue
            labels = dict(row['labels']); paths = {}
            for side, relative in row['actual_candidate_branches'].items():
                branch = ROOT/relative; path = branch/'candidate_wall_stop_certificate_v1.json'
                try:
                    result = read(path) if path.exists() else certify(branch)
                except (ValueError, KeyError, FileNotFoundError):
                    continue
                if result['status'] != 'BLOCKED':
                    continue
                if not path.exists():
                    write(path, result)
                labels[side] = result['status']; paths[side] = str(path.relative_to(ROOT))
            if not paths:
                continue
            known = all(labels[side] in ('PASSABLE', 'BLOCKED') for side in ('left', 'right'))
            healthy = all(any(attempt['run_root'] == row['actual_candidate_branches'][side]
                and attempt['actual_return_code'] == 0 and not attempt.get('timed_out')
                for attempt in child.get('completed', [])) for side in ('left', 'right'))
            labels['overall'] = 'PASSABLE' if 'PASSABLE' in (labels['left'], labels['right']) else 'BLOCKED' if known else 'LABEL_UNKNOWN'
            certificates.append(dict(row, labels=labels, new_certificates=paths,
                fully_labeled_bimanual=known, outcome_supervision_eligible=known and healthy,
                label_evidence_revision='SIM5090_NATIVE_GLOBAL_WALL_STOP_CERTIFICATE_V1'))
        if certificates:
            derived = OUT/'continuations'/(child_name+'_wall_certificates')
            write(derived/'state.json', dict(schema='SIM5090_NATURAL_OUTCOME_REGRESSION_STATE_V1',
                status='ACTUAL_SUPPLEMENTAL_WALL_CERTIFICATES', completed=[], cohort=certificates,
                extra_physics_launches=0, exact_resume_command=resume, research_complete=False))
        completed.append(dict(scene_id=scene, child_state=str(child_path.relative_to(ROOT)),
            child_return_code=code, child_status=child.get('status'),
            actual_candidate_launches=len(child.get('completed', []))))
        checkpoint('ACTUAL_SCENE_OUTCOMES_RECORDED', scene=scene)
        subprocess.run([sys.executable, str(HERE/'checkpoint_sim5090_v3_progress.py')],
            cwd=ROOT, env=environment, check=True)
    checkpoint('INITIAL_SUPERVISION_BATCH_RETURNED_2120_AND_TRAINING_NOT_COMPLETE')


if __name__ == '__main__':
    main()
