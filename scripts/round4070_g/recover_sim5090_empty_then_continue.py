"""Serialize one real lower-speed empty regression, outcomes and scene coverage.

The failed original empty trial stays intact. This adds exactly one separately
budgeted physics launch; the remaining 42-scene allocation is transferred, not
duplicated. No frozen source or physical safety limit is edited.
"""
from datetime import datetime, timezone
from pathlib import Path
import fcntl
import shlex
import subprocess
import sys
import time

from run_sim5090_v1 import ROOT, read, sha, write
from run_sim5090_v3_queue import runtime_environment

HERE = Path(__file__).resolve().parent
OUT = ROOT / 'outputs/round4070_comprehensive_traversability/sim5090_v3'
PRIMARY = 'v4_2_budget24_representatives'
RECOVERY = 'v4_3_empty_control_speed006_single'
FOLDER = OUT / 'continuations/v4_4_empty_and_native_control_recovery'


def main():
    FOLDER.mkdir(parents=True, exist_ok=True)
    lock = (FOLDER / 'orchestration.lock').open('a+')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    original = read(OUT / 'queues' / PRIMARY / 'state.json')
    parameters = dict(original['execution_parameters'], continuous_speed_mps=.06)
    recovery_command = [sys.executable, '-u', str(HERE / 'run_sim5090_v3_queue.py'),
        '--queue-name', RECOVERY, '--scenes', 'BI_A03_EMPTY_CONTROL', '--seeds', '1', '--max-jobs', '1']
    for key, value in parameters.items():
        if value is None or value is False:
            continue
        recovery_command.append('--' + key.replace('_', '-'))
        if value is not True:
            recovery_command.append(str(value))
    recovery_command += ['--timeout-s', '1100', '--capture-v4-video', '--video-wall-limit-s', '900']
    serial = read(OUT / 'continuations/v4_4_independent_candidate_regressions/automatic_resume_commands_v1.json')['serial_command']
    coverage = [sys.executable, '-u', str(HERE / 'continue_sim5090_natural_motion_coverage_v2.py'),
        '--after-queue', PRIMARY, '--queue-name', 'v4_3_recovered_control_remaining42',
        '--control-recovery-queue', RECOVERY, '--cloth-recovery-queue', 'v4_ordinary_cloth_sigbus_gdb_v1',
        '--supersedes-increment', 'v4_2_natural_remaining_static_and_cloth49']
    debugger = [sys.executable, '-u', str(HERE / 'diagnose_sim5090_cloth_native_crash.py')]
    prior_budget = OUT / 'continuations/v4_3_empty_control_recovery/budget_registration_v1.json'
    registration = dict(schema='SIM5090_EMPTY_CONTROL_RECOVERY_INCREMENT_V1',
        owner_authorization=original['owner_authorization'], maximum_new_physics_launches=2,
        maximum_new_physics_steps=120000, physics_wall_limit_s=900, video_wall_limit_s=900,
        actual_fault='Empty ARMS_EXTENDED hand normal speed 0.211677 > unchanged 0.20 m/s; safe STOP preserved',
        revision='Reduce body continuous/extension command from .08 to .06 m/s, unchanged upper reference and frozen limits',
        source_sha256={str(p.relative_to(ROOT)): sha(p) for p in (Path(__file__), HERE / 'continue_sim5090_natural_motion_coverage_v2.py',
            HERE / 'diagnose_sim5090_cloth_native_crash.py')},
        superseded_unspent_increment=dict(budget_sha256=sha(prior_budget), spent_launches=0,
            transferred_unspent_launch_slots=1, additional_launch_slots=1, reason='New actual ordinary-cloth SIGBUS; capture native stack'),
        frozen_primary_source_sha256=original['source_sha256'], legacy_ledgers_reset=False,
        recovery_command=shlex.join(recovery_command), native_debug_command=shlex.join(debugger),
        serial_command=shlex.join(serial), coverage_command=shlex.join(coverage),
        exact_resume_command=shlex.join([sys.executable, str(Path(__file__).resolve())]))
    budget = FOLDER / 'budget_registration_v1.json'
    if budget.exists() and read(budget) != registration:
        raise ValueError('Recovery increment changed; preserve its original record')
    if not budget.exists():
        write(budget, registration)
    def checkpoint(status, **details):
        write(FOLDER / 'state.json', dict(status=status, schema='SIM5090_EMPTY_CONTROL_RECOVERY_STATE_V1',
            time_utc=datetime.now(timezone.utc).isoformat(), budget_sha256=sha(budget),
            exact_resume_command=registration['exact_resume_command'], research_complete=False, **details))
        print('EMPTY_RECOVERY', status, details, flush=True)
    marker = None
    while True:
        state = read(OUT / 'queues' / PRIMARY / 'state.json')
        if any(row.get('hard_stop') == 'GLOBAL_RESOURCE_LIMIT' for row in state.get('completed', [])):
            checkpoint('GLOBAL_RESOURCE_STOP'); return
        if state['status'] == 'QUEUE_COMPLETE':
            break
        if state['status'] in ('PINNED_SOURCE_CHANGED', 'CHECKPOINT_NOT_COMPLETE'):
            checkpoint('PRECEDING_QUEUE_NEEDS_RECOVERY'); return
        now = state['status'], state.get('active'), len(state.get('completed', []))
        if now != marker:
            checkpoint('WAITING_FOR_ACTUAL_PRIMARY', active=now[1], completed=now[2]); marker = now
        time.sleep(10)
    environment = runtime_environment()
    for stage, command in (('REAL_EMPTY_RECOVERY', recovery_command), ('REAL_NATIVE_CLOTH_REPRODUCTION', debugger),
                           ('REAL_INDEPENDENT_OUTCOMES', serial),
                           ('REAL_REMAINING_SCENE_COVERAGE', coverage)):
        if any(sha(ROOT / name) != digest for name, digest in registration['source_sha256'].items()):
            checkpoint('PINNED_RECOVERY_SOURCE_CHANGED'); return
        checkpoint(stage, command=shlex.join(command))
        with (FOLDER / (stage.lower() + '.log')).open('a') as log:
            result = subprocess.run(command, cwd=ROOT, env=environment, stdout=log, stderr=subprocess.STDOUT)
        checkpoint(stage + '_RETURNED', actual_return_code=result.returncode)
        if stage == 'REAL_EMPTY_RECOVERY':
            state = read(OUT / 'queues' / RECOVERY / 'state.json')
            if any(row.get('hard_stop') == 'GLOBAL_RESOURCE_LIMIT' for row in state.get('completed', [])):
                checkpoint('GLOBAL_RESOURCE_STOP'); return
        if stage == 'REAL_INDEPENDENT_OUTCOMES':
            state = read(OUT / 'continuations/v4_4_independent_candidate_regressions/state.json')
            if state['status'] == 'GLOBAL_RESOURCE_LIMIT':
                checkpoint('GLOBAL_RESOURCE_STOP'); return
    checkpoint('SERIAL_BATCH_RETURNED_RESEARCH_NOT_COMPLETE')


if __name__ == '__main__':
    main()
