"""Run two bounded recording regressions after existing physics/outcome work.

The old queues, budgets and sources remain unchanged. Waiting never owns a
Kit slot; all subprocesses still use the existing exclusive campaign lock.
"""
from datetime import datetime, timezone
import fcntl
from pathlib import Path
import shlex
import subprocess
import sys
import time

from run_sim5090_v1 import ROOT, read, sha, write
from run_sim5090_recorded_queue_v2 import runtime_environment

HERE = Path(__file__).resolve().parent
OUT = ROOT / 'outputs/round4070_comprehensive_traversability/sim5090_v3'
FOLDER = OUT / 'continuations/v4_15_same_tick_recording_repair'


def main():
    FOLDER.mkdir(parents=True, exist_ok=True)
    lock = (FOLDER/'orchestration.lock').open('a+')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    original = OUT/'queues/v4_12_forward_stance_remaining42/state.json'
    supervision = OUT/'continuations/v4_13_natural_supervision/state.json'
    primary = read(original)
    sources = [Path(__file__), HERE/'run_sim5090_recorded_queue_v2.py',
        HERE/'sim5090_g1_natural_recorded_v2.py', HERE/'sim5090_video_replay_recorded_v2.py',
        HERE/'sim5090_scene_recording_v2.py', HERE/'physics_scene_builder.py',
        HERE/'bimanual_dynamic_scene_builder.py', ROOT/'lift_curtain/control/falcon_contract.py',
        ROOT/'lift_curtain/control/falcon_adapter.py']
    command = shlex.join([sys.executable, str(Path(__file__).resolve())])
    registration = dict(schema='SIM5090_SAME_TICK_RECORDING_INCREMENT_V2',
        owner_authorization=primary['owner_authorization'], virtual_simulation_only=True,
        legacy_ledgers_reset=False, maximum_new_physics_launches=2,
        maximum_recorded_physics_steps=120000, per_launch_wall_s=900,
        per_launch_external_timeout_s=1100, per_video_wall_s=900,
        concurrent_kit=1, gpu_stop_mib=24576, available_ram_min_mib=4096,
        process_rss_stop_mib=36864, net_additional_physics_launches=2,
        scenes=['BI_D_HEM_MASS', 'BI_E_PVC_INDEPENDENT_PROXY'],
        scope='Same physical conditions are diagnostic repeats, not new independent configurations. '
              'Record moving actors and zero-sample failures. PVC initializes zero node velocity once '
              'before controlled step 0 with exact readback; no runtime clamping or changed guards.',
        source_sha256={str(p.relative_to(ROOT)): sha(p) for p in sources},
        exact_resume_command=command)
    budget = FOLDER/'budget_registration_v2.json'
    if budget.exists() and read(budget) != registration:
        raise ValueError('Do not silently change the recording increment')
    if not budget.exists():
        write(budget, registration)
    state_path = FOLDER/'state.json'
    prior = read(state_path) if state_path.exists() else {}
    completed = prior.get('completed', [])

    def checkpoint(status, **extra):
        write(state_path, dict(schema='SIM5090_SAME_TICK_RECORDING_REPAIR_STATE_V2',
            status=status, time_utc=datetime.now(timezone.utc).isoformat(),
            budget_sha256=sha(budget), completed=completed, research_complete=False,
            exact_resume_command=command, **extra))
        print(status, extra, flush=True)

    checkpoint('WAITING_FOR_EXISTING_PHYSICS_AND_SUPERVISION')
    while True:
        if any(sha(ROOT/name) != digest for name, digest in registration['source_sha256'].items()):
            checkpoint('PINNED_SOURCE_CHANGED'); return
        motion = read(original)
        labels = read(supervision) if supervision.exists() else {}
        if (any(row.get('hard_stop') == 'GLOBAL_RESOURCE_LIMIT' for row in motion.get('completed', []))
                or labels.get('status') == 'GLOBAL_RESOURCE_STOP'):
            checkpoint('GLOBAL_RESOURCE_STOP'); return
        if motion['status'] == 'QUEUE_COMPLETE' and labels.get('status') == 'INITIAL_SUPERVISION_BATCH_RETURNED_2120_AND_TRAINING_NOT_COMPLETE':
            break
        time.sleep(10)

    for scene in registration['scenes']:
        if any(row['scene_id'] == scene for row in completed):
            continue
        if any(sha(ROOT/name) != digest for name, digest in registration['source_sha256'].items()):
            checkpoint('PINNED_SOURCE_CHANGED'); return
        queue_name = 'v4_15_recording_'+scene.lower()
        argv = [sys.executable, '-u', str(HERE/'run_sim5090_recorded_queue_v2.py'),
            '--queue-name', queue_name, '--scenes', scene, '--seeds', '2', '--max-jobs', '1']
        for key, value in primary['execution_parameters'].items():
            if value is None or value is False:
                continue
            argv.append('--'+key.replace('_', '-'))
            if value is not True:
                argv.append(str(value))
        argv += ['--timeout-s', '1100', '--capture-v4-video', '--video-wall-limit-s', '900']
        if scene == 'BI_E_PVC_INDEPENDENT_PROXY':
            argv.append('--zero-initial-cloth-velocity')
        checkpoint('RUNNING_RECORDING_REGRESSION', scene=scene, command=shlex.join(argv))
        with (FOLDER/(scene+'.log')).open('a') as log:
            code = subprocess.run(argv, cwd=ROOT, env=runtime_environment(),
                stdout=log, stderr=subprocess.STDOUT).returncode
        state = OUT/'queues'/queue_name/'state.json'
        result = read(state) if state.exists() else {}
        if result.get('status') != 'QUEUE_COMPLETE':
            checkpoint('EXECUTOR_RECOVERY_REQUIRED', scene=scene, actual_return_code=code); return
        completed.append(dict(scene_id=scene, queue=queue_name, actual_return_code=code,
            attempts=result.get('completed', [])))
        checkpoint('RECORDING_REGRESSION_RETURNED', scene=scene)
        if any(row.get('hard_stop') == 'GLOBAL_RESOURCE_LIMIT' for row in result.get('completed', [])):
            checkpoint('GLOBAL_RESOURCE_STOP'); return
    checkpoint('RECORDING_BATCH_RETURNED_RESEARCH_NOT_COMPLETE')


if __name__ == '__main__':
    main()
