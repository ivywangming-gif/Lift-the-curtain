"""Regenerate seven real representative videos with time-correct captions."""
from datetime import datetime, timezone
from pathlib import Path
import shlex
import subprocess
import sys

from run_sim5090_v1 import ROOT, read, sha, write
from run_sim5090_natural_queue import capture_natural_video, runtime_environment

HERE = Path(__file__).resolve().parent
OUT = ROOT/'outputs/round4070_comprehensive_traversability/sim5090_v3'
FOLDER = OUT/'continuations/v4_14_causal_representative_videos'


def main():
    FOLDER.mkdir(parents=True, exist_ok=True)
    primary = read(OUT/'queues/v4_2_budget24_representatives/state.json')
    control = read(OUT/'queues/v4_12_forward_stance_controls_speed006_ik015/state.json')
    scenes = ['BI_A01_BASIC_CLOTH', 'BI_C_LEFT_EDGE_FIXED', 'BI_D_DENSITY_HIGH',
              'BI_A02_RIGID_BOARD', 'BI_B_WALL_08CM', 'BI_B_WALL_02CM', 'BI_A03_EMPTY_CONTROL']
    runs = []
    for scene in scenes:
        source = control if scene in ('BI_A01_BASIC_CLOTH', 'BI_A03_EMPTY_CONTROL') else primary
        row = next(row for row in source['completed'] if row['run_id'].startswith(scene+'_s'))
        run = ROOT/row['raw_path']
        if not (run/'summary.json').exists():
            raise ValueError('No complete recorded source: '+scene)
        runs.append(run)
    renderer = HERE/'sim5090_video_replay_v3.py'
    registration = dict(schema='SIM5090_CAUSAL_VIDEO_ONLY_INCREMENT_V1',
        maximum_render_processes=7, maximum_physics_launches=0, maximum_new_physics_steps=0,
        per_render_wall_limit_s=900, renderer_sha256=sha(renderer), driver_sha256=sha(__file__),
        source_runs=[str(run.relative_to(ROOT)) for run in runs], raw_and_old_videos_modified=False,
        exact_resume_command=shlex.join([sys.executable, str(Path(__file__).resolve())]),
        owner_authorization=control['owner_authorization'],
        revision='Hide final route/stop/status until the recorded terminal event; preserve actual phase and FK. Remove asynchronous diagnostic traceback watchdog only. No model predictions invented.')
    budget = FOLDER/'budget_registration_v1.json'
    if budget.exists() and read(budget) != registration:
        raise ValueError('Video-only increment changed')
    if not budget.exists():
        write(budget, registration)
    state_path = FOLDER/'state.json'
    prior = read(state_path) if state_path.exists() else {}
    completed = prior.get('completed', [])

    def checkpoint(status, **extra):
        write(state_path, dict(schema='SIM5090_CAUSAL_REPRESENTATIVE_VIDEO_STATE_V1',
            status=status, time_utc=datetime.now(timezone.utc).isoformat(), completed=completed,
            physics_launches=0, physics_steps=0, research_complete=False,
            exact_resume_command=registration['exact_resume_command'], **extra))
        print('CAUSAL_REPRESENTATIVE_VIDEO', status, extra, flush=True)

    for run in runs:
        if any(row['source_run'] == str(run.relative_to(ROOT)) and row['result']['status'] == 'PASS'
                for row in completed):
            continue
        if sha(renderer) != registration['renderer_sha256']:
            checkpoint('PINNED_RENDERER_CHANGED'); return
        checkpoint('RENDERING_RECORDED_ROBOT_AND_CLOTH', source_run=str(run.relative_to(ROOT)))
        result = capture_natural_video(run, runtime_environment(), FOLDER, 900)
        completed.append(dict(source_run=str(run.relative_to(ROOT)), result=result))
        checkpoint('VIDEO_RECORDED', source_run=str(run.relative_to(ROOT)), result=result)
        subprocess.run([sys.executable, str(HERE/'checkpoint_sim5090_v3_progress.py')],
            cwd=ROOT, env=runtime_environment(), check=True)
    checkpoint('VIDEO_BATCH_RETURNED_RESEARCH_NOT_COMPLETE')


if __name__ == '__main__':
    main()
