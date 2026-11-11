"""Serial, resumable real shared-probe collection; keep every failed raw run."""
import argparse
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

from run_sim5090_candidate_pilots import SCENES, USD_ROOT, OUT, HERE
from run_sim5090_v1 import ROOT, read, sha, write

SCENES = dict(SCENES, light_x42=('BI_A01_BASIC_CLOTH','.42'),
    light_x44=('BI_A01_BASIC_CLOTH','.44'), board_x46=('BI_A02_RIGID_BOARD','.46'),
    board_x48=('BI_A02_RIGID_BOARD','.48'),
    wall02=('BI_B_WALL_02CM','.38'),
    bend_high=('BI_D_BEND_HIGH','.38'), damping_high=('BI_D_DAMPING_HIGH','.38'),
    friction_high=('BI_D_FRICTION_HIGH','.38'), thickness_high=('BI_D_THICKNESS_HIGH','.38'),
    pleat_gentle=('BI_D_PLEAT_GENTLE','.38'), stretch_high=('BI_D_STRETCH_HIGH','.38'),
    three_corners=('BI_C_THREE_MISSING_BOTTOM_RIGHT','.38'),
    top_bottom_corners=('BI_C_TOP_PLUS_BOTTOM_CORNERS','.38'),
    perimeter=('BI_C_FULL_PERIMETER','.38'),
    center_open=('BI_E_DOUBLE_CENTER_OPENING','.38'),
    left_open=('BI_E_LEFT_OPEN','.38'),right_open=('BI_E_RIGHT_OPEN','.38'))
SCENES.update({f'lateral{gap}_{side}':('BI_B_WALL_'+gap+'CM','.38')
    for gap in ('02','04','06','08') for side in ('left','right')})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scenes', nargs='+', choices=tuple(SCENES),
        default=['free','light','board','mesh','pvc_rest','wall02','wall04','wall06','wall08','light_x40','board_x44',
            'light_x42','light_x44','board_x46','board_x48','bend_high','damping_high','friction_high',
            'thickness_high','pleat_gentle','stretch_high','three_corners','top_bottom_corners','perimeter',
            'center_open','left_open','right_open'])
    parser.add_argument('--seeds', nargs='+', type=int, default=list(range(1,11)))
    parser.add_argument('--scene-version', nargs='*', default=[], help='Explicit new raw namespace, e.g. mesh:v2')
    parser.add_argument('--queue-name', default='paired_collection01')
    parser.add_argument('--max-jobs', type=int, default=0)
    args = parser.parse_args()
    if Path(args.queue_name).name != args.queue_name:
        raise ValueError('Queue name must be a basename')
    versions = dict(value.split(':',1) for value in args.scene_version)
    if any(c not in SCENES or Path(v).name!=v or not v for c,v in versions.items()):
        raise ValueError('Scene version must name a known configuration and safe basename')
    names = ('sim5090_g1_paired.py','sim5090_g1_safety.py','sim5090_followup.py',
        'audit_sim5090_paired_run.py','audit_sim5090_paired_outcome.py','audit_sim5090_followup.py',
        'audit_sim5090_cloth.py','audit_sim5090_static_cloth.py','sim5090_observation.py',
        'export_sim5090_paired.py','admit_sim5090_candidates.py','run_sim5090_candidate_pilots.py')
    pinned = {n:sha(HERE/n) for n in names}
    runner_sha = sha(__file__)
    archive = OUT/'queue_sources'/(runner_sha+'.py')
    archive.parent.mkdir(exist_ok=True)
    if not archive.exists():
        shutil.copyfile(__file__, archive)
    env = dict(os.environ, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
    offline = dict(env, PYTHONPATH=str(USD_ROOT)+':'+str(HERE)+':'+str(ROOT),
        LD_LIBRARY_PATH=str(Path(sys.prefix)/'lib')+':'+str(USD_ROOT/'bin'))
    jobs = [(c,s) for s in args.seeds for c in args.scenes]
    completed, quarantined = [], {}
    stopping = False
    def stop_after_current(*_):
        nonlocal stopping
        stopping = True
    signal.signal(signal.SIGINT, stop_after_current)
    signal.signal(signal.SIGTERM, stop_after_current)
    launched = 0
    state = OUT/(args.queue_name+'_state.json')
    for c,s in jobs:
        if stopping or (args.max_jobs and launched >= args.max_jobs):
            break
        name = f'paired_{c}_s{s}_{versions.get(c,"v1")}'
        root, target = OUT/'g1'/name, OUT/'paired_dataset_v1'/name
        if c in quarantined:
            completed.append(dict(run_id=name, status='QUARANTINED_CONFIGURATION', reason=quarantined[c]))
            continue
        if pinned != {n:sha(HERE/n) for n in names}:
            raise RuntimeError('Pinned collection sources changed; resume from checkpoint')
        write(state, dict(status='RUNNING', active=name, completed=completed,
            remaining=jobs[len(completed):], source_sha256=pinned, runner_sha256=runner_sha))
        if not (root/'summary.json').exists():
            if root.exists():
                quarantined[c] = 'Incomplete raw run retained; new path/version required after diagnosis'
                completed.append(dict(run_id=name,status='INCOMPLETE_RAW_RETAINED'))
                continue
            sid, plane = SCENES[c]
            command = [sys.executable,'-u',str(HERE/'sim5090_g1_paired.py'),'--run-root',str(root),
                '--scene-id',sid,'--scene-plane-x',plane,'--probe-mode','cartesian','--probe-depth','.10',
                '--probe-rise-ratio','.8','--effort-monitor','pd-proxy','--seed',str(s),'--followup-side','left']
            if c == 'pvc_rest':
                command.append('--zero-initial-cloth-velocity')
            write(OUT/'logs'/(name+'_launch.json'), dict(command=command,source_sha256=pinned,runner_sha256=runner_sha))
            print('PAIRED_LAUNCH', name, flush=True)
            with (OUT/'logs'/(name+'.log')).open('x') as log:
                started = time.monotonic()
                timed_out = False
                child = subprocess.Popen(command,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                try:
                    child.wait(timeout=600)
                except subprocess.TimeoutExpired:
                    timed_out = True
                    os.killpg(child.pid, signal.SIGTERM)
                    try:
                        child.wait(timeout=20)
                    except subprocess.TimeoutExpired:
                        os.killpg(child.pid, signal.SIGKILL)
                        child.wait()
            write(root/'child_exit.json',dict(returncode=child.returncode,timed_out=timed_out,
                wall_seconds=time.monotonic()-started,runner_sha256=runner_sha))
            launched += 1
        summary = read(root/'summary.json') if (root/'summary.json').exists() else {'status':'NO_SUMMARY'}
        failure = None
        outcome_path = root/'episode_labels_paired_v1.json'
        if (root/'paired_execution.json').exists():
            commands = []
            if not outcome_path.exists():
                commands.append([sys.executable,'-u',str(HERE/'audit_sim5090_paired_run.py'),'--run',str(root)])
            if not target.exists():
                commands.append([sys.executable,str(HERE/'export_sim5090_paired.py'),'--run',str(root),'--output',str(target)])
            with (OUT/'logs'/(name+'_independent_audits.log')).open('a') as log:
                for command in commands:
                    try:
                        result = subprocess.run(command,cwd=ROOT,env=offline,stdout=log,stderr=subprocess.STDOUT,timeout=300)
                        if result.returncode:
                            failure = 'AUDIT_OR_EXPORT_FAILED:'+Path(command[2] if command[1]=='-u' else command[1]).name
                            break
                    except subprocess.TimeoutExpired:
                        failure = 'AUDIT_TIMEOUT'
                        break
        else:
            failure = summary.get('hard_stop') or 'NO_ACTUAL_CANDIDATE_BRANCHES'
        outcome = read(outcome_path) if outcome_path.exists() else {}
        record = dict(run_id=name,status=summary['status'],hard_stop=summary.get('hard_stop') or summary.get('followup_hard_stop'),
            audit_failure=failure,labels=outcome.get('labels'),exported=(target/'metadata.json').exists(),
            fully_labeled=outcome.get('fully_labeled_left_right_overall',False))
        completed.append(record)
        print('PAIRED_RESULT', record, flush=True)
        if failure or record['hard_stop'] or not record['fully_labeled']:
            quarantined[c] = failure or record['hard_stop'] or 'Candidate UNKNOWN: diagnose before repetition'
        if record['hard_stop'] == 'GLOBAL_RESOURCE_LIMIT':
            stopping = True
        write(state, dict(status='CHECKPOINT',completed=completed,remaining=jobs[len(completed):],
            quarantined=quarantined,source_sha256=pinned,runner_sha256=runner_sha))
    write(state, dict(status='COMPLETE' if len(completed)==len(jobs) else 'CHECKPOINT_NOT_COMPLETE',
        completed=completed,remaining=jobs[len(completed):],quarantined=quarantined,
        source_sha256=pinned,runner_sha256=runner_sha,formal_screening_complete=False))


if __name__ == '__main__':
    main()
