"""One Kit process at a time, with bounded CPU audits of finished immutable runs."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

from run_sim5090_paired_queue import SCENES, HERE, OUT, USD_ROOT
from sim5090_parameter_profiles_v1 import PROFILES
from sim5090_parameter_profiles_v2 import PROFILES as PROFILES_V2
from run_sim5090_v1 import ROOT, read, sha, write

PROFILES = dict(PROFILES,**PROFILES_V2)
SCENES = dict(SCENES,**{name:(p['scene_id'],p['plane']) for name,p in PROFILES.items()})

def supervised_count():
    total = 0
    for path in (OUT/'paired_dataset_v1').glob('*/metadata.json'):
        try:
            total += read(path)['fully_labeled_left_right_overall']
        except (OSError,json.JSONDecodeError):
            # A CPU exporter may still be writing its final metadata file.
            continue
    return total


def finalize(name, env):
    started = time.time()
    root, target = OUT/'g1'/name, OUT/'paired_dataset_v1'/name
    summary = read(root/'summary.json') if (root/'summary.json').exists() else {'status':'NO_SUMMARY'}
    outcome_path = root/'episode_labels_paired_v1.json'
    failure = None
    if (root/'paired_execution.json').exists():
        commands = []
        if not outcome_path.exists():
            auditor = ('audit_sim5090_lateral_run_v3.py' if (root/'lateral_wall_dr_v3.json').exists()
                else 'audit_sim5090_paired_run.py')
            commands.append([sys.executable,'-u',str(HERE/auditor),'--run',str(root)])
        if not target.exists():
            commands.append([sys.executable,str(HERE/'export_sim5090_paired.py'),'--run',str(root),'--output',str(target)])
        if target.exists() and not (target/'metadata.json').exists():
            failure = 'INCOMPLETE_EXPORT_RETAINED'
        with (OUT/'logs'/(name+'_independent_audits.log')).open('a') as log:
            for command in commands:
                try:
                    result = subprocess.run(command,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=300)
                    if result.returncode:
                        failure = 'AUDIT_OR_EXPORT_FAILED'
                        break
                except subprocess.TimeoutExpired:
                    failure = 'CPU_AUDIT_TIMEOUT'
                    break
    else:
        failure = summary.get('hard_stop') or 'NO_ACTUAL_CANDIDATE_BRANCHES'
    outcome = read(outcome_path) if outcome_path.exists() else {}
    return dict(run_id=name,status=summary['status'],hard_stop=summary.get('hard_stop') or summary.get('followup_hard_stop'),
        audit_failure=failure,labels=outcome.get('labels'),exported=(target/'metadata.json').exists(),
        fully_labeled=outcome.get('fully_labeled_left_right_overall',False),
        cpu_finalization_started_utc_s=started,cpu_finalization_ended_utc_s=time.time())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scenes',nargs='+',choices=tuple(SCENES),default=[c for c in SCENES
        if c not in ('pvc','heavy') and not c.startswith('lateral') and c not in PROFILES])
    parser.add_argument('--seeds',nargs='+',type=int,default=list(range(1,21)))
    parser.add_argument('--scene-version',nargs='*',default=['mesh:v2'])
    parser.add_argument('--queue-name',default='paired_pipeline01')
    parser.add_argument('--entry',choices=('sim5090_g1_paired.py','sim5090_g1_paired_fatal_trace_v2.py',
        'sim5090_g1_lateral_wall_v3.py','sim5090_g1_parameter_dr_v1.py','sim5090_g1_parameter_dr_v2.py'),
        default='sim5090_g1_paired_fatal_trace_v2.py')
    parser.add_argument('--stop-at-complete',type=int,default=120)
    parser.add_argument('--max-jobs',type=int,default=0)
    args = parser.parse_args()
    if any(c.startswith('lateral') for c in args.scenes) != (args.entry=='sim5090_g1_lateral_wall_v3.py'):
        raise ValueError('Lateral configurations require their versioned DR entry')
    if args.entry=='sim5090_g1_lateral_wall_v3.py' and not all(c.startswith('lateral') for c in args.scenes):
        raise ValueError('Keep the lateral DR queue separate from the ordinary queue')
    parameter_entry = args.entry in ('sim5090_g1_parameter_dr_v1.py','sim5090_g1_parameter_dr_v2.py')
    if any(c in PROFILES for c in args.scenes) != parameter_entry:
        raise ValueError('Physical parameter profiles require their separate DR entry')
    if parameter_entry and not all(c in PROFILES for c in args.scenes):
        raise ValueError('Keep physical parameter DR separate from ordinary configurations')
    if parameter_entry:
        profiles = PROFILES_V2 if args.entry.endswith('_v2.py') else {k:v for k,v in PROFILES.items() if k not in PROFILES_V2}
        if not all(c in profiles for c in args.scenes):
            raise ValueError('Parameter profile version differs from the selected entry')
    versions = dict(value.split(':',1) for value in args.scene_version)
    if (Path(args.queue_name).name!=args.queue_name or any(c not in SCENES or not v or Path(v).name!=v
            for c,v in versions.items())):
        raise ValueError('Use known configurations and safe queue/version basenames')
    names = ('sim5090_g1_paired.py','sim5090_g1_safety.py','sim5090_followup.py',
        'audit_sim5090_paired_run.py','audit_sim5090_paired_outcome.py','audit_sim5090_followup.py',
        'audit_sim5090_cloth.py','audit_sim5090_static_cloth.py','sim5090_observation.py',
        'export_sim5090_paired.py','admit_sim5090_candidates.py','run_sim5090_paired_queue.py',
        'run_sim5090_candidate_pilots.py')
    if args.entry not in names:
        names += (args.entry,)
    if args.entry!='sim5090_g1_paired.py':
        names += ('sim5090_pre_followup_gate.py',)
    if args.entry=='sim5090_g1_lateral_wall_v3.py':
        names += ('sim5090_g1_paired_fatal_trace_v2.py','audit_sim5090_lateral_outcome_v3.py',
            'audit_sim5090_lateral_run_v3.py')
    if parameter_entry:
        names += ('sim5090_parameter_profiles_v1.py','sim5090_parameter_profiles_v2.py','sim5090_g1_paired_fatal_trace_v2.py',
            'bimanual_dynamic_scene_builder.py','physics_scene_builder.py')
    pinned = {n:sha(HERE/n) for n in names}
    runner_sha = sha(__file__)
    archive = OUT/'queue_sources'/(runner_sha+'.py')
    archive.parent.mkdir(exist_ok=True)
    if not archive.exists():
        shutil.copyfile(__file__,archive)
    env = dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
    offline = dict(env,PYTHONPATH=str(USD_ROOT)+':'+str(HERE)+':'+str(ROOT),
        LD_LIBRARY_PATH=str(Path(sys.prefix)/'lib')+':'+str(USD_ROOT/'bin'))
    jobs = [(c,s,f'paired_{c}_s{s}_{versions.get(c,"v3" if c.startswith("lateral") else "v1")}')
        for s in args.seeds for c in args.scenes]
    completed, quarantined, pending, dispatched = {}, {}, {}, set()
    stopping, launched = False, 0
    def stop_after_current(*_):
        nonlocal stopping
        stopping = True
    signal.signal(signal.SIGTERM,stop_after_current)
    signal.signal(signal.SIGINT,stop_after_current)
    state = OUT/(args.queue_name+'_state.json')
    def checkpoint(status, active=None):
        write(state,dict(status=status,active=active,completed=list(completed.values()),
            pending_cpu_audits=[name for name in pending],
            remaining=[(c,s,n) for c,s,n in jobs if n not in dispatched],quarantined=quarantined,
            source_sha256=pinned,runner_sha256=runner_sha,fully_labeled_episodes=supervised_count(),
            worker_entry=args.entry,
            gpu_kit_concurrency=1,cpu_audit_concurrency=2,formal_screening_complete=False))
    def finish(name, wait=False):
        if name not in pending or (not wait and not pending[name][1].done()):
            return
        config, future = pending.pop(name)
        try:
            record = future.result()
        except Exception as exc:
            record = dict(run_id=name,status='CPU_FINALIZATION_ERROR',audit_failure=repr(exc),fully_labeled=False)
        completed[name] = record
        if record.get('audit_failure') or record.get('hard_stop') or not record.get('fully_labeled'):
            quarantined[config] = record.get('audit_failure') or record.get('hard_stop') or 'Candidate UNKNOWN'
        print('PIPELINE_RESULT',record,'full_episode_count',supervised_count(),flush=True)
    with ThreadPoolExecutor(max_workers=2) as executor:
        for c,s,name in jobs:
            for previous in list(pending):
                finish(previous)
            if (stopping or (args.max_jobs and launched>=args.max_jobs)
                    or (args.stop_at_complete and supervised_count()>=args.stop_at_complete)):
                break
            for previous,(config,_) in list(pending.items()):
                if config==c:
                    finish(previous,wait=True)
            if stopping or (args.stop_at_complete and supervised_count()>=args.stop_at_complete):
                break
            if c in quarantined:
                dispatched.add(name)
                completed[name] = dict(run_id=name,status='QUARANTINED_CONFIGURATION',reason=quarantined[c])
                continue
            if pinned!={n:sha(HERE/n) for n in names}:
                stopping = True
                print('PIPELINE_PINNED_SOURCE_CHANGED',flush=True)
                break
            dispatched.add(name)
            root = OUT/'g1'/name
            checkpoint('RUNNING',name)
            if not (root/'summary.json').exists():
                if root.exists():
                    quarantined[c] = 'Incomplete raw run retained; diagnose under a new version'
                    completed[name] = dict(run_id=name,status='INCOMPLETE_RAW_RETAINED')
                    continue
                sid,plane = SCENES[c]
                command = [sys.executable,'-u',str(HERE/args.entry),'--run-root',str(root),
                    '--scene-id',sid,'--scene-plane-x',plane,'--probe-mode','cartesian','--probe-depth','.10',
                    '--probe-rise-ratio','.8','--effort-monitor','pd-proxy','--seed',str(s),'--followup-side','left']
                if c=='pvc_rest':
                    command.append('--zero-initial-cloth-velocity')
                if c.startswith('lateral'):
                    command.extend(('--wall-lateral-side',c.rsplit('_',1)[1]))
                if c in PROFILES:
                    command.extend(('--parameter-profile',c))
                write(OUT/'logs'/(name+'_launch.json'),dict(command=command,source_sha256=pinned,runner_sha256=runner_sha))
                print('PIPELINE_KIT_LAUNCH',name,flush=True)
                timed_out,started,started_utc = False,time.monotonic(),time.time()
                with (OUT/'logs'/(name+'.log')).open('x') as log:
                    child = subprocess.Popen(command,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                    try:
                        child.wait(timeout=600)
                    except subprocess.TimeoutExpired:
                        timed_out = True
                        os.killpg(child.pid,signal.SIGTERM)
                        try:
                            child.wait(timeout=20)
                        except subprocess.TimeoutExpired:
                            os.killpg(child.pid,signal.SIGKILL)
                            child.wait()
                write(root/'child_exit.json',dict(returncode=child.returncode,timed_out=timed_out,
                    wall_seconds=time.monotonic()-started,started_utc_s=started_utc,ended_utc_s=time.time(),
                    runner_sha256=runner_sha))
                launched += 1
            summary = read(root/'summary.json') if (root/'summary.json').exists() else {}
            hard = summary.get('hard_stop') or summary.get('followup_hard_stop')
            if hard:
                quarantined[c] = hard
            if (OUT/'paired_dataset_v1'/name/'metadata.json').exists():
                completed[name] = finalize(name,offline)
                if not completed[name]['fully_labeled']:
                    quarantined[c] = hard or 'Candidate UNKNOWN'
            else:
                pending[name] = (c,executor.submit(finalize,name,offline))
            if hard=='GLOBAL_RESOURCE_LIMIT':
                stopping = True
        for name in list(pending):
            finish(name,wait=True)
    checkpoint('REQUESTED_COHORT_THRESHOLD_REACHED' if args.stop_at_complete and supervised_count()>=args.stop_at_complete else
        'QUEUE_COMPLETE' if len(dispatched)==len(jobs) else 'CHECKPOINT_NOT_COMPLETE')


if __name__=='__main__':
    main()
