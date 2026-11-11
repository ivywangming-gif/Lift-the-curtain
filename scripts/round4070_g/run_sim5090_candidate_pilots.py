"""Resume actual bilateral probes and independent selected-candidate outcomes."""
import argparse
import os
from pathlib import Path
import signal
import shutil
import subprocess
import sys

from run_sim5090_v1 import ROOT,read,sha,write

OUT = ROOT/'outputs/round4070_comprehensive_traversability/sim5090_v2'
HERE = Path(__file__).resolve().parent
SCENES = {'light':('BI_A01_BASIC_CLOTH','.38'),'board':('BI_A02_RIGID_BOARD','.42'),
    'free':('BI_A03_EMPTY_CONTROL','.38'),
    'light_x40':('BI_A01_BASIC_CLOTH','.40'),
    'board_x44':('BI_A02_RIGID_BOARD','.44'),
    'heavy':('BI_D_DENSITY_VERY_HIGH','.38'),
    'mesh':('BI_E_OPEN_MESH_PROXY','.38'),
    'pvc':('BI_E_PVC_INDEPENDENT_PROXY','.38'),
    'pvc_rest':('BI_E_PVC_INDEPENDENT_PROXY','.38'),
    'wall04':('BI_B_WALL_04CM','.38'),
    'wall06':('BI_B_WALL_06CM','.38'),
    'wall08':('BI_B_WALL_08CM','.38')}
USD_ROOT = Path(sys.prefix)/'lib/python3.11/site-packages/isaacsim/extscache/omni.usd.libs-1.0.1+69cbf6ad.lx64.r.cp311'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scenes',nargs='+',choices=tuple(SCENES),default=['light','board'])
    parser.add_argument('--seeds',nargs='+',type=int,default=[1,2,3])
    parser.add_argument('--sides',nargs='+',choices=['left','right'],default=['left','right'])
    parser.add_argument('--max-jobs',type=int,default=0)
    parser.add_argument('--queue-name',default='candidate_pilot')
    args = parser.parse_args()
    if Path(args.queue_name).name!=args.queue_name:
        raise ValueError('Queue name must be a basename')
    jobs = [(c,s,h) for s in args.seeds for c in args.scenes for h in args.sides]
    names = ('sim5090_g1_safety.py','sim5090_followup.py','audit_sim5090_cloth.py',
        'audit_sim5090_followup.py','sim5090_observation.py','export_sim5090_observation.py',
        'audit_sim5090_static_cloth.py','audit_sim5090_wall_outcome_v4.py')
    sources = {n:sha(HERE/n) for n in names}
    runner_sha = sha(__file__)
    runner_archive = OUT/'queue_sources'/(runner_sha+'.py')
    runner_archive.parent.mkdir(exist_ok=True)
    if not runner_archive.exists():
        shutil.copyfile(__file__,runner_archive)
    env = dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
    offline = dict(env,PYTHONPATH=str(USD_ROOT)+':'+str(HERE)+':'+str(ROOT),
        LD_LIBRARY_PATH=str(Path(sys.prefix)/'lib')+':'+str(USD_ROOT/'bin'))
    state_path = OUT/(args.queue_name+'_state.json')
    completed = []
    quarantined = {}
    launched = 0
    requested_stop = False
    def stop_after_current(*_):
        nonlocal requested_stop
        requested_stop = True
    signal.signal(signal.SIGTERM,stop_after_current)
    signal.signal(signal.SIGINT,stop_after_current)
    for c,s,h in jobs:
        name = f'followup_{c}_{h}_s{s}_v35'
        root = OUT/'g1'/name
        target = OUT/'dataset_pilots_v1'/name
        if requested_stop or (args.max_jobs and launched>=args.max_jobs):
            break
        if (c,h) in quarantined:
            completed.append(dict(run_id=name,status='QUARANTINED_BRANCH',
                reason=quarantined[(c,h)],exported=False,independently_validated=False))
            print('CANDIDATE_BRANCH_QUARANTINED',name,quarantined[(c,h)],flush=True)
            continue
        if sources!={n:sha(HERE/n) for n in names}:
            raise RuntimeError('Pinned candidate sources changed; checkpoint retained')
        write(state_path,dict(status='RUNNING',active=name,source_sha256=sources,runner_sha256=runner_sha,
            completed=completed,remaining=jobs[len(completed):]))
        if not (root/'summary.json').exists():
            if root.exists():
                quarantined[(c,h)] = 'Incomplete raw run retained; diagnose before a new version/path'
                completed.append(dict(run_id=name,status='INCOMPLETE_RAW_RETAINED',
                    exported=False,independently_validated=False))
                print('CANDIDATE_INCOMPLETE_RAW_RETAINED',name,flush=True)
                continue
            sid,plane = SCENES[c]
            command = [sys.executable,'-u',str(HERE/'sim5090_g1_safety.py'),'--run-root',str(root),
                '--scene-id',sid,'--scene-plane-x',plane,'--probe-mode','cartesian','--probe-depth','.10',
                '--probe-rise-ratio','.8','--effort-monitor','pd-proxy','--seed',str(s),'--followup-side',h]
            if c=='pvc_rest':
                command.append('--zero-initial-cloth-velocity')
            write(OUT/'logs'/(name+'_launch.json'),dict(command=command,source_sha256=sources,
                runner_sha256=runner_sha,runner_archive=str(runner_archive.relative_to(ROOT))))
            print('CANDIDATE_LAUNCH',name,flush=True)
            with (OUT/'logs'/(name+'.log')).open('x') as log:
                child = subprocess.Popen(command,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                try:
                    child.wait(timeout=420)
                except subprocess.TimeoutExpired:
                    os.killpg(child.pid,signal.SIGTERM)
                    try:
                        child.wait(timeout=20)
                    except subprocess.TimeoutExpired:
                        os.killpg(child.pid,signal.SIGKILL)
                        child.wait()
            launched += 1
        summary = read(root/'summary.json') if (root/'summary.json').exists() else {'status':'NO_SUMMARY'}
        audit_failure = None
        if (root/'followup_result.json').exists():
            # CPU audits use frozen states after Kit exits; no extra physics or rendering.
            commands = []
            if (root/'synchronized_cloth_diagnostic.npz').exists() and summary.get('followup_hard_stop') is None:
                for followup in (False,True):
                    dest = root/('followup_cloth_audit_v3.json' if followup else 'probe_cloth_audit_v3.json')
                    if not dest.exists():
                        commands.append([sys.executable,'-u',str(HERE/'audit_sim5090_cloth.py'),
                            '--run',str(root),'--library',str(OUT/'native_calibration01/native_collision_library_5090.json'),
                            '--output',str(dest),*(['--followup'] if followup else [])])
            label_path = root/'episode_labels_v3_audit.json'
            static_check = root/'static_wall_cloth_audit_v1.json'
            full_tube_wall = ((root/'g_wall_collision_evidence.json').exists()
                and (root/'synchronized_cloth_diagnostic.npz').exists())
            if full_tube_wall:
                label_path = root/'episode_labels_v4_audit.json'
            if ((root/'g_wall_collision_evidence.json').exists()
                    and (root/'synchronized_cloth_diagnostic.npz').exists() and not static_check.exists()
                    and summary.get('followup_hard_stop') is None):
                commands.append([sys.executable,str(HERE/'audit_sim5090_static_cloth.py'),'--run',str(root)])
            if not label_path.exists():
                auditor = 'audit_sim5090_wall_outcome_v4.py' if full_tube_wall else 'audit_sim5090_followup.py'
                commands.append([sys.executable,str(HERE/auditor),'--run',str(root)])
            if not target.exists():
                commands.append([sys.executable,str(HERE/'export_sim5090_observation.py'),
                    '--run',str(root),'--output',str(target),'--outcome-file',label_path.name])
            with (OUT/'logs'/(name+'_cpu_audit.log')).open('a') as log:
                for command in commands:
                    script = next(Path(c).name for c in command if c.endswith('.py'))
                    try:
                        result = subprocess.run(command,cwd=ROOT,env=offline,stdout=log,stderr=subprocess.STDOUT,timeout=300)
                    except subprocess.TimeoutExpired:
                        audit_failure = 'CPU_AUDIT_TIMEOUT:'+script
                        print('CANDIDATE_AUDIT_TIMEOUT',name,script,flush=True)
                        break
                    if result.returncode:
                        audit_failure = 'CPU_AUDIT_FAILED:'+script
                        print('CANDIDATE_AUDIT_OR_EXPORT_FAILED',name,script,flush=True)
                        break
                    if static_check.exists() and read(static_check)['status']!='DISCRETE_200HZ_5MM_CLEAR':
                        audit_failure = 'PHYSICS_INVALID_STATIC_WALL_CLOTH'
                        print('CANDIDATE_STATIC_CLOTH_PHYSICS_INVALID',name,flush=True)
                        break
            labels = read(label_path) if label_path.exists() else {}
        else:
            labels = {}
        record = dict(run_id=name,status=summary['status'],hard_stop=summary.get('hard_stop') or summary.get('followup_hard_stop'),
            audit_failure=audit_failure,
            labels=labels.get('labels'),independently_validated=labels.get('independently_validated_candidate_outcome',False),
            exported=(target/'metadata.json').exists())
        if record['hard_stop'] is not None and (target/'metadata.json').exists():
            raise RuntimeError('Technical failure cannot have an exported supervised history: '+name)
        completed.append(record)
        print('CANDIDATE_RESULT',record,flush=True)
        if record['hard_stop'] or audit_failure or not record['independently_validated']:
            quarantined[(c,h)] = record['hard_stop'] or audit_failure or 'Candidate outcome remains UNKNOWN'
        write(state_path,dict(status='CHECKPOINT',completed=completed,source_sha256=sources,runner_sha256=runner_sha,remaining=jobs[len(completed):]))
        if record['hard_stop']=='GLOBAL_RESOURCE_LIMIT':
            break
    write(state_path,dict(status='COMPLETE' if len(completed)==len(jobs) else 'CHECKPOINT_NOT_COMPLETE',
        completed=completed,source_sha256=sources,runner_sha256=runner_sha,remaining=jobs[len(completed):],formal_screening_complete=False))


if __name__=='__main__':
    main()
