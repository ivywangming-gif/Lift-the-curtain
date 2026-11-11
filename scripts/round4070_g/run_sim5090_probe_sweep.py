"""Resume isolated, serial G1 probe diagnostics; never manufacture action labels."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from run_sim5090_v1 import ROOT, sha, read, write

OUT = ROOT / 'outputs/round4070_comprehensive_traversability/sim5090_v2'
WORKER = Path(__file__).with_name('sim5090_g1_probe_v2.py')
CONDITIONS = {
    'free': [],
    'light': ['--scene-id', 'BI_A01_BASIC_CLOTH', '--scene-plane-x', '.38'],
    'medium': ['--scene-id', 'BI_D_DENSITY_HIGH', '--scene-plane-x', '.38'],
    'rigid': ['--obstacle', '--obstacle-front-x', '.38'],
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--conditions', nargs='+', choices=tuple(CONDITIONS), default=list(CONDITIONS))
    parser.add_argument('--depths', nargs='+', type=float, choices=(.04,.06,.08,.10), default=[.10,.08,.06,.04])
    parser.add_argument('--seeds', nargs='+', type=int, default=[1,2,3])
    parser.add_argument('--retry-failed', action='store_true')
    parser.add_argument('--max-jobs', type=int, default=0)
    args = parser.parse_args()
    source_hash = sha(WORKER)
    common = ['--probe-mode', 'cartesian', '--probe-rise-ratio', '.8', '--effort-monitor', 'pd-proxy',
              '--prepose-shoulder', '-.10', '--prepose-elbow', '.60']
    queue = [dict(condition=c, depth=d, seed=s, worker_sha256=source_hash,
                  arguments=common+CONDITIONS[c]+['--probe-depth',str(d),'--seed',str(s)])
             for d in args.depths for c in args.conditions for s in args.seeds]
    state_path = OUT/'probe_sweep_state.json'
    results = []
    started = 0
    requested_stop = False
    def stop_after_current(*_):
        nonlocal requested_stop
        requested_stop = True
    signal.signal(signal.SIGTERM, stop_after_current)
    signal.signal(signal.SIGINT, stop_after_current)
    (OUT/'logs').mkdir(parents=True, exist_ok=True)
    for job in queue:
        key = hashlib.sha256(json.dumps(job, sort_keys=True).encode()).hexdigest()[:12]
        prefix = f"{job['condition']}_d{round(job['depth']*1000):03d}_s{job['seed']}_{key}"
        previous = sorted((OUT/'g1').glob(prefix+'*'))
        completed = [p for p in previous if (p/'summary.json').is_file()]
        if completed and (not args.retry_failed or read(completed[-1]/'summary.json').get('status')=='MOTION_DIAGNOSTIC_PASS'):
            results.append({**job,'path':str(completed[-1].relative_to(ROOT)), 'state':'RESUMED_EXISTING',
                            'summary':read(completed[-1]/'summary.json')})
            continue
        if requested_stop or (args.max_jobs and started >= args.max_jobs):
            break
        if sha(WORKER) != source_hash:
            raise RuntimeError('Worker changed during controlled queue; restart to create a new physical version')
        name = prefix if not previous else prefix+'_attempt_'+time.strftime('%Y%m%dT%H%M%S',time.gmtime())
        root = OUT/'g1'/name
        cmd = [sys.executable,'-u',str(WORKER),'--run-root',str(root),*job['arguments']]
        write(OUT/'logs'/(name+'_launch.json'),dict(job=job,command=cmd,launch_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))
        write(state_path,dict(status='RUNNING',active=job,completed=results,remaining=queue[len(results):]))
        print('PROBE_LAUNCH',name,flush=True)
        env = {**os.environ, 'OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1'}
        with (OUT/'logs'/(name+'.log')).open('w') as log:
            child = subprocess.Popen(cmd,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            try:
                code = child.wait(timeout=420)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid,signal.SIGTERM)
                try:
                    code = child.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    os.killpg(child.pid,signal.SIGKILL)
                    code = child.wait()
        summary = read(root/'summary.json') if (root/'summary.json').exists() else {'status':'INCOMPLETE_NO_SUMMARY'}
        results.append({**job,'path':str(root.relative_to(ROOT)),'exit_code':code,'summary':summary})
        started += 1
        print('PROBE_RESULT',name,summary.get('status'),summary.get('hard_stop'),summary.get('maximum_forward_depth_each_hand_m'),flush=True)
        write(state_path,dict(status='CHECKPOINT',completed=results,remaining=queue[len(results):]))
        if summary.get('hard_stop') == 'GLOBAL_RESOURCE_LIMIT':
            break
    write(state_path,dict(status='COMPLETE' if len(results)==len(queue) else 'CHECKPOINT_NOT_COMPLETE',
                          worker_sha256=source_hash,completed=results,remaining=queue[len(results):]))


if __name__ == '__main__':
    main()
