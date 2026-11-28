"""Resume coverage without duplicating a live process or interrupted trial.

An orphan main queue is reconciled to its real saved summary, or isolated with
unknown step/return status. Raw files are never edited and a new budget is not
created. Candidate orphan directories remain isolated by their existing runner.
"""
from datetime import datetime,timezone
import fcntl
from pathlib import Path
import subprocess
import sys
import time
from run_sim5090_v1 import ROOT,read,sha,write
from run_sim5090_v3_queue import runtime_environment


def main():
    folder=ROOT/'outputs/round4070_comprehensive_traversability/sim5090_v3/continuations/v4_17_coverage_predictive_memory'
    out=folder.parent.parent
    lock=(folder/'orchestration.lock').open('a+')
    try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:
        print('Existing coverage orchestrator is live; no duplicate launches.',flush=True);return
    # Parent interruption may leave a healthy native worker/renderer alive.
    markers=('sim5090_g1_natural_recorded_','sim5090_video_replay_recorded_',
        'sim5090_natural_candidate_extended.py','run_sim5090_extended_followups.py',
        'run_sim5090_recorded_queue_')
    for proc in Path('/proc').iterdir():
        if not proc.name.isdigit():continue
        try:parts=(proc/'cmdline').read_bytes().split(b'\0')
        except (FileNotFoundError,ProcessLookupError,PermissionError):continue
        if any(str(ROOT).encode() in v and any(m.encode() in v for m in markers) for v in parts):
            print('Existing project native/queue process is live (PID '+proc.name+'); no duplicate launches.',flush=True);return
    state=read(folder/'state.json')
    for q in sorted((out/'queues').glob('v4_17_cover_*/state.json')):
        old=read(q)
        if old['status']=='QUEUE_COMPLETE':continue
        archive=q.parent/('interrupted_state_'+sha(q)+'.json')
        if not archive.exists():write(archive,old)
        completed={r['run_id']:r for r in old.get('completed',[])}
        for runid in old.get('remaining',[]):
            if runid in completed:continue
            raw=out/'raw'/runid
            if (raw/'summary.json').exists():
                actual=read(raw/'summary.json')
                completed[runid]=dict(run_id=runid,raw_path=str(raw.relative_to(ROOT)),status=actual['status'],
                    hard_stop=actual.get('hard_stop'),physics_steps=actual.get('actual_physics_steps'),
                    return_code=None,resumed_from_existing_summary=True,return_code_not_inferred=True,
                    native_usd_reopen_status=actual.get('native_usd_reopen_status'),formal_episode=False)
            else:
                chunks=[p for p in (raw/'step_chunks').glob('*.npz') if not p.stem.endswith(('_cloth','_scene'))]
                completed[runid]=dict(run_id=runid,raw_path=str(raw.relative_to(ROOT)),
                    status='INTERRUPTED_NATIVE_NO_SUMMARY_ISOLATED',hard_stop='INTERRUPTED_TECHNICAL_RESULT_UNKNOWN',
                    physics_steps=None,recorded_step_lower_bound=max([int(p.stem.split('_')[-1])+1 for p in chunks],default=0),
                    return_code=None,formal_episode=False)
        recovered=dict(old,status='QUEUE_COMPLETE',active=None,remaining=[],completed=list(completed.values()),
            recovery_time_utc=datetime.now(timezone.utc).isoformat(),recovery_prior_state_sha256=sha(archive),
            recovery_scope='No new native launches. Actual saved summary or explicitly unknown interrupted result. Raw preserved.')
        write(q,recovered)
        print('Reconciled orphan queue without re-running:',q.parent.name,flush=True)
    fcntl.flock(lock,fcntl.LOCK_UN)
    argv=[sys.executable,'-u',str(Path(__file__).with_name('continue_sim5090_coverage_memory_v2.py'))]
    subprocess.run(argv,cwd=ROOT,env=runtime_environment(),check=True)


if __name__=='__main__':main()
