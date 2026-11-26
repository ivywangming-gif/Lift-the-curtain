"""Retry three real outcome branches affected by the evidence-directory bug."""
from datetime import datetime, timezone
import fcntl
import os
from pathlib import Path
import shlex
import signal
import subprocess
import sys
import time

from run_sim5090_v1 import ROOT, read, sha, write
from run_sim5090_v3_queue import runtime_environment

HERE=Path(__file__).resolve().parent
OUT=ROOT/'outputs/round4070_comprehensive_traversability/sim5090_v3'
FOLDER=OUT/'continuations/v4_6_wall_adapter_retry'
PRECEDING=OUT/'continuations/v4_4_empty_and_native_control_recovery/state.json'
PAIRED=OUT/'continuations/v4_4_independent_candidate_regressions/state.json'


def main():
    FOLDER.mkdir(parents=True,exist_ok=True)
    lock=(FOLDER/'orchestration.lock').open('a+');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    sources={str(p.relative_to(ROOT)):sha(p) for p in (Path(__file__),HERE/'sim5090_natural_candidate_outcome.py',
        HERE/'audit_sim5090_natural_candidate.py',HERE/'sim5090_wall_capture.py')}
    worker_hash=sources['scripts/round4070_g/sim5090_natural_candidate_outcome.py']
    adapter_hash=sources['scripts/round4070_g/sim5090_wall_capture.py']
    registration=dict(schema='SIM5090_WALL_EVIDENCE_DIRECTORY_RETRY_INCREMENT_V1',
        maximum_new_physics_launches=3,maximum_new_physics_steps=52800,physics_wall_limit_s=500,external_timeout_s=650,
        source_sha256=sources,legacy_ledgers_reset=False,
        scope='Only actual rigid left/right and 8cm left preparation failures. Append-only new raw, same source prefixes; not extra probe episodes.',
        owner_authorization='Project owner 2026-11-26 technically guarded software-only G1 simulation instruction',
        exact_resume_command=shlex.join([sys.executable,str(Path(__file__).resolve())]))
    budget=FOLDER/'budget_registration_v1.json'
    if budget.exists() and read(budget)!=registration:raise ValueError('Retry increment changed')
    if not budget.exists():write(budget,registration)
    path=FOLDER/'state.json';previous=read(path) if path.exists() else {}
    completed=previous.get('completed',[]);cohort=previous.get('cohort',[])
    def checkpoint(status,**extra):
        write(path,dict(schema='SIM5090_NATURAL_OUTCOME_REGRESSION_STATE_V1',status=status,
            time_utc=datetime.now(timezone.utc).isoformat(),budget_sha256=sha(budget),completed=completed,cohort=cohort,
            exact_resume_command=registration['exact_resume_command'],research_complete=False,**extra))
        print('WALL_RETRY',status,extra,flush=True)
    checkpoint('WAITING_FOR_SERIAL_INDEPENDENT_BRANCHES')
    while True:
        preceding=read(PRECEDING)
        if preceding['status']=='GLOBAL_RESOURCE_STOP':checkpoint('GLOBAL_RESOURCE_STOP');return
        if preceding['status']=='SERIAL_BATCH_RETURNED_RESEARCH_NOT_COMPLETE':break
        time.sleep(10)
    primary=read(OUT/'queues/v4_2_budget24_representatives/state.json')
    environment=runtime_environment()
    for scene,sides in [('BI_B_WALL_08CM',['left']),('BI_A02_RIGID_BOARD',['left','right'])]:
        parent=ROOT/next(row['raw_path'] for row in primary['completed'] if row['run_id'].startswith(scene+'_s'))
        source_row=next(row for row in read(PAIRED)['cohort'] if row['source_run']==str(parent.relative_to(ROOT)))
        labels=dict(source_row['labels']);branches=dict(source_row['actual_candidate_branches'])
        prepared=OUT/'natural_outcome_states'/parent.name
        for side in sides:
            if any(sha(ROOT/name)!=digest for name,digest in sources.items()):checkpoint('PINNED_SOURCE_CHANGED');return
            key=parent.name+'_'+side
            target=OUT/'natural_candidate_outcomes'/(key+'_src'+worker_hash[:8]+'_adapter'+adapter_hash[:8]+'_retry1')
            old=next((row for row in completed if row['run_root']==str(target.relative_to(ROOT))),None)
            if old is None:
                if target.exists():checkpoint('INTERRUPTED_RETRY_RAW_PRESERVED',path=str(target));return
                if len(completed)>=3:raise ValueError('Retry launch budget exhausted')
                argv=[sys.executable,'-u',str(HERE/'sim5090_natural_candidate_outcome.py'),'--prepared',str(prepared),
                    '--run-root',str(target),'--side',side]
                checkpoint('RUNNING_ACTUAL_WALL_RETRY',scene=scene,side=side,command=shlex.join(argv))
                start=time.monotonic()
                with (FOLDER/(scene+'_'+side+'.actual.log')).open('a') as log:
                    child=subprocess.Popen(argv,cwd=ROOT,env=environment,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                    timed_out=False
                    try:return_code=child.wait(timeout=650)
                    except subprocess.TimeoutExpired:
                        timed_out=True;os.killpg(child.pid,signal.SIGKILL);return_code=child.wait()
                actual=read(target/'summary.json') if (target/'summary.json').exists() else {}
                old=dict(key=key,run_root=str(target.relative_to(ROOT)),actual_return_code=return_code,timed_out=timed_out,
                    status=actual.get('status','NATIVE_PROCESS_FAILURE'),actual_physics_steps=actual.get('physics_steps_executed'),
                    hard_stop=actual.get('hard_stop'),wall_seconds=time.monotonic()-start)
                completed.append(old);checkpoint('ACTUAL_WALL_RETRY_RECORDED',scene=scene,side=side)
                if old['hard_stop']=='GLOBAL_RESOURCE_LIMIT':checkpoint('GLOBAL_RESOURCE_STOP');return
            audit=target/'candidate_outcome_audit.json'
            if not audit.exists() and (target/'candidate_bilateral.npz').exists():
                with (FOLDER/(scene+'_'+side+'.audit.log')).open('a') as log:
                    subprocess.run([sys.executable,'-u',str(HERE/'audit_sim5090_natural_candidate.py'),'--run',str(target),
                        '--prepared',str(prepared)],cwd=ROOT,env=environment,stdout=log,stderr=subprocess.STDOUT,timeout=900)
            labels[side]=read(audit)['status'] if audit.exists() else 'LABEL_UNKNOWN';branches[side]=str(target.relative_to(ROOT))
        row=dict(source_row,labels=dict(labels,left=labels['left'],right=labels['right']),actual_candidate_branches=branches)
        row['labels']['overall']='PASSABLE' if 'PASSABLE' in [labels['left'],labels['right']] else 'BLOCKED' if labels['left']==labels['right']=='BLOCKED' else 'LABEL_UNKNOWN'
        row['fully_labeled_bimanual']=all(labels[side] in ('PASSABLE','BLOCKED') for side in ('left','right'))
        row['outcome_supervision_eligible']=row['fully_labeled_bimanual'] and row['prefix_physics_status'] in ('NO_DEFORMABLE_SURFACE','DISCRETE_200HZ_5MM_CLEAR')
        row['training_admitted']=False
        cohort=[old for old in cohort if old['source_run']!=row['source_run']]+[row]
        checkpoint('PAIRED_WALL_OUTCOMES_RECORDED',scene=scene,labels=row['labels'])
        subprocess.run([sys.executable,str(HERE/'checkpoint_sim5090_v3_progress.py')],cwd=ROOT,env=environment,check=True)
    argv=[sys.executable,'-u',str(HERE/'continue_sim5090_runtime_repair.py')]
    checkpoint('CONTINUING_ACTUAL_RUNTIME_REPAIR',command=shlex.join(argv))
    with (FOLDER/'runtime_repair.log').open('a') as log:
        result=subprocess.run(argv,cwd=ROOT,env=environment,stdout=log,stderr=subprocess.STDOUT)
    checkpoint('SERIAL_BATCH_RETURNED_RESEARCH_NOT_COMPLETE',runtime_repair_return_code=result.returncode)


if __name__=='__main__':main()
