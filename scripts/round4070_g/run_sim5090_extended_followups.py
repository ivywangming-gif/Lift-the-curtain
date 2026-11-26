"""Execute real arms-held left/right outcomes from existing legal probe prefixes."""
import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shlex
import signal
import subprocess
import sys
import time

from run_sim5090_v1 import ROOT, read, sha, write
from run_sim5090_v3_queue import runtime_environment
from run_sim5090_natural_outcomes_then_coverage import prefix_audit
from prepare_sim5090_natural_outcome_state import prepare
from export_sim5090_v4_diagnostic_history import export
from sim5090_natural_candidate_extended import ACTION

HERE=Path(__file__).resolve().parent
OUT=ROOT/'outputs/round4070_comprehensive_traversability/sim5090_v3'


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-queue',required=True)
    parser.add_argument('--queue-name',required=True)
    parser.add_argument('--scenes',nargs='+',required=True)
    parser.add_argument('--max-new-launches',type=int,required=True)
    parser.add_argument('--wait-for-continuation')
    args=parser.parse_args()
    if args.max_new_launches!=2*len(set(args.scenes)):raise ValueError('Exactly two outcomes per selected scene')
    primary=read(OUT/'queues'/args.source_queue/'state.json')
    if primary['status']!='QUEUE_COMPLETE':raise ValueError('Source probes must be actually complete')
    folder=OUT/'continuations'/args.queue_name;folder.mkdir(parents=True,exist_ok=True)
    lock=(folder/'orchestration.lock').open('a+');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    files=[Path(__file__),HERE/'sim5090_natural_candidate_extended.py',HERE/'audit_sim5090_natural_candidate_extended.py',
        HERE/'prepare_sim5090_natural_outcome_state.py',HERE/'sim5090_wall_capture.py']
    sources={str(p.relative_to(ROOT)):sha(p) for p in files}
    registration=dict(schema='SIM5090_EXTENDED_CANDIDATE_INCREMENT_V1',source_queue=args.source_queue,
        maximum_new_physics_launches=args.max_new_launches,maximum_new_physics_steps=args.max_new_launches*ACTION['maximum_physics_steps'],
        action=ACTION,sources=sources,legacy_ledgers_reset=False,scenes=args.scenes,virtual_simulation_only=True,
        owner_authorization='Project owner: maintain natural arms, continuous guarded software-only G1 exploration',
        exact_resume_command=shlex.join([sys.executable,str(Path(__file__).resolve()),*sys.argv[1:]]))
    budget=folder/'budget_registration_v1.json'
    if budget.exists() and read(budget)!=registration:raise ValueError('Arms-held outcome increment changed')
    if not budget.exists():write(budget,registration)
    path=folder/'state.json';previous=read(path) if path.exists() else {};completed=previous.get('completed',[]);cohort=previous.get('cohort',[])
    def checkpoint(status,**extra):
        write(path,dict(schema='SIM5090_NATURAL_OUTCOME_REGRESSION_STATE_V1',status=status,
            time_utc=datetime.now(timezone.utc).isoformat(),budget_sha256=sha(budget),completed=completed,cohort=cohort,
            exact_resume_command=registration['exact_resume_command'],research_complete=False,**extra))
        print('EXTENDED_OUTCOME',status,extra,flush=True)
    if args.wait_for_continuation:
        checkpoint('WAITING_FOR_SERIAL_NATIVE_PROCESS')
        while True:
            state=read(OUT/'continuations'/args.wait_for_continuation/'state.json')
            if state['status']=='GLOBAL_RESOURCE_STOP':checkpoint('GLOBAL_RESOURCE_STOP');return
            if state['status']=='SERIAL_BATCH_RETURNED_RESEARCH_NOT_COMPLETE':break
            time.sleep(10)
    environment=runtime_environment()
    for scene in args.scenes:
        rows=[r for r in primary['completed'] if r['run_id'].startswith(scene+'_s') and r.get('status')=='V4_MOTION_DIAGNOSTIC_PASS' and not r.get('hard_stop')]
        if not rows:checkpoint('ISOLATED_NO_HEALTHY_SOURCE_PREFIX',scene=scene);continue
        parent=ROOT/rows[-1]['raw_path'];prepared=OUT/'natural_outcome_states'/parent.name
        if not prepared.exists():prepare(parent,prepared)
        prefix=prefix_audit(parent,prepared,environment)
        if prefix['status'] not in ('NO_DEFORMABLE_SURFACE','DISCRETE_200HZ_5MM_CLEAR'):
            checkpoint('ISOLATED_PREFIX_NOT_VERIFIED',scene=scene);continue
        labels={};branches={};healthy={}
        for side in ('left','right'):
            if any(sha(ROOT/name)!=digest for name,digest in sources.items()):checkpoint('PINNED_SOURCE_CHANGED');return
            key=parent.name+'_'+side
            target=OUT/'natural_candidate_outcomes'/(key+'_held_src'+sha(HERE/'sim5090_natural_candidate_extended.py')[:8])
            old=next((r for r in completed if r['run_root']==str(target.relative_to(ROOT))),None)
            if old is None:
                if target.exists():checkpoint('INTERRUPTED_RAW_PRESERVED',path=str(target));return
                if len(completed)>=args.max_new_launches:raise ValueError('Launch increment exhausted')
                argv=[sys.executable,'-u',str(HERE/'sim5090_natural_candidate_extended.py'),'--prepared',str(prepared),'--run-root',str(target),'--side',side]
                checkpoint('RUNNING_ACTUAL_ARMS_HELD_CANDIDATE',scene=scene,side=side,command=shlex.join(argv));start=time.monotonic()
                with (folder/(scene+'_'+side+'.actual.log')).open('a') as log:
                    child=subprocess.Popen(argv,cwd=ROOT,env=environment,stdout=log,stderr=subprocess.STDOUT,start_new_session=True);timeout=False
                    try:code=child.wait(timeout=650)
                    except subprocess.TimeoutExpired:timeout=True;os.killpg(child.pid,signal.SIGKILL);code=child.wait()
                actual=read(target/'summary.json') if (target/'summary.json').exists() else {}
                old=dict(key=key,run_root=str(target.relative_to(ROOT)),actual_return_code=code,timed_out=timeout,
                    actual_physics_steps=actual.get('physics_steps_executed'),hard_stop=actual.get('hard_stop'),
                    status=actual.get('status','NATIVE_PROCESS_FAILURE'),wall_seconds=time.monotonic()-start)
                completed.append(old);checkpoint('ACTUAL_ARMS_HELD_CANDIDATE_RECORDED',scene=scene,side=side)
                if old['hard_stop']=='GLOBAL_RESOURCE_LIMIT':checkpoint('GLOBAL_RESOURCE_STOP');return
            audit=target/'candidate_outcome_audit.json'
            if not audit.exists() and (target/'candidate_bilateral.npz').exists():
                with (folder/(scene+'_'+side+'.audit.log')).open('a') as log:
                    subprocess.run([sys.executable,'-u',str(HERE/'audit_sim5090_natural_candidate_extended.py'),'--run',str(target),
                        '--prepared',str(prepared)],cwd=ROOT,env=environment,stdout=log,stderr=subprocess.STDOUT,timeout=900)
            labels[side]=read(audit)['status'] if audit.exists() else 'LABEL_UNKNOWN'
            branches[side]=str(target.relative_to(ROOT));healthy[side]=old['actual_return_code']==0 and not old.get('timed_out')
        overall='PASSABLE' if 'PASSABLE' in labels.values() else 'BLOCKED' if all(v=='BLOCKED' for v in labels.values()) else 'LABEL_UNKNOWN'
        spec=read(parent/'effective_scene.json')['asset']['scene_config'];physical={k:spec[k] for k in ('geometry','physics','topology','sheets','wall') if k in spec}
        identity=hashlib.sha256(json.dumps(physical,sort_keys=True,separators=(',',':')).encode()).hexdigest()
        history=OUT/'natural_diagnostic_histories'/parent.name
        if not history.exists():export(parent,history)
        known=all(v in ('PASSABLE','BLOCKED') for v in labels.values())
        row=dict(source_run=str(parent.relative_to(ROOT)),scene_id=scene,labels=dict(labels,overall=overall),
            actual_candidate_branches=branches,physical_configuration_group_sha256=identity,prefix_physics_status=prefix['status'],
            diagnostic_history=str(history.relative_to(ROOT)),fully_labeled_bimanual=known,
            outcome_supervision_eligible=known and all(healthy.values()),training_admitted=False,
            split='UNASSIGNED_CONFIGURATION_GROUP_SPLIT_REQUIRED',outcome_action_profile_id=ACTION['id'])
        cohort=[r for r in cohort if r['source_run']!=row['source_run']]+[row];checkpoint('PAIRED_ARMS_HELD_OUTCOMES_RECORDED',scene=scene,labels=row['labels'])
        subprocess.run([sys.executable,str(HERE/'checkpoint_sim5090_v3_progress.py')],cwd=ROOT,env=environment,check=True)
    checkpoint('ARMS_HELD_BATCH_FINISHED_RESEARCH_NOT_COMPLETE')


if __name__=='__main__':main()
