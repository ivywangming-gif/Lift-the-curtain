"""Run bounded real left/right outcome regressions, then resume scene coverage.

This consumes a separate append-only increment, preserves failed branches, and
uses one Kit process per candidate. It does not restart the fixed-stance queue.
"""
import argparse
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import shlex
import shutil
import signal
import subprocess
import sys
import time

import numpy as np

from run_sim5090_v1 import ROOT,read,sha,write
from run_sim5090_v3_queue import runtime_environment
from prepare_sim5090_natural_outcome_state import prepare
from export_sim5090_v4_diagnostic_history import export
from sim5090_natural_candidate_outcome import ACTION

HERE=Path(__file__).resolve().parent
OUT=ROOT/'outputs/round4070_comprehensive_traversability/sim5090_v3'
SCENES=('BI_A03_EMPTY_CONTROL','BI_A01_BASIC_CLOTH','BI_A02_RIGID_BOARD','BI_D_DENSITY_HIGH','BI_B_WALL_08CM','BI_C_LEFT_EDGE_FIXED')


def prefix_audit(parent,prepared,environment):
    folder=OUT/'natural_prefix_audits'/parent.name
    result_path=folder/'prefix_cloth_audit.json'
    if result_path.exists():return read(result_path)
    metadata=read(prepared/'preparation.json')
    cutoff=metadata['first_decision_control_step']
    summary=read(parent/'summary.json')
    start=round(next(e['time_s'] for e in summary['motion_phase_events'] if e['phase']=='ARMS_EXTENDED')/.005)
    if not (parent/'synchronized_cloth_diagnostic.npz').exists():
        return dict(status='NO_DEFORMABLE_SURFACE',scope='Rigid/empty native scene; no cloth audit required')
    folder.mkdir(parents=True,exist_ok=True)
    for name in ('asset_evidence.json','native_body_inventory.json','g1_safety_scene.usd'):
        if not (folder/name).exists():os.link(parent/name,folder/name)
    with np.load(parent/'synchronized_bilateral_diagnostic.npz',allow_pickle=False) as raw:
        indices=np.flatnonzero((raw['step']>=start)&(raw['step']<=cutoff))
        robot={k:raw[k][indices] for k in ('step','body_pos','body_quat','physics_time_s')}
    with np.load(parent/'synchronized_cloth_diagnostic.npz',allow_pickle=False) as raw:
        indices=np.flatnonzero((raw['step']>=start)&(raw['step']<=cutoff))
        cloth={k:raw[k][indices] for k in ('step','positions')}
    if not np.array_equal(robot['step'],cloth['step']) or not np.all(np.diff(robot['step'])==1):
        raise ValueError('No complete same-tick 200Hz natural prefix')
    for name,value in (('followup_synchronized_bilateral.npz',robot),('followup_synchronized_cloth.npz',cloth)):
        if not (folder/name).exists():np.savez_compressed(folder/name,**value)
    write(folder/'derived_prefix_source.json',dict(source_run=str(parent.relative_to(ROOT)),
        source_sha256={name:sha(parent/name) for name in ('summary.json','synchronized_bilateral_diagnostic.npz','synchronized_cloth_diagnostic.npz')},
        start_step=start,end_inclusive_step=cutoff,
        scope='Exact actual natural exploration samples plus terminal decision state for physical restoration. No interpolation. Learning export still excludes the decision boundary.'))
    command=[sys.executable,'-u',str(HERE/'audit_sim5090_cloth.py'),'--run',str(folder),
        '--library',str(OUT.parent/'sim5090_v2/native_calibration01/native_collision_library_5090.json'),
        '--output',str(result_path),'--followup']
    with (folder/'actual_audit.log').open('a') as log:
        result=subprocess.run(command,cwd=ROOT,env=environment,stdout=log,stderr=subprocess.STDOUT,timeout=900)
    return read(result_path) if result_path.exists() else dict(status='AUDIT_FAILED',return_code=result.returncode)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--after-queue',default='v4_2_budget24_representatives')
    parser.add_argument('--queue-name',default='v4_2_independent_candidate_regressions')
    parser.add_argument('--coverage-queue-name',default='v4_2_natural_remaining_static_and_cloth49')
    parser.add_argument('--supersedes-increment',help='Prior unspent candidate increment replaced by this technical revision; spent attempts remain recorded')
    args=parser.parse_args()
    folder=OUT/'continuations'/args.queue_name;folder.mkdir(parents=True,exist_ok=True)
    primary_path=OUT/'queues'/args.after_queue/'state.json'
    sources={str(p.relative_to(ROOT)):sha(p) for p in (Path(__file__),HERE/'sim5090_natural_candidate_outcome.py',
        HERE/'audit_sim5090_natural_candidate.py',HERE/'prepare_sim5090_natural_outcome_state.py')}
    prior_accounting=None
    if args.supersedes_increment:
        prior_folder=OUT/'continuations'/args.supersedes_increment
        prior_budget,prior_state=read(prior_folder/'budget_registration_v1.json'),read(prior_folder/'state.json')
        spent=len(prior_state.get('completed',[]))
        prior_accounting=dict(increment=args.supersedes_increment,budget_sha256=sha(prior_folder/'budget_registration_v1.json'),
            spent_attempts_preserved=spent,unused_launch_slots_superseded=prior_budget['maximum_new_physics_launches']-spent,
            new_launch_slots_in_excess_of_superseded_unspent=12-(prior_budget['maximum_new_physics_launches']-spent),
            reason='Actual outcome regressions failed unchanged final-speed checks. This revision uses explicit frozen-FALCON stand mode for release/settle, records the mode, and requires measured stable hold; limits remain unchanged.')
    registration=dict(schema='SIM5090_NATURAL_OUTCOME_REGRESSION_INCREMENT_V1',after_queue=args.after_queue,
        scenes=list(SCENES),candidate_sides=['left','right'],maximum_new_physics_launches=12,
        maximum_new_physics_steps=12*ACTION['maximum_physics_steps'],physics_wall_limit_s_per_branch=500,external_timeout_s_per_branch=650,
        action=ACTION,prior_increment_accounting=prior_accounting,
        sources=sources,legacy_ledgers_reset=False,virtual_simulation_only=True,
        owner_authorization='Project owner 2026-11-26 software-only physics and technically guarded virtual G1 instruction',
        exact_resume_command=shlex.join([sys.executable,str(Path(__file__).resolve()),*sys.argv[1:]]))
    budget=folder/'budget_registration_v1.json'
    if budget.exists() and read(budget)!=registration:raise ValueError('Existing increment differs; preserve it')
    if not budget.exists():write(budget,registration)
    archive=folder/('source_'+sha(__file__)+'.py')
    if not archive.exists():shutil.copyfile(__file__,archive)
    state_path=folder/'state.json'
    previous_state=read(state_path) if state_path.exists() else {}
    completed=previous_state.get('completed',[]);cohort=previous_state.get('cohort',[])
    def checkpoint(status,**extra):
        write(state_path,dict(schema='SIM5090_NATURAL_OUTCOME_REGRESSION_STATE_V1',status=status,
            time_utc=datetime.now(timezone.utc).isoformat(),budget_sha256=sha(budget),completed=completed,cohort=cohort,
            research_complete=False,exact_resume_command=registration['exact_resume_command'],**extra))
        print('NATURAL_OUTCOME_REGRESSION',status,extra,flush=True)
    marker=None
    while True:
        if any(sha(ROOT/name)!=digest for name,digest in sources.items()):checkpoint('PINNED_SOURCE_CHANGED');return
        primary=read(primary_path)
        if any(row.get('hard_stop')=='GLOBAL_RESOURCE_LIMIT' for row in primary.get('completed',[])):
            checkpoint('GLOBAL_RESOURCE_STOP_IN_PRECEDING_QUEUE');return
        if primary['status']=='QUEUE_COMPLETE':break
        if primary['status'] in ('PINNED_SOURCE_CHANGED','CHECKPOINT_NOT_COMPLETE'):
            checkpoint('PRECEDING_QUEUE_REQUIRES_RECOVERY',preceding_status=primary['status']);return
        now=primary['status'],primary.get('active'),len(primary.get('completed',[]))
        if now!=marker:checkpoint('WAITING_FOR_ACTUAL_REPRESENTATIVES',preceding_status=now[0],active=now[1],completed_physics=now[2]);marker=now
        time.sleep(10)
    environment=runtime_environment()
    for scene in SCENES:
        rows=[row for row in primary['completed'] if row['run_id'].startswith(scene+'_s')
            and row.get('status')=='V4_MOTION_DIAGNOSTIC_PASS' and not row.get('hard_stop')]
        if not rows:
            checkpoint('ISOLATED_INVALID_PARENT',scene=scene);continue
        parent=ROOT/rows[-1]['raw_path']
        prepared=OUT/'natural_outcome_states'/parent.name
        try:
            if not prepared.exists():prepare(parent,prepared)
            prefix=prefix_audit(parent,prepared,environment)
        except Exception as exc:
            checkpoint('ISOLATED_PARENT_PREPARATION_ERROR',scene=scene,reason=str(exc));continue
        if prefix['status'] not in ('NO_DEFORMABLE_SURFACE','DISCRETE_200HZ_5MM_CLEAR'):
            checkpoint('ISOLATED_PREFIX_PHYSICS_NOT_VERIFIED',scene=scene,audit_status=prefix['status']);continue
        labels={};branches={}
        for side in ('left','right'):
            if any(sha(ROOT/name)!=digest for name,digest in sources.items()):checkpoint('PINNED_SOURCE_CHANGED');return
            key=parent.name+'_'+side
            old=next((row for row in completed if row['key']==key),None)
            target=OUT/'natural_candidate_outcomes'/(key+'_src'+sources['scripts/round4070_g/sim5090_natural_candidate_outcome.py'][:8])
            if old is None:
                if target.exists():
                    checkpoint('INTERRUPTED_BRANCH_PRESERVED',scene=scene,side=side,path=str(target.relative_to(ROOT)))
                    completed.append(dict(key=key,status='INTERRUPTED_RETURN_CODE_UNKNOWN',run_root=str(target.relative_to(ROOT)),actual_return_code=None));continue
                if len(completed)>=12:checkpoint('INCREMENT_LAUNCH_BUDGET_EXHAUSTED');return
                if shutil.disk_usage(OUT).free<20*1024**3:checkpoint('INSUFFICIENT_DISK');return
                target.parent.mkdir(exist_ok=True)
                command=[sys.executable,'-u',str(HERE/'sim5090_natural_candidate_outcome.py'),'--prepared',str(prepared),'--run-root',str(target),'--side',side]
                checkpoint('RUNNING_ACTUAL_CANDIDATE',scene=scene,side=side,command=shlex.join(command))
                started=time.monotonic();timed_out=False
                log_path=folder/(key+'.actual.log')
                with log_path.open('a') as log:
                    child=subprocess.Popen(command,cwd=ROOT,env=environment,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                    try:return_code=child.wait(timeout=650)
                    except subprocess.TimeoutExpired:
                        timed_out=True;os.killpg(child.pid,signal.SIGTERM)
                        try:return_code=child.wait(timeout=15)
                        except subprocess.TimeoutExpired:os.killpg(child.pid,signal.SIGKILL);return_code=child.wait()
                actual=read(target/'summary.json') if (target/'summary.json').exists() else {}
                old=dict(key=key,status=actual.get('status','NATIVE_PROCESS_FAILURE'),actual_return_code=return_code,
                    timed_out=timed_out,wall_seconds=time.monotonic()-started,run_root=str(target.relative_to(ROOT)),
                    actual_physics_steps=actual.get('physics_steps_executed'),hard_stop=actual.get('hard_stop'),reason=actual.get('reason'))
                completed.append(old);checkpoint('ACTUAL_CANDIDATE_COMPLETED',scene=scene,side=side,return_code=return_code)
                if actual.get('hard_stop')=='GLOBAL_RESOURCE_LIMIT':checkpoint('GLOBAL_RESOURCE_LIMIT');return
            audit_path=target/'candidate_outcome_audit.json'
            if not audit_path.exists() and (target/'candidate_bilateral.npz').exists():
                command=[sys.executable,'-u',str(HERE/'audit_sim5090_natural_candidate.py'),'--run',str(target),'--prepared',str(prepared)]
                with (folder/(key+'.audit.log')).open('a') as log:
                    try:subprocess.run(command,cwd=ROOT,env=environment,stdout=log,stderr=subprocess.STDOUT,timeout=900)
                    except subprocess.TimeoutExpired:checkpoint('ISOLATED_OUTCOME_AUDIT_TIMEOUT',scene=scene,side=side)
            outcome=read(audit_path) if audit_path.exists() else {}
            labels[side]=outcome.get('status','LABEL_UNKNOWN');branches[side]=str(target.relative_to(ROOT))
        labels={side:labels.get(side,'LABEL_UNKNOWN') for side in ('left','right')}
        overall='PASSABLE' if 'PASSABLE' in labels.values() else 'BLOCKED' if all(v=='BLOCKED' for v in labels.values()) else 'LABEL_UNKNOWN'
        spec=read(parent/'effective_scene.json')['asset']['scene_config']
        physical={key:spec[key] for key in ('geometry','physics','topology','sheets','wall') if key in spec}
        import hashlib
        identity=hashlib.sha256(json.dumps(physical,sort_keys=True,separators=(',',':')).encode()).hexdigest()
        fully_labeled=all(v in ('PASSABLE','BLOCKED') for v in labels.values())
        history=OUT/'natural_diagnostic_histories'/parent.name
        if not history.exists():export(parent,history)
        row=dict(source_run=str(parent.relative_to(ROOT)),scene_id=scene,labels=dict(labels,overall=overall),
            actual_candidate_branches=branches,physical_configuration_group_sha256=identity,
            prefix_physics_status=prefix['status'],diagnostic_history=str(history.relative_to(ROOT)),
            fully_labeled_bimanual=fully_labeled,outcome_supervision_eligible=fully_labeled and overall!='LABEL_UNKNOWN',
            training_admitted=False,split='UNASSIGNED_CONFIGURATION_GROUP_SPLIT_REQUIRED')
        cohort=[old for old in cohort if old['source_run']!=row['source_run']]+[row]
        checkpoint('PAIRED_OUTCOME_RECORDED',scene=scene,labels=row['labels'])
    command=[sys.executable,'-u',str(HERE/'continue_sim5090_natural_motion_coverage.py'),
        '--after-queue',args.after_queue,'--queue-name',args.coverage_queue_name]
    checkpoint('CONTINUING_REMAINING_ACTUAL_SCENES',command=shlex.join(command),
        eligible_fully_labeled_episodes=sum(row['outcome_supervision_eligible'] for row in cohort))
    with (folder/'remaining_coverage.log').open('a') as log:
        result=subprocess.run(command,cwd=ROOT,env=environment,stdout=log,stderr=subprocess.STDOUT)
    checkpoint('SERIAL_BATCH_FINISHED_RESEARCH_NOT_COMPLETE',coverage_return_code=result.returncode)


if __name__=='__main__':main()
