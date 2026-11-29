"""Data-dependent research stages; missing implementations are explicit blocks."""
import subprocess
import sys
import time
from datetime import datetime,timezone
from collections import Counter
from run_sim5090_v1 import ROOT,read,write

OUT=ROOT/'outputs/round4070_comprehensive_traversability/sim5090_v5'
HERE=ROOT/'scripts/round4070_g'


def bounded_stage(entry,argv,run,ready):
    if not ready:return dict(status='WAITING_FOR_DATA',entry=entry)
    if (run/'complete.json').exists():return dict(status='COMPLETED',output=str(run.relative_to(ROOT)))
    run.mkdir(parents=True,exist_ok=True);attempts=run/'invocations.json'
    history=read(attempts) if attempts.exists() else []
    if len(history)>=4:return dict(status='TECHNICALLY_BLOCKED',reason='Finite invocation budget exhausted',entry=entry)
    history.append(dict(start_utc=datetime.now(timezone.utc).isoformat()));write(attempts,history)
    with (run/'training.log').open('a') as log:
        child=subprocess.Popen([sys.executable,str(HERE/entry),*argv],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
        start=time.monotonic()
        while child.poll() is None:
            state=read(OUT/'state.json');state.update(status='RUNNING_'+entry,heartbeat_utc=datetime.now(timezone.utc).isoformat(),training_pid=child.pid)
            write(OUT/'state.json',state)
            if time.monotonic()-start>13800:child.terminate()
            if time.monotonic()-start>13830:child.kill()
            time.sleep(5)
    history[-1]['return_code']=child.returncode;write(attempts,history)
    return dict(status='COMPLETED' if (run/'complete.json').exists() else 'TECHNICALLY_BLOCKED',entry=entry,
        output=str(run.relative_to(ROOT)),return_code=child.returncode)


def advance(manifest,data,completed):
    cohort=read(ROOT/data['cohort']);episodes=cohort['episodes']
    classes=Counter(e['overall'] for e in episodes)
    families={e['scene_id'].split('_')[1] for e in episodes}
    role_support=all(len({e['group'] for e in episodes if e['split']==role})>=2 and
        {e['overall'] for e in episodes if e['split']==role}=={0,1} for role in ('train','validation','calibration','test'))
    support=(min(classes.get(0,0),classes.get(1,0))>=30 and data['physical_configs']>=20 and len(families)>=6 and role_support)
    training=OUT/'training_state.json'
    stages=[]
    for threshold in (120,400):
        run=OUT/'learning'/('formal'+str(threshold)+'_v1')
        if len(episodes)<threshold or not support:
            stages.append(dict(threshold=threshold,status='WAITING_FOR_VALID_CLASS_CONFIGURATION_AND_FAMILY_SUPPORT',
                episodes=len(episodes),class_counts=dict(classes),families=len(families)))
            continue
        entry=HERE/'train_sim5090_v5_formal.py'
        if not entry.exists():
            stages.append(dict(threshold=threshold,status='TECHNICAL_BLOCK_FORMAL_TRAINER_NOT_IMPLEMENTED'))
            continue
        if not (run/'complete.json').exists():
            run.mkdir(parents=True,exist_ok=True)
            # Freeze the first supported threshold cohort. Resumption never
            # silently enlarges a registered training/Calibration/Test batch.
            frozen=run/'cohort.json'
            if not frozen.exists():__import__('shutil').copyfile(ROOT/data['cohort'],frozen)
            attempts=run/'invocations.json';history=read(attempts) if attempts.exists() else []
            if len(history)>=4:
                stages.append(dict(threshold=threshold,status='FINITE_TRAINING_INVOCATION_BUDGET_EXHAUSTED_REPAIR_REQUIRED'))
                continue
            history.append(dict(start_utc=datetime.now(timezone.utc).isoformat(),status='STARTED'));write(attempts,history)
            with (run/'training.log').open('a') as log:
                child=subprocess.Popen([sys.executable,str(entry),'--cohort',str(frozen),
                    '--run',str(run)],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
                start=time.monotonic()
                while child.poll() is None:
                    state=read(OUT/'state.json');state.update(status='RUNNING_FORMAL_OFFLINE_TRAINING',
                        heartbeat_utc=datetime.now(timezone.utc).isoformat(),training_pid=child.pid,
                        training_run=str(run.relative_to(ROOT)),child_pid=None)
                    write(OUT/'state.json',state)
                    if time.monotonic()-start>14400:child.terminate()
                    if time.monotonic()-start>14430:child.kill()
                    time.sleep(5)
            history[-1].update(status='RETURNED',return_code=child.returncode);write(attempts,history)
        stages.append(dict(threshold=threshold,status='COMPLETE' if (run/'complete.json').exists() else 'TRAINING_FAILED_SAVED_FOR_REPAIR'))
    from render_sim5090_v5_representatives import advance_videos
    # R3 initially studies the value of further observation under Y_ref only.
    # It has no authority to release early; actual Y_now branches are separate.
    reference=OUT/'learning/formal400_v1';value=OUT/'learning/offline_r3_400_v1'
    r3=dict(status='WAITING_FOR_FORMAL400_AND_FAMILY_CLASS_SUPPORT',actual_Y_now=0)
    if (reference/'complete.json').exists():
        value.mkdir(parents=True,exist_ok=True)
        attempts=value/'invocations.json';history=read(attempts) if attempts.exists() else []
        if not (value/'complete.json').exists() and not (value/'support_block.json').exists() and len(history)<4:
            history.append(dict(start_utc=datetime.now(timezone.utc).isoformat()));write(attempts,history)
            with (value/'training.log').open('a') as log:
                child=subprocess.Popen([sys.executable,str(HERE/'train_sim5090_v5_continue_value.py'),
                    '--cohort',str(reference/'cohort.json'),'--representation-run',str(reference),'--run',str(value)],
                    cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
                start=time.monotonic()
                while child.poll() is None:
                    state=read(OUT/'state.json');state.update(status='RUNNING_OFFLINE_FAMILY_CROSSFITTED_R3',
                        heartbeat_utc=datetime.now(timezone.utc).isoformat(),training_pid=child.pid,child_pid=None)
                    write(OUT/'state.json',state)
                    if time.monotonic()-start>14400:child.terminate()
                    if time.monotonic()-start>14430:child.kill()
                    time.sleep(5)
            history[-1]['return_code']=child.returncode;write(attempts,history)
        r3=dict(status='OFFLINE_VALUE_COMPLETE' if (value/'complete.json').exists() else 'FAMILY_CLASS_SUPPORT_BLOCK' if (value/'support_block.json').exists() else 'RESUMABLE_OR_INVOCATION_LIMIT',
                actual_Y_now=0,online_release_authority=False)
    from sim5090_v5_early_branches import register_early,now_cohort,register_online
    early=register_early(manifest,data,completed,OUT);actual=now_cohort(manifest,completed,OUT)
    roles={r:len([e for e in actual['episodes'] if e['split']==r]) for r in ('train','validation','calibration','test')}
    classes={r:{label for e in actual['episodes'] if e['split']==r for label in e['labels'].values() if label>=0} for r in ('train','validation')}
    early_ids=set(early.get('tasks',[]));finished={r['task_id'] for r in completed}
    now_ready=bool(early_ids and early_ids.issubset(finished) and all(roles.values()) and all(v=={0,1} for v in classes.values()))
    now_run=OUT/'learning/actual_now_v1'
    if now_ready and not (now_run/'cohort.json').exists():
        now_run.mkdir(parents=True,exist_ok=True);__import__('shutil').copyfile(OUT/'early_now_cohort.json',now_run/'cohort.json')
    now_fit=bounded_stage('train_sim5090_v5_now.py',['--cohort',str(now_run/'cohort.json'),'--run',str(now_run)],now_run,now_ready)
    value_run=OUT/'learning/actual_now_r3_v1'
    train_families={e['matched_family'] for e in actual['episodes'] if e['split']=='train'}
    actual_r3=bounded_stage('train_sim5090_v5_now_value.py',['--cohort',str(now_run/'cohort.json'),
        '--now-run',str(now_run),'--run',str(value_run)],value_run,
        now_fit['status']=='COMPLETED' and len(train_families)>=6)
    registration=now_run/'online_policy_registration.json'
    if registration.exists():
        from sim5090_v5_live_model import attach_reference_selector
        attach_reference_selector(registration,OUT/'learning/formal120_v1')
    online=register_online(manifest,data,completed,OUT)
    video=advance_videos(manifest,completed)
    write(training,dict(stages=stages,formal_ranking_available=False,
        stage_F=dict(registration=early,actual_early_physical_runs=actual['early_physical_runs'],
            roles=roles,actual_now_fit=now_fit,actual_now_R3=actual_r3,
            closed_loop_online_model_evaluation=online),
        early_branch_budget=manifest['early_branch_budget'],fake_Y_now_from_Y_ref=False,
        offline_R3=r3,
        technical_implementation_blocks=['Post-nearfield visual recheck not implemented; native collision protection triggers STOP/detour instead; no vision result claimed'],
        implemented_waiting_for_data=['A11 Train-empty response residual','A12 matched-history consistency',
            'Real Y_now prefix replays','Family/episode repeated-look risk calibration','Actual-Y_now R3 cross-fitted targets'],
        M0_online_adapter='IMPLEMENTED; WAITING_FOR_ACTUAL_M0_VALIDATION',
        stage_G=video,
        raw_and_frozen_models_preserved=True))
