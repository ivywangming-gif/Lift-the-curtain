"""Data-dependent research stages; missing implementations are explicit blocks."""
import subprocess
import sys
import time
from datetime import datetime,timezone
from collections import Counter
from run_sim5090_v1 import ROOT,read,write

OUT=ROOT/'outputs/round4070_comprehensive_traversability/sim5090_v5'
HERE=ROOT/'scripts/round4070_g'


def advance(manifest,data,completed):
    cohort=read(ROOT/data['cohort']);episodes=cohort['episodes']
    classes=Counter(e['overall'] for e in episodes)
    families={e['scene_id'].split('_')[1] for e in episodes}
    support=(min(classes.get(0,0),classes.get(1,0))>=30 and data['physical_configs']>=20 and len(families)>=6)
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
    video=advance_videos(manifest,completed)
    write(training,dict(stages=stages,formal_ranking_available=False,
        stage_F='WAITING_FOR_CALIBRATED_REGISTERED_POLICY_AND_REAL_Y_NOW_BRANCHES',
        early_branch_budget=manifest['early_branch_budget'],fake_Y_now_from_Y_ref=False,
        offline_R3=r3,
        technical_implementation_blocks=['Actual early-stop branch executor and episode-level repeated-look calibration are not implemented in V5',
            'A11 Train-free-response residual retraining and A12 verified-prefix consistency retraining are not implemented',
            'Frozen M0 raw-rule audit implemented; operational caution/candidate-release adapter still needs validation'],
        stage_G=video,
        raw_and_frozen_models_preserved=True))
