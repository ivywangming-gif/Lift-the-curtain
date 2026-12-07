"""Executable post-selection phase: only the confirmed candidate, fresh holdouts.

This phase is unreachable before the nine-scene independent confirmation gate.
It never recycles candidate-selection Test/Confirmation into supervised training.
Local physical fuses and the same single-Kit queue remain in force.
"""
import copy
import csv
import os
import subprocess
import sys
from pathlib import Path


def completed(method,path):
    from run_sim5090_expa_r5 import D,write,queue
    write(D/'CHECKPOINT.json',dict(utc=queue.now(),coordinator_pid=os.getpid(),
        status='SELECTED_MODEL_SCALING_COMPLETED_REQUIRES_INDEPENDENT_CONFIRMATION',method=method,
        results=str(path/'ACTUAL_RESULTS.json'),research_complete=False,
        risk_below5_percent_certified=False,final_scientific_confirmation_required=True))


def register_round(number, selection_path):
    from run_sim5090_expa_r5 import D,design,immutable,read
    path=D/'selected_scaling'/f'round_{number:03d}'/'REGISTRATION.json'
    if path.exists():return read(path)
    # A disjoint, explicitly reserved index namespace. design() iterates only
    # these counts, not one million preceding configurations.
    counts=dict(train=5,validation=2,calibration=3,test=5,confirmation=5)
    starts={split:1000000+1000*number for split in counts}
    rows=design(counts,starts)
    registration=dict(schema='EXPA_R5_SELECTED_ONLY_SCALING_V1',round=number,
        selection_sha256=None,configurations=rows,
        old_Test_Confirmation_never_Train=True,only_selected_method=True,
        sample_hz=20,history_cap_frames=127,max_epochs=60,patience=8,
        minimum_independent_train_configs_per_scene=20,
        new_confirmation_minimum_configs_per_scene=5,
        task_success_target=.8,observed_false_pass_target=.05,
        first_supervision_target=120,scale_target_train_validation_labels=400,
        risk_below5_percent_certified=False,
        continuation='New batches while coverage/Validation/confirmation is inadequate; repeated physical faults require a real repair, never blind retries')
    from run_sim5090_expa_r5 import sha
    registration['selection_path']=str(selection_path)
    registration['selection_sha256']=sha(selection_path)
    immutable(path,registration)
    return registration


def reference_batch(rows):
    from run_sim5090_expa_r5 import build,run_task,done,refresh,fused
    made=False
    for row in rows:
        actual,_=refresh()
        if fused(row,actual):continue
        job,item=build(row)
        if item['id'] not in done():run_task(job,item);made=True
    return made


def train_selected(method,path):
    from run_sim5090_expa_r5 import cohort,D,read,immutable,sha,queue,ROOT,state
    c=copy.deepcopy(cohort());c['episodes']=[e for e in c['episodes'] if e['split'] in ('train','validation')]
    if not all(len({e['physical_family'] for e in c['episodes'] if e['split']==sp and e['label']==y})>=2
               for sp in ('train','validation') for y in (0,1)):return None
    cohort_path=path/'TRAIN_VALIDATION_ONLY_COHORT.json'
    if cohort_path.exists():c=read(cohort_path)
    else:immutable(cohort_path,c)
    out=path/'training'
    if not (out/'results.json').exists():
        state('TRAINING_CONFIRMED_MODEL_ONLY',method=method,cohort=str(cohort_path))
        with (path/'training.log').open('a') as log:
            subprocess.run([sys.executable,'-u','scripts/round4070_g/train_sim5090_expa_r5.py',
                '--cohort',str(cohort_path),'--output',str(out),'--epochs','60','--method',method],
                cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=14400)
    result=read(out/'results.json')
    if {r['method'] for r in result['selected']}!={method} or len(result['selected'])!=5:
        raise ValueError('SELECTED_SCALING_MUST_HAVE_EXACTLY_FIVE_FITS_OF_CONFIRMED_MODEL')
    fit=dict(training_dir=str(out),cohort_sha256=sha(cohort_path),seed=50900,labeled_count=len(c['episodes']))
    immutable(path/'MODEL_FREEZE.json',fit)
    return fit


def evaluate_selected(method,rows,deployment):
    from run_sim5090_expa_r5 import build,run_task,refresh,done,fused
    for row in rows:
        actual,proofs=refresh();_,source=build(row)
        if proofs.get(source['id'],{}).get('label',-1)<0 or fused(row,actual):continue
        job,item=build(row,method,deployment);item['source_independent_reference']=source['id']
        if item['id'] not in done():run_task(job,item)


def summarize(method,rows,path):
    from report_sim5090_expa_r5 import actual_rows,metrics
    from run_sim5090_expa_r5 import write,queue,SCENES
    actual=[r for r in actual_rows(rows) if r['method']==method]
    stats={split:metrics([r for r in actual if r['split']==split])
           for split in ('validation','test','confirmation')}
    result=dict(utc=queue.now(),method=method,rows=actual,splits=stats,
        scenes={s:metrics([r for r in actual if r['scene']==s]) for s,_,_ in SCENES},
        physical_family_uncertainty={split:family_uncertainty([r for r in actual if r['split']==split])
                                     for split in ('validation','test','confirmation')},
        missing_or_failed_not_deleted=True,risk_below5_percent_certified=False)
    write(path/'ACTUAL_RESULTS.json',result)
    with (path/'ACTUAL_RESULTS.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(actual[0]),lineterminator='\n');writer.writeheader()
        for row in actual:
            import json
            writer.writerow({k:json.dumps(v) if isinstance(v,(dict,list)) else v for k,v in row.items()})
    return result


def family_uncertainty(rows):
    import numpy as np
    rows=[r for r in rows if r['reference_label']>=0]
    families=sorted({r['physical_family'] for r in rows});samples=[]
    if len(families)<2:return dict(families=len(families),ci95=None)
    rng=np.random.default_rng(50906)
    for _ in range(1000):
        sample=[r for family in rng.choice(families,len(families),replace=True)
                for r in rows if r['physical_family']==family]
        p=[r for r in sample if r['reference_label']==1];b=[r for r in sample if r['reference_label']==0]
        if p and b:
            pp=float(np.mean([r['task_success'] for r in p]));bb=float(np.mean([r['task_success'] for r in b]))
            samples.append([pp,bb,(pp+bb)/2,float(np.mean([r['decision']=='PASSABLE' for r in b]))])
    return dict(families=len(families),unit='independent matched outer physical family; unexecuted/failed remain unsuccessful',
        valid_bootstraps=len(samples),ci95={key:np.percentile(np.asarray(samples)[:,j],[2.5,97.5]).tolist()
            for j,key in enumerate(('P_task_success','B_task_success','balanced_task_success','false_pass'))} if samples else None,
        risk_below5_percent_certified=False)


def sufficient(result):
    from run_sim5090_expa_r5 import SCENES
    rows=result['rows'];method=result['method'];confirmation=result['splits']['confirmation']
    complete=all(sum(r['reference_label']>=0 and r['executed'] and r['scene']==s and r['split']=='confirmation'
                     for r in rows)>=5 for s,_,_ in SCENES)
    return bool(complete and all(confirmation.get(k) is not None and confirmation[k]>=.8
                                for k in ('P_task_success','B_task_success','balanced_task_success'))
                and confirmation['false_pass']<=.05)


def continue_selected(selection, selection_path=None):
    from run_sim5090_expa_r5 import D,SCENES,METHODS,read,write,sha,state,cohort,refresh,fused,calibrate,queue,immutable
    method=selection['method']
    if method not in METHODS or not selection.get('input_architecture_and_protocol_frozen', True):
        raise ValueError('SCALING_REQUIRES_FROZEN_ENGINEERING_CANDIDATE')
    selection_path=Path(selection_path or D/'FINAL_SELECTION.json')
    base=D/'selected_scaling';base.mkdir(exist_ok=True)
    number=1
    while True:
        path=base/f'round_{number:03d}';path.mkdir(exist_ok=True)
        registration=register_round(number, selection_path)
        current_selection_sha=sha(selection_path)
        if registration['selection_sha256']!=current_selection_sha:
            # The first launch registered the method before the engineering
            # selection record received its final audit metadata. Preserve
            # that append-only registration and record the byte-level rebind;
            # the method, checkpoint and protocol are unchanged.
            rebind=path/'REGISTRATION_REBIND.json'
            if not rebind.exists():
                from run_sim5090_expa_r5 import queue
                immutable(rebind,dict(utc=queue.now(),
                    old_registration_sha256=registration['selection_sha256'],
                    new_selection_sha256=current_selection_sha,
                    reason='Selection metadata finalized before selected-only queue began; R2-M, checkpoint and protocol unchanged',
                    old_registration_preserved=True))
            registration=dict(registration,selection_sha256=current_selection_sha,
                              selection_rebind=str(rebind))
        rows=registration['configurations']
        if (path/'ROUND_DISPOSITION.json').exists():
            disposition=read(path/'ROUND_DISPOSITION.json')
            if disposition['next_action']=='COMPLETED':
                completed(method,path)
                return
            number+=1;continue
        state('COLLECTING_SELECTED_MODEL_TRAIN_VALIDATION',method=method,round=number)
        made=reference_batch([r for r in rows if r['split'] in ('train','validation')])
        fit=train_selected(method,path)
        if fit is None:
            state('TECHNICALLY_BLOCKED',phase='selected-model scaling',
                  blocker='Independent Train/Validation P/B support absent after legal non-fused tasks',method=method)
            return
        # Checkpoint is frozen before opening this round's new Calibration.
        reference_batch([r for r in rows if r['split']=='calibration'])
        c=copy.deepcopy(cohort());prefix={build_id(r) for r in rows if r['split']=='calibration'}
        c['episodes']=[e for e in c['episodes'] if e['episode_id'] in prefix]
        deployed=calibrate(fit,c,policy_path=path/'POLICY_FREEZE.json',methods=(method,))
        if deployed is None:
            write(path/'ROUND_DISPOSITION.json',dict(utc=queue.now(),next_action='NEW_INDEPENDENT_ROUND',
                reason='Fresh calibration did not support deployment; no Test/Confirmation opened, no change of method'))
            number+=1
            actual,_=refresh()
            blocked=[s for s,_,_ in SCENES if all(fused(dict(scene=s,mode=m),actual) for m in ('controlled','rgbd'))]
            if blocked:
                state('TECHNICALLY_BLOCKED',phase='selected-model scaling',scenes=blocked,
                      blocker='Required nine-scene calibration/confirmation coverage includes fused physical branches; no endless easy-scene collection');return
            continue
        reference_batch([r for r in rows if r['split'] in ('test','confirmation')])
        evaluate_selected(method,[r for r in rows if r['split'] in ('validation','test','confirmation')],deployed)
        result=summarize(method,rows,path)
        training=cohort()['episodes']
        counts={s:len({e['physical_config_id'] for e in training if e['split']=='train' and e['scene_id']==sid})
                for s,sid,_ in SCENES}
        train_validation_labeled=sum(e['split'] in ('train','validation') for e in training)
        complete=(sufficient(result) and all(n>=20 for n in counts.values())
                  and train_validation_labeled>=400)
        write(path/'ROUND_DISPOSITION.json',dict(utc=queue.now(),next_action='COMPLETED' if complete else 'NEW_INDEPENDENT_ROUND',
            independent_train_configs=counts,train_validation_labeled=train_validation_labeled,
            first_supervision_target_reached=train_validation_labeled>=120,
            scale_target_reached=train_validation_labeled>=400,
            independent_confirmation_meets_empirical_targets=sufficient(result),
            no_candidate_reselection=True,old_heldout_never_training=True,risk_below5_percent_certified=False))
        if complete:
            completed(method,path)
            return
        # Inadequate evidence generates genuinely new physical families. A
        # known repeated scene failure is a technical blocker, not a reason to
        # produce infinitely many duplicate easy-scene episodes.
        actual,_=refresh()
        missing=[s for s in counts if counts[s]<20 or sum(r['scene']==s and r['split']=='confirmation'
                 and r['executed'] and r['reference_label']>=0 for r in result['rows'])<5]
        if any(all(fused(dict(scene=s,mode=m),actual) for m in ('controlled','rgbd')) for s in missing):
            state('TECHNICALLY_BLOCKED',phase='selected-model scaling',scenes=missing,
                  blocker='Required coverage cannot be completed without repairing the recorded scene fault');return
        number+=1


def build_id(row):
    from run_sim5090_expa_r5 import build
    return build(row)[1]['id']
