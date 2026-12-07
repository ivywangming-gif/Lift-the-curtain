"""Selected R2-M development: immutable cohorts, local fuses, real rolling jobs.

No architecture comparison or PPO. Old experiment records remain immutable;
only derived audit/cohort views and the live checkpoint are refreshed.
"""
import copy
import fcntl
import json
import os
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
import numpy as np

from run_sim5090_expa_r5 import (D,ROOT,V,BASE,SCENES,read,write,sha,immutable,queue,
    catalog,done,cohort,build,run_task,refresh,design,calibrate)
from sim5090_r2m_sensor_stream import specification,FeatureStream,REVISION as INPUT_REVISION

OUT=D/'r2m_final_v1'
REVISION='R2M_FINAL_DEVELOPMENT_V1'
REQUEST=Path('/home/ivy/.codex/attachments/183b2aca-4d1c-4054-b2bd-a4a44104e3c4/Pasted text.txt')


def state(status,**kw):
    obj=dict(utc=queue.now(),status=status,coordinator_pid=os.getpid(),research_complete=False,
        revision=REVISION,**kw)
    write(OUT/'CHECKPOINT.json',obj);write(D/'CHECKPOINT.json',obj)


def sensor_spec(item):
    seed=int(queue.digest([item['outer_physical_fingerprint'],INPUT_REVISION])[:8],16)
    return specification(seed)


def input_cohort():
    from sim5090_core_v4_online import CausalFeatureStream
    from sim5090_core_v4_dataset import load_chunks
    from sim5090_falcon_foundation import ArmKinematics
    source=cohort();items={i['id']:i for i in catalog()};episodes=[]
    for e in source['episodes']:
        item=items[e['episode_id']];spec=sensor_spec(item)
        key=queue.digest([e['history']['observations_sha256'],spec,sha(Path(__file__).with_name('sim5090_r2m_sensor_stream.py'))])
        target=OUT/'histories'/f'{e["episode_id"]}_{key[:16]}.npz'
        if not target.exists():
            state('RUNNING',phase='causal input revision export',episode=e['episode_id'],exported=len(episodes))
            with np.load(e['history']['observations_path']) as z:
                names=z['feature_names'].tolist();groups=z['feature_groups'].tolist()
            run=Path(item['run']);idx,raw,_=load_chunks(run,'legal_proprio_200hz')
            cfg=read(run/'run_config.json');bank=read(cfg['foundation_bank']);kin=ArmKinematics(bank['urdf']);protocol=read(item['protocol'])
            stream=FeatureStream(CausalFeatureStream(names,groups,idx['joint_names'],kin,protocol),spec,idx['joint_names'],kin,protocol)
            samples=[];times=[];phases=[]
            for j in np.flatnonzero((raw['step']<=e['history']['cutoff_step'])&np.isin(raw['phase'],['ADVANCE','HOLD'])):
                row={k:v[j] for k,v in raw.items()};x=stream.observe(row)
                if x is not None:samples.append(x);times.append(float(raw['time'][j]));phases.append(str(raw['phase'][j]))
            target.parent.mkdir(parents=True,exist_ok=True)
            with target.open('xb') as f:np.savez_compressed(f,observations=np.asarray(samples),timestamps=np.asarray(times),feature_names=np.asarray(names),feature_groups=np.asarray(groups),phase=np.asarray(phases))
        with np.load(target) as z:
            if len(z['observations'])!=e['history']['samples'] or not np.isfinite(z['observations']).all():raise ValueError('R2M_REVISED_HISTORY_INCOMPLETE')
        revised=copy.deepcopy(e);revised['history'].update(observations_path=str(target),observations_sha256=sha(target),input_revision=INPUT_REVISION)
        revised.update(input_revision=INPUT_REVISION,sensor_stream=spec,original_history=e['history'])
        episodes.append(revised)
    result=dict(source,episodes=episodes,input_revision=INPUT_REVISION,
        feature_semantics='241 channels; effort is computable clipped PD-command proxy with stated correlated sensor assumptions, not native contact or measured hardware torque',
        source_cohort_sha256=queue.digest(source),different_exploration_protocols_not_silently_pooled=True)
    target=OUT/'cohorts'/f'{queue.digest(result)}.json';immutable(target,result)
    write(OUT/'LATEST_COHORT.json',dict(path=str(target),sha256=sha(target),counts=dict(Counter(f'{e["split"]}:{e["label"]}' for e in episodes)),episodes=len(episodes)))
    return result,target


def train(c):
    tv=copy.deepcopy(c);tv['episodes']=[e for e in c['episodes'] if e['split'] in ('train','validation')]
    cp=OUT/'training_cohorts'/f'{queue.digest(tv)}.json';immutable(cp,tv)
    dest=OUT/'fits'/queue.digest(tv)[:20];dest.mkdir(parents=True,exist_ok=True)
    output=dest/'training'
    if not (output/'results.json').exists():
        state('RUNNING',phase='R2-M five initialization training',labeled_count=len(tv['episodes']),cohort=str(cp))
        with (dest/'training.log').open('a') as log:
            subprocess.run([sys.executable,'-u',str(ROOT/'scripts/round4070_g/train_sim5090_expa_r5.py'),
                '--cohort',str(cp),'--output',str(output),'--epochs','60','--method','R2-M'],cwd=ROOT,
                env=queue.runtime_environment(),stdout=log,stderr=subprocess.STDOUT,timeout=14400,check=True)
    rr=read(output/'results.json')
    if len(rr['selected'])!=5 or any(x['method']!='R2-M' for x in rr['selected']):raise ValueError('R2M_ONLY_FIVE_SEEDS_REQUIRED')
    freeze=dict(training_dir=str(output),cohort_sha256=sha(cp),seed=50900,labeled_count=len(tv['episodes']),input_revision=INPUT_REVISION)
    immutable(dest/'MODEL_FREEZE.json',freeze);write(OUT/'LATEST_MODEL.json',freeze)
    return freeze,dest


def local_fuse(row,method='REFERENCE'):
    # A failed TCN return must never fuse a successful REFERENCE or R2-M path.
    # Keep consecutive same-branch faults after the latest real success.
    statuses=done();faults=[]
    for item in catalog():
        if item['scene_family']!=row['scene'] or item['method']!=method or item['r5_design']['mode']!=row['mode']:continue
        if item['r5_design'].get('execution_revision')!=row.get('execution_revision'):continue
        result=statuses.get(item['id'])
        if not result:continue
        if result['status']=='COMPLETED':faults=[]
        elif result['status'] in ('TASK_INCOMPLETE','PHYSICAL_PROTECTION_STOP','TECHNICAL_FAILURE'):faults.append(result.get('reason'))
    causes=Counter(faults)
    return next((reason for reason,n in causes.items() if n>=2),None)


def execute(row,method='REFERENCE',deployment=None,source=None):
    if row['scene']=='S7' and method=='R2-M' and row.get('execution_revision')!='R5_EXISTING_ROUTE_50S_REPAIR_V1':
        # The valid old reference's material/route is unchanged. Carry over
        # the already implemented PVC 50s leg budget to its new online job;
        # selecting the first old reference must not revert that repair.
        row=copy.deepcopy(row);row['execution_revision']='R5_EXISTING_ROUTE_50S_REPAIR_V1'
    reason=local_fuse(row,method)
    if reason:
        write(OUT/'branches'/f'{row["scene"]}_{row["mode"]}_{method}.json',dict(status='LOCAL_BRANCH_FUSED',reason=reason,method=method,scene=row['scene'],other_branches_continue=True))
        return False
    job,item=build(row,method,deployment)
    if item['id'] in done():return False
    # Revised input semantics are explicit in online specs. REFERENCE motion
    # and raw recording are unchanged; derived sensors never drive FALCON.
    if method=='R2-M':
        protocol=read(item['protocol']);protocol['core_online_controller']['sensor_stream']=sensor_spec(item)
        protocol['core_online_controller']['input_adapter_sha256']=sha(Path(__file__).with_name('sim5090_r2m_sensor_stream.py'))
        pp=OUT/'protocols'/f'{item["id"]}_{queue.digest(protocol)[:12]}.json';immutable(pp,protocol)
        job['standing_protocol']=item['protocol']=str(pp)
        item['source_independent_reference']=source['id'] if source else None
        item['input_revision']=INPUT_REVISION
    state('RUNNING',phase='actual Isaac physics',task=item['id'],scene=row['scene'],method=method)
    run_task(job,item)
    refresh()
    from report_sim5090_r2m_final import report
    report()
    return True


def calibrate_model(fit,c,dest):
    es=[e for e in c['episodes'] if e['split']=='calibration']
    support={str(y):len({e['physical_family'] for e in es if e['label']==y}) for y in (0,1)}
    write(dest/'CALIBRATION_SUPPORT.json',dict(status='RUNNING' if min(support.values())>=2 else 'WAITING_FOR_DATA',families=support,episodes=len(es),threshold_search_started=min(support.values())>=2))
    if min(support.values())<2:return None
    path=dest/f'POLICY_{queue.digest(es)[:16]}.json'
    state('RUNNING',phase='actual independent calibration threshold search',episodes=len(es))
    return calibrate(fit,c,policy_path=path,methods=('R2-M',))


def final_holdouts(deployment):
    """One immutable final model/policy; new physical families, no retuning."""
    actual_dr={}
    for item in catalog():
        p=Path(item['run'])/'r2m_final_dr_execution.json'
        if p.exists() and read(p).get('actual_steps',0)>0:
            actual_dr.setdefault(item['scene_family'],[]).append(read(p))
    def verified(r):
        frames=r.get('camera_transport',[])
        return (r.get('feedback_depth_uses_same_corrupted_exposure')
            and r.get('camera_delay_randomization_implemented')
            and r.get('physics_task_clean') and r.get('probe_completed')
            and any(f.get('simulation_age_s',0)>0 and not f.get('stale',True) for f in frames))
    dr_missing=[s for s,_,_ in SCENES if not any(verified(r) for r in actual_dr.get(s,[]))]
    if dr_missing:
        state('TECHNICALLY_BLOCKED',phase='final DR execution completeness',
            blocker='No verified actual delayed/noisy RGBD navigation exposure in these physical branches',scenes=dr_missing,
            final_checkpoint=deployment,test_confirmation_opened=False,no_human_signature_required=True)
        return
    path=OUT/'FINAL_HELDOUT_REGISTRATION.json'
    if path.exists():rows=read(path)['configurations']
    else:
        rows=design(dict(train=0,validation=0,calibration=0,test=5,confirmation=5),
            {s:3000000 for s in ('train','validation','calibration','test','confirmation')})
        for row in rows:register_dr(row)
        immutable(path,dict(configurations=rows,model=deployment,model_selection_after_opening_forbidden=True))
    for row in rows:
        execute(row)
        _,proofs=refresh();source=build(row)[1]
        if proofs.get(source['id'],{}).get('label',-1)>=0:
            execute(row,'R2-M',deployment,source)
    from report_sim5090_r2m_final import report
    result=report();actual=[r for r in result['rows'] if r['split'] in ('test','confirmation')]
    coverage={s:sum(r['scene']==s and r['split']=='confirmation' and r['reference_label']>=0 for r in actual) for s,_,_ in SCENES}
    # Do not turn an unfinished DR implementation or missing scene into an
    # administrative approval request, or call a finite queue research done.
    missing=[]
    if any(n<5 for n in coverage.values()):missing.append('INSUFFICIENT_NINE_SCENE_VALID_CONFIRMATION')
    if any(not r['task_success'] for r in actual):missing.append('ACTUAL_HELDOUT_TASK_FAILURES_REQUIRE_REPORTED_LIMITS')
    write(OUT/'FINAL_VALIDATION_RESULTS.json',dict(coverage=coverage,rows=actual,missing=missing,research_complete=False,holdouts_cannot_be_reused_as_new_confirmation=True))
    state('TECHNICALLY_BLOCKED',phase='independent final validation completed with explicit remaining limitations',blockers=missing,
        final_checkpoint=deployment,confirmation_coverage=coverage,no_human_signature_required=True)


def run(selection,dr_check_first=False):
    OUT.mkdir(parents=True,exist_ok=True)
    with (V/'coordinator.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        immutable(OUT/'AUTHORIZATION.json',dict(request=str(REQUEST),sha256=sha(REQUEST),method='R2-M',no_other_training=True,no_PPO=True,old_evidence_preserved=True))
        with queue.queue_lock():
            cp=read(BASE/'ORDINARY_SKILLS_CHECKPOINT.json')
            if cp.get('current_job') or cp.get('worker_pid'):raise RuntimeError('SINGLE_KIT_IDLE_BOUNDARY_REQUIRED')
            cp['boundary_stop_requested']=False;write(BASE/'ORDINARY_SKILLS_CHECKPOINT.json',cp)
        if (OUT/'FINAL_MODEL_AND_POLICY.json').exists():
            final_holdouts(read(OUT/'FINAL_MODEL_AND_POLICY.json'));return
        number=1;last_n=-1;deployment=None;last_fit=None
        if (OUT/'LATEST_MODEL.json').exists() and (OUT/'LATEST_DEPLOYMENT.json').exists():
            existing=read(OUT/'LATEST_MODEL.json');candidate=read(OUT/'LATEST_DEPLOYMENT.json')
            if existing.get('input_revision')==INPUT_REVISION and candidate.get('cohort_sha256')==existing['cohort_sha256']:
                results=read(Path(existing['training_dir'])/'results.json')
                for fit in results['selected']:
                    if sha(fit['checkpoint'])!=fit['checkpoint_sha256']:raise ValueError('R2M_RESUME_CHECKPOINT_IDENTITY_CHANGED')
                last_fit=existing;last_n=existing['labeled_count'];deployment=candidate
                write(OUT/'TRAINING_RESUME.json',dict(utc=queue.now(),previous_model=existing,
                    policy=candidate,minimum_new_Train_Validation_before_refit=24,
                    service_restart_does_not_trigger_small_growth_refit=True))
        while True:
            c,cp=input_cohort();tv=sum(e['split'] in ('train','validation') for e in c['episodes'])
            if tv>=last_n+24 or last_fit is None:
                last_fit,dest=train(c);last_n=tv
                deployment=calibrate_model(last_fit,c,dest)
                if deployment:write(OUT/'LATEST_DEPLOYMENT.json',deployment)
            # Before opening untouched Test/Confirmation, repair/validate only
            # Train/Validation physical branches with the newly frozen model.
            if deployment:
                if dr_check_first:
                    rows=design(dict(train=1,validation=0,calibration=0,test=0,confirmation=0),{'train':2100001})
                    row=next(r for r in rows if r['scene']=='S1')
                    register_dr(row);row['mode']='rgbd'
                    row['r2m_final_dr']['camera_delay_frames']=1
                    row['execution_revision']='R2M_RGBD_TRANSPORT_STANDING_ALIGNMENT_V2'
                    row['alignment_readiness_revision']='R2M_STANDING_SHOULDER_TARGET_V1'
                    immutable(OUT/'DR_NATIVE_CHECK_REGISTRATION_V2.json',dict(row=row,
                        task='One actual independent ordinary-curtain reference and R2-M online pair; no heldout tuning'))
                    execute(row)
                    _,proofs=refresh();source=build(row)[1]
                    if proofs.get(source['id'],{}).get('label',-1)>=0:execute(row,'R2-M',deployment,source)
                    dr_check_first=False
                es={e['episode_id']:e for e in c['episodes']}
                representatives=[]
                for scene in ('S3','S4','S5','S6','S2','S7','S8','S9','S1'):
                    choices=[i for i in catalog() if i['method']=='REFERENCE' and i['scene_family']==scene and i['split']=='validation' and i['id'] in es]
                    if choices:representatives.append(choices[0])
                for item in representatives:execute(item['r5_design'],'R2-M',deployment,item)
                from video_sim5090_r2m_final import representative
                # Serial renderer, one representative per pass; never repeated
                # for every episode and never labelled reference as R2-M.
                representative()
            path=OUT/'rounds'/f'{number:03d}.json'
            if path.exists():rows=read(path)['configurations']
            else:
                rows=design(dict(train=3,validation=2,calibration=2,test=0,confirmation=0),
                    {s:2000000+1000*number for s in ('train','validation','calibration','test','confirmation')})
                # Controlled thin-wall starts are already physically fused;
                # their successful RGB-D branch remains legal and independent.
                for row in rows:
                    if row['scene'] in ('S4','S5','S6'):row['mode']='rgbd'
                    if row['scene']=='S7':row['execution_revision']='R5_EXISTING_ROUTE_50S_REPAIR_V1'
                    register_dr(row)
                immutable(path,dict(revision=REVISION,configurations=rows,heldout_not_opened=True,physical_gaps_not_easy_scene_duplicates=True))
            made=False;growth_boundary=False
            write(OUT/'QUEUE_STATE.json',dict(utc=queue.now(),round=number,
                registration=str(path),training_checkpoint=last_fit,deployment=deployment,
                status='RUNNING',configuration_ids=[queue.digest(r) for r in rows],
                unexecuted_and_locally_fused_preserved=True))
            for row in rows:
                if execute(row):made=True
                # Train at substantive growth without waiting for all scenes.
                current=cohort();newtv=sum(e['split'] in ('train','validation') for e in current['episodes'])
                if newtv>=last_n+24:growth_boundary=True;break
            counts=Counter(e['scene_id'] for e in cohort()['episodes'])
            write(OUT/'COVERAGE.json',dict(utc=queue.now(),valid_supervision=sum(counts.values()),scenes=dict(counts),research_complete=False))
            if not made:
                state('WAITING_FOR_DATA',phase='healthy branches exhausted',local_branches=[str(p) for p in (OUT/'branches').glob('*.json')],reason='No legal unexecuted tasks in this round; advance to fresh independent configurations, retaining local fuses')
            # A cohort target is not final completion. Held-out execution is
            # implemented separately after all nine branches pass development.
            if tv>=400:
                final_fit,final_dest=train(c)
                final_deployment=calibrate_model(final_fit,c,final_dest)
                if final_deployment is None:
                    state('WAITING_FOR_DATA',phase='final calibration',reason='No nonempty legal calibrated stopping policy for final weights; heldouts remain unopened',supervision=tv)
                    return
                immutable(OUT/'FINAL_MODEL_AND_POLICY.json',final_deployment)
                final_holdouts(final_deployment)
                return
            if not made and all(local_fuse(dict(scene=s,mode=m)) for s,_,_ in SCENES for m in ('controlled','rgbd')):
                state('TECHNICALLY_BLOCKED',reason='All reference branches have repeated concrete faults; source repair required')
                return
            if not growth_boundary:number+=1


def register_dr(row):
    """Matched wall/no-wall outers share camera, body and sensor assumptions."""
    row['alignment_readiness_revision']='R2M_STANDING_SHOULDER_TARGET_V1'
    rng=np.random.default_rng(int(queue.digest([row['outer'],REVISION])[:8],16))
    row['r2m_final_dr']=dict(hardware_calibrated=False,
        initial_yaw_rad=float(rng.uniform(-.0087,.0087)),
        initial_joint_offset_rad=rng.uniform(-.0005,.0005,29).tolist(),
        robot_mass_scale=float(rng.uniform(.99,1.01)),control_delay_updates=int(rng.integers(0,2)),
        camera_translation_error_m=rng.uniform(-.001,.001,3).tolist(),
        camera_rotation_error_rad=rng.uniform(-.0017,.0017,3).tolist(),
        depth_patch_missing=bool(rng.integers(0,2)),camera_delay_frames=int(rng.integers(0,2)),
        camera_transport_revision='R2M_CAUSAL_RGBD_TRANSPORT_V1')
