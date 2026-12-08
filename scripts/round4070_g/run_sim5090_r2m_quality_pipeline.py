"""Resume after diagnosis: separate protocol, real collection/training/calibration.

One Kit, unchanged physical protections, concrete append-only tasks and local
fault fuses. Test/confirmation opens only after the final model, policy and
nine-scene execution/DR checks have been frozen successfully.
"""
import os,sys,time,copy,fcntl,subprocess,threading
from pathlib import Path
from collections import Counter
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'scripts/round4070_g')]
import run_sim5090_r2m_quality_repair as repair
from run_sim5090_expa_r5 import D,V,BASE,read,write,sha,immutable,queue,catalog,done,design,run_task,heartbeat
from sim5090_r2m_final import sensor_spec,local_fuse
from audit_sim5090_r2m_probe_quality import audit as quality_audit
Q=repair.OUT;REV=repair.REV

def active_execution():
    p=Q/'ACTIVE_EXPLORATION.json'
    return read(p) if p.exists() else dict(contract=REV,dock_offset_m=None)

def state(phase,**kw):
    status='TECHNICALLY_BLOCKED' if phase.startswith('TECHNICAL') else 'PAUSED_AT_SAFE_TASK_BOUNDARY' if phase.startswith('PAUSED_') else 'FROZEN_EVALUATION_FINISHED_WITH_REPORTED_LIMITATIONS' if phase.startswith('frozen independent evaluation completed') else 'RUNNING'
    write(Q/'ROLLING_CHECKPOINT.json',dict(utc=queue.now(),status=status,phase=phase,coordinator_pid=os.getpid(),research_complete=False,**kw))

def refresh_report():
    with (Q/'report_refresh.log').open('a') as log:
        try:subprocess.run([sys.executable,str(ROOT/'scripts/round4070_g/report_sim5090_r2m_quality.py')],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,timeout=60,check=True)
        except (OSError,subprocess.SubprocessError) as exc:write(Q/'REPORT_REFRESH_ERROR.json',dict(error=repr(exc),physics_not_interrupted=True))

def record_training_accounting(fitdir,result):
    path=Q/'SUPERVISED_TRAINING_LEDGER.json';ledger=read(path) if path.exists() else dict(events=[],PPO_ledger_untouched=True,all_events_are_actual_completed_supervised_AdamW_updates=True)
    key=sha(fitdir/'results.json')
    if not any(e['results_sha256']==key for e in ledger['events']):
        ledger['events'].append(dict(recorded_utc=queue.now(),training_dir=str(fitdir),results_sha256=key,manifest_sha256=sha(fitdir/'frozen_training_manifest.json'),actual_fits=len(result['selected']),actual_optimizer_updates=sum(r['actual_optimizer_updates'] for r in result['selected']),wall_s=result['wall_s'],device='cpu',threads=2,not_PPO_updates=True,registration_is_the_immutable_pre_fit_manifest=True))
        write(path,ledger)

def record(item):
    from sim5090_r2m_evidence import cached_audit
    target=Q/'probe_evidence'/f'{item["id"]}.json'
    if target.exists():return read(target)
    started=time.perf_counter();proof=cached_audit(item);reference_wall=time.perf_counter()-started
    result=dict(item=item,reference=proof,quality=None,terminal_training_eligible=False)
    result['reference_audit_wall_s']=reference_wall
    if proof.get('label',-1)>=0 and proof.get('history'):
        e=dict(episode_id=item['id'],split=item['split'],physical_family=item['physical_family'],label=proof['label'],history=proof['history'],label_evidence=proof)
        try:
            result['quality']=quality_audit(e,item)
            result['terminal_training_eligible']=bool(result['quality']['strict_interaction_gate_passed'])
        except (OSError,ValueError,KeyError,IndexError) as exc:
            result['quality']=dict(audit_error=repr(exc),strict_interaction_gate_passed=False,not_converted_to_BLOCKED=True)
    immutable(target,result);return result

def cohort(splits=('train','validation')):
    from sim5090_core_v4_online import CausalFeatureStream
    from sim5090_core_v4_dataset import load_chunks
    from sim5090_r2m_sensor_stream import FeatureStream
    from sim5090_falcon_foundation import ArmKinematics
    started=time.perf_counter();export_wall=0.;episodes=[];all_records=[];finished=done()
    for i in catalog():
        if i.get('repair_revision')!=REV or i.get('acquisition_contract')!=active_execution()['contract'] or i.get('role')!='reference' or i['split'] not in splits or i['id'] not in finished:continue
        r=record(i);all_records.append(r)
        # Calibration includes every legal independently labelled operation,
        # including low-information probes. No quality-based error dilution.
        eligible=(r['reference'].get('label',-1)>=0 and r['reference'].get('history')) if splits==('calibration',) else r['terminal_training_eligible']
        if not eligible:continue
        h=copy.deepcopy(r['reference']['history']);spec=sensor_spec(i);target=Q/'sensor_histories'/f'{i["id"]}_{queue.digest([h,spec])[:16]}.npz'
        if not target.exists():
            export_start=time.perf_counter()
            with np.load(h['observations_path']) as z:names=z['feature_names'].tolist();groups=z['feature_groups'].tolist()
            run=Path(i['run']);idx,raw,_=load_chunks(run,'legal_proprio_200hz');cfg=read(run/'run_config.json');kin=ArmKinematics(read(cfg['foundation_bank'])['urdf']);p=read(i['protocol']);stream=FeatureStream(CausalFeatureStream(names,groups,idx['joint_names'],kin,p),spec,idx['joint_names'],kin,p)
            samples=[];times=[];phases=[]
            for j in np.flatnonzero((raw['step']<=h['cutoff_step'])&np.isin(raw['phase'],['ADVANCE','HOLD'])):
                x=stream.observe({k:v[j] for k,v in raw.items()})
                if x is not None:samples.append(x);times.append(float(raw['time'][j]));phases.append(str(raw['phase'][j]))
            target.parent.mkdir(parents=True,exist_ok=True)
            with target.open('xb') as f:np.savez_compressed(f,observations=np.asarray(samples),timestamps=np.asarray(times),phase=np.asarray(phases),feature_names=np.asarray(names),feature_groups=np.asarray(groups))
            export_wall+=time.perf_counter()-export_start
        h.update(observations_path=str(target),observations_sha256=sha(target),input_revision='R2M_PROPRIO_SENSOR_ASSUMPTIONS_V1')
        e=dict(episode_id=i['id'],split=i['split'],physical_config_id=i['physical_config_id'],physical_family=i['physical_family'],scene_id=i['scene_id'],label=r['reference']['label'],history=h,protocol_revision=active_execution()['contract'],formal_eligible=False,label_evidence=r['reference'],quality_review=r['quality'])
        if r['quality'] and r['quality'].get('first_credible_interaction_s') is not None:e['quality_supervision_start_s']=r['quality']['first_credible_interaction_s']
        episodes.append(e)
    c=dict(schema='R2M_QUALITY_REVIEWED_CAUSAL_COHORT_V2',episodes=episodes,protocol_versions=[active_execution()['contract']],quality_protocol_revision=active_execution()['contract'],history_scope='One explicit docking and response contract; old and changed exploration protocols excluded',reference_protocols=['EXPERIMENT_A_RGBD_CENTER_DIRECT_3M_V1'],development_only=True)
    cp=Q/'cohorts'/f'{queue.digest(c)}.json';immutable(cp,c)
    write(Q/('CALIBRATION_COHORT_STATUS.json' if splits==('calibration',) else 'COHORT_STATUS.json'),dict(utc=queue.now(),path=str(cp),sha256=sha(cp),episodes=len(episodes),counts=dict(Counter(f'{e["split"]}:{e["label"]}' for e in episodes)),reviewed=len(all_records),quality_exclusions=sum(not r['terminal_training_eligible'] for r in all_records),old_protocols_pooled=False,cohort_audit_and_export_wall_s=time.perf_counter()-started,new_feature_export_wall_s=export_wall))
    return c,cp

def registered_row(row):
    r=copy.deepcopy(row);r['execution_revision']=active_execution()['contract']
    active=active_execution()
    if active['dock_offset_m'] is not None:r.update(quality_dock_offset_m=active['dock_offset_m'],mode='rgbd')
    if active.get('visible_start_extra_m') is not None:r.update(quality_visible_start_extra_m=active['visible_start_extra_m'],mode='rgbd')
    if active.get('stance_response'):r['quality_stance_response']=True
    # The controlled near-wall reset has unresolved conservative envelope
    # overlap. Use the already available onboard approach, without disabling
    # the initialization/penetration check or counting an overlap as B.
    if r['scene'] in ('S1','S3','S4','S5','S6'):r['mode']='rgbd'
    return r

def execute(row):
    r=registered_row(row)
    # Use the exact row stored by prepare. In particular, mode may be changed
    # to onboard RGB-D for near-wall resets; a fuse must match that real branch.
    _,prepared=repair.prepare(r)
    if prepared['id'] in done():return repair.execute(r)
    reason=local_fuse(prepared['r5_design'])
    if reason:
        write(Q/'branches'/f'{r["scene"]}_{r["mode"]}.json',dict(status='TECHNICAL_LOCAL_FUSE',reason=reason,source_repair_required=True,unchanged_fault_not_repeated=True));return None
    item=repair.execute(r);refresh_report();return item

def docking_validation():
    target=Q/'DOCK_STANCE_CLOSURE_VALIDATION_V3.json'
    if target.exists():return read(target)
    from sim5090_core_v4_dataset import raw_probe_return
    rows=read(Q/'PRIORITY_REGISTRATION.json')['rows'];cases=[];accepted=[]
    planned=[]
    for offset in (.02,.04):
        for scene in ('S1','S4','S5','S6'):
            row=copy.deepcopy(next(r for r in rows if r['scene']==scene));row.update(mode='rgbd',quality_dock_offset_m=offset,quality_visible_start_extra_m=.55,quality_stance_response=True)
            _,item=repair.prepare(row);planned.append(dict(id=item['id'],row=row,contract=item['acquisition_contract']))
    immutable(Q/'DOCK_STANCE_CLOSURE_REGISTRATION_V3.json',dict(tasks=planned,selection='Largest correction with S1/S6 clean, original return gate and both ordinary-cloth depths >=8cm; S4/S5 are independently audited companion branches and cannot block valid S1/S6; no wall classification claim',truth_not_used_for_control=True,created_before_execution=True))
    for offset in (.02,.04):
        results=[]
        for scene in ('S1','S4','S5','S6'):
            row=copy.deepcopy(next(r for r in rows if r['scene']==scene));row.update(mode='rgbd',quality_dock_offset_m=offset,quality_visible_start_extra_m=.55,quality_stance_response=True)
            state('actual matched RGBD docking closure validation',scene=scene,forward_correction_m=offset)
            i=repair.execute(row);run=Path(i['run']);raw=read(run/'ordinary_skill_result.json')
            try:ret=raw_probe_return(run,{},True)
            except (OSError,ValueError,KeyError) as exc:ret=dict(valid=False,audit_error=repr(exc))
            depth=None
            if (run/'standing_trace.npz').exists():
                with np.load(run/'standing_trace.npz') as z:
                    m=np.isin(z['phase'],['extend','hold']);plane=read(run/'effective_scene.json')['asset']['scene_config']['geometry']['center_x_m']
                    if m.any():depth=((z['tip'][m,:,0].max(0)-plane)*100).tolist()
            results.append(dict(id=i['id'],scene=scene,run=i['run'],depth_LR_cm=depth,return_valid=ret.get('valid',False),physical_error=raw.get('physical_error'),technical_error=raw.get('technical_error'),complete=raw.get('phase')=='complete'))
        core=[r for r in results if r['scene'] in ('S1','S6')]
        passed=all(r['complete'] and r['return_valid'] and not r['physical_error'] and not r['technical_error'] for r in core) and min(results[0]['depth_LR_cm'] or [-1])>=8
        cases.append(dict(offset_m=offset,results=results,basic_motion_and_workspace_passed=passed,companion_branch_failures=[r['scene'] for r in results if not (r['complete'] and r['return_valid'] and not r['physical_error'] and not r['technical_error'])],wall_constraint_information_not_automatically_certified=True))
        if passed:accepted.append(offset)
        write(Q/'DOCK_STANCE_CLOSURE_PROGRESS_V3.json',dict(cases=cases))
    selected=max(accepted) if accepted else None
    contract=REV if selected is None else REV+f'_RGBD_DOCK_{round(selected*100):02d}CM_STANCE_V1_FAR55CM'
    result=dict(cases=cases,selected_offset_m=selected,status='BASIC_DOCK_CLOSURE_VERIFIED' if selected else 'DOCK_CLOSURE_STILL_TECHNICALLY_UNRESOLVED',contract=contract,old_results_not_rewritten=True)
    immutable(target,result);immutable(Q/'ACTIVE_EXPLORATION.json',dict(contract=contract,dock_offset_m=selected,visible_start_extra_m=.55 if selected else None,stance_response=bool(selected),selection_evidence=str(target),only_same_contract_histories_pooled=True));return result

def stance_free_validation():
    row=copy.deepcopy(read(Q/'PRIORITY_REGISTRATION.json')['rows'][0]);row['quality_stance_response']=True
    state('actual paired no-contact validation of legal stance reference response')
    item=repair.execute(row,free=True);raw=read(Path(item['run'])/'ordinary_skill_result.json');core=read(Path(item['run'])/'core_trial_result.json')
    passed=bool(raw.get('acceptance',{}).get('full_return') and not raw.get('physical_error') and not raw.get('technical_error') and not core['blocked_reference_events'])
    write(Q/'STANCE_FREE_VALIDATION.json',dict(id=item['id'],passed=passed,original_physical_guards_retained=True,result=raw.get('acceptance'),hold_events=core['blocked_reference_events']))
    if not passed:raise RuntimeError('STANCE_REFERENCE_RESPONSE_FAILED_MATCHED_EMPTY_VALIDATION')

def pvc_visibility_validation():
    """One new, explicitly different start after the all-clipped diagnosis."""
    target=Q/'PVC_VISIBILITY_START_RESULT.json'
    if target.exists():return read(target)
    row=copy.deepcopy(next(r for r in read(Q/'PRIORITY_REGISTRATION.json')['rows'] if r['scene']=='S7'))
    row.update(mode='rgbd',quality_visible_start_extra_m=.55,quality_stance_response=True)
    if active_execution()['dock_offset_m'] is not None:row['quality_dock_offset_m']=active_execution()['dock_offset_m']
    _,item=repair.prepare(row)
    immutable(Q/'PVC_VISIBILITY_START_REGISTRATION.json',dict(task=item['id'],row=row,reason='All 66 prior frames rejected LATERAL_EDGE_CLIPPED; 0 navigation rows. Farther authored start restores a chance to see edges; no change to masks, plane tolerances, wall guards or frozen FALCON.'))
    state('actual PVC aperture-visibility start verification',task=item['id'])
    item=repair.execute(row);run=Path(item['run']);raw=read(run/'ordinary_skill_result.json');visual=read(run/'standing_rgbd_result.json')['records']
    result=dict(id=item['id'],run=str(run),contract=item['acquisition_contract'],phase=raw.get('phase'),physical_error=raw.get('physical_error'),technical_error=raw.get('technical_error'),visual_reasons=dict(Counter(r.get('reason') for r in visual)),acceptance=raw.get('acceptance'),success_not_assumed=True)
    immutable(target,result);return result

def fresh_calibration(model,policy,round_index):
    import torch
    from sim5090_expa_r5_models import make_model
    path=Q/'calibration_batches'/f'{sha(model["checkpoint"])[:16]}.json'
    rows=design(dict(train=0,validation=0,calibration=5,test=0,confirmation=0),{'calibration':6000000+round_index*1000})
    immutable(path,dict(model=model,policy=policy,rows=rows,new_families_not_previous_development_calibration=True,threshold_model_fixed_before_collection=True,acceptance=dict(empirical_FP_max=.05,empirical_FN_max=.1,minimum_B=20,minimum_P=20,risk_below5_percent_certified=False)))
    for row in sorted(rows,key=lambda r:(('S6','S2','S4','S5','S1','S3','S7','S8','S9').index(r['scene']),r['index'])):execute(row)
    c,_=cohort(('calibration',));allowed={repair.prepare(registered_row(r))[1]['id'] for r in rows};es=[e for e in c['episodes'] if e['episode_id'] in allowed]
    z=torch.load(model['checkpoint'],map_location='cpu',weights_only=True);m=make_model('R2-M',z['feature_names'],z['feature_groups'],z['mean'],z['std'],False);m.load_state_dict(z['model']);m.eval();results=[]
    with torch.inference_mode():
      for e in es:
        with np.load(e['history']['observations_path']) as a:x=torch.tensor(a['observations']);t=a['timestamps']
        p=m(x[None],torch.tensor([len(x)]))['p_trav'][0].numpy();streak=0;choice=int(p[-1]>=policy['final_pass_threshold']);early=False;elapsed=float(t[-1]-t[0])
        for j in range(len(p)):
            streak=streak+1 if policy['early_block_enabled'] and t[j]-t[0]>=.5 and p[j]<=policy['early_block_threshold'] else 0
            if streak>=policy['persistence_updates']:choice=0;early=True;elapsed=float(t[j]-t[0]);break
        results.append(dict(id=e['episode_id'],label=e['label'],prediction=choice,early_B=early,elapsed_s=elapsed,final_p=float(p[-1])))
    b=[r for r in results if r['label']==0];p=[r for r in results if r['label']==1];fp=sum(r['prediction']==1 for r in b);fn=sum(r['prediction']==0 for r in p)
    passed=len(b)>=20 and len(p)>=20 and fp/len(b)<=.05 and fn/len(p)<=.1
    result=dict(status='DEVELOPMENT_CALIBRATION_PASSED' if passed else 'CALIBRATION_FAILED_OR_INSUFFICIENT',model=model,policy=policy,rows=results,B=len(b),P=len(p),FP=fp,FN=fn,missing_or_invalid_reference_tasks=len(rows)-len(es),risk_below5_percent_certified=False,old_known_failures_not_diluted=True)
    immutable(path.with_name(path.stem+'_RESULT.json'),result);return result

def online(item,model,policy):
    j,i=repair.prepare(item['r5_design']);p=read(i['protocol']);tag=sha(model['checkpoint'])[:12];task=i['id']+'_online_'+tag
    training=Path(model['checkpoint']).parent.parent;manifest=training/'frozen_training_manifest.json';m=read(manifest)
    p['core_online_controller']=dict(kind='R2-M',method='R2-M',comparison_name='R2-M',seed=model['seed'],model_implementation='EXPA_R5_FINAL_TWO_CANDIDATES_V1',training_dir=str(training),training_manifest_sha256=sha(manifest),training_results_sha256=sha(training/'results.json'),cohort_sha256=m['cohort_sha256'],checkpoint_sha256=sha(model['checkpoint']),block_probability_threshold=policy['early_block_threshold'],budget_pass_probability_threshold=policy['final_pass_threshold'],persistence_updates=policy['persistence_updates'],minimum_decision_s=.5,early_block_enabled=policy['early_block_enabled'],decision_source_schema='EXPERIMENT_A_V1',status='R5_CALIBRATED_DEVELOPMENT_NOT_RISK_CERTIFIED',sensor_stream=sensor_spec(i),input_adapter_sha256=sha(Path(__file__).with_name('sim5090_r2m_sensor_stream.py')))
    pp=Q/'protocols'/f'{task}.json';immutable(pp,p);j.update(id=task,standing_protocol=str(pp));i.update(id=task,protocol=str(pp),run=str(BASE/'ordinary_skills_queue'/task),method='R2-M',role='online',input_revision='R2M_PROPRIO_SENSOR_ASSUMPTIONS_V1',source_independent_reference=item['id']);run_task(j,i);return i

def online_results(items):
    from sim5090_core_dataset import _passage_proof
    from sim5090_core_v4_dataset import raw_probe_return
    from report_sim5090_experiment_a import rigid_return_audit
    lookup={i['id']:i for i in catalog()};rows=[]
    for item in items:
        if item['id'] not in done():continue
        run=Path(item['run']);raw=read(run/'ordinary_skill_result.json');trace=read(run/'online_decision_trace.json') if (run/'online_decision_trace.json').exists() else {};decision=trace.get('committed_decision') or {}
        proof=record(lookup[item['source_independent_reference']])['reference'];label=proof.get('label',-1);clean=not any(raw.get(k) for k in ('physical_error','technical_error','failures'));ret={};passage=None
        try:
            if clean:
                ret=rigid_return_audit(run,{}) if item['scene_family']=='S3' else raw_probe_return(run,{},True)
                if decision.get('decision')=='PASSABLE':passage=_passage_proof(run)
        except (OSError,ValueError,KeyError,IndexError) as exc:ret=dict(valid=False,audit_error=repr(exc))
        correct=label>=0 and decision.get('decision')==('PASSABLE' if label else 'BLOCKED')
        rows.append(dict(id=item['id'],scene=item['scene_family'],split=item['split'],physical_family=item['physical_family'],reference_label=label,decision=decision.get('decision'),decision_source=decision.get('decision_source'),classification_correct=correct,task_success=bool(correct and clean and raw.get('phase')=='complete' and ret.get('valid') and (label==0 or passage)),return_audit=ret,passage=passage,physical_error=raw.get('physical_error'),technical_error=raw.get('technical_error'),elapsed_decision_s=decision.get('elapsed_probe_s'),control_timing=decision.get('control_timing'),run=str(run)))
    return rows

def final_holdouts(deployment):
    """A single final model; new Test/Confirmation families, never retuned."""
    path=Q/'FINAL_HELDOUT_REGISTRATION.json'
    if path.exists():registration=read(path)
    else:
        rows=design(dict(train=0,validation=0,calibration=0,test=5,confirmation=5),{'test':7000000,'confirmation':8000000})
        registration=dict(rows=rows,deployment=deployment,model_and_policy_frozen_before_opening=True,model_selection_after_opening_forbidden=True,experiment_B_not_enabled=True)
        immutable(path,registration)
    if registration['deployment']!=deployment:raise ValueError('FINAL_MODEL_OR_POLICY_CHANGED_AFTER_HOLDOUT_OPENING')
    online_items=[];unknown=[]
    for row in registration['rows']:
        state('frozen independent Test/Confirmation execution; no retraining',split=row['split'],scene=row['scene'])
        item=execute(row)
        if item is None:unknown.append(dict(row=row,reason='LOCAL_TECHNICAL_FUSE'));continue
        evidence=record(item)['reference']
        if evidence.get('label',-1)<0:unknown.append(dict(id=item['id'],reason=evidence.get('reason')));continue
        online_items.append(online(item,deployment['model'],deployment['policy']))
        actual=online_results(online_items)
        write(Q/'FINAL_HELDOUT_PROGRESS.json',dict(rows=actual,unknown_or_invalid_reference=unknown,final_checkpoint_unchanged=True))
    actual=online_results(online_items);coverage={split:{s:sum(r['split']==split and r['scene']==s for r in actual) for s in ('S1','S2','S3','S4','S5','S6','S7','S8','S9')} for split in ('test','confirmation')}
    missing=[]
    if any(n<5 for scenes in coverage.values() for n in scenes.values()):missing.append('MISSING_VALID_INDEPENDENT_SCENE_COVERAGE')
    if any(not r['task_success'] for r in actual):missing.append('HELDOUT_CLASSIFICATION_OR_EXECUTION_FAILURES')
    write(Q/'FINAL_HELDOUT_RESULTS.json',dict(rows=actual,coverage=coverage,unknown_or_invalid_reference=unknown,limitations=missing,final_model=deployment,holdouts_are_no_longer_unseen=True,risk_below5_percent_certified=False,research_complete=False))
    state('frozen independent evaluation completed; scientific report and explicit limitations remain',limitations=missing,not_research_complete=True);refresh_report()

def run():
    if os.environ.get('R2M_QUALITY_PIPELINE_RUNTIME')!='1':
        env=queue.runtime_environment();env['R2M_QUALITY_PIPELINE_RUNTIME']='1';os.execve(sys.executable,[sys.executable,'-u',__file__],env)
    def other_service_live(unit):
        r=subprocess.run(['systemctl','--user','show','--value','-p','MainPID',unit],capture_output=True,text=True)
        pid=int(r.stdout.strip() or 0)
        return pid>0 and pid!=os.getpid()
    while any(other_service_live(unit) for unit in ('sim5090-r2m-quality-repair.service','sim5090-r2m-quality-pipeline.service','sim5090-r2m-quality-pipeline-v2.service')):
        state('waiting for current diagnosis-only physics batch; no duplicate Kit');time.sleep(20)
    # Same registered IDs are idempotent; finish pending diagnostic scenes
    # using the corrected route-budget/profiling code after a safe boundary.
    # Runtime has already been initialized above. Calling repair.run must not
    # exec the diagnosis-only entry and discard the continuation pipeline.
    os.environ['R2M_NATIVE_RUNTIME_INITIALIZED']='1'
    repair.run()
    with (V/'coordinator.lock').open('a+') as lock:
      fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
      cp=read(BASE/'ORDINARY_SKILLS_CHECKPOINT.json')
      if cp.get('worker_pid') or cp.get('current_job') or cp['status'] in ('GLOBAL_RESOURCE_STOP','ZERO_STEP_CIRCUIT_BREAKER','PREFLIGHT_STOP_NO_NATIVE_CHARGE'):raise RuntimeError('TECHNICAL_BOUNDARY_REQUIRED_'+cp['status'])
      free=[read(p) for p in (Q/'actual').glob('*_free_*.json')]
      if not free or any(r['result_summary']['physical_error'] or r['result_summary']['technical_error'] or not r['result_summary']['acceptance'].get('full_return') for r in free):raise RuntimeError('PAIRED_FREE_CONTROL_NOT_VALIDATED')
      threading.Thread(target=heartbeat,daemon=True).start()
      immutable(Q/'ROLLING_REGISTRATION.json',dict(revision=REV,owner_request_sha256=sha(repair.REQUEST),priority_scenes=['S6','S2','S4','S5','S1','S3','S7','S8','S9'],initial_goal_quality_Train_Validation=400,refit_growth=24,min_first_fit=32,all_fits_five_seeds=True,calibration_requires_new_unseen_families=True,test_confirmation_automatically_opened=False,old_data_or_budgets_reset=False))
      state('latest129 actual video generation, exact saved online sources')
      from video_sim5090_r2m_quality import latest_native,overhead_wall_diagnostic
      try:latest_native()
      except Exception as exc:write(Q/'NATIVE_VIDEO_FAILURE.json',dict(error=repr(exc),other_physics_continues=True))
      try:overhead_wall_diagnostic()
      except Exception as exc:write(Q/'OVERHEAD_VIDEO_FAILURE.json',dict(error=repr(exc),other_physics_continues=True))
      refresh_report()
      stance_free_validation()
      docking=docking_validation()
      pvc_visibility_validation()
      refresh_report()
      if docking['selected_offset_m'] is None:
          state('TECHNICAL_DOCKING_WORKSPACE_VERIFICATION_STILL_UNRESOLVED',evidence=str(Q/'DOCK_STANCE_CLOSURE_VALIDATION_V3.json'),reason='Neither finite paired correction established effective ordinary-cloth workspace plus safe 6cm-wall return; do not scale a known unresolved shared probe protocol',independent_diagnoses_and_videos_preserved=True);return
      if (Q/'FINAL_MODEL_AND_POLICY.json').exists():
          final_holdouts(read(Q/'FINAL_MODEL_AND_POLICY.json'));return
      last_fit_n=-1;round_index=0;last_quality_n=-1;stalled_batches=0
      if (Q/'ROLLING_STATE.json').exists():saved=read(Q/'ROLLING_STATE.json');round_index=saved['round_index'];last_fit_n=saved.get('last_fit_n',-1)
      while True:
        c,cohort_path=cohort();n=len(c['episodes']);counts=Counter((e['split'],e['label']) for e in c['episodes'])
        stalled_batches=stalled_batches+1 if n==last_quality_n else 0;last_quality_n=n
        if stalled_batches>=2:
            state('TECHNICALLY_BLOCKED_NO_NEW_QUALITY_EVIDENCE',quality_episodes=n,reason='Two physically varied batches yielded no additional reviewed eligible histories; inspect interaction quality instead of repeating collection');return
        if n>=32 and (n>=last_fit_n+24 or n>=400 and n!=last_fit_n) and all(counts[sp,y]>=minimum for sp,minimum in [('train',8),('validation',4)] for y in (0,1)):
            from train_sim5090_r2m_quality import run as train
            state('actual five-seed repaired-protocol training',quality_episodes=n)
            fitdir=Q/'fits'/queue.digest(c)[:20];result=train(cohort_path,fitdir);record_training_accounting(fitdir,result);last_fit_n=n;chosen=result['chosen'];policy=read(fitdir/'VALIDATION_POLICY_CANDIDATES.json')['selected_on_validation_only'];write(Q/'LATEST_QUALITY_MODEL.json',dict(fitdir=str(fitdir),model=chosen,policy=policy,not_yet_calibrated=True))
            if policy['false_pass']<=.05 and policy['false_reject']<=.1:
                state('fresh independent calibration; old Calibration remains development evidence',quality_episodes=n)
                cal=fresh_calibration(chosen,policy,round_index)
                if cal['status']=='DEVELOPMENT_CALIBRATION_PASSED':
                    sources={i['scene_family']:i for i in catalog() if i.get('repair_revision')==REV and i.get('acquisition_contract')==active_execution()['contract'] and i['role']=='reference' and i['split']=='validation' and i['id'] in done() and record(i)['reference'].get('label',-1)>=0}
                    online_items=[]
                    for scene in ('S1','S2','S4','S5','S6','S3','S7','S8','S9'):
                        if scene in sources:online_items.append(online(sources[scene],chosen,policy))
                    write(Q/'LATEST_QUALITY_DEPLOYMENT.json',dict(model=chosen,policy=policy,calibration=cal,validation_online=online_results(online_items),test_confirmation_opened=False))
        if n>=400:
            dep=read(Q/'LATEST_QUALITY_DEPLOYMENT.json') if (Q/'LATEST_QUALITY_DEPLOYMENT.json').exists() else None
            candidate=read(Q/'LATEST_QUALITY_MODEL.json') if (Q/'LATEST_QUALITY_MODEL.json').exists() else None
            online_ok=bool(dep and len(dep['validation_online'])==9 and all(r['task_success'] for r in dep['validation_online']))
            current=bool(dep and candidate and dep['model']['checkpoint_sha256']==candidate['model']['checkpoint_sha256'])
            dr_verified=set()
            for item in catalog():
                p=Path(item['run'])/'r2m_final_dr_execution.json'
                if item.get('acquisition_contract')!=active_execution()['contract'] or not p.exists():continue
                dr=read(p)
                if (dr.get('physics_task_clean') and dr.get('probe_completed') and dr.get('feedback_depth_uses_same_corrupted_exposure') and dr.get('camera_delay_randomization_implemented') and any(f.get('simulation_age_s',0)>0 and not f.get('stale',True) for f in dr.get('camera_transport',[]))):dr_verified.add(item['scene_family'])
            if current and online_ok and len(dr_verified)==9:
                immutable(Q/'FINAL_MODEL_AND_POLICY.json',dep);final_holdouts(dep)
            else:state('TECHNICAL_FINAL_FREEZE_GATE_NOT_MET',quality_episodes=n,latest_model_calibrated=current,nine_scene_full_online_success=online_ok,verified_delayed_RGBD_scenes=sorted(dr_verified),reason='Do not open Test or invent final success; inspect calibration and actual execution failures')
            refresh_report();return
        # Concrete new physics, not old failed tasks renamed as new samples.
        rows=design(dict(train=2,validation=1,calibration=0,test=0,confirmation=0),{'train':4000000+round_index*20,'validation':5000000+round_index*20})
        registration=Q/'rolling_batches'/f'{round_index:04d}.json';immutable(registration,dict(rows=rows,targeted_B_and_heavyP=True,new_protocol=REV))
        progress=0
        for row in sorted(rows,key=lambda r:(('S6','S2','S4','S5','S1','S3','S7','S8','S9').index(r['scene']),r['index'],r['split'])):
            state('actual prioritized repaired-protocol collection',round_index=round_index,scene=row['scene'],quality_episodes=n)
            if execute(row) is not None:progress+=1
        round_index+=1;write(Q/'ROLLING_STATE.json',dict(round_index=round_index,last_fit_n=last_fit_n,quality_episodes_last_review=n))
        if not progress:
            state('TECHNICALLY_BLOCKED_ALL_BRANCHES_REQUIRE_SOURCE_REPAIR',local_fault_records=str(Q/'branches'),no_unchanged_retry=True);return

if __name__=='__main__':
    try:run()
    except BaseException as exc:
        boundary=str(exc)=='PAUSED_AT_JOB_BOUNDARY'
        write(Q/'PIPELINE_FAILURE.json',dict(utc=queue.now(),error=repr(exc),controlled_boundary=boundary,research_complete=False,raw_data_preserved=True))
        state('PAUSED_AT_SAFE_TASK_BOUNDARY' if boundary else 'TECHNICAL_PIPELINE_EXIT',error=repr(exc),physical_worker_not_interrupted=boundary)
        raise
