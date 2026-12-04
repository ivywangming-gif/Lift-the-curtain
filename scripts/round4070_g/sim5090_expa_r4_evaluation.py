"""Freeze own Experiment A fits and schedule denominator-preserving comparisons."""
import copy,subprocess,sys,time,os
from pathlib import Path
from collections import Counter
from run_sim5090_core_v4_experiment_a import A,BASE,ROOT,REV,METHODS,read,write,sha,immutable,execute,queue,task_id
from run_sim5090_core_v4_online import controller_spec
D=A/'continuation_r4'


def rail_isolation():
    """Two different controls follow the immobile1N full-scene diagnostic.

    These standalone no-robot invocations have a separate actual ledger; they
    never masquerade as robot episodes in the historical queue checkpoint.
    """
    cat=read(A/'CATALOG.json')['jobs']
    source=next(i for i in cat if i.get('reference_variant')=='rail_force')
    for mode in('rail_only','attached_cloth','attached_cloth_cameras_v2','attached_cloth_cameras_v3','attached_cloth_extension_v4','attached_with_jambs_v4','attached_jamb_clearance_v4'):
        out=D/'rail_isolation'/mode;result=out/'result.json';attempt=out/'ATTEMPT.json'
        if result.exists()or attempt.exists():continue
        if mode in('attached_with_jambs_v4','attached_jamb_clearance_v4')and not(D/'rail_isolation/attached_cloth_extension_v4/result.json').exists():
            write(D/'RAIL_ISOLATION_LOCAL_CIRCUIT.json',dict(reason='Repaired camera-enabled cloth diagnostic did not initialize; no repeated same fault',remaining_jamb_controls='NOT_RUN'))
            break
        out.mkdir(parents=True,exist_ok=True)
        event='EXPA_R4_RAIL_ISOLATION_'+mode
        with queue.queue_lock():
            queue.resources();ledger=read(BASE/'budget_ledger.json')
            e=copy.deepcopy(ledger['events'][-1]);e.update(version=e['version']+1,event_id=event,utc=queue.now(),
                additional_native_invocations=1,new_total_native_invocations=e['new_total_native_invocations']+1,
                additional_training_updates=0,queue_family='experiment_a_standalone_rail_isolation',
                reason='Different paired mechanism controls: original rail-only versus same rail with original cloth;1N pulse, no robot',
                actual_ledger=str(attempt),authorization='Owner current Experiment A continuation request')
            ledger['events'].append(e);write(BASE/'budget_ledger.json',ledger)
            cmd=[sys.executable,'-u','scripts/round4070_g/diagnose_sim5090_expa_rail.py','--headless','--scene-config',source['scene_config'],'--mode',mode,'--output',str(out)]
            with(out/'native.log').open('w')as log:
                process=subprocess.Popen(cmd,cwd=ROOT,env=queue.runtime_environment(),stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                write(attempt,dict(id=event,pid=process.pid,utc=queue.now(),argv=cmd,source_sha256=sha(ROOT/'scripts/round4070_g/diagnose_sim5090_expa_rail.py'),status='RUNNING'))
                start=time.monotonic()
                try:
                    while process.poll()is None:
                        queue.resources()
                        if time.monotonic()-start>240:raise TimeoutError('BOUNDED_RAIL_ISOLATION_TIMEOUT')
                        time.sleep(1)
                except BaseException:
                    import signal
                    os.killpg(process.pid,signal.SIGTERM);process.wait(timeout=15);raise
            record=read(attempt);record.update(exit_code=process.returncode,status='COMPLETED'if result.exists()and process.returncode==0 else'TECHNICAL_FAILURE_NO_IDENTICAL_RETRY')
            if result.exists():record.update(native_physics_steps=read(result)['native_physics_steps'])
            write(attempt,record)
    paths=[D/'rail_isolation'/m/'result.json'for m in('attached_cloth_extension_v4','attached_with_jambs_v4','attached_jamb_clearance_v4')]
    if all(p.exists()for p in paths):
        a,b,c=map(read,paths)
        if a['mobility_observed']and not b['mobility_observed']and c['mobility_observed']and all(not r['failure']for r in(a,b,c)):
            immutable(D/'RAIL_CLEARANCE_VERIFIED.json',dict(schema='EXPA_R4_RAIL_JAMB_CLEARANCE_V1',
                diagnostic_sources=[dict(path=str(p),sha256=sha(p))for p in paths],
                static_jambs_height_old_m=2.1,new_m=2.0,rail_bottom_m=2.016,
                no_wall_collision_disabled=True,material_calibrated=False))


def freeze():
    out=D/'COMPARISON_FREEZE.json'
    if out.exists():return read(out)
    pp=D/'LATEST_TRAINING.json'if(D/'LATEST_TRAINING.json').exists()else A/'LATEST_TRAINING.json'
    pointer=read(pp);td=Path(pointer['output']);manifest=read(td/'frozen_training_manifest.json');results=read(td/'results.json')
    rule=D/'confound_audit/RULE_SELECTION.json'
    if not rule.exists():return None
    if results['test_calibration_confirmation_histories_opened']:raise ValueError('HOLDOUT_OPENED_DURING_MODEL_SELECTION')
    for f in results['selected']:
        if sha(f['checkpoint'])!=f['checkpoint_sha256']:raise ValueError('OWN_MODEL_CHECKPOINT_CHANGED')
    p=dict(schema='EXPA_R4_OWN_MODELS_COMPARISON_FREEZE_V1',training_dir=str(td),
        manifest_sha256=sha(td/'frozen_training_manifest.json'),results_sha256=sha(td/'results.json'),cohort_sha256=manifest['cohort_sha256'],
        rules_path=str(rule),rules_sha256=sha(rule),seed=50900,
        seed_choice='Predeclared initialization50900 for first live common panel; all5 initialized fits retained',
        methods=METHODS,early_pass_enabled=False,stage='A1_OWN_EXPERIMENT_A_MODELS_DEVELOPMENT_NOT_RISK_CERTIFIED',
        all_methods_same_actuator_budget_guard=True,old_protocol_transfer_explicit=True,
        test_selection=False,metrics='All planned methods remain in denominator; distinguish fallback, safety, no-decision and execution failure')
    immutable(out,p);return p


def identity(frozen):
    td=Path(frozen['training_dir']);return td,td/'frozen_training_manifest.json',td/'results.json',read(td/'frozen_training_manifest.json'),read(td/'results.json')


def online_pair(source,method,frozen):
    cp=read(BASE/'ORDINARY_SKILLS_CHECKPOINT.json');jobs={j['id']:j for j in cp['manifest_jobs']}
    job=copy.deepcopy(jobs[source['id']]);item=copy.deepcopy(source);p=read(source['protocol'])
    p.update(core_role='probe',expa_reference_response_revision='EXPA_R4_EARLY_REFERENCE_HOLD_V1')
    # A short independent label check is never a short common online budget.
    p['advance_budget_s']=1.25 if frozen.get('reference_variant')=='short'else 35.
    actual='R2'if method=='R3'else method.removesuffix('_FIXED');kind='FIXED_BUDGET'if method.endswith('_FIXED')else actual
    spec=controller_spec(method,kind,actual,identity(frozen));spec.update(
        model_implementation='EXPA_V2_FROZEN_IMPLEMENTATION',status='EXPA_R4_OWN_MODELS_A1_UNCALIBRATED',
        decision_source_schema='EXPERIMENT_A_V1',experiment_a_phase='A1')
    if method in('E1','E2'):
        rule=read(frozen['rules_path'])['selected'][method]
        spec.update(rule_settings=rule['settings'],window_s=rule['window_s'],rule_selection_revision='EXPA_R4_TRAIN_VALIDATION_RULES_V1',
            rule_selection_path=frozen['rules_path'],rule_selection_sha256=frozen['rules_sha256'])
    if frozen.get('sequential_policy_path') and method in read(frozen['sequential_policy_path'])['selected']:
        spec.update(sequential_policy_revision='EXPA_R4_A2_V1',sequential_policy_path=frozen['sequential_policy_path'],
            sequential_policy_sha256=frozen['sequential_policy_sha256'],R3_value_path=str(D/'R3_TRAIN_ONLY_VALUE.json'),
            experiment_a_phase='A2',status='INDEPENDENT_CALIBRATION_SELECTED_NOT_RISK_CERTIFIED')
    p['core_online_controller']=spec
    tag=queue.digest(dict(source=source['id'],method=method,freeze=frozen,spec=spec))[:16]
    task='expa_r4_own_'+source['scene_family']+'_'+method.replace('-','_')+'_'+tag
    path=D/'protocols'/(task+'.json');immutable(path,p);job.update(id=task,standing_protocol=str(path))
    item.update(id=task,protocol=str(path),run=str(BASE/'ordinary_skills_queue'/task),role='online',method=method,
        recovery_capture_policy=None,online_comparison_revision='EXPA_R4_OWN_COMMON_PANEL_V1'if not frozen.get('sequential_policy_path')else'EXPA_R4_A2_PANEL_V1',
        source_independent_reference=source['id'],source_checkpoint_sha256=spec.get('checkpoint_sha256'),
        initialization_adapter='EXPA_R4_SHARED_CONTROLLED_INITIALIZATION_AND_REFERENCE_HOLD_V1',
        classification_history_eligible=False,formal_eligible=False)
    return job,item


def run_gap_panel(max_tasks=4):
    from report_sim5090_experiment_a import report,method_metrics
    frozen=freeze()
    if frozen is None:return []
    trial_rows=report();cat=read(A/'CATALOG.json')['jobs'];byid={i['id']:i for i in cat};done={r['id']:r for r in read(BASE/'ORDINARY_SKILLS_CHECKPOINT.json')['completed']}
    proofs={e['id']:e for e in read(A/'REFERENCE_EVIDENCE.json')['references']if e['label']>=0}
    pairs=[]
    # Round robin P/B first: difficulties are not reserved for R2 alone.
    for f in('S1','S6','S2','S5','S3','S4','S7','S8','S9'):
        if f=='S9':
            cat=[i for i in cat if i['scene_family']!='S9'or read(i['scene_config'])['scene_config']['topology'].get('rail_jamb_height_m')==2.]
        sources=[i for i in cat if i['scene_family']==f and i['role']=='reference'and i['id']in proofs
            and i['split']=='train'and not i.get('independent_short_label_check')]
        if not sources:
            # A separate clean short B proof may validate the physical config;
            # cloned shared full-budget exploration is still not that short run.
            configs={byid[k]['physical_config_id']for k in proofs if byid[k]['scene_family']==f and byid[k]['split']=='train'}
            sources=[i for i in cat if i['scene_family']==f and i['role']=='reference'and i['physical_config_id']in configs
                and i['split']=='train'and not i.get('independent_short_label_check')]
        if not sources:continue
        source=sources[0]
        for method in METHODS:pairs.append(online_pair(source,method,frozen))
    # Method-major interleaving exposes every method to common P and B early.
    order=['Causal-TCN','R1','R2','E1','E2','MLP-S','MLP-H','R2-M','R2-P','R1_FIXED','R2_FIXED']
    pairs.sort(key=lambda x:(order.index(x[1]['method']),('S1','S6','S2','S5','S3','S4','S7','S8','S9').index(x[1]['scene_family'])))
    write(D/'OWN_METHOD_SCENE_PLANNED.json',dict(utc=queue.now(),planned=len(pairs),
        tasks=[dict(id=i['id'],method=i['method'],scene=i['scene_family'],physical_config_id=i['physical_config_id'],
            status=done.get(i['id'],{}).get('status','NOT_RUN'),run=i['run'])for j,i in pairs],
        no_missing_decision_excluded_from_denominator=True))
    current=read(BASE/'ORDINARY_SKILLS_CHECKPOINT.json').get('current_job')
    completed=0;rows=[]
    for job,item in pairs:
        old=done.get(item['id']);faults=[done[x['id']]for x in cat if x.get('online_comparison_revision')=='EXPA_R4_OWN_COMMON_PANEL_V1'
            and x['physical_config_id']==item['physical_config_id']and x['id']in done]
        reasons=Counter(r.get('reason')for r in faults if r['status']in('TASK_INCOMPLETE','PHYSICAL_PROTECTION_STOP','TECHNICAL_FAILURE'))
        fused=any(n>=2 for n in reasons.values())
        rows.append(dict(id=item['id'],scene=item['scene_family'],method=item['method'],physical_config_id=item['physical_config_id'],
            status=old.get('status')if old else'RUNNING'if item['id']==current else'LOCAL_CONFIG_FUSED'if fused else'NOT_RUN',reason=old.get('reason')if old else None,
            checkpoint_sha256=item.get('source_checkpoint_sha256'),run=item['run']))
        if old or fused or completed>=max_tasks:continue
        execute('r4_own_panel_'+queue.digest(item['id'])[:16],[(job,item)]);completed+=1
        done={r['id']:r for r in read(BASE/'ORDINARY_SKILLS_CHECKPOINT.json')['completed']};cat=read(A/'CATALOG.json')['jobs']
        rows[-1].update(status=done[item['id']]['status'],reason=done[item['id']].get('reason'))
    write(D/'OWN_METHOD_SCENE_MATRIX.json',dict(utc=queue.now(),planned=len(rows),attempted=sum(r['id']in done or r['id']==current for r in rows),
        scope_planned=len(METHODS)*9,missing_reference_tasks=len(METHODS)*sum(not any(r['scene']==f for r in rows)for f in('S1','S2','S3','S4','S5','S6','S7','S8','S9')),
        completed=sum(done.get(r['id'],{}).get('status')=='COMPLETED'for r in rows),matrix=rows,
        missing_scene_reference=[f for f in('S1','S2','S3','S4','S5','S6','S7','S8','S9')if not any(r['scene']==f for r in rows)],
        latest_training_weights_used=True,all_failures_in_denominator=True,risk_certified=False))
    trial_rows=report();own_ids={i['id']for j,i in pairs}
    actual=[r for r in trial_rows if r['id']in own_ids and r['actual_native_launched']and r['status']!='RUNNING']
    write(D/'OWN_PANEL_ACTUAL_METRICS.json',dict(utc=queue.now(),cohort='Frozen own-model A1 panel only, never pooled with historical controllers',
        methods=[dict(method=m,planned_scenes=9,**method_metrics([r for r in actual if r['method']==m]))for m in METHODS],
        per_scene=[dict(method=m,scene_family=f,**method_metrics([r for r in actual if r['method']==m and r['scene_family']==f]))for m in METHODS for f in('S1','S2','S3','S4','S5','S6','S7','S8','S9')]))
    return [i['id']for j,i in pairs if i['id']not in done]


def run_a2_panel(max_tasks=2):
    """Execute only after independent calibration and own new-reference fits."""
    p=D/'A2_POLICY_FREEZE.json'
    if not p.exists():return []
    from report_sim5090_experiment_a import report
    policy=read(p);frozen=dict(policy['models'],sequential_policy_path=str(p),sequential_policy_sha256=sha(p))
    report();cat=read(A/'CATALOG.json')['jobs'];done={r['id']:r for r in read(BASE/'ORDINARY_SKILLS_CHECKPOINT.json')['completed']}
    evidence={e['id']:e for e in read(A/'REFERENCE_EVIDENCE.json')['references']if e['label']>=0}
    methods=METHODS+['R3'];pairs=[]
    for split in('train','test','confirmation'):
        for family in('S1','S6','S2','S5','S3','S4','S7','S8','S9'):
            source=next((i for i in cat if i['id']in evidence and i['split']==split and i['scene_family']==family and i['role']=='reference'),None)
            if source is None:continue
            pairs.extend(online_pair(source,m,frozen)for m in methods)
    count=0;rows=[]
    for j,i in pairs:
        faults=Counter(r.get('reason')for x in cat if x.get('online_comparison_revision')=='EXPA_R4_A2_PANEL_V1'and x['physical_config_id']==i['physical_config_id']
            and (r:=done.get(x['id']))and r['status']in('TASK_INCOMPLETE','TECHNICAL_FAILURE','PHYSICAL_PROTECTION_STOP'))
        fused=any(n>=2 for n in faults.values())
        if i['id']not in done and count<max_tasks and not fused:
            execute('r4_a2_'+queue.digest(i['id'])[:16],[(j,i)]);count+=1
            done={r['id']:r for r in read(BASE/'ORDINARY_SKILLS_CHECKPOINT.json')['completed']};cat=read(A/'CATALOG.json')['jobs']
        r=done.get(i['id'],{});rows.append(dict(id=i['id'],method=i['method'],scene=i['scene_family'],split=i['split'],
            status=r.get('status','LOCAL_CONFIG_FUSED'if fused else'NOT_RUN'),reason=r.get('reason'),run=i['run']))
    write(D/'A2_METHOD_SCENE_MATRIX.json',dict(utc=queue.now(),planned=len(rows),actual=sum(r['id']in done for r in rows),matrix=rows,
        policy_sha256=sha(p),R3_train_only_value=True,E1_E2_early_PASS_disabled_RESPONSIVE_remains_CONTINUE=True))
    return [r['id']for r in rows if r['status']=='NOT_RUN']


def pvc_video():
    """One requested existing real success, rendered only at an idle Kit boundary."""
    out=A/'videos/05_r4_latest_pvc_actual_success.mp4';proof=out.with_suffix('.json')
    if out.exists()and proof.exists()and read(proof).get('mp4_sha256')==sha(out):return read(proof)
    cat=read(A/'CATALOG.json')['jobs'];refs={e['id']:e for e in read(A/'REFERENCE_EVIDENCE.json')['references']if e['label']==1}
    source=next((i for i in cat if i['scene_family']=='S7'and i['id']in refs and i.get('recovery_capture_policy')=='EXPA_RECOVERY_STATIONARY_FULL_REFERENCE_V3'),None)
    if source is None:return dict(status='WAITING_FOR_TRUE_PVC_P_REFERENCE')
    run=Path(source['run'])
    import numpy as np
    with np.load(run/'native_states.npz',allow_pickle=False)as z:end=float(z['time'][-1])
    out.parent.mkdir(exist_ok=True);ledger_path=BASE/'budget_ledger.json';event='EXPA_R4_PVC_EXISTING_SUCCESS_RECORDED_VIDEO'
    with queue.queue_lock():
        ledger=read(ledger_path)
        if not any(e.get('event_id')==event for e in ledger['events']):
            e=copy.deepcopy(ledger['events'][-1]);e.update(version=e['version']+1,event_id=event,utc=queue.now(),additional_native_invocations=1,
                new_total_native_invocations=e['new_total_native_invocations']+1,additional_training_updates=0,queue_family='experiment_a_recorded_video',
                reason='Requested latest true PVC P, native state-only 1080p multiview; no physics simulation',authorization='Owner latest Experiment A continuation attachment')
            ledger['events'].append(e);write(ledger_path,ledger)
        queue.resources()
        cmd=[sys.executable,'-u','scripts/round4070_g/render_sim5090_falcon_skills.py','--source',str(run),'--start-s','20','--end-s',str(end),'--output',str(out),'--wall-limit-s','1500']
        write(D/'PVC_VIDEO_CHECKPOINT.json',dict(status='RENDERING_RECORDED_ACTUAL_STATES',source=source['id'],argv=cmd,physics_reexecuted=False))
        with(D/'pvc_video.log').open('a')as log:subprocess.run(cmd,cwd=ROOT,env=queue.runtime_environment(),stdout=log,stderr=subprocess.STDOUT,check=True,timeout=1650)
    r=read(proof)
    if r.get('mp4_sha256')!=sha(out):raise ValueError('VIDEO_VERIFICATION_REQUIRED')
    r.update(source_episode_id=source['id'],reference_label='P',physics_reexecuted=False,kind='OFFLINE_REPLAY_OF_ACTUAL_NATIVE_STATES')
    write(proof,r);write(D/'PVC_VIDEO_CHECKPOINT.json',dict(status='VERIFIED',video=str(out),proof=str(proof)));return r


def render_requested_evidence(max_videos=1):
    """Native saved-state evidence, preserving failed outcomes and causal trace."""
    cat=read(A/'CATALOG.json')['jobs'];cp=read(BASE/'ORDINARY_SKILLS_CHECKPOINT.json');done={r['id']:r for r in cp['completed']}
    requests=[]
    for family,name in(('S6','06_r4_tcn_wall6_actual_early_stop'),('S1','07_r4_tcn_free_actual_pass')):
        item=next((i for i in cat if i.get('online_comparison_revision')=='EXPA_R4_OWN_COMMON_PANEL_V1'and i['method']=='Causal-TCN'and i['scene_family']==family and i['id']in done),None)
        if item:requests.append((item,name,True))
    for family,name in(('S3','08_r4_barewall_return_actual_U'),('S4','09_r4_wall2_actual_protection_failure')):
        item=next((i for i in reversed(cat)if i['scene_family']==family and i['role']=='reference'and i['id']in done and Path(i['run'],'native_states.npz').exists()),None)
        if item:requests.append((item,name,False))
    count=0
    for item,name,online in requests:
        out=A/'videos'/(name+'.mp4');proof=out.with_suffix('.json');attempt=D/(name+'_RENDER_ATTEMPT.json')
        if out.exists()and proof.exists()and read(proof).get('mp4_sha256')==sha(out):continue
        if attempt.exists()or count>=max_videos:continue
        run=Path(item['run'])
        import numpy as np
        with np.load(run/'native_states.npz',allow_pickle=False)as z:end=float(z['time'][-1])
        cmd=[sys.executable,'-u','scripts/round4070_g/render_sim5090_falcon_skills.py','--source',str(run),
            '--start-s','20','--end-s',str(end),'--output',str(out),'--wall-limit-s','1500']
        if online:cmd+=['--online-diagnostic']
        with queue.queue_lock():
            queue.resources();ledger=read(BASE/'budget_ledger.json');e=copy.deepcopy(ledger['events'][-1])
            e.update(version=e['version']+1,event_id='EXPA_R4_RENDER_'+name,utc=queue.now(),additional_native_invocations=1,
                new_total_native_invocations=e['new_total_native_invocations']+1,additional_training_updates=0,
                queue_family='experiment_a_recorded_video',reason='Requested real saved-state multiview; zero new physics steps',
                authorization='Owner current Experiment A continuation request')
            ledger['events'].append(e);write(BASE/'budget_ledger.json',ledger)
            write(attempt,dict(status='RENDERING_ACTUAL_NATIVE_STATES',source=item['id'],actual_source_status=done[item['id']]['status'],argv=cmd))
            try:
                with(D/(name+'.log')).open('w')as log:subprocess.run(cmd,cwd=ROOT,env=queue.runtime_environment(),stdout=log,stderr=subprocess.STDOUT,timeout=1650,check=True)
                p=read(proof)
                if p.get('mp4_sha256')!=sha(out):raise ValueError('RENDER_HASH_VERIFICATION_REQUIRED')
                write(attempt,dict(status='VERIFIED',source=item['id'],actual_source_status=done[item['id']]['status'],video=str(out),proof=str(proof),physics_reexecuted=False))
            except (OSError,ValueError,subprocess.SubprocessError)as ex:
                write(attempt,dict(status='LOCAL_RENDER_FAILURE',source=item['id'],error=str(ex),physics_queue_continues=True))
        count+=1
