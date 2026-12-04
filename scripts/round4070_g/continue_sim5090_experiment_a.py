"""Dependency-driven continuation of the existing Experiment A queue.

Called under its coordinator lock. No old paused research queue is invoked,
and no Test/Confirmation history is opened. Every new Kit task is registered
with the preserved resource ledger before execution.
"""
from pathlib import Path
import copy,subprocess,sys
from run_sim5090_core_v4_experiment_a import A,BASE,ROOT,SCENES,METHODS,REV,pair,task_id,execute,plan,queue,read,write,sha,immutable,catalog,local_prerequisite_faults,LOCAL_VISUAL_PREREQUISITES
from report_sim5090_experiment_a import report


def state(status,**kwargs):
    write(A/'CONTINUATION_CHECKPOINT.json',dict(status=status,utc=queue.now(),research_complete=False,**kwargs))


def cpu(script,*args):
    queue.resources()
    with (A/'continuation_cpu.log').open('a')as log:
        subprocess.run([sys.executable,'-u',str(ROOT/'scripts/round4070_g'/script),*map(str,args)],
                       cwd=ROOT,env=queue.runtime_environment(),stdout=log,stderr=subprocess.STDOUT,check=True,timeout=3600)


def render_evidence(kind):
    # expand() already holds the coordinator lock. Invoke the same renderer
    # directly, rather than launching a second coordinator that would deadlock.
    from render_sim5090_experiment_a import render
    try:result=render(kind)
    except Exception as exc:result=dict(status='LOCAL_VIDEO_FAILURE_PHYSICS_CONTINUES',error=type(exc).__name__+': '+str(exc))
    write(A/('CONTINUATION_VIDEO_'+kind+'.json'),result)


def isolated(adapter='LEGACY_SVD'):
    cp=read(BASE/'ORDINARY_SKILLS_CHECKPOINT.json');done={r['id']:r for r in cp['completed']}
    cat=read(A/'CATALOG.json')['jobs'];faults={}
    for item in cat:
        if item['protocol_revision']!=REV:continue
        if item.get('initialization_adapter','LEGACY_SVD')!=adapter:continue
        row=done.get(item['id'],{})
        if row.get('status')not in('TECHNICAL_FAILURE','PHYSICAL_PROTECTION_STOP','TASK_INCOMPLETE','PREFLIGHT_FAILED'):continue
        key=(item['scene_id'],str(row.get('reason')))
        faults.setdefault(key,[]).append(item['id'])
    blocked={s for(s,r),ids in faults.items()if len(ids)>=2}
    blocked.update(f['scene_id']for f in local_prerequisite_faults(cp,[i for i in cat if i['protocol_revision']==REV])if f['initialization_adapter']==adapter)
    write(A/'LOCAL_BRANCH_ISOLATION.json',dict(initialization_adapter=adapter,rows=[dict(scene_id=s,reason=r,ids=ids,
        isolated=len(ids)>=2 or r in LOCAL_VISUAL_PREREQUISITES)for(s,r),ids in faults.items()],old_records_preserved=True))
    return blocked


def valid_references():
    cat=read(A/'CATALOG.json')['jobs'];evidence={r['id']:r for r in read(A/'REFERENCE_EVIDENCE.json')['references']}
    return [i for i in cat if i['role']=='reference'and i['protocol_revision']==REV and evidence.get(i['id'],{}).get('label',-1)>=0],evidence


def method_panel():
    """Compare exact registered reference inputs, including non-default widths."""
    valid,evidence=valid_references()
    if not valid:
        state('COMMON_METHOD_PANEL_WAITING_FOR_ANY_VALID_REFERENCE');return
    # One-class runs already measure false rejection and actual P execution.
    # They cannot establish balanced performance or risk, but need not wait
    # for an unrelated negative-reference fault to be repaired.
    support=sorted({evidence[i['id']]['label']for i in valid})
    write(A/'COMMON_METHOD_PANEL_CLASS_SUPPORT.json',dict(labels=support,
          one_class_diagnostic_only=support!=[0,1],formal_ranking=False,utc=queue.now()))
    selected={}
    full_captures=[i for i in read(A/'CATALOG.json')['jobs']if i['role']=='reference'
                   and i['protocol_revision']==REV and i.get('classification_history_eligible')is not False]
    for item in valid:
        # A shortened independent label check never shortens the methods'
        # common maximum budget. Clone its original full-budget registration.
        source=item if item.get('classification_history_eligible')is not False else next((i for i in full_captures if i['physical_config_id']==item['physical_config_id']
                    and i['physical_family']==item['physical_family']and i['seed']==item['seed']
                    and i.get('initialization_adapter')==item.get('initialization_adapter')),None)
        if source is not None:selected.setdefault(item['scene_family'],source)
    cp=read(BASE/'ORDINARY_SKILLS_CHECKPOINT.json');jobs={j['id']:j for j in cp['manifest_jobs']}
    for method in METHODS:
        for family,item in selected.items():
            if item['scene_id']in isolated(item.get('initialization_adapter','LEGACY_SVD')):continue
            existing=read(A/'CATALOG.json')['jobs']
            if any(i['role']=='online'and i.get('method')==method and i['physical_config_id']==item['physical_config_id']
                   and i['seed']==item['seed']and i['protocol_revision']==REV
                   and i.get('initialization_adapter')==item.get('initialization_adapter')for i in existing):continue
            from run_sim5090_core_v4_online import controller_spec,training_identity
            job=copy.deepcopy(jobs[item['id']]);new=copy.deepcopy(item)
            task=task_id(item['id']+'_compare_'+method.lower().replace('-','_'))
            protocol=read(item['protocol']);actual=method.removesuffix('_FIXED')
            protocol['core_role']='probe'
            spec=controller_spec(method,'FIXED_BUDGET'if method.endswith('_FIXED')else actual,actual,training_identity())
            spec.update(decision_source_schema='EXPERIMENT_A_V1',status='DEVELOPMENT_ONLINE_UNCALIBRATED',experiment_a_phase='A1')
            protocol['core_online_controller']=spec
            target=A/'protocols'/(task+'.json');immutable(target,protocol)
            job.update(id=task,standing_protocol=str(target))
            new.update(id=task,role='online',method=method,protocol=str(target),run=str(BASE/'ordinary_skills_queue'/task),matched_reference_id=item['id'])
            state('RUNNING_EXACT_CONFIG_COMMON_METHOD_PANEL',method=method,scene=family,reference=item['id'])
            execute('a1r5_exact_'+method.replace('-','_')+'_'+family,[(job,new)])
    render_evidence('comparisons')


def bounded_reference_checks():
    """Independent physical interaction evidence, never a model stop/label.

    A common 1s advance cap, followed by the original HOLD and return, is
    applied to both the no-wall control and all fixed-wall configurations.
    These shorter label-validation captures are excluded from the common
    full-budget training cohort; they may bind an independently audited
    geometry/interaction label to exactly the same physical configuration.
    """
    policy=dict(id='EXPA_REFERENCE_INTERACTION_CAP_1S_V1',advance_cap_s=1.,
        retain_original_hold_and_return=True,model_used=False,
        materials=['S1','S3','S4','S5','S6'],classification_history_eligible=False,
        reason='Full-budget independent wall references encountered conservative cloth-envelope uncertainty; validate bounded interaction and clean return without weakening protection or using online predictions as truth')
    immutable(A/'BOUNDED_REFERENCE_VALIDATION_POLICY_V1.json',policy)
    for family,sid,mass in SCENES:
        if family not in policy['materials']:continue
        job,item=pair(family,sid,mass,'REFERENCE')
        p=read(job['standing_protocol']);p.pop('core_online_controller',None)
        p.update(core_role='probe',advance_budget_s=policy['advance_cap_s'],
                 independent_reference_capture_policy=policy['id'])
        task=task_id(job['id']+'_bounded1s');pp=A/'protocols'/(task+'.json');immutable(pp,p)
        job.update(id=task,standing_protocol=str(pp))
        item.update(id=task,protocol=str(pp),run=str(BASE/'ordinary_skills_queue'/task),
                    reference_capture_policy=policy['id'],classification_history_eligible=False)
        state('RUNNING_MODEL_INDEPENDENT_BOUNDED_REFERENCE_VALIDATION',scene=family)
        execute('a1r5_bounded1s_'+family,[(job,item)])


def repaired_proxy_checks():
    adapter='ONBOARD_MASK_DEPTH_FRONTAL_CONSENSUS_V1'
    for family,sid,mass in SCENES:
        if family not in('S7','S8'):continue
        if sid in isolated(adapter):continue
        state('RUNNING_VERSIONED_FRAGMENTED_MASK_RGBD_REPAIR',scene=family,adapter=adapter)
        execute('a1r5_consensus_v1_'+family,[pair(family,sid,mass,method,adapter=adapter)for method in('REFERENCE','R2')])


def pvc_passage_time_recheck():
    """One targeted reference recheck, not a replay of the failed alignment."""
    items=read(A/'CATALOG.json')['jobs']
    source=next((i for i in items if i['scene_family']=='S7'and i['role']=='reference'
        and i.get('initialization_adapter')=='ONBOARD_MASK_DEPTH_FRONTAL_CONSENSUS_V1'
        and not i.get('postdecision_execution_revision')),None)
    if source is None:return
    result=read(Path(source['run'])/'ordinary_skill_result.json')
    if result.get('technical_error')!='FEEDBACK_LEG_TIME_BUDGET':return
    state('RUNNING_PVC_POSTPROBE_ROUTE_TIME_RECHECK',old_reference=source['id'],route_time_s=50.,
          exploration_protocol_changed=False,alignment_failure_not_retried=True)
    execute('a1r5_consensus_v1_S7_reference_route50s',[
        pair('S7','BI_E_PVC_INDEPENDENT_PROXY',.26,'REFERENCE',
             adapter='ONBOARD_MASK_DEPTH_FRONTAL_CONSENSUS_V1',passage_leg_s=50.)])


def free_response_controls(count=2):
    from sim5090_expa_registry import REVISION
    for k,x in enumerate((1.35,1.50)[:count]):
        outer=dict(family=f'expa_free_response_{k}',split='train',width_m=1.4,damping=.055,static_friction=.48)
        job,item=pair('S1','BI_B_WALL_NOWALL',.252,'REFERENCE',7800+k,outer,
                      scene_overrides={'geometry':{'center_x_m':x}},registry_revision=REVISION,
                      alignment_revision='EXPA_CONTROLLED_STATIONARY_ALIGNMENT_V2')
        protocol=read(job['standing_protocol']);protocol['core_role']='probe'
        protocol.update(core_authored_plane_revision='EXPA_AUTHORED_PLANE_FIXED_ROBOT_V1',
                        core_alignment_position_closure=False)
        task=task_id(job['id']+'_far_no_contact_control');pp=A/'protocols'/(task+'.json');immutable(pp,protocol)
        # The worker resets relative to its obstacle plane. Preserve the SAME
        # robot world location; moving the sheet must not move the robot too.
        job.update(id=task,standing_protocol=str(pp),cloth_stand_off_m=job['cloth_stand_off_m']+x-.72)
        item.update(id=task,protocol=str(pp),scene_family='S0_FAR_CONTROL',
                    outer_physical_family_id='expa_panel_matched_outer252',
                    role='free_response_control',method='NO_MODEL_CONTROL',run=str(BASE/'ordinary_skills_queue'/task))
        state('RUNNING_TRAIN_ONLY_FAR_NO_CONTACT_RESPONSE_CONTROL',plane_x_m=x)
        execute('a1r5_registryv2_stationaryv2_free_response_'+str(k),[(job,item)])


def train_if_supported():
    cohort=read(A/'COHORT_DEVELOPMENT.json');episodes=cohort['episodes']
    support={s:{str(y):len({e['physical_family']for e in episodes if e['split']==s and e['label']==y})for y in(0,1)}for s in('train','validation')}
    # Do not repeat the previous tiny, single-family ranking exercise.
    if any(support[s][str(y)]<2 for s in support for y in(0,1)):
        state('CLASSIFIER_WAITING_FOR_INDEPENDENT_TRAIN_VALIDATION_P_AND_B',support=support);return
    cohort.pop('utc',None);key=queue.digest(cohort)
    snapshots=A/'training_cohorts';snapshots.mkdir(exist_ok=True)
    snapshot=snapshots/(key+'.json')
    if not snapshot.exists():write(snapshot,cohort)
    dest=A/'training'/key
    if not(dest/'results.json').exists():
        state('ACTUAL_JOINT_CLASSIFICATION_RESPONSE_TRAINING',output=str(dest),support=support)
        cpu('train_sim5090_core_v4.py','--cohort',snapshot,'--output',dest,'--mode','exploratory','--epochs','12')
    write(A/'LATEST_TRAINING.json',dict(output=str(dest),cohort_sha256=sha(snapshot),results_sha256=sha(dest/'results.json'),scope='Experiment A own protocol only; five initializations; no Test/Confirmation; not risk calibrated'))


def expand():
    if (A/'SOURCE_ADAPTER_BOUNDARY_PENDING.json').exists():
        state('SOURCE_ADAPTER_REPAIR_AT_COMPLETED_PANEL_BOUNDARY');return
    # CHECKPOINT tracks the last child group, not the lifetime panel. A later
    # completed comparison must not erase the nine original disposed groups.
    done={r['id']for r in read(BASE/'ORDINARY_SKILLS_CHECKPOINT.json')['completed']}
    markers=[A/('a1r5_'+family+'_registration.json')for family,_,_ in SCENES]
    if not all(p.exists()and set(read(p)['ids'])<=done for p in markers):
        state('DEPENDENCY_NOT_MET_INITIAL_PANEL',missing=[str(p)for p in markers if not p.exists()or not set(read(p)['ids'])<=done]);return
    report()
    cat=read(A/'CATALOG.json')['jobs'];valid,evidence=valid_references()
    if not any(evidence[i['id']]['label']==1 for i in valid):
        state('NO_VALID_DIRECT_PASSAGE_REFERENCE_REQUIRES_TARGETED_TECHNICAL_REPAIR',references=[dict(id=i['id'],reason=evidence.get(i['id'],{}).get('reason'))for i in cat if i['role']=='reference'and i['protocol_revision']==REV]);return
    # Shared-history screen first. Online models remain the same frozen
    # seed50900 development fits throughout this common panel.
    cpu('evaluate_sim5090_experiment_a_prefixes.py')
    cpu('summarize_sim5090_experiment_a_prefixes.py')
    bounded_reference_checks()
    repaired_proxy_checks()
    pvc_passage_time_recheck()
    render_evidence('materials')
    method_panel()
    free_response_controls()
    # Diverse Train/Validation references, no frozen Test/Confirmation tasks.
    for k,outer in enumerate(plan()['families']):
        if outer['split']not in('train','validation'):continue
        for repeat,seed in enumerate(outer['seeds']):
            for sid in outer['conditions']:
                if sid in isolated():continue
                if sid=='BI_B_WALL_NOWALL':family='S2'if outer['mass_kg_m2']>.3 else'S1'
                else:family={'BI_B_WALL_02CM':'S4','BI_B_WALL_04CM':'S5','BI_B_WALL_06CM':'S6'}[sid]
                state('RUNNING_REGISTERED_INDEPENDENT_OUTER_FAMILY',family=outer['family'],scene_id=sid,seed=seed)
                execute(f'a2r5_outer{k:02d}_repeat{repeat}_{family}',[pair(family,sid,outer['mass_kg_m2'],'REFERENCE',seed,outer)])
            report()
            if repeat==0 and k in(3,6):train_if_supported()
    for family,sid,mass in SCENES:
        if family not in('S3','S7','S8','S9'):continue
        for k,width in enumerate((1.26,1.38,1.52)):
            adapter='ONBOARD_MASK_DEPTH_FRONTAL_CONSENSUS_V1'if family in('S7','S8')else None
            if sid in isolated(adapter or'LEGACY_SVD'):break
            outer=dict(family=f'expa_{family}_extra{k:02d}',split='train'if k<2 else'validation',width_m=width,damping=.05+k*.005,static_friction=.44+k*.04)
            for repeat in range(2):
                execute(f'a2r5_{family}_extra{k}_repeat{repeat}',[pair(family,sid,mass,'REFERENCE',7700+2*k+repeat,outer,adapter=adapter)])
    report();train_if_supported();method_panel();cpu('evaluate_sim5090_experiment_a_prefixes.py')
    cpu('summarize_sim5090_experiment_a_prefixes.py');cpu('plot_sim5090_experiment_a.py')
    cpu('plot_sim5090_expa_online_summary.py')
    state('IMPLEMENTED_DEVELOPMENT_QUEUE_DISPOSED_RESEARCH_NOT_COMPLETE',next='Inspect actual P/B support, technical failures and own-protocol five-seed fits; freeze episode-level Calibration before A2 early P and independent Test',test_confirmation_still_reserved=True,A2_early_P_implemented=False,R3_value_training_completed=False)
