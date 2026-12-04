"""Actual rolling recovery of the existing Experiment A, not a new campaign.

All registrations are appended to the old ledger. Per-config/adapter failures
are bounded; no completed ID is repeated. Test/Confirmation stay reserved.
"""
import argparse,copy,fcntl,os,subprocess,sys
from pathlib import Path
from collections import Counter
from run_sim5090_core_v4_experiment_a import A,V,BASE,ROOT,REV,SCENES,METHODS,pair,task_id,execute,queue,read,write,sha,immutable,plan
from report_sim5090_experiment_a import report,R,csvout
from sim5090_expa_registry import REVISION,validate_partitions
from continue_sim5090_experiment_a import free_response_controls
POLICY='EXPA_RECOVERY_STATIONARY_FULL_REFERENCE_V3'
ALIGN='EXPA_CONTROLLED_STATIONARY_ALIGNMENT_V2'


def state(stage,**extra):
    value=dict(utc=queue.now(),pid=os.getpid(),stage=stage,research_complete=False,**extra)
    write(A/'RECOVERY_V2_CHECKPOINT.json',value)
    with(A/'RECOVERY_V2_EVENTS.jsonl').open('a')as f:
        import json;f.write(json.dumps(value)+'\n')


def disposed():return {r['id']:r for r in read(BASE/'ORDINARY_SKILLS_CHECKPOINT.json')['completed']}


def bounded_pair(family,sid,mass,seed,outer,rail=False,label_only=False):
    override={'topology':dict(rail_viscous_damping_ns_m=2.,rail_resistance_force_limit_n=5.)}if rail else None
    visual='ONBOARD_MASK_DEPTH_FRONTAL_CONSENSUS_V1'if family in('S7','S8')else None
    job,item=pair(family,sid,mass,'REFERENCE',seed,outer,adapter=visual,passage_leg_s=50. if family=='S7'else None,
        registry_revision=REVISION,alignment_revision=ALIGN,scene_overrides=override)
    protocol=read(job['standing_protocol']);protocol.update(independent_reference_capture_policy=POLICY,core_acquisition_contract=POLICY)
    if label_only:protocol['advance_budget_s']=1.
    task=task_id(job['id']+('_label1s_v3_adapterbind'if label_only else'_full_v3_adapterbind'));pp=A/'protocols'/(task+'.json');immutable(pp,protocol)
    job.update(id=task,standing_protocol=str(pp));item.update(id=task,protocol=str(pp),run=str(BASE/'ordinary_skills_queue'/task),
        recovery_capture_policy=POLICY,classification_history_eligible=not label_only,
        independent_short_label_check=label_only,
        initialization_adapter=ALIGN+('_RGBD_MASK_CONSENSUS_V1'if visual else''),
        visible_plane_adapter=visual,
        capture_budget_s=protocol['advance_budget_s'],acquisition_contract=POLICY)
    return job,item


def local_fused(item):
    jobs=read(A/'CATALOG.json')['jobs'];done=disposed()
    rows=[done[x['id']]for x in jobs if x.get('recovery_capture_policy')==POLICY and x['physical_config_id']==item['physical_config_id']and x['id']in done]
    faults=[r for r in rows if r['status']in('TASK_INCOMPLETE','PHYSICAL_PROTECTION_STOP','TECHNICAL_FAILURE','PREFLIGHT_FAILED')]
    return any(n>=2 for n in Counter(str(r.get('reason'))for r in faults).values())


def collect():
    report();cohort=read(A/'COHORT_DEVELOPMENT.json');cat={i['id']:i for i in read(A/'CATALOG.json')['jobs']}
    cohort['episodes']=[e for e in cohort['episodes']if cat[e['episode_id']].get('recovery_capture_policy')==POLICY or e.get('is_free_response')]
    for e in cohort['episodes']:
        e['role']='model_independent_actual_full_bounded_reference'if not e.get('is_free_response')else'verified_train_no_contact_response'
        e['capture_policy']=POLICY;e['no_fabricated_completion']=True
    # A failed source stays failed/U in all original results. A separately
    # proven same-config label may supervise its strictly pre-guard prefix.
    # This is a derived development episode, never a clean full-run claim.
    from sim5090_core_v4_dataset import causal_history,load_chunks
    import numpy as np
    proofs=read(A/'REFERENCE_EVIDENCE.json')['references'];bound={}
    for p in proofs:
        i=cat[p['id']]
        if i.get('recovery_capture_policy')==POLICY and p['label']>=0:
            bound[(i['physical_family'],i['physical_config_id'])]=p
    present={e['episode_id']for e in cohort['episodes']}
    for i in cat.values():
        if i.get('recovery_capture_policy')!=POLICY or i.get('independent_short_label_check')or i['id']in present:continue
        proof=bound.get((i['physical_family'],i['physical_config_id']))
        run=Path(i['run']);rp=run/'ordinary_skill_result.json'
        if not proof or not rp.exists():continue
        r=read(rp)
        if r.get('physical_error')!='OUTER_ENVELOPE_INTERIOR_OVERLAP_UNKNOWN' or r.get('technical_error'):continue
        sample=read(run/'cloth_skill_result.json').get('failure_sample')or{}
        if sample.get('time_s')is None:continue
        try:h=causal_history(i,A/'guard_source_histories')
        except ValueError:continue
        _,raw,_=load_chunks(run,'legal_proprio_200hz');cut=min(h['cutoff_s'],float(sample['time_s'])-.2)
        check=raw['time']<=cut+1e-8
        if not np.all(raw['valid'][check]):continue
        with np.load(h['observations_path'],allow_pickle=False)as z:
            keep=z['timestamps']<=cut+1e-8
            if keep.sum()<10:continue
            content={k:z[k][keep]if k in('observations','timestamps','phase')else z[k].copy()for k in z.files}
        target=A/'safe_prefix_histories'/(i['id']+'_safe_prefix.npz');target.parent.mkdir(exist_ok=True)
        if target.exists():
            with np.load(target,allow_pickle=False)as z:
                if not all(np.array_equal(z[k],v)for k,v in content.items()):raise ValueError('DERIVED_PREFIX_IMMUTABLE')
        else:
            with target.open('xb')as f:np.savez_compressed(f,**content)
        h.update(observations_path=str(target),observations_sha256=sha(target),samples=int(keep.sum()),cutoff_s=float(content['timestamps'][-1]),
            cutoff_step=int(round(content['timestamps'][-1]/.005)),truncated_technical=True,probe_complete=False,
            source_original_result_sha256=sha(rp),original_raw_label='U',guard_exclusion_margin_s=.2)
        cohort['episodes'].append(dict(episode_id=i['id']+'_safe_prefix',split=i['split'],physical_config_id=i['physical_config_id'],
            physical_family=i['physical_family'],scene_id=i['scene_id'],label=proof['label'],history=h,
            label_evidence=dict(independent_reference_id=proof['id'],independent_label=proof['label'],evidence=proof,
                label_not_inferred_from_protection=True,original_failed_trial_unchanged=True),
            protocol_revision=REV,formal_eligible=False,capture_policy=POLICY,role='DERIVED_VALID_PRE_GUARD_PREFIX',no_fabricated_completion=True))
    cohort.update(schema='EXPERIMENT_A_RECOVERY_BOUNDED_CAUSAL_COHORT_V2',capture_policy=POLICY,
        masked_length_semantics='Only actually captured ADVANCE/HOLD frames; no padding counted as observations; failed references remain U',
        old_initialization_protocol_not_pooled=True)
    write(A/'RECOVERY_V2_COHORT.json',cohort);return cohort


def train_ready():
    cohort=collect();eps=cohort['episodes'];free=[e for e in eps if e.get('is_free_response')]
    if free and not(A/'normal_response_v2/manifest.json').exists():
        from train_sim5090_expa_v2 import load_histories,fit_normal_response,save_torch
        from sim5090_expa_v2_models import response_layout,REGIONS
        c=copy.deepcopy(cohort);c['episodes']=free;data,names,groups=load_histories(c,A/'RECOVERY_V2_COHORT.json','exploratory')
        layout=response_layout(names,groups);fields=[i for r in REGIONS for i in layout[r]]
        fitted=fit_normal_response(data,names,groups,fields)
        if fitted is not None:
            dest=A/'normal_response_v2';dest.mkdir(exist_ok=True);save_torch(dest/'normal_response.pt',fitted)
            write(dest/'manifest.json',dict(status='ACTUALLY_FITTED_TRAIN_ONLY_RIDGE_RESPONSE_MODEL',source_episode_ids=fitted['source_episode_ids'],
                 checkpoint_sha256=sha(dest/'normal_response.pt'),not_classifier_training=True,independent_evaluation_pending=True))
            state('NORMAL_RESPONSE_MODEL_ACTUALLY_FITTED',episodes=len(free))
    support={s:{str(y):len({e['physical_family']for e in eps if e['split']==s and e['label']==y})for y in(0,1)}for s in('train','validation')}
    if any(support[s][str(y)]<2 for s in support for y in(0,1)):
        state('CLASSIFIER_WAITING_FOR_REAL_INDEPENDENT_P_B_SUPPORT',support=support);return
    cohort.pop('utc',None);key=queue.digest(cohort);snap=A/'training_cohorts'/(key+'.json');immutable(snap,cohort);dest=A/'training'/key
    if not(dest/'results.json').exists():
        state('ACTUAL_EXPERIMENT_A_FIVE_INIT_JOINT_TRAINING',support=support,output=str(dest));queue.resources()
        with(A/'recovery_training_v2.log').open('a')as log:
            subprocess.run([sys.executable,'-u','scripts/round4070_g/train_sim5090_expa_v2.py','--cohort',str(snap),'--output',str(dest),'--mode','exploratory','--epochs','12'],
                cwd=ROOT,env=queue.runtime_environment(),stdout=log,stderr=subprocess.STDOUT,check=True,timeout=7200)
    write(A/'LATEST_TRAINING.json',dict(output=str(dest),cohort_sha256=sha(snap),results_sha256=sha(dest/'results.json'),
        own_experiment_a_protocol=True,capture_policy=POLICY,five_initializations=True,formal_risk_calibration=False))


def missing_panel(matrix_only=False):
    # Exact old configurations, new explicit stationary initialization adapter.
    # Do not replay previously disposed comparisons. Record migration rather
    # than pooling a changed initialization as identical formal evaluation.
    cat=read(A/'CATALOG.json')['jobs'];done=disposed();evidence=read(A/'REFERENCE_EVIDENCE.json')['references']
    valid={e['id']:e for e in evidence if e.get('label',-1)>=0}
    matrix=[]
    for family in ('S1','S2','S5','S6','S7','S8','S9'):
        source=next((i for i in cat if i['scene_family']==family and i['id']in valid and i['role']=='reference'),None)
        if source is None:continue
        for method in METHODS:
            hits=[i for i in cat if i['physical_config_id']==source['physical_config_id']and i['method']==method and i['role']=='online'and i['protocol_revision']==REV]
            matrix.append(dict(scene=family,physical_config_id=source['physical_config_id'],method=method,
                attempted=any(i['id']in done for i in hits),ids=';'.join(i['id']for i in hits),label=valid[source['id']]['label']))
    csvout(R/'MISSING_METHOD_CONFIG_MATRIX_V2.csv',matrix)
    if matrix_only:return matrix
    # S5 and PVC require their new repair/reference to pass first. S6 has an
    # independently established B and safe R2 return; all never-run methods
    # receive the same new precontact adapter and full common action budget.
    from run_sim5090_core_v4_online import controller_spec,training_identity
    cp=read(BASE/'ORDINARY_SKILLS_CHECKPOINT.json');jobs={j['id']:j for j in cp['manifest_jobs']}
    source=next(i for i in cat if i['scene_family']=='S6'and i['role']=='reference'and i.get('classification_history_eligible')is not False and i['protocol_revision']==REV)
    failures=sum(done.get(i['id'],{}).get('status')in('TECHNICAL_FAILURE','PHYSICAL_PROTECTION_STOP','TASK_INCOMPLETE')
        for i in cat if i.get('initialization_adapter')==ALIGN and i['scene_family']=='S6'and i['role']=='online')
    for row in matrix:
        if row['scene']!='S6':continue
        method=row['method'];task=task_id(source['id']+'_recoveryv2_'+method.replace('-','_'))
        if task in disposed():continue
        if failures>=2:
            state('COMMON_B_PANEL_LOCAL_CONFIG_FUSED',physical_config_id=source['physical_config_id'],remaining_methods=[r['method']for r in matrix if r['scene']=='S6'and not r['attempted']]);break
        job=copy.deepcopy(jobs[source['id']]);item=copy.deepcopy(source);p=read(source['protocol'])
        p.update(core_role='probe',core_controlled_stationary_alignment_revision=ALIGN,core_geometry_audit_v1=True)
        actual=method.removesuffix('_FIXED');spec=controller_spec(method,'FIXED_BUDGET'if method.endswith('_FIXED')else actual,actual,training_identity())
        spec.update(decision_source_schema='EXPERIMENT_A_V1',status='DEVELOPMENT_ONLINE_UNCALIBRATED',experiment_a_phase='A1');p['core_online_controller']=spec
        pp=A/'protocols'/(task+'.json');immutable(pp,p);job.update(id=task,standing_protocol=str(pp));item.update(id=task,role='online',method=method,protocol=str(pp),run=str(BASE/'ordinary_skills_queue'/task),initialization_adapter=ALIGN)
        state('ACTUAL_COMMON_B_MISSING_COMPARISON',method=method,physical_config_id=item['physical_config_id']);execute('recoveryv2_B6_'+method.replace('-','_'),[(job,item)])
        r=disposed().get(task,{});failures+=r.get('status')in('TECHNICAL_FAILURE','PHYSICAL_PROTECTION_STOP','TASK_INCOMPLETE')


def pvc_panel(source,job):
    report();e=next((e for e in read(A/'REFERENCE_EVIDENCE.json')['references']if e['id']==source['id']),{})
    if e.get('label')!=1:
        state('PVC_METHODS_WAITING_FOR_ACTUAL_CLEAN_P_REFERENCE',reference=source['id'],reason=e.get('reason'));return
    from run_sim5090_core_v4_online import controller_spec,training_identity
    failures=0
    for method in METHODS:
        task=task_id(source['id']+'_online_'+method.replace('-','_'));old=disposed().get(task)
        if old:
            failures+=old['status']in('PHYSICAL_PROTECTION_STOP','TECHNICAL_FAILURE','TASK_INCOMPLETE');continue
        if failures>=2:
            state('PVC_LOCAL_ADAPTER_CONFIG_FUSED_OTHER_REFERENCE_FAMILIES_CONTINUE',reference=source['id']);break
        p=read(source['protocol']);actual=method.removesuffix('_FIXED')
        spec=controller_spec(method,'FIXED_BUDGET'if method.endswith('_FIXED')else actual,actual,training_identity())
        spec.update(decision_source_schema='EXPERIMENT_A_V1',status='DEVELOPMENT_ONLINE_UNCALIBRATED',experiment_a_phase='A1')
        p.update(core_role='probe',core_online_controller=spec);pp=A/'protocols'/(task+'.json');immutable(pp,p)
        j=copy.deepcopy(job);i=copy.deepcopy(source);j.update(id=task,standing_protocol=str(pp));i.update(id=task,protocol=str(pp),
            run=str(BASE/'ordinary_skills_queue'/task),role='online',method=method,matched_reference_id=source['id'])
        state('ACTUAL_PVC_REPAIRED_COMMON_METHOD_PANEL',method=method,reference=source['id']);execute('recoveryv4_PVC_compare_'+method.replace('-','_'),[(j,i)])
        failures+=disposed().get(task,{}).get('status')in('PHYSICAL_PROTECTION_STOP','TECHNICAL_FAILURE','TASK_INCOMPLETE')


def main():
    with(V/'coordinator.lock').open('a+')as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if read(BASE/'ORDINARY_SKILLS_CHECKPOINT.json').get('boundary_stop_requested'):
            with queue.queue_lock():
                p=BASE/'ORDINARY_SKILLS_CHECKPOINT.json';c=read(p)
                if c.get('current_job')or c.get('worker_pid'):raise RuntimeError('RESUME_REQUIRES_COMPLETED_NATIVE_BOUNDARY')
                c.setdefault('boundary_resume_history',[]).append(dict(utc=queue.now(),prior_sha256=sha(p),reason='Load full-budget independent reference collection; active free-control worker completed without interruption'))
                c['boundary_stop_requested']=False;write(p,c)
        immutable(A/'RECOVERY_REFERENCE_CAPTURE_POLICY_V3.json',dict(id=POLICY,authorization='Owner current attachment, bounded simulation recovery and valid prefixes',
            advance_cap_s='ORIGINAL_FULL_BOUNDED_REFERENCE',same_for_all_materials=True,original_hold_retract_and_guards=True,no_model_stopping=True,
            independent_label_validation_cap_s=1.,valid_prefix_guard_exclusion_margin_s=.2,
            barewall_B_rule='Independent actual native fixed barrier spans registered walking channel, safe initialization and clean reference return; hand collision not required. Old U evidence unchanged.',
            purpose='Full reference histories plus explicit safe prefixes bound to independent same-config label evidence; short checks never classification episodes',test_confirmation_reserved=True,
            faults='Two identical reasons fuse only this physical config and adapter; no identical disposed ID retry',
            rail_proxy=dict(damping_ns_m=2.,max_force_n=5.,measured_material=False),planned_outer_families=plan()['families']))
        train_ready();free_response_controls(count=2);train_ready();missing_panel(matrix_only=True)
        # Independent PVC initialization repair can proceed before wall-family
        # expansion. Its true passage result must precede any method claims.
        pvc=next(s for s in SCENES if s[0]=='S7')
        j,i=bounded_pair(*pvc,7950,{})
        state('ACTUAL_PVC_STATIONARY_INITIALIZATION_REPAIR',task=i['id'])
        execute('recoveryv5_PVC_consensus_stationary_route50_reference',[(j,i)])
        pvc_panel(i,j)
        missing_panel()
        families=[f for f in plan()['families']if f['split']in('train','validation')]
        # Get both classes across independent Train/Validation families before
        # repeating seeds and filling the harder 2/4cm branches.
        ordered=families[:2]+families[4:6]+families[2:4]+families[6:]
        for f in ordered:
            for sid in ('BI_B_WALL_NOWALL','BI_B_WALL_06CM','BI_B_WALL_04CM','BI_B_WALL_02CM'):
                family=('S2'if f['mass_kg_m2']>.3 else'S1')if sid=='BI_B_WALL_NOWALL'else{'BI_B_WALL_06CM':'S6','BI_B_WALL_04CM':'S5','BI_B_WALL_02CM':'S4'}[sid]
                for seed in f['seeds']:
                    job,item=bounded_pair(family,sid,f['mass_kg_m2'],seed,f)
                    if local_fused(item):state('LOCAL_CONFIG_ISOLATED_OTHER_SCENES_CONTINUE',physical_config_id=item['physical_config_id']);break
                    state('ACTUAL_INDEPENDENT_MATCHED_REFERENCE',family=f['family'],scene=family,seed=seed)
                    execute('recoveryv2_'+f['family']+'_'+family+'_'+str(seed),[(job,item)])
                    result=disposed().get(item['id'],{})
                    if family in('S3','S4','S5','S6')and result.get('status')=='PHYSICAL_PROTECTION_STOP':
                        j,check=bounded_pair(family,sid,f['mass_kg_m2'],seed,f,label_only=True)
                        state('INDEPENDENT_SHORT_REFERENCE_LABEL_CHECK_NO_CLASSIFICATION_HISTORY',source=item['id'])
                        execute('recoveryv3_label_'+f['family']+'_'+family+'_'+str(seed),[(j,check)])
            train_ready()
            if f==ordered[3]:missing_panel()
        for family,sid,mass in SCENES:
            if family not in('S3','S7','S8','S9'):continue
            for k,width in enumerate((1.26,1.38,1.52)):
                outer=dict(family=f'expa_recovery_{family}_{k}',split='train'if k<2 else'validation',width_m=width,damping=.05+k*.005,static_friction=.44+k*.04)
                for repeat in range(2):
                    j,i=bounded_pair(family,sid,mass,7900+2*k+repeat,outer,rail=family=='S9')
                    if local_fused(i):break
                    state('ACTUAL_PARAMETERIZED_PROXY_REFERENCE',scene=family,width_m=width)
                    execute('recoveryv2_'+family+'_'+str(k)+'_'+str(repeat),[(j,i)])
            train_ready()
        train_ready();missing_panel();state('REGISTERED_RECOVERY_QUEUE_DISPOSED_NOT_RESEARCH_COMPLETE',next='Review new support and own fits; calibrated A2/R3 and independent Test/Confirmation still required')


if __name__=='__main__':
    try:main()
    except Exception as exc:
        state('COMMON_TECHNICAL_STOP_REQUIRES_FIX_NO_IDENTICAL_RETRY',error=type(exc).__name__+': '+str(exc));raise
