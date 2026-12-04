"""Gap-driven continuation; immutable old evidence and one native Kit worker.

Short, fixed-window diagnostics and full response-bounded references are kept
as separate acquisitions. Reserved families are never relabeled development.
"""
import copy,fcntl,json,os,sys,subprocess,threading,time
from pathlib import Path
from collections import Counter
from run_sim5090_core_v4_experiment_a import A,BASE,V,ROOT,REV,SCENES,METHODS,plan,pair,task_id,execute,immutable,read,write,sha,queue
from sim5090_expa_registry import REVISION
from recover_sim5090_experiment_a_v2 import ALIGN

D=A/'continuation_r4';POLICY='EXPA_R4_UNIFORM_REFERENCE_V1'


def state(status,**kw):
    D.mkdir(exist_ok=True)
    write(D/'CHECKPOINT.json',dict(status=status,utc=queue.now(),pid=os.getpid(),research_complete=False,**kw))


def heartbeat():
    while True:
        try:
            c=read(BASE/'ORDINARY_SKILLS_CHECKPOINT.json')
            write(D/'HEARTBEAT.json',dict(utc=queue.now(),coordinator_pid=os.getpid(),worker_pid=c.get('worker_pid'),
                current_job=c.get('current_job'),physics_steps=c.get('native_physics_steps'),queue_status=c.get('status')))
        except (OSError,ValueError):pass
        time.sleep(15)


def disposed():return {r['id']:r for r in read(BASE/'ORDINARY_SKILLS_CHECKPOINT.json')['completed']}


def build(family,sid,mass,seed,outer,mode='short'):
    visual='ONBOARD_MASK_DEPTH_FRONTAL_CONSENSUS_V1'if family in('S7','S8')else None
    override={'topology':dict(rail_viscous_damping_ns_m=2.,rail_resistance_force_limit_n=5.)}if family=='S9'else None
    if family=='S9'and mode=='full':override['topology']['rail_jamb_height_m']=2.
    if mode in('rail_force','free'):
        override=copy.deepcopy(override)or{}
        override['geometry']=dict(center_x_m=1.35)
    j,i=pair(family,sid,mass,'REFERENCE',seed,outer,adapter=visual,passage_leg_s=50. if family=='S7'else None,
        scene_overrides=override,registry_revision=REVISION,alignment_revision=ALIGN)
    p=read(j['standing_protocol']);p.update(independent_reference_capture_policy=POLICY,
        core_acquisition_contract=POLICY,expa_reference_response_revision='EXPA_R4_EARLY_REFERENCE_HOLD_V1')
    # Same cap and hold for all materials in the short acquisition. Full
    # histories retain the original cap, with earlier legal motor-response HOLD.
    if mode in('short','rail_force','free'):p.update(advance_budget_s=1.25,hold_s=.3)
    if mode in('free','rail_force'):
        p.update(core_authored_plane_revision='EXPA_AUTHORED_PLANE_FIXED_ROBOT_V1',core_authored_plane_x_m=1.35)
        j['cloth_stand_off_m']+=.63
    if mode=='free':p['core_role']='probe'
    if mode=='rail_force':p['expa_rail_mobility_diagnostic']='EXPA_R4_RAIL_FORCE_V1'
    task=task_id(j['id']+'_r4_'+mode+('_no_passage_v2'if mode=='free'else'')+('_rail_clear_v1'if family=='S9'and mode=='full'else''));pp=D/'protocols'/(task+'.json');pp.parent.mkdir(exist_ok=True);immutable(pp,p)
    j.update(id=task,standing_protocol=str(pp));i.update(id=task,protocol=str(pp),run=str(BASE/'ordinary_skills_queue'/task),
        recovery_capture_policy=POLICY,classification_history_eligible=mode not in('rail_force','free'),
        acquisition_contract=POLICY,reference_variant=mode,
        initialization_adapter=ALIGN+('_RGBD_MASK_CONSENSUS_V1'if visual else'')+'_R4_REFERENCE_HOLD_V1',
        physical_guard_limits_unchanged=True)
    if mode=='free':i['role']='free_response_control'
    if mode=='rail_force':i['role']='mechanism_diagnostic'
    return j,i


def task_matrix():
    tasks=[];families=plan()['families'];dev=[f for f in families if f['split']in('train','validation')]
    # A failed bare-wall branch gets a concrete earlier-target-stop revision,
    # not another identical full-budget collision attempt.
    bare=('S3','BI_A02_RIGID_BOARD',.252)
    for k,width in enumerate((1.26,1.38,1.52)):
        o=dict(family=f'expa_recovery_S3_{k}',split='train'if k<2 else'validation',width_m=width,damping=.05+k*.005,static_friction=.44+k*.04)
        for repeat in range(2):tasks.append(build(*bare,7900+2*k+repeat,o))
    for f in dev:
        for sid in ('BI_B_WALL_NOWALL','BI_B_WALL_06CM','BI_B_WALL_04CM','BI_B_WALL_02CM'):
            family=('S1'if f['mass_kg_m2']<=.3 else'S2')if sid.endswith('NOWALL')else{'BI_B_WALL_06CM':'S6','BI_B_WALL_04CM':'S5','BI_B_WALL_02CM':'S4'}[sid]
            for seed in f['seeds']:tasks.append(build(family,sid,f['mass_kg_m2'],seed,f))
    # One bounded independent lateral rail test before interpreting frontal
    # robot exploration. It never supplies a classifier observation or label.
    rail_outer=dict(family='expa_rail_force_diagnostic_train',split='train',width_m=1.42,damping=.055,static_friction=.48)
    tasks.insert(2,build('S9','BI_F_TOP_RAIL',.26,8120,rail_outer,'rail_force'))
    for k in range(4):
        o=dict(family=f'expa_r4_free_{k}',split='train',width_m=1.28+.07*k,damping=.048+.004*k,static_friction=.43+.025*k)
        tasks.append(build('S1'if k%2==0 else'S2','BI_B_WALL_NOWALL',.23 if k%2==0 else .36,8140+k,o,'free'))
        # Same far-away outer cloth, optional rear wall: both are no-contact
        # controls, not extra independent families or supervised B histories.
        tasks.append(build('S6','BI_B_WALL_06CM',.23 if k%2==0 else .36,8140+k,o,'free'))
    for f in dev:
        for sid in ('BI_B_WALL_NOWALL','BI_B_WALL_06CM','BI_B_WALL_04CM','BI_B_WALL_02CM'):
            family=('S1'if f['mass_kg_m2']<=.3 else'S2')if sid.endswith('NOWALL')else{'BI_B_WALL_06CM':'S6','BI_B_WALL_04CM':'S5','BI_B_WALL_02CM':'S4'}[sid]
            for seed in f['seeds']:tasks.append(build(family,sid,f['mass_kg_m2'],seed,f,'full'))
    for family,sid,mass in SCENES:
        if family not in('S7','S8','S9'):continue
        for k,width in enumerate((1.26,1.38,1.52)):
            o=dict(family=f'expa_recovery_{family}_{k}',split='train'if k<2 else'validation',width_m=width,damping=.05+k*.005,static_friction=.44+k*.04)
            for rep in range(2):tasks.append(build(family,sid,mass,7900+2*k+rep,o,'full'))
    for f in families:
        if f['split']not in('calibration','test','confirmation'):continue
        for sid in ('BI_B_WALL_NOWALL','BI_B_WALL_06CM','BI_B_WALL_04CM','BI_B_WALL_02CM'):
            family=('S1'if f['mass_kg_m2']<=.3 else'S2')if sid.endswith('NOWALL')else{'BI_B_WALL_06CM':'S6','BI_B_WALL_04CM':'S5','BI_B_WALL_02CM':'S4'}[sid]
            for seed in f['seeds']:
                tasks.append(build(family,sid,f['mass_kg_m2'],seed,f,'short'))
                tasks.append(build(family,sid,f['mass_kg_m2'],seed,f,'full'))
    return tasks


def isolated(item,tasks,done):
    faults=[done[x['id']]for _,x in tasks if x['id']in done and x['physical_config_id']==item['physical_config_id']
            and x['reference_variant']==item['reference_variant']and x['scene_family']==item['scene_family']]
    return any(n>=2 for n in Counter(r.get('reason')for r in faults if r['status']in('TECHNICAL_FAILURE','PHYSICAL_PROTECTION_STOP','TASK_INCOMPLETE','PREFLIGHT_FAILED')).values())


def refresh(tasks):
    done=disposed();rows=[]
    for j,i in tasks:
        r=done.get(i['id'],{});rows.append(dict(id=i['id'],scene=i['scene_family'],split=i['split'],physical_config_id=i['physical_config_id'],
            family=i['physical_family'],variant=i['reference_variant'],status=r.get('status','NOT_RUN'),reason=r.get('reason'),
            native_steps=r.get('native_physics_steps',0),run=i['run']))
    write(D/'TASK_MATRIX.json',dict(utc=queue.now(),planned=len(rows),actual=sum(r['native_steps']>0 for r in rows),
        statuses=dict(Counter(r['status']for r in rows)),tasks=rows,research_complete=False,
        unexecuted_reason='Reserved splits require a frozen comparison; locally fused configurations preserve all failed attempts'))
    return rows


def cohort(mode):
    from report_sim5090_experiment_a import report
    report();cat={i['id']:i for i in read(A/'CATALOG.json')['jobs']}
    c=read(A/'COHORT_DEVELOPMENT.json');c['episodes']=[e for e in c['episodes']if cat[e['episode_id']].get('recovery_capture_policy')==POLICY
        and cat[e['episode_id']].get('reference_variant')in(mode,'free')]
    c.update(schema='EXPA_R4_UNIFORM_REFERENCE_COHORT',capture_policy=POLICY,reference_variant=mode,
        acquisition_integrity_separate_from_label=True,future_length_not_an_input=True)
    for e in c['episodes']:
        e.update(acquisition_integrity='COMPLETE_NATIVE_RUN',reference_label_valid=e['label']>=0,
            reference_variant=cat[e['episode_id']]['reference_variant'])
    write(D/('COHORT_'+mode+'.json'),c);return c


def maybe_train():
    viable=[]
    for mode in('full','short'):
        c=copy.deepcopy(cohort(mode));c['episodes']=[e for e in c['episodes']if e['split']in('train','validation')]
        support={s:{str(y):len({e['physical_family']for e in c['episodes']if e['split']==s and e['label']==y})for y in(0,1)}for s in('train','validation')}
        if all(support[s][str(y)]>=2 for s in support for y in(0,1)):viable.append((mode,c,support))
    if not viable:return False
    mode,c,support=viable[0]
    # Short and full acquisitions are never pooled. The first independently
    # calibrated variant stays fixed even if a different variant later succeeds.
    if (D/'A2_MODEL_FREEZE.json').exists():return True
    labeled=sum(e['label']>=0 for e in c['episodes'])
    old=read(D/'LATEST_TRAINING.json')if(D/'LATEST_TRAINING.json').exists()else{}
    if old.get('reference_variant')==mode and labeled-old.get('labeled_histories',0)<12:return bool(old)
    if labeled<12:return False
    c.pop('utc',None);key=queue.digest(c);p=D/'cohorts'/(key+'.json');p.parent.mkdir(exist_ok=True);immutable(p,c);out=D/'training'/key
    state('TRAINING_ACTUAL_NEW_COMPLETE_REFERENCE_COHORT',support=support,labeled=labeled)
    if not(out/'results.json').exists():
        with(D/'training.log').open('a')as log:subprocess.run([sys.executable,'-u','scripts/round4070_g/train_sim5090_expa_v2.py','--cohort',str(p),'--output',str(out),'--mode','exploratory','--epochs','12'],cwd=ROOT,env=queue.runtime_environment(),stdout=log,stderr=subprocess.STDOUT,check=True,timeout=7200)
    write(D/'LATEST_TRAINING.json',dict(output=str(out),cohort_sha256=sha(p),results_sha256=sha(out/'results.json'),labeled_histories=labeled,
        reference_variant=mode,source='R4 complete physical runs only; variants never pooled',not_risk_certified=True));return True


def main():
    D.mkdir(exist_ok=True)
    with(V/'coordinator.lock').open('a+')as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        cp=read(BASE/'ORDINARY_SKILLS_CHECKPOINT.json')
        if cp.get('current_job')or cp.get('worker_pid'):raise RuntimeError('SINGLE_KIT_BOUNDARY_REQUIRED')
        if cp.get('boundary_stop_requested'):
            with queue.queue_lock():
                cp=read(BASE/'ORDINARY_SKILLS_CHECKPOINT.json')
                cp.setdefault('continuation_resume_events',[]).append(dict(utc=queue.now(),reason='Explicit continuation after graceful source-reload boundary; no failed task retried',coordinator='EXPA_R4'))
                cp.update(boundary_stop_requested=False,status='CONTINUATION_REGISTERING')
                write(BASE/'ORDINARY_SKILLS_CHECKPOINT.json',cp)
        immutable(D/'REGISTERED_SCOPE.json',dict(id=POLICY,authorization='/home/ivy/.codex/attachments/6878a787-a697-4bf9-bfb8-6bcf2ff60cdd/Pasted text.txt',
            short=dict(advance_s=1.25,hold_s=.3,all_materials_same=True),full='Original maximum budget; legal tracking increase >0.03rad persists40ms -> target HOLD, never a B label',
            original_physical_guards_unchanged=True,barewall_reference='Native fixed barrier covers registered channel plus clean existing return audit; no deliberate collision required',
            rules_and_models='Train/Validation selection only; old455 fits preserved',reserved_splits='collect/evaluate only after comparison freeze',
            no_fixed_native_call_stop=True,no_identical_id_retries=True))
        threading.Thread(target=heartbeat,daemon=True).start();tasks=task_matrix();refresh(tasks)
        from sim5090_expa_r4_evaluation import pvc_video,run_gap_panel,freeze,run_a2_panel,rail_isolation,render_requested_evidence
        from calibrate_sim5090_expa_r4 import calibrate
        freeze()
        state('RUNNING_BOUNDED_RAIL_ISOLATION',note='Two no-robot controls after failed full-scene force test; single Kit lock retained')
        rail_isolation()
        try:pvc_video()
        except (OSError,ValueError,subprocess.SubprocessError)as e:
            write(D/'PVC_VIDEO_ERROR.json',dict(utc=queue.now(),error=str(e),physics_queue_continues=True))
        render_requested_evidence(max_videos=1)
        state('RUNNING_OWN_FROZEN_MODEL_COMMON_PANEL')
        run_gap_panel(max_tasks=1)
        since_panel=0
        for job,item in tasks:
            rows=refresh(tasks);done=disposed()
            if item['id']in done or isolated(item,tasks,done):continue
            if item['scene_family']=='S9'and item['reference_variant']=='full'and not(D/'RAIL_CLEARANCE_VERIFIED.json').exists():continue
            if item['split']in('calibration','test','confirmation'):
                # Do not open reserved families until an implemented frozen
                # comparison artifact and complete two-class reference support
                # exist. Missing dependency is explicit, never invented data.
                required='COMPARISON_FREEZE.json'if item['split']=='calibration'else'A2_POLICY_FREEZE.json'
                if not(D/required).exists():continue
            state('RUNNING_ACTUAL_REFERENCE',task=item['id'],variant=item['reference_variant'],split=item['split'])
            execute('r4_'+queue.digest(item['id'])[:16],[(job,item)])
            refresh(tasks);cohort(item['reference_variant']if item['reference_variant']in('short','full')else'full')
            # Substantial family/batch changes, not65 fits per new history.
            if item['reference_variant']in('full','short'):maybe_train()
            since_panel+=1
            if since_panel>=8:
                run_gap_panel(max_tasks=4);render_requested_evidence(max_videos=1);since_panel=0
            if item['split']=='calibration':
                calibrate();run_a2_panel(max_tasks=2)
        refresh(tasks);maybe_train()
        # Drain newly executable common comparisons, rather than mistaking the
        # end of a reference batch for the end of the research.
        while True:
            before=len(disposed());run_gap_panel(max_tasks=8);calibrate();run_a2_panel(max_tasks=4);render_requested_evidence(max_videos=1)
            if len(disposed())==before:break
        pending=[r for r in refresh(tasks)if r['status']=='NOT_RUN']
        state('WAITING_FOR_VALID_DATA'if not(D/'LATEST_TRAINING.json').exists()else'QUEUE_EMPTY_RESEARCH_INCOMPLETE',
            remaining=len(pending),dependencies=['Clean B return support','Frozen common comparison','Calibration/A2','R3 value evaluation','Independent Test/Confirmation'],
            note='No executable task left in implemented scope; failed branches retained, no identical retry or research-complete claim')


if __name__=='__main__':
    try:main()
    except Exception as e:
        if str(e)=='PAUSED_AT_JOB_BOUNDARY':
            state('PAUSED_AT_REQUESTED_SOURCE_RELOAD_BOUNDARY',note='Native task finished normally; explicit graceful reload request, not a physical/technical fault')
            sys.exit(0)
        state('TECHNICALLY_BLOCKED',error=type(e).__name__+': '+str(e),no_identical_retry=True);raise
