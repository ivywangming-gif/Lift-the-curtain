"""Owner-directed Core V1 recovery; reuse the original queue, ledger and Kit lock.

Actual recorded videos -> paired gate diagnostics -> independent passage
references/topology physics -> causal model training. Never relabel old trials.
"""
import argparse,copy,fcntl,os,subprocess,sys,time
from pathlib import Path
import numpy as np
from run_sim5090_core_research import ROOT,BASE,OUT,REP,queue,preflight
from run_sim5090_v1 import read,write,sha

REQUEST=Path('/home/ivy/.codex/attachments/0ad8c112-1e94-48d3-87a5-894cfedbaddd/Pasted text.txt')
STATE=OUT/'RECOVERY_V2_CHECKPOINT.json'
GATE='CORE_EVIDENCE_GATES_V2'

def progress(status,**kw):
    write(STATE,dict(status=status,pid=os.getpid(),heartbeat_utc=queue.now(),research_complete=False,**kw))

def videos(specs=None):
    # Each is a complete separate recorded episode; no new physics is run.
    specs=specs or [
        ('ordinary_core_v1_core_draw003_rgbdv2_BI_B_WALL_NOWALL_reference_right_s7362','01_original_cloth_speed_failure'),
        ('ordinary_core_v1r4_heavy350_reference_right','02_original_heavy350_complete_pass'),
        ('ordinary_core_v1_core_draw005_rgbdv2_BI_B_WALL_04CM_probe_s7362','03_original_wall4_hand_gate')]
    for episode,name in specs:
        source=BASE/'ordinary_skills_queue'/episode;target=OUT/'videos'/f'{name}.mp4'
        if target.with_suffix('.json').exists()and target.exists()and read(target.with_suffix('.json')).get('mp4_sha256')==sha(target):continue
        if target.exists():raise RuntimeError('PRESERVE_UNVERIFIED_VIDEO:'+str(target))
        with queue.queue_lock():
            ledger=read(BASE/'budget_ledger.json');event_id='CORE_VIDEO_'+name
            if not any(e.get('event_id')==event_id for e in ledger['events']):
                last=ledger['events'][-1];event=copy.deepcopy(last)
                event.update(version=last['version']+1,event_id=event_id,utc=queue.now(),additional_native_invocations=1,new_total_native_invocations=last['new_total_native_invocations']+1,additional_training_updates=0,reason='Owner explicitly requests synchronized original robot/cloth diagnostic replay; no new physics',authorization=str(REQUEST),queue_family='core_recovery_video')
                ledger['events'].append(event);write(BASE/'budget_ledger.json',ledger)
        with np.load(source/'native_states.npz',allow_pickle=False)as d:end=float(d['time'][-1])
        progress('RENDERING_RECORDED_STATES',episode=episode,output=str(target))
        queue.resources();log=OUT/(name+'_render.log')
        command=[sys.executable,'-u',str(ROOT/'scripts/round4070_g/render_sim5090_falcon_skills.py'),'--source',str(source),'--output',str(target),'--start-s','0','--end-s',str(end),'--wall-limit-s','1500']
        with log.open('a')as handle:subprocess.run(command,cwd=ROOT,env=queue.runtime_environment(),stdout=handle,stderr=subprocess.STDOUT,check=True,timeout=1650)
        assert read(target.with_suffix('.json'))['status']=='VERIFIED'
    index=[]
    for p in sorted((OUT/'videos').glob('*.mp4')):
        if p.with_suffix('.json').exists():index.append(dict(path=str(p),**read(p.with_suffix('.json'))))
    write(REP/'RECOVERY_VIDEO_INDEX.json',dict(videos=index,original_frames_only=True,no_model_control=True))

def retire_surplus():
    marker=OUT/'RECOVERY_SURPLUS_RETIRED.json'
    if marker.exists():return
    if not queue.kit_available():raise RuntimeError('WAIT_FOR_NATIVE_BOUNDARY')
    with queue.queue_lock():
        p=BASE/'ORDINARY_SKILLS_CHECKPOINT.json';cp=read(p)
        if cp.get('current_job'):raise RuntimeError('WAIT_FOR_NATIVE_BOUNDARY')
        catalog=read(OUT/'job_catalog_v1.json');disposed={r['id']for r in cp['completed']};ids=[]
        for item in catalog['jobs']:
            if item['id']not in disposed and item['id'].startswith('ordinary_core_v1_core_draw'):
                if Path(item['run']).exists():raise RuntimeError('CANNOT_RETIRE_STARTED_TASK:'+item['id'])
                item['cancelled_before_native']=True;ids.append(item['id'])
                cp['completed'].append(dict(id=item['id'],status='CANCELLED_BEFORE_NATIVE',native_physics_steps=0,native_charged=False,utc=queue.now(),reason='Owner pauses surplus negative-only acquisition; evidence-based recovery priority.'))
        cp.update(status='PAUSED_AT_JOB_BOUNDARY',remaining_jobs=[]);write(p,cp);write(OUT/'job_catalog_v1.json',catalog);write(marker,dict(ids=ids,budget_reset=False,request_sha256=sha(REQUEST)))

def pair(original,tag,diagnostic=False):
    catalog=read(OUT/'job_catalog_v1.json')['jobs'];item=copy.deepcopy(next(x for x in catalog if x['id']==original))
    old=read(queue.versions()[-1]);job=copy.deepcopy(next(x for x in old['jobs']if x['id']==original))
    name='ordinary_core_recovery_v2_'+tag;p=read(job['standing_protocol']);p.update(core_gate_revision=GATE,core_navigation_revision='PRECONTACT_RGBD_MAP_V1')
    if diagnostic:p['core_speed_diagnostic_tail_s']=2.
    pp=OUT/'protocols'/f'{name}.json';write(pp,p);job.update(id=name,standing_protocol=str(pp))
    item.update(id=name,protocol=str(pp),run=str(BASE/'ordinary_skills_queue'/name),repaired_from_original_id=original,gate_revision=GATE)
    if diagnostic:item['role']='diagnostic'
    return job,item

def asset(sid,family,split,mass=.25,width=1.28,role='probe',seed=7364):
    source=ROOT/'research/round4070_comprehensive_traversability/bimanual_v1_assets/scene_specs'/f'{sid}.json'
    a=copy.deepcopy(read(source));s=a['scene_config'];s['core_protocol_asset']=True
    ref=read(OUT/'configs/pilot250_BI_B_WALL_NOWALL.json');g=s['geometry']
    if s.get('sheets'):
        low=min(x['center_y_m']-x['width_m']/2 for x in s['sheets']);high=max(x['center_y_m']+x['width_m']/2 for x in s['sheets'])
        scale=width/(high-low);center=(low+high)/2
        for sheet in s['sheets']:
            sheet['width_m']*=scale;sheet['center_y_m']=(sheet['center_y_m']-center)*scale+g.get('center_y_m',0.)
    g.update(width_m=width,height_m=ref['scene_config']['geometry']['height_m'],bottom_z_m=ref['scene_config']['geometry']['bottom_z_m'],center_x_m=.72)
    s['physics'].update(density_kg_m3=mass/s['physics']['thickness_m'],damping=.055,static_friction=.48,dynamic_friction=.384)
    # Keep the original sheets/topology. Their authored attributes are retained,
    # not silently replaced by a plain cloth for proxy families.
    if s.get('wall'):s['wall']['width_m']=width
    s.pop('physical_config_id',None);s.pop('bimanual_metadata',None)
    cfgid=queue.digest(s)[:16];s['physical_config_id']=a['physical_config_id']=cfgid
    a['core_material']=dict(areal_mass_kg_m2=mass,width_m=width,nominal_total_sheet_mass_kg=mass*width*g['height_m'],actual_native_mass_requires_readback=True)
    a['core_provenance']=dict(parent_scene_id=sid,parent_sha256=sha(source),matched_family=family,split=split,historical_physics_status_not_inherited=True)
    # A mass/width change is a different immutable physical asset even inside
    # one deliberately matched Train family. Never overwrite a registered path.
    path=OUT/'configs'/f'{family}_{sid}_{cfgid}.json'
    if path.exists() and read(path)!=a:raise ValueError('RECOVERY_ASSET_CONFLICT:'+str(path))
    if not path.exists():write(path,a)
    base=read(OUT/'prepared_jobs_v1.json')['jobs'][0];p=read(OUT/'protocols/ordinary_core_v1r2_pilot250_BI_B_WALL_NOWALL_reference_left.json')
    p.update(core_gate_revision=GATE,core_role='probe'if role=='probe'else'reference_pass',core_rgbd_approach=True,core_dock_stand_off_m=.425,passage_side='center'if role=='probe'else role.split('_')[1],core_navigation_revision='PRECONTACT_RGBD_MAP_V1')
    name=f'ordinary_core_recovery_v2_{family}_{sid}_{role}_s{seed}';pp=OUT/'protocols'/f'{name}.json';write(pp,p)
    job=copy.deepcopy(base);job.update(id=name,scene_config=str(path),standing_protocol=str(pp),cloth_stand_off_m=1.1,episode_s=175.,seed=seed,side='right'if role=='probe'else role.split('_')[1])
    item=dict(id=name,name=family,path=str(path),scene_id=sid,physical_config_id=cfgid,matched_family=family,split=split,seed=seed,role=role,protocol=str(pp),run=str(BASE/'ordinary_skills_queue'/name),acquisition_contract='MATCHED_ALL_RGBD_V2',gate_revision=GATE,common_initial_replay=True,mid_contact_restore=False)
    return job,item

def register_phase(name,pairs):
    marker=OUT/(name+'_registration.json')
    if marker.exists():return read(marker)
    for job,item in pairs:preflight(job)
    m=queue.register([j for j,_ in pairs],'Core V1 recovery '+name+': measured gate diagnosis, independent positive references, matched topology/wall response. No low-level training.',repair_reason='Owner-authorized gate audit V2: software hand speed and cloth node-speed alerts become diagnostics; retain native motor, finite state, structural attachments, penetration and stability stops.',rolling=True)
    catalog=read(OUT/'job_catalog_v1.json');catalog['jobs'] += [i for _,i in pairs];write(OUT/'job_catalog_v1.json',catalog)
    result=dict(manifest=m['manifest_path'],ids=[j['id']for j,_ in pairs]);write(marker,result);return result

def diagnostics():
    return register_phase('recovery_v2_diagnostics',[
        pair('ordinary_core_v1_core_draw003_rgbdv2_BI_B_WALL_NOWALL_reference_right_s7362','cloth_speed_tail2s',True),
        pair('ordinary_core_v1_core_draw005_rgbdv2_BI_B_WALL_04CM_probe_s7362','wall4_hand_gate_pair')])

def references():
    return register_phase('recovery_v2_references',[
        pair('ordinary_core_v1_core_draw003_rgbdv2_BI_B_WALL_NOWALL_reference_right_s7362','draw003_right_reference'),
        pair('ordinary_core_v1_core_draw002_rgbdv2_BI_B_WALL_NOWALL_reference_left_s7362_navmap1','draw002_left_reference'),
        asset('BI_A01_BASIC_CLOTH','recovery_heavy_val_001','validation',.35,1.28,'reference_right'),
        asset('BI_B_WALL_NOWALL','recovery_matched_train_001','train',.252,1.28,'reference_right'),
        asset('BI_B_WALL_NOWALL','recovery_normal_val_002','validation',.27,1.36,'reference_right'),
        asset('BI_B_WALL_NOWALL','recovery_normal_cal_001','calibration',.255,1.32,'reference_right'),
        asset('BI_B_WALL_NOWALL','recovery_normal_test_001','test',.265,1.34,'reference_right'),
        *[asset(s,'recovery_matched_train_001','train',.252,1.28)for s in ['BI_B_WALL_NOWALL','BI_B_WALL_02CM','BI_B_WALL_04CM','BI_B_WALL_06CM','BI_C_LEFT_BOTTOM_CORNER','BI_C_RIGHT_BOTTOM_CORNER','BI_C_THREE_MISSING_BOTTOM_LEFT','BI_C_THREE_MISSING_BOTTOM_RIGHT','BI_C_FOUR_CORNERS','BI_F_TOP_RAIL']],
        asset('BI_B_WALL_NOWALL','recovery_matched_train_001','train',.35,1.28,'reference_left')])

def run_phase(registration):
    from sim5090_core_pipeline import ingest
    ids=set(registration['ids'])
    while ids-{r['id']for r in read(BASE/'ORDINARY_SKILLS_CHECKPOINT.json')['completed']}:
        progress('RUNNING_PHYSICS',manifest=registration['manifest'])
        queue.run_queue(registration['manifest'],recover=True,max_jobs=1)
        live=read(BASE/'ORDINARY_SKILLS_CHECKPOINT.json');ingest()
        if live['status']in('PREFLIGHT_STOP_NO_NATIVE_CHARGE','GLOBAL_RESOURCE_STOP','ZERO_STEP_CIRCUIT_BREAKER'):raise RuntimeError(live['status'])
        if live.get('boundary_stop_requested'):
            progress('PAUSED_AT_JOB_BOUNDARY',reason='Requested coordinator stop; all raw steps preserved. Resume this same entry.');raise SystemExit(0)
        maybe_fit()
        milestone_videos()
        from sim5090_core_recovery_report import report
        report()

def milestone_videos():
    """Render a new result once; never simulate again to manufacture footage."""
    audit=read(OUT/'run_audit_v1.json')['jobs'];specs=[]
    for row in audit:
        if not row['id'].startswith('ordinary_core_recovery_v2_'):continue
        if row['status']=='NOT_RUN' or row['split']in('test','confirmation'):continue
        r=read(Path(row['run'])/'ordinary_skill_result.json')
        clean=not(r.get('physical_error')or r.get('technical_error')or r.get('failures'))
        if row['id'].endswith('wall4_hand_gate_pair'):
            specs.append((row['id'],'04_repaired_wall4_probe_actual'))
        if clean and row['role'].startswith('reference') and r.get('acceptance',{}).get('passage'):
            # Keep the first new independent positive reference as a milestone.
            specs.append((row['id'],'05_new_independent_passage'));break
    for sid,name in [('BI_B_WALL_02CM','06_repaired_wall2_probe_actual'),('BI_B_WALL_06CM','07_repaired_wall6_probe_actual'),('BI_C_FOUR_CORNERS','08_four_corner_probe_actual')]:
        row=next((r for r in audit if r['id'].startswith('ordinary_core_recovery_v2_')and r['scene_id']==sid and r['status']not in('NOT_RUN','CANCELLED_BEFORE_NATIVE')and r['split']=='train'),None)
        if row:specs.append((row['id'],name))
    # A completed filename always retains its original source episode.
    specs=[s for s in specs if not(OUT/'videos'/(s[1]+'.json')).exists()]
    if specs:videos(specs)

def maybe_fit():
    """Do not wait for every topology before fitting supported class data."""
    marker=OUT/'RECOVERY_FORMAL_FIT_TRIGGER.json'
    if marker.exists():return
    cohort=read(OUT/'cohort_v1.json');rows=[e for e in cohort['episodes']if e.get('formal_eligible')]
    if not all(len({e['matched_family']for e in rows if e['split']==s and 1 in e['labels'].values()})>=2 for s in ('train','validation')):return
    command=['systemd-run','--user','--unit=sim5090-core-supported-fit','--collect','--property=WorkingDirectory='+str(ROOT),'--property=MemoryMax=12G','--setenv=OPENBLAS_NUM_THREADS=1','--setenv=OMP_NUM_THREADS=1','--setenv=PYTHONPATH=.:scripts/round4070_g',sys.executable,'-u',str(ROOT/'scripts/round4070_g/train_sim5090_core.py')]
    subprocess.run(command,check=True,cwd=ROOT,timeout=20)
    write(marker,dict(utc=queue.now(),cohort_at_trigger_sha256=sha(OUT/'cohort_v1.json'),unit='sim5090-core-supported-fit',purpose='First five-seed class-supported comparison; CPU training while single-Kit physics continues. Cal/Test never select weights. No final generalization claim.'))

def evaluate_supported_fit():
    state=read(OUT/'training_status.json')
    if state.get('status')!='COMPLETED':return
    from evaluate_sim5090_core import evaluate
    # Evaluator uses exactly this fit's frozen Cal/Test, not a mutable cohort.
    # It explicitly waits if that original frozen version lacked either class.
    result=evaluate(OUT/'training'/state['cohort_sha256'])
    write(OUT/'evaluation_status.json',result)

def rolling_positive_expansion():
    """Persistent P-first draws with finite branch retries and no B-only fallback."""
    from sim5090_core_pipeline import ingest
    path=OUT/'RECOVERY_DRAW_REGISTRY.json'
    while True:
        registry=read(path)if path.exists()else dict(draws=[])
        draw=len(registry['draws'])+1
        # Actual material/geometry changes, not new initial seeds as fake families.
        split=['train','validation','calibration','test','confirmation'][((draw-1)//2)%5]
        rng=np.random.default_rng(50909200+draw);mass=float(rng.uniform(.21,.30));width=float(rng.uniform(1.25,1.55))
        family=f'recovery_roll_{draw:03d}_{split}'
        audit=read(OUT/'run_audit_v1.json')['jobs']
        candidates=['BI_B_WALL_NOWALL','BI_C_LEFT_BOTTOM_CORNER','BI_C_RIGHT_BOTTOM_CORNER','BI_C_THREE_MISSING_BOTTOM_LEFT','BI_C_THREE_MISSING_BOTTOM_RIGHT','BI_C_FOUR_CORNERS','BI_F_TOP_RAIL','BI_E_PVC_INDEPENDENT_PROXY','BI_E_OPEN_MESH_PROXY']
        isolated=set()
        for sid in candidates:
            recent=[r for r in audit if r['id'].startswith('ordinary_core_recovery_v2_')and r['scene_id']==sid and r['role']=='reference_right'and r['status']not in('NOT_RUN','CANCELLED_BEFORE_NATIVE')and r['split']not in('test','confirmation')][-2:]
            if len(recent)==2 and all(r['status']=='TECHNICALLY_BLOCKED'for r in recent)and recent[0].get('technical_reason')==recent[1].get('technical_reason'):isolated.add(sid)
        cohort=read(OUT/'cohort_v1.json')
        p_families={role:len({e['matched_family']for e in cohort['episodes']if e.get('formal_eligible')and e['split']==role and 1 in e['labels'].values()})for role in ('train','validation','calibration','test')}
        # First repair missing P coverage; then expand actual topologies/proxies.
        # Never fill the total with only ordinary cloth or repeated 6 cm walls.
        options=[s for s in candidates if s not in isolated]
        if not options:progress('TECHNICALLY_BLOCKED',reason='All implemented P-candidate families isolated after repeated technical faults. No B-only fallback.');return
        sid=('BI_B_WALL_NOWALL'if min(p_families.values())<2 and'BI_B_WALL_NOWALL'in options else options[(draw-1)%len(options)])
        pairs=[asset(sid,family,split,mass,width,'reference_right',7364),asset(sid,family,split,mass,width,'reference_left',7365),asset(sid,family,split,mass,width,'probe',7364)]
        reg=register_phase(f'recovery_roll_{draw:03d}',pairs)
        registry['draws'].append(dict(draw=draw,family=family,split=split,scene_id=sid,mass_kg_m2=mass,width_m=width,isolated_scenes=sorted(isolated),registration=reg,registered_utc=queue.now()));write(path,registry)
        run_phase(reg);ingest()
        # Reuse a frozen formal fit until a genuinely new analysis version is
        # requested; do not retrain all models after every single extra episode.
        if read(OUT/'training_status.json').get('status')!='COMPLETED':
            progress('TRAINING_FORMAL_IF_SUPPORTED')
            subprocess.run([sys.executable,str(ROOT/'scripts/round4070_g/train_sim5090_core.py')],cwd=ROOT,check=True,timeout=15000)
        evaluate_supported_fit()

def run():
    hold=OUT/'ALIGNMENT_AUDIT_HOLD_V3.json'
    if hold.exists() and not read(hold).get('old_protocol_resume_allowed',False):
        raise RuntimeError('OLD_PROTOCOL_HELD_FOR_BIMANUAL_ALIGNMENT: use the versioned alignment entry; preserve this queue')
    with(OUT/'core_recovery.lock').open('a+')as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        retire_surplus();videos();d=diagnostics();run_phase(d)
        from sim5090_core_pipeline import ingest
        ingest();milestone_videos()
        trial=BASE/'ordinary_skills_queue/ordinary_core_recovery_v2_cloth_speed_tail2s';r=read(trial/'ordinary_skill_result.json')
        # Full reference continuation requires an actual bounded diagnostic,
        # not the mere fact that the speed-only stop was removed.
        from audit_sim5090_core_gates import chunks
        samples=chunks(trial/'cloth_guard_200hz');tail=samples['time_s']>=samples['time_s'][-1]-.25
        valid=(r.get('physical_error')=='CORE_BOUNDED_SPEED_DIAGNOSTIC_ENDED_NOT_A_LABEL'and np.max(samples['stretch'])<3 and np.max(samples['drift_top_m'])<.02 and np.isfinite(samples['speed_mps']).all())
        write(REP/'BOUNDED_CLOTH_CONTINUATION_V2.json',dict(valid_for_reference_retry=bool(valid),actual_steps=r['native_steps'],physical_error=r.get('physical_error'),peak_speed_mps=float(np.max(samples['speed_mps'])),last_250ms_speed_max_mps=float(np.max(samples['speed_mps'][tail])),max_stretch=float(np.max(samples['stretch'])),max_attachment_drift_m=float(np.max(samples['drift_top_m'])),no_supervised_label=True,source_sha256=sha(trial/'ordinary_skill_result.json')))
        if not valid:progress('TECHNICALLY_BLOCKED',reason='Bounded cloth continuation did not retain structural validity; do not blindly retry full references');return
        reg=references();run_phase(reg)
        ingest();progress('TRAINING_LEGAL_TRAIN_RESPONSE')
        subprocess.run([sys.executable,str(ROOT/'scripts/round4070_g/train_sim5090_core.py'),'--response-smoke','--response-output-name','response_recovery_v2'],cwd=ROOT,check=True,timeout=1800)
        progress('TRAINING_FORMAL_IF_SUPPORTED')
        subprocess.run([sys.executable,str(ROOT/'scripts/round4070_g/train_sim5090_core.py')],cwd=ROOT,check=True,timeout=15000)
        evaluate_supported_fit()
        progress('ROLLING_POSITIVE_PRIORITY',training_status=read(OUT/'training_status.json'),remaining_research='R3 requires real branching and independent risk calibration; no negative-only fallback')
        rolling_positive_expansion()

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--videos',action='store_true');p.add_argument('--run',action='store_true');a=p.parse_args()
    if a.videos:videos()
    if a.run:run()
