"""Owner-authorized core research, reusing the existing single-Kit queue/ledger.
No nudge policy or low-level PPO is resumed. Every new job has a fresh ID.
"""
from pathlib import Path
import argparse,copy,hashlib,json,subprocess,sys,time,os,fcntl
import numpy as np
from run_sim5090_v1 import ROOT,read,write,sha
import run_sim5090_ordinary_skills_queue as queue
BASE=queue.OUT
OUT=BASE.parent/'sim5090_core_v1'
REP=ROOT/'research/round4070_comprehensive_traversability/sim5090_core_v1'
HERE=ROOT/'scripts/round4070_g'


def prepare():
    OUT.mkdir(parents=True,exist_ok=True);REP.mkdir(parents=True,exist_ok=True)
    if (OUT/'job_catalog_v1.json').exists():
        raise RuntimeError('CORE_ALREADY_PREPARED: preserve the existing catalog, raw runs and budgets; use --run to resume')
    request=Path('/home/ivy/.codex/attachments/ec1cc6a4-8f5d-4623-b377-f6df402da31a/Pasted text.txt')
    from sim5090_falcon_foundation import ArmKinematics
    from scipy.spatial.transform import Rotation
    initial=read(BASE/'standing_native_tip_initial_v65.json');bank=read(BASE/'foundation_reference_bank_v2.json')
    kin=ArmKinematics(bank['urdf']);joints=dict(zip(initial['joint_names'],initial['q']))
    root=np.asarray(initial['root_state']);r=Rotation.from_quat(root[[4,5,6,3]]).as_matrix()
    ankles=[float((r@kin.pose(s+'_ankle_roll_link',joints)[:3,3]+root[:3])[2])for s in ('left','right')]
    bottom=float(np.mean(ankles))
    if not .025<bottom<.25:raise ValueError('ACTUAL_ANKLE_HEIGHT_NOT_PLAUSIBLE:'+str(ankles))
    authorization=dict(schema='CORE_V1_OWNER_AUTHORIZATION',request_path=str(request),request_sha256=sha(request),recorded_utc=queue.now(),scope='Core traversability; frozen FALCON; bounded standing probe, .4s HOLD, independent direct passage references; causal proprioception only; no nudge PPO',old_evidence_preserved=True,ankle_height_derivation=dict(ankle_world_z_m=ankles,bottom_m=bottom,root_state_source_sha256=sha(BASE/'standing_native_tip_initial_v65.json'),method='Recorded initial pose + URDF FK; construction/audit only'),resource_limits=dict(gpu_mib=24576,rss_mib=36864,available_ram_mib_min=4096,disk_gib_min=80),legacy_budget_reset=False)
    if not (OUT/'authorization.json').exists():write(OUT/'authorization.json',authorization)
    # Initial paired family has identical material, mesh, init, seed and reference.
    configs=[]
    for family,areal,width in [('pilot250',.250,1.2),('heavy350',.350,1.2)]:
        ids=['BI_B_WALL_NOWALL','BI_B_WALL_02CM','BI_B_WALL_04CM','BI_B_WALL_06CM']if family=='pilot250'else['BI_A01_BASIC_CLOTH']
        for sid in ids:
            source=ROOT/'research/round4070_comprehensive_traversability/bimanual_v1_assets/scene_specs'/f'{sid}.json'
            asset=copy.deepcopy(read(source));s=asset['scene_config'];s['core_protocol_asset']=True
            s['geometry'].update(width_m=width,bottom_z_m=bottom,height_m=2.02-bottom,center_x_m=.72)
            s['physics']['density_kg_m3']=areal/s['physics']['thickness_m']
            if s.get('wall'):s['wall']['width_m']=width
            s.pop('physical_config_id',None);s.pop('bimanual_metadata',None)
            cfgid=hashlib.sha256(json.dumps(s,sort_keys=True).encode()).hexdigest()[:16]
            s['physical_config_id']=asset['physical_config_id']=cfgid
            asset['core_material']=dict(areal_mass_kg_m2=areal,width_m=width,height_m=2.02-bottom,nominal_total_sheet_mass_kg=areal*width*(2.02-bottom),actual_native_mass_requires_readback=True)
            asset['core_provenance']=dict(parent_scene_id=sid,parent_sha256=sha(source),matched_family=family,split='Train',historical_physics_status_not_inherited=True)
            asset['physics_status']='NOT_RUN';asset['overall_gate_status']='NEW_CORE_RUNTIME_CHECK_REQUIRED'
            name=f'{family}_{sid}';path=OUT/'configs'/f'{name}.json';write(path,asset)
            configs.append(dict(name=name,path=str(path),scene_id=sid,physical_config_id=cfgid,matched_family=family,split='Train'))
    template=read(BASE/'ordinary_feedback_request_v34.json')['jobs'][1]
    p=read(BASE/'ordinary_v37_long_center_s7362_protocol.json')
    # The path itself remains exactly the already successful .05m/s reference.
    for key in list(p):
        if 'nudge' in key or 'diagonal' in key:p.pop(key)
    p.update(schema='SIM5090_CORE_STANDING_V1',core_protocol='CORE_V1',hold_s=.4,advance_budget_s=35.,settle_s=14.,final_settle_s=4.,goal_behind_visible_plane_m=2.0,isolated_stationary_contact=False,max_visual_frames=500,consistent_initial_height=True)
    jobs=[];records=[]
    for c in configs:
        roles=['probe','reference_left','reference_right']if c['scene_id']in ('BI_B_WALL_NOWALL','BI_A01_BASIC_CLOTH')else['probe']
        for role in roles:
            protocol=copy.deepcopy(p);protocol['core_role']='probe'if role=='probe'else'reference_pass';protocol['passage_side']='center'if role=='probe'else role.split('_')[1]
            pp=OUT/'protocols'/f'{c["name"]}_{role}.json';write(pp,protocol)
            job=copy.deepcopy(template);job.update(id=f'ordinary_core_v1_{c["name"]}_{role}',ordinary_test='workflow',scene_config=c['path'],standing_protocol=str(pp),episode_s=145.,cloth_stand_off_m=.405,controlled_initialization=True,seed=7362,side=protocol['passage_side']if role!='probe'else'right',requires_acceptance=[],upper_target_rate=.5)
            jobs.append(job);records.append(dict(**c,id=job['id'],role=role,seed=7362,protocol=str(pp),run=str(BASE/'ordinary_skills_queue'/job['id']),common_initial_replay=True,mid_contact_restore=False))
    write(OUT/'prepared_jobs_v1.json',dict(jobs=jobs));write(OUT/'job_catalog_v1.json',dict(schema='CORE_V1_JOB_CATALOG',jobs=records,formal_labels_not_yet_available=True))
    return jobs


def preflight(job):
    argv=queue.command(job,OUT/'preflight_not_a_run')+['--preflight-only']
    result=subprocess.run(argv,env=queue.runtime_environment(),cwd=ROOT,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=180)
    write(OUT/'last_preflight.json',dict(job=job['id'],exit_code=result.returncode,output=result.stdout,utc=queue.now()))
    if result.returncode:raise RuntimeError(result.stdout[-5000:])


def register_required_representatives():
    """Independent rigid/asymmetric checks and far-RGBD heavy references.

    Explicit wall front for the rigid board prevents the historical half-
    thickness/nominal-plane initialization error. This is a new asset version.
    """
    marker=OUT/'required_representatives_v1.json'
    if marker.exists():return read(marker)
    base=read(OUT/'prepared_jobs_v1.json')['jobs'][0]
    template=read(OUT/'protocols/ordinary_core_v1r2_pilot250_BI_B_WALL_NOWALL_reference_right.json')
    reference=read(OUT/'configs/pilot250_BI_B_WALL_NOWALL.json');jobs=[];records=[]
    for sid in ('BI_A02_RIGID_BOARD','BI_C_LEFT_BOTTOM_CORNER','BI_C_RIGHT_BOTTOM_CORNER'):
        source=ROOT/'research/round4070_comprehensive_traversability/bimanual_v1_assets/scene_specs'/f'{sid}.json'
        asset=copy.deepcopy(read(source));s=asset['scene_config'];s['core_protocol_asset']=True;s['geometry']=copy.deepcopy(reference['scene_config']['geometry'])
        if sid=='BI_A02_RIGID_BOARD':
            s['geometry']['kind']='rigid_board'
            s['wall']=dict(initial_gap_m=0.,width_m=1.2,height_m=2.02,thickness_m=.04,center_y_m=0.,bottom_z_m=0.,fixed=True)
        s['physics']=copy.deepcopy(reference['scene_config']['physics']);s.pop('physical_config_id',None);s.pop('bimanual_metadata',None)
        cfgid=queue.digest(s)[:16];s['physical_config_id']=asset['physical_config_id']=cfgid
        family='asymmetric_bottom_mirrors_v1'if sid.startswith('BI_C_')else'rigid_core_v1'
        asset['core_provenance']=dict(parent_scene_id=sid,parent_sha256=sha(source),matched_family=family,split='Train',historical_physics_status_not_inherited=True)
        asset['physics_status']='NOT_RUN';asset['core_material']=copy.deepcopy(reference['core_material'])if sid!='BI_A02_RIGID_BOARD'else dict(kind='fixed_rigid_board',front_is_explicit_wall_front=True)
        cfg=OUT/'configs'/f'core_{sid}_v1.json';write(cfg,asset)
        p=copy.deepcopy(template);p.update(core_role='probe',core_rgbd_approach=False,passage_side='center')
        name=f'ordinary_core_v1r4_{sid}_probe';pp=OUT/'protocols'/f'{name}.json';write(pp,p)
        job=copy.deepcopy(base);job.update(id=name,scene_config=str(cfg),standing_protocol=str(pp),cloth_stand_off_m=.425,episode_s=120.,seed=7362)
        jobs.append(job);records.append(dict(id=name,name=sid,path=str(cfg),scene_id=sid,physical_config_id=cfgid,matched_family=family,split='Train',seed=7362,role='probe',protocol=str(pp),run=str(BASE/'ordinary_skills_queue'/name),common_initial_replay=True,mid_contact_restore=False))
    for side in ('right','left'):
        cfg=OUT/'configs/heavy350_BI_A01_BASIC_CLOTH.json';asset=read(cfg);p=copy.deepcopy(template);p.update(core_role='reference_pass',core_rgbd_approach=True,passage_side=side)
        name=f'ordinary_core_v1r4_heavy350_reference_{side}';pp=OUT/'protocols'/f'{name}.json';write(pp,p)
        job=copy.deepcopy(base);job.update(id=name,scene_config=str(cfg),standing_protocol=str(pp),cloth_stand_off_m=1.1,episode_s=175.,seed=7362,side=side)
        jobs.append(job);records.append(dict(id=name,name='heavy350',path=str(cfg),scene_id=asset['scene_id'],physical_config_id=asset['physical_config_id'],matched_family='heavy350_far_v1',split='Train',seed=7362,role='reference_'+side,protocol=str(pp),run=str(BASE/'ordinary_skills_queue'/name),common_initial_replay=True,mid_contact_restore=False))
    for job in jobs:preflight(job)
    registered=queue.register(jobs,'CORE_V1 required independent rigid-front, mirrored constraints and real 350g/m2 direct-passage references. No nudge, PPO, old-task replay or label assumptions.',rolling=True)
    cat=read(OUT/'job_catalog_v1.json');cat['jobs']+=records;write(OUT/'job_catalog_v1.json',cat)
    result=dict(manifest=registered['manifest_path'],job_ids=[j['id']for j in jobs]);write(marker,result);return result


def repair_matched_starts():
    """Retire only never-started confounded draws, preserving every ledger row."""
    marker=OUT/'MATCHED_START_REPAIR_EXECUTED.json'
    if marker.exists():return read(marker)
    if not queue.kit_available():raise RuntimeError('WAIT_FOR_CURRENT_NATIVE_TASK_BOUNDARY')
    with queue.queue_lock():
        statepath=BASE/'ORDINARY_SKILLS_CHECKPOINT.json';state=read(statepath);cat=read(OUT/'job_catalog_v1.json')
        if state.get('worker_pid')and queue.identity(state['worker_pid'])is not None:raise RuntimeError('CURRENT_NATIVE_WORKER_STILL_ALIVE')
        retired=[r for r in cat['jobs']if r['id'].startswith('ordinary_core_v1_core_draw001_')]
        for item in retired:
            if Path(item['run']).exists():raise RuntimeError('CANNOT_RETIRE_STARTED_DRAW:'+item['id'])
        before=OUT/'matched_start_repair_checkpoint_before.json';write(before,state)
        disposed={r['id']for r in state['completed']};cancelled=[]
        for item in retired:
            item['cancelled_before_native']=True
            if item['id']not in disposed:
                state['completed'].append(dict(id=item['id'],status='CANCELLED_BEFORE_NATIVE',reason='Pilot audit found outcome/start-mode confounding. Replaced by all-RGBD matched starts with fresh IDs; no physics run or label fabricated.',native_physics_steps=0,native_charged=False,utc=queue.now()));cancelled.append(item['id'])
        state.update(status='PAUSED_AT_JOB_BOUNDARY',current_job=None,worker_pid=None,native_physics_steps=0)
        disposed={r['id']for r in state['completed']};state['remaining_jobs']=[j['id']for j in state['manifest_jobs']if j['id']not in disposed]
        write(statepath,state);write(OUT/'job_catalog_v1.json',cat)
        draws=read(OUT/'draw_registry.json')
        for d in draws['draws']:
            if d['draw']==1:
                d.update(cancelled_before_native=True,initial_declared_physical_configs=d['physical_configs'],physical_configs=len({r['physical_config_id']for r in retired}),reason='Correct registered config count and retire unstarted mixed-initialization draw. Original budget allocation and snapshots are retained.')
        write(OUT/'draw_registry.json',draws)
    # All variants, including negative probes, now approach from the same far
    # starting state. Outcome cannot be predicted from the initialization mode.
    from sim5090_core_pipeline import build_family
    jobs,records=build_family(2,'train')
    base=read(OUT/'prepared_jobs_v1.json')['jobs'][0];cfg=OUT/'configs/heavy350_BI_A01_BASIC_CLOTH.json';asset=read(cfg)
    p=read(OUT/'protocols/ordinary_core_v1r4_heavy350_reference_left.json');name='ordinary_core_v1r5_heavy350_reference_left';pp=OUT/'protocols'/f'{name}.json';write(pp,p)
    job=copy.deepcopy(base);job.update(id=name,scene_config=str(cfg),standing_protocol=str(pp),cloth_stand_off_m=1.1,episode_s=175.,seed=7362,side='left')
    jobs=[job]+jobs;records=[dict(id=name,name='heavy350',path=str(cfg),scene_id=asset['scene_id'],physical_config_id=asset['physical_config_id'],matched_family='heavy350_far_v1',split='Train',seed=7362,role='reference_left',protocol=str(pp),run=str(BASE/'ordinary_skills_queue'/name),common_initial_replay=True,mid_contact_restore=False)]+records
    for job in jobs:preflight(job)
    registered=queue.register(jobs,'CORE_V1 all-RGBD matched acquisition: same initial state and approach for positive/negative branches; previous unstarted mixed draw retired with zero native charge.',repair_reason='Correct native sheet mass capability/geometry readback and initial-stance metadata; remove label/start-mode confounding before scaling. Current Native task completed under its recorded old hashes.',rolling=True)
    cat=read(OUT/'job_catalog_v1.json');cat['jobs']+=records;write(OUT/'job_catalog_v1.json',cat)
    draws=read(OUT/'draw_registry.json');draws['draws'].append(dict(draw=2,role='train',manifest=registered['manifest_path'],physical_configs=len({r['physical_config_id']for r in records if r.get('acquisition_contract')}),native_tasks=len(jobs)-1,registered_utc=queue.now()));write(OUT/'draw_registry.json',draws)
    result=dict(manifest=registered['manifest_path'],cancelled_unstarted_ids=cancelled,new_ids=[j['id']for j in jobs],prior_checkpoint_sha256=sha(before),reason='Prevent class/start-mode shortcut; original real labels retained as pilot mechanisms only.',budget_reset=False)
    write(marker,result);return result


def repair_navigation_map():
    """Version the observed post-crossing goal reversal, without replaying IDs."""
    marker=OUT/'NAVIGATION_MAP_REPAIR_EXECUTED.json'
    if marker.exists():return read(marker)
    if not queue.kit_available():raise RuntimeError('WAIT_FOR_CURRENT_NATIVE_TASK_BOUNDARY')
    # The source hash guard stops the old runner before the next Native task.
    with queue.queue_lock():
        state=read(BASE/'ORDINARY_SKILLS_CHECKPOINT.json')
        if state.get('current_job'):raise RuntimeError('WAIT_FOR_CURRENT_NATIVE_TASK_BOUNDARY')
        old=read(queue.versions()[-1]);catalog=read(OUT/'job_catalog_v1.json')
        lookup={j['id']:j for j in old['jobs']};meta={r['id']:r for r in catalog['jobs']}
        replay=['ordinary_core_v1_core_draw002_rgbdv2_BI_B_WALL_NOWALL_reference_left_s7362']
        replay += [r['id']for r in state['completed']
                   if r['id'].startswith('ordinary_core_v1_core_draw002_')
                   and r.get('status')=='PREFLIGHT_FAILED'
                   and not r.get('native_charged',False)]
        jobs=[];records=[]
        for original in dict.fromkeys(replay):
            job=copy.deepcopy(lookup[original]);item=copy.deepcopy(meta[original])
            name=original+'_navmap1';job['id']=name
            protocol=read(job['standing_protocol']);protocol['core_navigation_revision']='PRECONTACT_RGBD_MAP_V1'
            pp=OUT/'protocols'/f'{name}.json';write(pp,protocol);job['standing_protocol']=str(pp)
            item.update(id=name,protocol=str(pp),run=str(BASE/'ordinary_skills_queue'/name),
                        replaces_after_real_technical_repair=original)
            jobs.append(job);records.append(item)
    for job in jobs:preflight(job)
    m=queue.register(jobs,'CORE_V1: preserve the original precontact RGB-D obstacle map and behind-plane goal; old source-hash stop and failed reference retained.',
        repair_reason='Actual draw002 left reference fitted the curtain backside after crossing; its normal reversed and PointGoal moved behind the start. Freeze the onboard precontact map; do not use simulator geometry.',rolling=True)
    catalog=read(OUT/'job_catalog_v1.json');catalog['jobs']+=records;write(OUT/'job_catalog_v1.json',catalog)
    result=dict(manifest=m['manifest_path'],new_ids=[j['id']for j in jobs],
                source_revision='PRECONTACT_RGBD_MAP_V1',old_failed_reference_label='U',
                old_completed_trials_unchanged=True,budget_reset=False)
    write(marker,result);return result


def main():
    p=argparse.ArgumentParser();p.add_argument('--prepare',action='store_true');p.add_argument('--pilot',action='store_true');p.add_argument('--run',action='store_true');p.add_argument('--register-representatives',action='store_true');p.add_argument('--repair-matched-starts',action='store_true');p.add_argument('--repair-navigation-map',action='store_true');p.add_argument('--status',action='store_true');a=p.parse_args()
    if a.status:
        native=read(BASE/'ORDINARY_SKILLS_CHECKPOINT.json');cohort=read(OUT/'cohort_v1.json')
        print(json.dumps(dict(native_status=native['status'],native_runner_pid=native.get('runner_pid'),worker_pid=native.get('worker_pid'),worker_identity_valid=queue.identity(native['worker_pid'])is not None if native.get('worker_pid')else False,current_task=native.get('current_job'),native_physics_steps=native.get('native_physics_steps'),live_native_heartbeat_utc=native.get('heartbeat_utc'),checkpoint_manifest=native.get('manifest'),registered_latest_manifest=str(queue.versions()[-1]),remaining_registered_tasks=len(native.get('remaining_jobs',[])),valid_reference_episodes=len(cohort['episodes']),formal_role_counts=cohort.get('formal_role_counts'),old_evidence_preserved=True,research_complete=False),ensure_ascii=False,indent=2))
    if a.prepare:jobs=prepare();print(json.dumps(dict(prepared=len(jobs),output=str(OUT))))
    if a.pilot:
        jobs=read(OUT/'prepared_jobs_v1.json')['jobs'];preflight(jobs[0]);manifest=queue.register([jobs[0]],'CORE_V1 owner requested actual standing probe restart; 250g/m2 ankle-height construction, existing .05m/s path, independent causal recorder',rolling=True);write(OUT/'active_queue.json',dict(manifest=manifest['manifest_path'],stage='PILOT'));print(manifest['manifest_path'])
        queue.run_queue(manifest['manifest_path'],recover=True,max_jobs=1)
    if a.run:
        from sim5090_core_pipeline import run_pipeline
        run_pipeline()
    if a.register_representatives:print(register_required_representatives())
    if a.repair_matched_starts:print(repair_matched_starts())
    if a.repair_navigation_map:print(repair_navigation_map())

if __name__=='__main__':main()
