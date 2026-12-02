"""V3 development-only bimanual alignment; reuse existing queue and ledger.

Old Core acquisition remains held. Never retrain, relabel or silently mix the
new control protocol with the frozen old-model cohorts.
"""
import argparse,copy,fcntl,os,sys
import numpy as np
from run_sim5090_core_research import ROOT,BASE,OUT,REP,queue,preflight
from run_sim5090_core_recovery import asset
from run_sim5090_v1 import read,write,sha

REV='RGBD_MIRROR_ALIGNMENT_V3'
STATE=OUT/'ALIGNMENT_V3_CHECKPOINT.json'

def prepare(sid,mode='rgbd',seed=7364):
    job,item=asset(sid,'alignment_dev_v3','train',.252,1.28,'probe',seed)
    name=f'ordinary_core_align_v3_{sid}_{mode}_s{seed}'
    p=read(job['standing_protocol']);path=np.asarray(p['joint_reference_path']);sign=np.array([1,-1,-1,1,-1,1,-1])
    common=.5*(path[:,:7]+path[:,7:]*sign);mirrored=np.c_[common,common*sign]
    p.update(core_alignment_revision=REV,core_rgbd_approach=mode.startswith('rgbd'),joint_reference_path=mirrored.tolist(),initial_upper_reference=mirrored[0].tolist(),extended_upper_reference=mirrored[-1].tolist(),walking_upper_reference=mirrored[0].tolist(),core_protocol_data_version='CORE_V3_ALIGNMENT_DEVELOPMENT',core_empty_virtual_plane=sid=='BI_A03_EMPTY_CONTROL',alignment_source_protocol_sha256=sha(job['standing_protocol']),mirror_joint_sign=sign.tolist(),alignment_quality_targets_are_not_physical_guards=True)
    if mode in('rgbd_r2','rgbd_r3','rgbd_r4','rgbd_r5','rgbd_r5b','rgbd_r6'):p.update(core_alignment_revision='RGBD_MIRROR_ALIGNMENT_V3R2',core_alignment_heading_controller='BOUNDED_PI_V3R2',core_protocol_data_version='CORE_V3R2_ALIGNMENT_DEVELOPMENT',heading_rate_cap_rad_s=.30)
    if mode in('rgbd_r3','rgbd_r4','rgbd_r5','rgbd_r5b','rgbd_r6'):p.update(core_alignment_revision='RGBD_MIRROR_ALIGNMENT_V3R3',core_alignment_readiness='STOP_THEN_WINDOW_RECHECK_V3R3',core_protocol_data_version='CORE_V3R3_ALIGNMENT_DEVELOPMENT')
    if mode in('rgbd_r4','rgbd_r5','rgbd_r5b','rgbd_r6'):p.update(core_alignment_revision='RGBD_MIRROR_ALIGNMENT_V3R4',core_protocol_data_version='CORE_V3R4_ALIGNMENT_DEVELOPMENT',core_alignment_position_closure=True,core_dock_stand_off_m=.405)
    if mode in('rgbd_r5','rgbd_r5b','rgbd_r6'):p.update(core_alignment_revision='RGBD_MIRROR_ALIGNMENT_V3R5',core_protocol_data_version='CORE_V3R5_ALIGNMENT_DEVELOPMENT',core_heading_legal_calibration=read(OUT/'alignment_yaw_legal_calibration_v3r5.json'),core_alignment_standing_settle_s=6.)
    if mode in('rgbd_r5b','rgbd_r6'):p.update(core_alignment_revision='RGBD_MIRROR_ALIGNMENT_V3R5B',core_protocol_data_version='CORE_V3R5B_ALIGNMENT_DEVELOPMENT',core_alignment_reset_command_state=True)
    if mode=='rgbd_r6':p.update(core_alignment_revision='RGBD_MIRROR_ALIGNMENT_V3R6',core_protocol_data_version='CORE_V3R6_ALIGNMENT_DEVELOPMENT',core_precontact_encoder_trim=True,core_alignment_heading_readiness_rad=.05)
    pp=OUT/'protocols'/f'{name}.json';write(pp,p)
    job.update(id=name,standing_protocol=str(pp),cloth_stand_off_m=1.1 if mode.startswith('rgbd') else .425,episode_s=180.,controlled_initialization=not mode.startswith('rgbd'))
    item.update(id=name,protocol=str(pp),run=str(BASE/'ordinary_skills_queue'/name),acquisition_contract='CORE_RGBD_MIRROR_V3_DEVELOPMENT',formal_eligible=False,protocol_revision=p['core_alignment_revision'],controlled_initialization=not mode.startswith('rgbd'))
    if sid=='BI_A03_EMPTY_CONTROL':job.update(foundation_contact='empty')
    return job,item

def register(name,pairs):
    marker=OUT/(name+'_registration.json')
    if marker.exists():return read(marker)
    for job,item in pairs:preflight(job)
    m=queue.register([j for j,i in pairs],'Owner urgent precontact yaw/mirror repair; new Train/development IDs, .05m/s path, original FALCON, no PPO, no historical cohort mixing.',repair_reason='V3 opt-in RGBD/encoder heading closure and physically mirrored references; all actual physical protections unchanged.',rolling=True)
    catalog=read(OUT/'job_catalog_v1.json');catalog['jobs'] +=[i for j,i in pairs];write(OUT/'job_catalog_v1.json',catalog)
    r=dict(manifest=m['manifest_path'],ids=[j['id']for j,i in pairs]);write(marker,r);return r

def prepare_rgbd_no_contact(mode):
    # A visible far curtain supplies a real RGB-D normal while the entire
    # bimanual workspace remains free. This is explicitly not a removed-cloth
    # scene or a traversability-labelled trial.
    job,item=prepare('BI_B_WALL_NOWALL',mode,7366)
    name='ordinary_core_align_v3_BI_B_WALL_NOWALL_rgbd_no_contact_control_s7366'
    p=read(job['standing_protocol']);p.update(core_dock_stand_off_m=.72,core_protocol_data_version='CORE_V3R6_RGBD_NO_CONTACT_CONTROL',no_contact_control_declared=True)
    pp=OUT/'protocols'/(name+'.json');write(pp,p);job.update(id=name,standing_protocol=str(pp))
    item.update(id=name,protocol=str(pp),run=str(BASE/'ordinary_skills_queue'/name),role='diagnostic_no_contact',acquisition_contract='CORE_V3R6_RGBD_NO_CONTACT_CONTROL')
    return job,item

def run_group(name,pairs):
    r=register(name,pairs);ids=set(r['ids'])
    while ids-{x['id']for x in read(BASE/'ORDINARY_SKILLS_CHECKPOINT.json')['completed']}:
        write(STATE,dict(status='RUNNING_NATIVE_ALIGNMENT_VALIDATION',pid=os.getpid(),utc=queue.now(),registration=r,old_protocol_held=True,research_complete=False))
        queue.run_queue(r['manifest'],recover=True,max_jobs=1)
        cp=read(BASE/'ORDINARY_SKILLS_CHECKPOINT.json')
        if cp.get('boundary_stop_requested') or cp['status']in('GLOBAL_RESOURCE_STOP','ZERO_STEP_CIRCUIT_BREAKER','PREFLIGHT_STOP_NO_NATIVE_CHARGE'):raise SystemExit(cp['status'])
    catalog=read(OUT/'job_catalog_v1.json')['jobs']
    from audit_sim5090_core_alignment import audit_one
    from sim5090_falcon_foundation import ArmKinematics
    kin=ArmKinematics(read(BASE/'foundation_reference_bank_v2.json')['urdf']);rows=[]
    for item in catalog:
        if item['id']not in ids:continue
        row,trace=audit_one(item,kin,plot=True);rows.append(row)
        if trace:write(OUT/'alignment_audit_traces'/f"{item['id']}.json",trace)
    from sim5090_falcon_foundation_contact import _finite_json
    write(REP/(name+'_ACTUAL.json'),_finite_json(dict(rows=rows,registration=r)))
    return rows

def run(repaired_heading=False,settle_on_heading=False,position_closure=False,calibrated_heading=False,encoder_trim=False):
    with (OUT/'alignment_v3.lock').open('a+')as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        # The first real runs must establish mirror/workspace and stopped
        # heading before expanding independent contact topologies.
        mode='rgbd_r6'if encoder_trim else'rgbd_r5b'if calibrated_heading else'rgbd_r4'if position_closure else'rgbd_r3'if settle_on_heading else'rgbd_r2'if repaired_heading else'rgbd';tag='alignment_v3r6'if encoder_trim else'alignment_v3r5b'if calibrated_heading else'alignment_v3r4'if position_closure else'alignment_v3r3'if settle_on_heading else'alignment_v3r2'if repaired_heading else'alignment_v3'
        if not repaired_heading:run_group('alignment_v3_empty',[prepare('BI_A03_EMPTY_CONTROL','controlled')])
        rows=run_group(tag+'_rgbd_cloth',[prepare('BI_B_WALL_NOWALL',mode)])
        good=rows and rows[0]['status']=='AUDITED' and abs(rows[0]['left_minus_right_depth_m'])<.03 and abs(rows[0]['pelvis_yaw_deg'])<4 and not rows[0].get('physical_error') and min(rows[0]['left_max_advance_depth_m'],rows[0]['right_max_advance_depth_m'])>.03
        if not good:
            write(STATE,dict(status='REPAIR_REVIEW_REQUIRED',utc=queue.now(),reason='Actual paired readiness, not administrative approval; inspect cloth run before extending same controller',rows=rows,old_protocol_held=True,research_complete=False));return
        run_group(tag+'_matched',[prepare(s,mode)for s in('BI_B_WALL_06CM','BI_C_LEFT_BOTTOM_CORNER','BI_B_WALL_02CM','BI_B_WALL_04CM','BI_C_RIGHT_BOTTOM_CORNER','BI_C_THREE_MISSING_BOTTOM_LEFT','BI_C_FOUR_CORNERS')])
        if encoder_trim:
            run_group(tag+'_triangle_mirror',[prepare('BI_C_THREE_MISSING_BOTTOM_RIGHT',mode)])
            run_group(tag+'_rgbd_no_contact',[prepare_rgbd_no_contact(mode)])
        write(STATE,dict(status='PAIRED_VALIDATION_COMPLETED',utc=queue.now(),old_protocol_held=True,new_development_protocol=True,research_complete=False,next='Review physical coverage, causal data impacts and three actual multiview videos; then resume new-version acquisition without mixing old frozen cohorts.'))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',action='store_true');p.add_argument('--repaired-heading',action='store_true');p.add_argument('--settle-on-heading',action='store_true');p.add_argument('--position-closure',action='store_true');p.add_argument('--calibrated-heading',action='store_true');p.add_argument('--encoder-trim',action='store_true');a=p.parse_args()
    if a.run:run(a.repaired_heading,a.settle_on_heading,a.position_closure,a.calibrated_heading,a.encoder_trim)
