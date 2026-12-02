"""Read original native guard failures; never alter a historical trial or label."""
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from run_sim5090_v1 import ROOT,read,write,sha
from sim5090_core_dataset import OUT,REP
from lift_curtain.control.falcon_contract import ISAACLAB_TO_OFFICIAL,JOINT_VELOCITY_LIMIT,JOINT_EFFORT_LIMIT

def chunks(path):
    index=read(path/'index.json');parts=[]
    for row in index['chunks']:
        p=Path(row['path']);assert sha(p)==row['sha256']
        with np.load(p,allow_pickle=False)as z:parts.append({k:z[k].copy()for k in z.files})
    return {k:np.concatenate([p[k]for p in parts])for k in parts[0]}

def audit():
    from sim5090_falcon_foundation import ArmKinematics
    bank=read(OUT.parent/'sim5090_skills_v1/foundation_reference_bank_v2.json');kin=ArmKinematics(bank['urdf'])
    catalog=read(OUT/'job_catalog_v1.json')['jobs'];hands=[];cloth=[]
    for item in catalog:
        run=Path(item['run']);p=run/'ordinary_skill_result.json'
        if not p.exists()or item['split'].lower()in('test','confirmation'):continue
        result=read(p);reason=result.get('physical_error')
        if reason and 'HAND_'in reason:
            sample=read(run/'standing_result.json').get('failure_sample',{});surface=np.array(sample.get('hand_surface_velocity_mps',[]))
            if not surface.size:continue
            h=int(sample.get('hand')or 0);v=surface[h];j=int(np.argmax(abs(v[:,0])))
            raw=chunks(run/'proprio_200hz');i=int(np.argmin(abs(raw['time']-sample['time_s'])))
            q=raw['q'][i,0];dq=raw['qdot'][i,0];names=read(run/'legal_proprio_200hz/index.json')['joint_names'];qmap=dict(zip(names,q));nextmap=dict(zip(names,q+dq*1e-5))
            angular=[]
            root=raw['root'][i,0];rot=Rotation.from_quat(root[[4,5,6,3]]).as_matrix()
            for side in('left','right'):
                a=kin.pose(side+'_rubber_hand',qmap)[:3,:3];b=kin.pose(side+'_rubber_hand',nextmap)[:3,:3]
                angular.append((root[10:13]+rot@Rotation.from_matrix(b@a.T).as_rotvec()/1e-5).tolist())
            legal=chunks(run/'legal_proprio_200hz');window=abs(legal['time']-sample['time_s'])<=.25
            vel=legal['fk_velocity'][window];near=chunks(run/'cloth_guard_200hz')if(run/'cloth_guard_200hz/index.json').exists()else None
            ni=int(np.argmin(abs(near['time_s']-sample['time_s'])))if near is not None else None
            rigid=[]
            for hi in range(2):
                points=np.asarray(sample['hand_surface_vertices_w'][hi]);origin=np.asarray(sample['hand_link_pos_w'][hi]);blocks=[]
                for x,y,z in points-origin:
                    blocks.append(np.c_[np.eye(3),np.array([[0,z,-y],[-z,0,x],[y,-x,0]])])
                matrix=np.concatenate(blocks);state=np.linalg.lstsq(matrix,surface[hi].reshape(-1),rcond=None)[0]
                rigid.append(dict(link_linear_velocity_world_mps=state[:3].tolist(),angular_velocity_world_rad_s=state[3:].tolist(),surface_reconstruction_residual_mps=float(np.max(abs(matrix@state-surface[hi].reshape(-1))))))
            hands.append(dict(id=item['id'],phase=sample['phase'],physics_step=sample['completed_physics_step'],time_s=sample['time_s'],hand=h,
                max_abs_world_x_mps=np.max(abs(surface[:,:,0]),axis=1).tolist(),max_surface_norm_mps=np.max(np.linalg.norm(surface,axis=2),axis=1).tolist(),
                worst_x_surface_velocity_mps=v[j].tolist(),legacy_limits=dict(world_x=.20,norm=.50),limits_source='Project-only software guard, not G1 hardware endpoint limit',
                rigid_velocity_decomposition_from_native_surface=rigid,
                native_joint_reference_at_trigger=sample['q_cmd'],native_tracking_error_at_trigger=(np.asarray(sample['q_cmd'])-np.asarray(sample['q'])).tolist(),
                legal_command_max_step_last_250ms=float(np.max(abs(np.diff(legal['q_cmd'][window],axis=0)))),
                legal_tracking_error_last_250ms_absmax=float(np.max(abs(legal['q_cmd'][window]-legal['q'][window]))),
                blocked_each=sample['blocked_each'],base_command=sample['base_command'],phase_elapsed_s=sample['phase_elapsed_s'],
                angular_velocity_world_encoder_estimate_rad_s=angular,angular_measurement_note='Synchronized q/qdot FK + recorded root angular velocity; not an independently recorded native hand angular sample',
                max_joint_velocity_ratio=float(np.max(abs(dq[np.array(ISAACLAB_TO_OFFICIAL)])/np.array(JOINT_VELOCITY_LIMIT))),
                motor_ratio_denominators='Frozen falcon_contract JOINT_VELOCITY_LIMIT / JOINT_EFFORT_LIMIT; native executor scaling is separately recorded in native_motor_limit_readback.json',
                max_applied_effort_ratio=float(np.max(abs(np.array(sample['applied_torque']))/np.array(JOINT_EFFORT_LIMIT))),
                projected_gravity=raw['gravity'][i,0].tolist(),actual_effort_nm=raw['effort'][i,0].tolist(),
                hand_node_gap_m=None if near is None else[float(near[k][ni])for k in('hand_left_node_aabb_gap_m','hand_right_node_aabb_gap_m')],
                near_contact_is_not_native_callback=True,recorded_legal_fk_velocity_last_250ms_mps=vel.tolist(),source_sample_sha256=sha(run/'standing_result.json'),
                independent_robot_failure_events=read(run/'joint_failure_events.json')if(run/'joint_failure_events.json').exists()else None))
        trigger=run/'cloth_guard_200hz/trigger.json'
        if trigger.exists():
            t=read(trigger);raw=chunks(trigger.parent);i=int(np.argmin(abs(raw['time_s']-t['time_s'])))
            peak=int(np.argmax(raw['speed_mps']));tail=raw['time_s']>=raw['time_s'][-1]-.25
            row=dict(**t,id=item['id'],source_trigger_sha256=sha(trigger),
                actual_run_peak_node_speed_mps=float(raw['speed_mps'][peak]),peak_time_s=float(raw['time_s'][peak]),peak_phase=str(raw['phase'][peak]),peak_node_index=int(raw['speed_node'][peak]),
                actual_run_peak_stretch=float(raw['stretch'].max()),actual_run_max_attachment_drift_m=float(max(raw['drift_top_m'].max(),raw['drift_other_m'].max())),last_250ms_peak_node_speed_mps=float(raw['speed_mps'][tail].max()),
                hand_node_aabb_gap_m=[float(raw[k][i])for k in('hand_left_node_aabb_gap_m','hand_right_node_aabb_gap_m')],other_body_node_aabb_gap_m=float(raw['other_body_node_aabb_gap_m'][i]),
                full_body_crossings_before_trigger=[r for r in result.get('full_body_passage_records',[])if r['step']<=t['step']],
                released_from_robot_certified=False,proximity_scope='Conservative node/AABB proximity; cannot certify cloth release from one nearest distance',
                original_native_rest_sha256=sha(trigger.parent/'native_rest.npz'),
                interpretation='Velocity-only trigger, stability not disproved and requires bounded continuation'if t['triggered']==['speed_trigger']else'Structural validity condition also triggered')
            cloth.append(row)
    cohort=read(OUT/'cohort_v1.json');rules=read(REP/'E1_E2_EXECUTION_STATUS.json')
    train=[e for e in cohort['episodes']if e['split']=='train'];formal=[e for e in train if e.get('formal_eligible')];pilot=[e for e in train if not e.get('formal_eligible')]
    scope=dict(all_train_ids=[e['episode_id']for e in train],formal_train_ids=[e['episode_id']for e in formal],pilot_train_ids=[e['episode_id']for e in pilot],
        explanation='Legacy E1/E2 initial check includes all Train references, including four mixed-start pilot episodes. Formal training excludes them. Never Test/Confirmation.',
        all_train_counts=dict(P=sum(1 in e['labels'].values()for e in train),B=sum(set(e['labels'].values())=={0}for e in train)),formal_train_counts=dict(P=sum(1 in e['labels'].values()for e in formal),B=sum(set(e['labels'].values())=={0}for e in formal)),
        actual_initial_rule_check=rules['train_reference_check'])
    output=dict(schema='CORE_GATE_AUDIT_V2',hand_failures=hands,cloth_triggers=cloth,rule_scope=scope,held_out_failure_histories_not_opened=True,
        official_schema='https://docs.omniverse.nvidia.com/kit/docs/omni_usd_schema_physics/latest/physxschema/class_physx_schema_physx_deformable_surface_a_p_i.html',
        official_maxVelocity_default='inf; configurable solver clamp, not a universal 5 m/s validity criterion',old_trials_unchanged=True)
    write(REP/'GATE_AUDIT_V2.json',output)
    print(json.dumps(dict(hand_events=len(hands),cloth_events=len(cloth),hand_summary=[{k:r[k]for k in('id','phase','max_abs_world_x_mps','max_surface_norm_mps','max_joint_velocity_ratio','max_applied_effort_ratio','hand_node_gap_m')}for r in hands[-3:]],cloth_summary=[{k:r[k]for k in('id','node_speed_mps','neighbor_stretch','attachment_drift_m','other_body_node_aabb_gap_m','triggered')}for r in cloth[-3:]])))

if __name__=='__main__':audit()
