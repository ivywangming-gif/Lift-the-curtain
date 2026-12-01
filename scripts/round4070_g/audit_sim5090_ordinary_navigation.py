"""Read-only calibration from real successful probes and synchronized rates.

Native geometry/velocity appears only in this retrospective audit, not commands.
No trial, controller threshold, frozen policy or historical result is changed.
"""
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from run_sim5090_v1 import ROOT, sha, write
from audit_sim5090_cloth import bind_library, prepared_parts
from collision_clearance import actual_collider_min_world_x
from sim5090_falcon_foundation import ArmKinematics
from sim5090_ordinary_rate_kinematics import instantaneous_surface_velocity

OUT=ROOT/'outputs/round4070_comprehensive_traversability/sim5090_skills_v1'
REPORT=ROOT/'research/round4070_comprehensive_traversability/sim5090_skills_v1'
LIB=ROOT/'outputs/round4070_comprehensive_traversability/sim5090_v2/native_calibration01/native_collision_library_5090.json'


def load_raw(run,keys):
    index=json.loads((run/'proprio_200hz/index.json').read_text()); data={k:[] for k in keys}
    for part in index['chunks']:
        assert sha(part['path'])==part['sha256']
        with np.load(part['path']) as z:
            assert len(z['step'])==part['samples']
            for k in keys:data[k].append(z[k])
    return {k:np.concatenate(v) for k,v in data.items()}


def calibration():
    # Locate the actual accepted long-curtain IDs, retaining repeated initials.
    ledger=json.loads((OUT/'ORDINARY_SKILLS_CHECKPOINT.json').read_text())
    candidates=[]
    for row in ledger['completed']:
        run=OUT/'ordinary_skills_queue'/row['id']; f=run/'ordinary_skill_result.json'
        if not f.exists():continue
        result=json.loads(f.read_text())
        if result.get('acceptance',{}).get('ordinary_probe') and row['id'].startswith(('ordinary_v5_','ordinary_v8_','ordinary_v10_','ordinary_v15_')):
            config=json.loads((run/'run_config.json').read_text())
            scene=json.loads(Path(config['scene_config']).read_text())['scene_config']
            if not scene.get('diagnostic_short_curtain'):candidates.append((run,result,config))
    rows=[];mirror=np.diag([-1.,-1.,1.])
    for run,result,config in candidates:
        library=bind_library(run,LIB)
        parts=[dict(p,geometry=g) for p,g in prepared_parts(library) if 'rubber_hand' not in p['body_name']]
        expected=sorted(set(p['body_index'] for p in parts))
        with np.load(run/'standing_trace.npz') as z:
            use=(z['time_s']>=13)&(z['time_s']<14)
            minima=[];witnesses=[];evidence=[];knee_gaps=[];core_gaps=[]
            for i in np.flatnonzero(use)[::20]:
                pos=z['body_pos'][i]@mirror.T
                rotation=mirror@Rotation.from_quat(z['body_quat'][i][:,[1,2,3,0]]).as_matrix()
                quat=Rotation.from_matrix(rotation).as_quat()[:,[3,0,1,2]]
                bound=actual_collider_min_world_x(parts,pos,quat,expected_body_indices=expected)
                minima.append(.72+bound['min_world_x_m']);evidence.append(bound['min_world_x_evidence'])
                witnesses.append(parts[bound['min_part_index']]['body_name'])
                for item in bound['per_part']:
                    name=parts[item['part_index']]['body_name'];gap=.72+item['min_world_x_m']
                    if 'knee' in name:knee_gaps.append(gap)
                    if any(k in name for k in ('pelvis','torso','head')):core_gaps.append(gap)
            rows.append(dict(id=run.name,run_config_sha256=sha(run/'run_config.json'),
                trace_sha256=sha(run/'standing_trace.npz'),initialization_parameter_m=config['cloth_stand_off_m'],
                actual_body_to_initial_plane_m=float(.72-z['root'][use,0].mean()),
                actual_initial_tip_gap_m=(.72-z['tip'][use,:,0].mean(0)).tolist(),
                actual_initial_pelvis_height_m=float(z['root'][use,2].mean()),
                actual_initial_yaw_rad=float(Rotation.from_quat(z['root'][use][:,[4,5,6,3]]).as_euler('xyz')[:,2].mean()),
                actual_extension_world_travel_m=result['extension_world_travel_m'],
                actual_peak_depth_behind_initial_plane_m=result['peak_depth_behind_initial_plane_m'],
                sampled_nonhand_surface_gap_lower_bound_m=min(minima),nonhand_witnesses=sorted(set(witnesses)),
                sampled_knee_surface_gap_lower_bound_m=min(knee_gaps) if knee_gaps else None,
                sampled_core_surface_gap_lower_bound_m=min(core_gaps) if core_gaps else None,
                support_evidence=sorted(set(evidence)),native_shape_count=len(parts),
                scope='13–14s initialization samples, 10Hz; not continuous collision certification'))
    return dict(schema='ORDINARY_REAL_DOCK_CALIBRATION_V1',
        parameter_definition='cloth_stand_off_m=.72-initial root X; not hand gap. Actual settled gap is measured separately.',
        control_target_body_gap_m=.39,control_source='Onboard RGBD plane in own encoder/IMU frame',
        truth_scope='Retrospective calibration only; native root and scene geometry excluded from deployment inputs',
        rows=rows,native_library_sha256=sha(LIB))


def rate_audit():
    run=OUT/'ordinary_skills_queue/ordinary_v10_surface_probe_s7341'
    raw=load_raw(run,('step','time','q','qdot','gravity','imu_ang_vel'))
    names=json.loads((run/'native_contract.json').read_text())['joint_names']
    kin=ArmKinematics(json.loads((OUT/'foundation_reference_bank_v2.json').read_text())['urdf'])
    lib=json.loads(LIB.read_text());vertices=[next(p['vertices_body_m'] for p in lib['parts'] if p['body_name']==s+'_rubber_hand') for s in ('left','right')]
    commands=json.loads((run/'ordinary_commands.json').read_text())['rows']; command_times=np.array([r['time_s'] for r in commands])
    with np.load(run/'standing_trace.npz') as trace:
        assert np.array_equal(trace['step'],raw['step'])
        rows=[]
        for i in np.flatnonzero((raw['time']>=21.8)&(raw['time']<=21.97001)):
            j=max(0,np.searchsorted(command_times,raw['time'][i],side='right')-1);c=commands[j]
            vx,norm=instantaneous_surface_velocity(kin,dict(zip(names,raw['q'][i].reshape(-1))),
                dict(zip(names,raw['qdot'][i].reshape(-1))),vertices,raw['imu_ang_vel'][i].reshape(-1),
                raw['gravity'][i].reshape(-1),np.asarray(c['odometry']))
            r=Rotation.from_quat(trace['body_quat'][i][:,[1,2,3,0]]).as_matrix()
            native_x=[];native_norm=[]
            for h,s in enumerate(('left','right')):
                b=lib['body_names'].index(s+'_rubber_hand'); offsets=np.asarray(vertices[h])@r[b].T
                v=trace['hand_link_velocity'][i,h]+np.cross(trace['hand_link_angular_velocity'][i,h],offsets)
                native_x.append(float(abs(v[:,0]).max()));native_norm.append(float(np.linalg.norm(v,axis=1).max()))
            rows.append(dict(time_s=float(raw['time'][i]),new_qdot_imu_estimate_abs_x_mps=vx.tolist(),
                new_qdot_imu_estimate_norm_mps=norm.tolist(),old_50Hz_command_estimate_abs_x_mps=c['legal_surface_abs_x_mps'],
                native_surface_abs_x_audit_mps=native_x,native_surface_norm_audit_mps=native_norm))
    return dict(schema='ORDINARY_SURFACE_RATE_REPLAY_V1',source_id=run.name,trace_sha256=sha(run/'standing_trace.npz'),
        limitation='Offline estimator replay; stationary-foot assumption. No counterfactual closed-loop success or replacement of native protection.',
        measurement_dt_s=.005,policy_dt_s=.02,rows=rows)


def main():
    dock=calibration();rate=rate_audit()
    write(REPORT/'ORDINARY_DOCK_TARGET_CALIBRATION.json',dock)
    write(REPORT/'ORDINARY_INSTANTANEOUS_RATE_AUDIT.json',rate)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    rows=rate['rows'];fig,ax=plt.subplots(figsize=(8,4))
    for key,label in [('native_surface_abs_x_audit_mps','Native surface (audit only)'),
                      ('old_50Hz_command_estimate_abs_x_mps','Previous estimate at command'),
                      ('new_qdot_imu_estimate_abs_x_mps','Synchronized qdot + IMU replay')]:
        ax.plot([r['time_s'] for r in rows],[r[key][1] for r in rows],label=label)
    ax.axhline(.2,color='red',linestyle='--',label='Unchanged X-speed guard')
    ax.set(xlabel='Physical time (s)',ylabel='Right hand surface |vx| (m/s)',
           title='Failed cloth seed7341: offline estimator audit, not closed-loop proof')
    ax.legend(fontsize=8);fig.tight_layout()
    folder=REPORT/'ORDINARY_SKILL_FIGURES';folder.mkdir(exist_ok=True)
    fig.savefig(folder/'INSTANTANEOUS_RATE_AUDIT.png',dpi=160);plt.close(fig)
    print(json.dumps(dict(calibration=dock['rows'],last_rate_sample=rate['rows'][-1]),ensure_ascii=False,indent=2))

if __name__=='__main__':main()
