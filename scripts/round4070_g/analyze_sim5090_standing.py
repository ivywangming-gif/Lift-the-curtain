"""Independent physical measurements of actual standing/docking trials."""
import numpy as np
from scipy.spatial.transform import Rotation
from pathlib import Path
from analyze_sim5090_foundation import load_raw
from run_sim5090_v1 import ROOT,read,write,sha
OUT=ROOT/'outputs/round4070_comprehensive_traversability/sim5090_skills_v1'

def analyze(run):
    run=Path(run);z=np.load(run/'standing_trace.npz');raw=load_raw(run);cfg=read(run/'run_config.json');s=read(run/'summary.json')
    t=z['time_s'];root=z['root'];last=t>=max(14,t[-1]-5);hold=(t>=12)&(t<14)
    names=read(run/'native_contract.json')['joint_names'];knee=[names.index(side+'_knee_joint') for side in ('left','right')]
    knee_q=raw['q'][:,0,knee]
    extend=z['phase']=='extend';retract=z['phase']=='retract'
    phases={}
    for p in np.unique(z['phase']):
        m=z['phase']==p;ids=np.flatnonzero(m);lo,hi=ids[0],ids[-1]
        phases[str(p)]=dict(duration_s=float(m.sum()*.005),pelvis_mean_m=float(root[m,2].mean()),pelvis_min_m=float(root[m,2].min()),
            root_displacement_m=(root[hi,:3]-root[lo,:3]).tolist(),tip_displacement_m=(z['tip'][hi]-z['tip'][lo]).tolist(),
            palm_displacement_m=(z['palm'][hi]-z['palm'][lo]).tolist(),tilt_rms=float(np.sqrt(np.mean(z['tilt'][m]**2))))
    r=dict(test=cfg['standing_test'],command_height_target_m=cfg['height'],actual_steps=s['native_physics_steps'],native_failures=s['failures'],
        physical_error=read(run/'standing_result.json')['physical_error'],final_pelvis_mean_m=float(root[last,2].mean()),
        final_pelvis_std_m=float(root[last,2].std()),height_command_final_m=float(z['height_command'][-1]),
        knee_angle_mean_rad=knee_q[last].mean(0).tolist(),knee_angle_p95_rad=np.quantile(knee_q[last],.95,axis=0).tolist(),
        knee_link_forward_from_pelvis_m=(z['knees'][last,:,0]-root[last,None,0]).mean(0).tolist(),
        final_root_drift_xy_m=float(np.linalg.norm(root[-1,:2]-root[np.flatnonzero(last)[0],:2])),
        foot_position_std_m=z['feet'][last].std(0).tolist(),max_leg_command_mps=float(abs(z['command']).max()),
        actual_palm_gap_final_m=float(np.mean(z['palm'][last,0,1]-z['palm'][last,1,1])),
        root_z_modified_after_initialization=False,actual_timestamps_200hz=bool(np.allclose(np.diff(t),.005)),
        phases=phases,raw_sha256=sha(run/'proprio_200hz/index.json'),trace_sha256=sha(run/'standing_trace.npz'),
        actor_onnx_sha256=sha(ROOT/'external_inputs/falcon/g1_29dof.onnx'),full_protocol_certified=False)
    from lift_curtain.control.falcon_contract import JOINT_EFFORT_LIMIT,OFFICIAL_TO_ISAACLAB
    limits=np.asarray(JOINT_EFFORT_LIMIT)[list(OFFICIAL_TO_ISAACLAB)]
    r['effort_proxy_peak_fraction']=float(np.max(abs(raw['effort'][:,0])/limits));r['joint_tracking_rms_rad']=float(np.sqrt(np.mean((raw['q_cmd'][:,0]-raw['q'][:,0])**2)))
    r['actual_height_error_to_command_m']=r['final_pelvis_mean_m']-cfg['height']
    r['pelvis_at_command_height_within_10mm']=bool(abs(r['actual_height_error_to_command_m'])<=.01)
    if extend.any():
        i=np.flatnonzero(extend)[0];j=np.flatnonzero(extend)[-1]
        r['probe_tip_world_progress_each_m']=(z['tip'][j,:,0]-z['tip'][i,:,0]).tolist()
        r['probe_palm_world_progress_each_m']=(z['palm'][j,:,0]-z['palm'][i,:,0]).tolist()
        r['probe_pelvis_x_displacement_m']=float(root[j,0]-root[i,0]);r['probe_pelvis_height_change_m']=float(root[j,2]-root[i,2])
        probe=(t>=t[i])&(t<=t[j]);r['probe_pelvis_min_height_change_m']=float(root[probe,2].min()-root[i,2])
        r['probe_pelvis_most_backward_displacement_m']=float(root[probe,0].min()-root[i,0])
        r['probe_final_tip_height_m']=z['tip'][j,:,2].tolist()
        r['probe_tip_max_depth_from_nominal_plane_m']=np.max(z['tip'][probe,:,0]-.72,axis=0).tolist()
        r['probe_leg_command_max_mps']=float(abs(z['command'][probe]).max())
        body_names=read(run/'native_contract.json')['body_names'];angles=[]
        for side in ('left','right'):
            elbow=body_names.index(side+'_elbow_link');wrist=body_names.index(side+'_wrist_yaw_link')
            v=z['body_pos'][j,wrist]-z['body_pos'][j,elbow]
            angles.append(float(np.degrees(np.arctan2(v[2],np.linalg.norm(v[:2])))))
        r['probe_final_forearm_elevation_deg']=angles
    if 'body_pos' in z.files:
        # Actual native collision vertices transformed by recorded link poses.
        # This is offline audit only; no obstacle truth enters control.
        lib=read(ROOT/'outputs/round4070_comprehensive_traversability/sim5090_v2/native_calibration01/native_collision_library_5090.json')
        selected=np.arange(0,len(t),20);front={};body_pos=z['body_pos'][selected];body_q=z['body_quat'][selected]
        for part in lib['parts']:
            idx=part['body_index'];quat=body_q[:,idx];rot=Rotation.from_quat(quat[:,[1,2,3,0]]).as_matrix();pos=body_pos[:,idx]
            if part['type']=='convex':
                vertices=np.asarray(part['vertices_body_m']);support=np.max(np.einsum('tij,vj->tvi',rot,vertices)[:,:,0],axis=1)+pos[:,0]
            elif part['type']=='sphere':support=(np.einsum('tij,j->ti',rot,part['center_body_m'])+pos)[:,0]+part['radius_m']
            else:
                axis=np.einsum('tij,j->ti',rot,part['axis_body']);center=np.einsum('tij,j->ti',rot,part['center_body_m'])+pos
                support=center[:,0]+abs(axis[:,0])*part['half_height_m']+part['radius_m']*np.sqrt(np.maximum(0,1-axis[:,0]**2))
            name=part['body_name'];front[name]=np.maximum(front.get(name,np.full(len(selected),-np.inf)),support)
        hand=np.maximum(front['left_rubber_hand'],front['right_rubber_hand']);nonhand=np.max([v for k,v in front.items() if 'rubber_hand' not in k],axis=0)
        knee_front=np.maximum(front['left_knee_link'],front['right_knee_link'])
        r['actual_native_envelope_audit_10hz']=dict(minimum_hand_lead_over_knee_m=float(np.min(hand-knee_front)),
            minimum_hand_lead_over_all_nonhand_m=float(np.min(hand-nonhand)),
            minimum_each_hand_lead_over_all_nonhand_m=[float(np.min(front[s+'_rubber_hand']-nonhand)) for s in ('left','right')],
            minimum_each_hand_lead_over_knee_m=[float(np.min(front[s+'_rubber_hand']-knee_front)) for s in ('left','right')],
            original_plane=.72,minimum_knee_plane_gap_m=float(np.min(.72-knee_front)),minimum_nonhand_plane_gap_m=float(np.min(.72-nonhand)),
            initial_hand_plane_gap_m=float(.72-hand[0]),final_hand_plane_gap_m=float(.72-hand[-1]),
            plane_is_evaluator_only=True)
    if (run/'standing_rgbd_result.json').exists():
        rgbd=read(run/'standing_rgbd_result.json');rows=rgbd['records'];stop=rgbd['stop'];r['docking']=dict(events=rgbd['events'],error=rgbd['error'],stop=stop,
            frames=len(rows),valid_surface_frames=sum(v['valid'] for v in rows),fresh_docking_frames=sum(v.get('docking_surface_fresh',False) for v in rows),
            robot_pixels_removed_total=sum(v.get('removed_robot_pixels',0) for v in rows),
            warm_latency_median_s=float(np.median([v['total_latency_s'] for v in rows[1:]])) if len(rows)>1 else None)
        r['docking']['stop_intervals']=[]
        for ei,event in enumerate(rgbd['events']):
            if event['phase']!='brake':continue
            following=rgbd['events'][ei+1:];settled=next((e for e in following if e['phase']=='docked'),None)
            if settled is None:continue
            a=int(np.argmin(abs(t-event['time_s'])));b=int(np.argmin(abs(t-settled['time_s'])))
            r['docking']['stop_intervals'].append(dict(command_time_s=event['time_s'],settled_time_s=settled['time_s'],reason=event['reason'],
                actual_braking_displacement_m=(root[b,:3]-root[a,:3]).tolist(),tip_gap_at_stop_command_m=(.72-z['tip'][a,:,0]).tolist(),
                tip_gap_after_settle_m=(.72-z['tip'][b,:,0]).tolist(),actual_root_velocity_after_settle_mps=root[b,7:10].tolist()))
        r['docking']['actual_observation_wall_fps']=(len(rows)-1)/(rows[-1]['wall_time_s']-rows[0]['wall_time_s']) if len(rows)>1 else None
        r['docking']['warm_latency_p95_s']=float(np.quantile([v['total_latency_s'] for v in rows[1:]],.95)) if len(rows)>1 else None
        # A settled body is not evidence of light-touch docking. This stricter
        # evaluator does not change the controller, labels or old records.
        intervals=r['docking']['stop_intervals']
        r['docking']['light_touch_or_30mm_gap_demonstrated']=bool(intervals and max(intervals[-1]['tip_gap_after_settle_m'])<=.03 and min(intervals[-1]['tip_gap_after_settle_m'])>=-.005 and not rgbd['error'])
        if 'stop_command_sim_time_s' in stop:
            r['docking']['legacy_first_command_last_settle_is_not_one_braking_interval']=True
    r['height_standing_practical_check']=bool(s['failures']==0 and abs(r['final_pelvis_mean_m']-cfg['height'])<.025 and r['final_root_drift_xy_m']<.04 and max(r['knee_angle_p95_rad'])<1.45)
    write(run/'standing_metrics.json',r);return r
if __name__=='__main__':
    import sys
    for name in sys.argv[1:]:
        r=analyze(OUT/'queue'/name);print(name,{k:r.get(k) for k in ['final_pelvis_mean_m','knee_angle_mean_rad','final_root_drift_xy_m','actual_palm_gap_final_m','height_standing_practical_check','probe_tip_world_progress_each_m','probe_pelvis_height_change_m']})
