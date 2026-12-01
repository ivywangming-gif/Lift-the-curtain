"""Derived nudge outcome audit; never rewrites trials or drives the controller."""
import argparse,json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from run_sim5090_v1 import ROOT,read,write,sha
OUT=ROOT/'outputs/round4070_comprehensive_traversability/sim5090_skills_v1'
REP=ROOT/'research/round4070_comprehensive_traversability/sim5090_skills_v1'

def audit(run):
    r=read(run/'ordinary_skill_result.json');c=read(run/'run_config.json');p=read(c['standing_protocol']);h=0 if p['passage_side']=='right'else 1
    item=dict(id=run.name,width_m=read(c['scene_config'])['scene_config']['geometry']['width_m'],contact=c['foundation_contact'],side=p['passage_side'],controlled_start=p['nudge_controlled_start'],nudge_enabled=p['nudge_enabled'],physics_steps=r.get('native_steps',r.get('physics_steps',r.get('native_physics_steps'))),phase=r['phase'],acceptance=r['acceptance'],physical_error=r.get('physical_error'),technical_error=r.get('technical_error') or next((f.get('technical_failure')for f in r.get('failures',[])if f.get('technical_failure')),None),result_sha256=sha(run/'ordinary_skill_result.json'),all_body_crossed=bool(r.get('full_body_passage_records')))
    summary=read(run/'summary.json');item['resource_peak']=summary.get('resource_peak')
    with np.load(run/'standing_trace.npz')as a:
        t=a['time_s'];tip=a['tip'];root=a['root'];phase=a['phase'];rot=Rotation.from_quat(root[:,[4,5,6,3]]).as_matrix()
        local=np.einsum('tji,thj->thi',rot,tip-root[:,:3,None].transpose(0,2,1))
        mask=phase=='nudge'
        if mask.any():
            v=local[mask,h];item['active_tip_root_delta_m']=(np.mean(v[-min(80,len(v)):],axis=0)-np.mean(v[:min(20,len(v))],axis=0)).tolist()
            item['active_tip_world_delta_m']=(np.mean(tip[mask,h][-min(80,len(v)):],axis=0)-np.mean(tip[mask,h][:min(20,len(v))],axis=0)).tolist()
        item['max_tilt_rad']=float(a['tilt'].max());item['pelvis_height_range_m']=[float(root[:,2].min()),float(root[:,2].max())];item['elapsed_s']=float(t[-1]);item['native_root_lateral_displacement_m']=float(root[-1,1]-root[0,1])
    nav=read(run/'feedback_navigation.json');m=nav.get('map');item['visual_map']=m;item['min_wall_gap_lower_m']=r.get('feedback_v34',{}).get('min_wall_aabb_clearance_m');item['wall_contacts']=len(nav.get('sidewall_contacts',[]))
    if m and (run/'ordinary_commands.json').exists():
        rows=read(run/'ordinary_commands.json')['rows'];s=[v for v in rows if v['phase']=='normal_side_move']
        side=[v for v in rows if 'side' in v['phase']]
        item['side_nonzero_translation_commands']=int(sum(np.linalg.norm(v['body_command'][:2])>.01 for v in side))
        item['active_visual_side_motion_verified']=False
        if s:
            a=np.asarray(s[0]['odometry'])[:3,3];b=np.asarray(s[-1]['odometry'])[:3,3];item['actual_side_leg_own_odom_delta_m']=(b-a).tolist();item['side_leg_tangent_displacement_m']=float((b-a)@np.asarray(m['tangent']))
            signed=item['side_leg_tangent_displacement_m']*(1 if p['passage_side']=='left'else -1)
            item['active_visual_side_motion_verified']=bool(item['side_nonzero_translation_commands']>0 and signed>=.025)
    if item['technical_error']=='JOINT_VELOCITY':
        from lift_curtain.control.falcon_contract import ISAACLAB_JOINT_ORDER,OFFICIAL_POLICY_JOINT_ORDER,JOINT_VELOCITY_LIMIT
        arrays=[dict(np.load(f))for f in sorted((run/'proprio_200hz').glob('*.npz'))]
        if arrays:
            q=np.concatenate([a['q'][:,0]for a in arrays]);dq=np.concatenate([a['qdot'][:,0]for a in arrays]);times=np.concatenate([a['time']for a in arrays])
            limits=np.array([JOINT_VELOCITY_LIMIT[OFFICIAL_POLICY_JOINT_ORDER.index(n)]for n in ISAACLAB_JOINT_ORDER]);i,j=np.unravel_index(np.argmax(abs(dq)/limits),dq.shape)
            item['joint_speed_failure_audit']=dict(joint=ISAACLAB_JOINT_ORDER[j],time_s=float(times[i]),native_rad_s=float(dq[i,j]),limit_rad_s=float(limits[j]),ratio=float(abs(dq[i,j])/limits[j]),position_difference_rad_s=float((q[i,j]-q[i-1,j])/(times[i]-times[i-1]))if i else None,source='Unfiltered 200Hz Isaac joint order; deployment contract mapped by name',raw_index_sha256=sha(run/'proprio_200hz/index.json'))
    chunks=sorted((run/'cloth_guard_200hz').glob('chunk_*.npz'))
    if chunks:
        arrays=[dict(np.load(f))for f in chunks];item['cloth_guard_samples']=sum(len(a['step'])for a in arrays);item['max_native_cloth_speed_mps']=float(max(a['speed_mps'].max()for a in arrays));item['max_neighbor_stretch']=float(max(a['stretch'].max()for a in arrays));item['max_top_drift_m']=float(max(a['drift_top_m'].max()for a in arrays));f=run/'cloth_guard_200hz/trigger.json';item['trigger']=read(f)if f.exists()else None
        if item['trigger']:
            v={k:np.concatenate([a[k]for a in arrays])for k in arrays[0]};gap=np.minimum.reduce([v[k]for k in ['hand_left_node_aabb_gap_m','hand_right_node_aabb_gap_m','other_body_node_aabb_gap_m']]);near=np.flatnonzero(gap<=.05)
            item['cloth_trigger_separation_diagnostic']=dict(last_node_aabb_gap_at_most_5cm_s=float(v['time_s'][near[-1]])if len(near)else None,trigger_min_node_body_aabb_gap_m=float(gap[-1]),trailing_300ms_min_gap_m=float(gap[-60:].min()),not_a_native_contact_or_exact_triangle_release_certificate=True)
            window=dict(np.load(run/'cloth_guard_200hz/trigger_window.npz'));node=item['trigger']['speed_node'];item['cloth_trigger_separation_diagnostic']['trigger_node_5ms_position_difference_speed_mps']=float(np.linalg.norm(window['positions'][-1,node]-window['positions'][-2,node])/.005)if len(window['positions'])>=2 else None
    return item

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--prefix',default='ordinary_v40');parser.add_argument('--output',type=Path,required=True);a=parser.parse_args()
    rows=[audit(run)for run in sorted((OUT/'ordinary_skills_queue').glob(a.prefix+'*'))if(run/'ordinary_skill_result.json').exists()]
    write(a.output,dict(schema='SIM5090_NUDGE_ACTUAL_AUDIT_V40',trials=rows,no_new_labels=True,no_PPO=True));print([(r['id'],r['phase'],r['physical_error'],r.get('active_tip_root_delta_m'))for r in rows])
