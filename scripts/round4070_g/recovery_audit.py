"""Recompute engineering metrics from synchronized control, native and proprioceptive records."""
import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from run_sim5090_v1 import ROOT, read, write, sha
from audit_sim5090_expa_infrastructure_closure import analyze, rot
from lift_curtain.control.falcon_contract import ISAACLAB_TO_OFFICIAL, JOINT_EFFORT_LIMIT

LIB=ROOT/'outputs/round4070_comprehensive_traversability/sim5090_v2/native_calibration01/native_collision_library_5090.json'


def first(t,mask):
    js=np.flatnonzero(mask)
    return float(t[js[0]]) if len(js) else None


def audit(run):
    scene=read(run/'effective_scene.json')['asset']['scene_config']
    kind=scene['geometry']['kind']
    key={'empty':'EMPTY','rigid_board':'S3'}.get(kind,scene['scene_id'])
    row,_,(time,depth,delta,speed,qerr,phase,legal)=analyze(run,key,'RECOVERY_V1')
    d=dict(np.load(run/'standing_trace.npz'))
    x=dict(np.load(run/'control_50hz.npz'))
    cfg=read(run/'run_config.json')
    p=read(cfg['standing_protocol'])
    summary=read(run/'summary.json')
    a=read(run/'ordinary_skill_result.json')
    c=read(run/'core_trial_result.json')
    t=x['t']
    assert len(t)==(len(time)+3)//4 and np.allclose(x['step'],np.arange(len(t))*4)
    assert np.allclose(x['cmd'],legal['q_cmd'][::4][:,list(ISAACLAB_TO_OFFICIAL)])
    assert np.allclose(x['history'][1:,-1,:29],x['action'][:-1])
    assert np.allclose(x['history'][1:,:4],x['history'][:-1,1:])
    start=first(t,x['phase']=='extend')
    end=first(t,x['phase']=='retract')
    final=first(t,x['phase']=='final_settle')
    if None in (start,end,final):
        raise ValueError('INCOMPLETE_PHASES_RETAIN_FAILURE')
    motion=(time>=start)&(time<=row['final_recovery_sample_s'])
    tail=(time>=row['final_recovery_sample_s']-1)&motion
    active=(t>=start)&(t<=end)
    post=(t>=end)&(t<=row['final_recovery_sample_s'])
    diff=lambda v:np.diff(v,axis=0,prepend=v[:1])
    norm=lambda v:np.linalg.norm(v,axis=-1)
    err=np.sqrt(np.mean((x['previous_cmd'][:,15:]-x['q'][:,15:]).reshape(-1,2,7)**2,axis=2))
    err-=err[np.flatnonzero(active)[0]]
    contact=read(run/'barrier_contacts.json')
    times=np.array([r['step']*.005 for r in contact])
    j=first(t,active&(x['stall'].max(1)>0))
    f=[first(t,x['frozen'][:,h]) for h in range(2)]
    probe=active|post
    dqref=diff(x['ref']).reshape(-1,2,7)
    ref_speed=norm(dqref)
    pt=np.array(p['joint_reference_path'])
    # Nearest commanded path fraction for each hand. Only valid on a simple path.
    executed=np.stack([np.argmin(norm(x['ref'][:,None,h:h+7]-pt[None,:,h:h+7]),axis=1)
                       for h in (0,7)],axis=1)/(len(pt)-1)
    reverse=first(t,(t>=end)&(ref_speed.max(1)>1e-6)&(diff(x['progress']).min(1)<0))
    row.update(native_status=summary['status'],seed=cfg['seed'],end_phase=a['phase'],
        protocol_sha256=sha(cfg['standing_protocol']),scene_sha256=sha(cfg['scene_config']),
        response=p.get('expa_reference_response_revision'),controller=p.get('recovery_governor','legacy'),
        transport_updates=p.get('r2m_final_dr',{}).get('control_delay_updates',0),
        initial_sha256=sha(cfg['initial_pose']),native_wall_points=len(contact),
        first_wall_s=float(times.min()) if len(times) else None,last_wall_s=float(times.max()) if len(times) else None,
        contact_ticks=len(set(times)),contact_min_sep_m=min((z['separation_m'] for z in contact),default=None),
        contact_impulse_norm_sum_Ns=sum(float(norm(z['impulse'])) for z in contact) if contact and all(z['impulse'] is not None for z in contact) else None,
        start_s=start,stop_phase_s=end,reverse_s=reverse,settle_s=final,
        first_response_s=j,freeze_l_s=f[0],freeze_r_s=f[1],freeze_delta_s=abs(f[0]-f[1]) if None not in f else None,
        advance_duration_s=end-start,reference_fraction=c['per_hand_peak_reference_fraction'],
        first_risk_s=first(t,active&(x['risk'].max(1)>.1)),
        reference_backlog_rad=float(np.abs(x['ref']-x['planned'])[probe].max()),
        cmd_backlog_rad=float(np.abs(x['cmd'][:,15:]-x['ref']-x['residual'])[probe].max()),
        ref_cycle_max_rad=float(np.abs(dqref[probe]).max()),
        raw_residual_cycle_max_rad=float(abs(diff(x['action'][:,15:]*.25)[probe]).max()),
        bounded_residual_cycle_max_rad=float(abs(diff(x['residual'])[probe]).max()),
        lower_cmd_cycle_max_rad=float(abs(diff(x['cmd'][:,:15])[probe]).max()),
        max_error_rise_rad=float(err[active].max()),max_reverse_error_rise_rad=float(err[post].max()),
        max_gyro_rps=float(norm(d['root'][motion,10:13]).max()),max_hand_mps=float(norm(d['hand_link_velocity'][motion]).max()),
        foot_p95_mps=float(np.quantile(norm(d['foot_velocity'][tail]).max(1),.95)),
        max_foot_mps=float(norm(d['foot_velocity'][motion]).max()),
        max_root_x_range_mm=float(np.ptp(d['root'][motion,0])*1000),
        max_abs_error_by_joint_rad=abs(qerr[motion]).max(0).tolist(),
        max_abs_excursion_by_joint_rad=abs(x['q'][probe,15:]-x['q'][np.flatnonzero(active)[0],15:]).max(0).tolist(),
        extension_m=a.get('extension_world_travel_m'),recovery_walk=c.get('recovery_walk'),
        resources=summary['resource_peak'],wall_seconds=summary['wall_s'])
    walk=run/'recovery_walk_result.json'
    if walk.is_file():
        walk_result=read(walk)
        i=np.flatnonzero(d['phase']=='recover_walk')
        if not len(i):raise ValueError('MISSING_WALK_SAMPLES')
        walk_result['native_xy_displacement_m']=(d['root'][-1,:2]-d['root'][i[0]-1,:2]).tolist()
        walk_result['legal_xy_displacement_m']=(legal['own_pose'][-1,:2,3]-legal['own_pose'][i[0]-1,:2,3]).tolist()
        row['recovery_walk']=walk_result
        row['mobility_test']='RECOVERY_WALK_AND_STOP' if walk_result.get('completed') else 'RECOVERY_WALK_INCOMPLETE'
    if 'hand_net_normal_force_w' in d:
        force=norm(d['hand_net_normal_force_w'])
        reported=(force.max(1)>.1)&motion
        row.update(hand_net_normal_peak_N=force[motion].max(0).tolist(),
                   first_rigid_hand_force_s=first(time,reported),
                   last_rigid_hand_force_s=float(time[reported][-1]) if reported.any() else None,
                   hand_force_ticks=int(reported.sum()))
    if scene['wall']:
        front=read(run/'core_initial_rigid_clearance.json')['actual_front_x_m']
        row['wall_front_m']=front
        distances=[]
        for part in read(LIB)['parts']:
            if not any(tag in part['body_name'] for tag in ('wrist','elbow','rubber_hand')):continue
            i=part['body_index']
            r=rot(d['body_quat'][:,i])[:,0,:]
            if 'vertices_body_m' in part:
                s=(r @ np.asarray(part['vertices_body_m']).T).max(1)
            else:
                s=r@np.asarray(part['center_body_m'])+part['radius_m']+part.get('half_height_m',0.)
            distances.append(front-d['body_pos'][:,i,0]-s)
        gap=np.min(distances,axis=0)
        near=motion&(gap<=.005)
        row.update(minimum_wall_gap_mm=float(gap[motion].min()*1000),
                   min_tail_wall_gap_mm=float(gap[tail].min()*1000),
                   first_near_wall_s=first(time,near),
                   last_near_wall_s=float(time[near][-1]) if near.any() else None,
                   separated_after_s=first(time,motion&(time>time[near][-1])) if near.any() else None)
    for name,mask in [('loading',active),('unload',(t>=end)&(t<final)),('tail',tail[::4])]:
        row[name]=dict(peak_upper_rate=float(abs(x['dq'][mask,15:]).max()),
            peak_lower_rate=float(abs(x['dq'][mask,:15]).max()),
            peak_effort_ratio=float(abs(x['applied_prior'][mask,15:]/JOINT_EFFORT_LIMIT[15:]).max()),
            peak_wrist_err=float(abs(x['previous_cmd']-x['q'])[mask][:,[19,20,21,26,27,28]].max()),
            max_upper_cmd_step=float(abs(diff(x['cmd'][:,15:])[mask]).max()),
            max_lower_cmd_step=float(abs(diff(x['cmd'][:,:15])[mask]).max()),
            max_upper_residual_step=float(abs(diff(x['residual'])[mask]).max()))
    out=run/'recovery_metrics.json'
    write(out,row)
    with (run/'recovery_timeline.csv').open('w',newline='') as fp:
        w=csv.writer(fp)
        w.writerow('t phase progress_l progress_r approx_ref_l approx_ref_r frozen_l frozen_r stall_l stall_r err_l err_r risk_l risk_r root_x root_speed gyro foot_speed max_dcmd_leg max_dcmd_arm max_dresidual max_wrist_err hand_x_l hand_x_r'.split())
        for i in range(len(t)):
            k=i*4
            w.writerow([t[i],x['phase'][i],*x['progress'][i],*executed[i],*x['frozen'][i],*x['stall'][i],
                *err[i],*x['risk'][i],d['root'][k,0],speed[k],norm(d['root'][k,10:13]),norm(d['foot_velocity'][k]).max(),
                abs(x['cmd'][i]-x['previous_cmd'][i])[:15].max(),abs(x['cmd'][i]-x['previous_cmd'][i])[15:].max(),
                abs(x['residual'][i]-x['residual'][max(0,i-1)]).max(),abs(qerr[k,:,4:]).max(),*d['tip'][k,:,0]])
    return row


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('runs',nargs='+',type=Path)
    for run in p.parse_args().runs:
        r=audit(run)
        print(run.name,{k:r[k] for k in ('first_wall_s','last_wall_s','first_response_s','freeze_l_s',
              'freeze_r_s','stop_phase_s','reverse_s','settle_s','max_error_rise_rad','max_reverse_error_rise_rad',
              'max_root_x_range_mm','reference_backlog_rad','new_kinematic_recovery','old_motion_quality')})
