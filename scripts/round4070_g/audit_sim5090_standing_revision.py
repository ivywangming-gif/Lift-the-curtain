"""Offline audit of retained failure windows and saved RGB-D; no Kit launches."""
from pathlib import Path
from datetime import datetime,timezone

import numpy as np
from scipy.spatial.transform import Rotation

from run_sim5090_v1 import ROOT,read,write,sha
from analyze_sim5090_foundation import load_raw
from sim5090_standing_surface import tracked_plane_mask,visible_plane,docking_stop_terms
from lift_curtain.control.falcon_contract import ISAACLAB_TO_OFFICIAL,OFFICIAL_POLICY_JOINT_ORDER,JOINT_EFFORT_LIMIT

OUT=ROOT/'outputs/round4070_comprehensive_traversability/sim5090_skills_v1'
REPORT=ROOT/'research/round4070_comprehensive_traversability/sim5090_skills_v1'


def failure_windows():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    names=['standing_v44_E4_left_fixed','standing_v44_E4_rigid',
           'standing_v53_E4_rigid_response_stop','standing_v54_E4_left_fixed_response_stop']
    library=read(ROOT/'outputs/round4070_comprehensive_traversability/sim5090_v2/native_calibration01/native_collision_library_5090.json')
    fig,axes=plt.subplots(4,3,figsize=(15,12),layout='constrained')
    reports=[]
    for row,name in enumerate(names):
        run=OUT/'queue'/name;raw=load_raw(run);z=np.load(run/'standing_trace.npz');result=read(run/'standing_result.json')
        t=raw['time'];dt=float(np.median(np.diff(t)))
        if not np.allclose(t,z['time_s'],atol=1.e-8):raise ValueError('RAW_TRACE_TIMES_DIFFER')
        selected=t>=t[-1]-.50
        contract=read(run/'native_contract.json')
        order=np.asarray([contract['joint_names'].index(n) for n in OFFICIAL_POLICY_JOINT_ORDER])
        if not np.array_equal(order,ISAACLAB_TO_OFFICIAL):raise ValueError('ACTUAL_JOINT_NAME_ORDER_CHANGED')
        q=raw['q'][:,0,order];target=raw['q_cmd'][:,0,order]
        error=np.sqrt(np.mean((target[:,15:].reshape(-1,2,7)-q[:,15:].reshape(-1,2,7))**2,axis=-1))
        effort=(np.abs(raw['effort'][:,0,order])/np.asarray(JOINT_EFFORT_LIMIT))[:,15:].reshape(-1,2,7).max(-1)
        surface_fd=[];angular_fd=[]
        for h,side in enumerate(('left','right')):
            body=contract['body_names'].index(side+'_rubber_hand')
            vertices=np.asarray(next(p for p in library['parts'] if p['body_name']==side+'_rubber_hand')['vertices_body_m'])
            rotations=Rotation.from_quat(z['body_quat'][:,body][:,[1,2,3,0]])
            world=np.einsum('tij,vj->tvi',rotations.as_matrix(),vertices)+z['body_pos'][:,body,None]
            v=np.diff(world,axis=0)/dt
            angular=(rotations[1:]*rotations[:-1].inv()).as_rotvec()/dt
            surface_fd.append(v);angular_fd.append(angular)
            axes[row,0].plot(t[1:][selected[1:]],np.max(np.abs(v[selected[1:],:,0]),axis=1),label=side+' surface FD')
            axes[row,1].plot(t[selected],error[selected,h],label=side+' tracking')
            axes[row,2].plot(t[selected],effort[selected,h],label=side+' effort / limit')
        top=np.argmax(np.max(np.abs(raw['qdot'][selected,0]),axis=0));joint_name=contract['joint_names'][top]
        source=read(run/'proprio_200hz/index.json')
        hashes_valid=all(sha(c['path'])==c['sha256'] for c in source['chunks'])
        reports.append(dict(id=name,source_result_sha256=sha(run/'standing_result.json'),
            raw_index_sha256=sha(run/'proprio_200hz/index.json'),raw_chunk_sha256_valid=hashes_valid,
            terminal_time_s=float(t[-1]),terminal_phase=str(z['phase'][-1]),
            phase_window=sorted(set(z['phase'][selected].tolist())),
            surface_fd_abs_x_peak_each_mps=[float(np.max(np.abs(v[selected[1:],:,0]))) for v in surface_fd],
            angular_fd_norm_peak_each_rad_s=[float(np.max(np.linalg.norm(a[selected[1:]],axis=1))) for a in angular_fd],
            tracking_rms_peak_each_rad=np.max(error[selected],axis=0).tolist(),
            effort_proxy_peak_each_fraction=np.max(effort[selected],axis=0).tolist(),
            top_native_qdot_joint=joint_name,top_native_qdot_peak_rad_s=float(np.max(abs(raw['qdot'][selected,0,top]))),
            actor_output_delta_peak=float(np.max(abs(np.diff(raw['action'][selected,0],axis=0)))),
            upper_reference_step_peak_rad=float(np.max(abs(np.diff(raw['upper_ref'][selected,0],axis=0)))),
            actual_target_step_peak_rad=float(np.max(abs(np.diff(target[selected,15:],axis=0)))),
            body_command_peak_mps=float(np.max(abs(raw['base_command'][selected,0]))),
            exact_guard_sample_saved=bool(result.get('failure_sample')),
            failure=result.get('physical_error'),
            limitation='Old surface/rotation values are 5ms recorded-pose finite differences, not replacement native guard values; no samples after protection exist. New V58 exact native surface failure snapshot is separate.'))
        axes[row,0].axhline(.20,c='r',ls='--');axes[row,0].set(ylabel='|world X speed| (m/s)',title=name)
        axes[row,1].set(ylabel='Motor tracking RMS (rad)');axes[row,2].set(ylabel='Effort proxy / limit')
        for ax in axes[row]:ax.grid(alpha=.25);ax.legend(fontsize=7);ax.set_xlabel('Actual simulation time (s)')
    fig.suptitle('Retained protection windows: no post-stop samples; finite-difference diagnostics only')
    fig.savefig(REPORT/'STANDING_FAILURE_WINDOWS_V60.png',dpi=150);plt.close(fig)
    write(REPORT/'STANDING_FAILURE_WINDOWS_V60.json',dict(runs=reports,all_raw_sha256_valid=all(r['raw_chunk_sha256_valid'] for r in reports)))
    return reports


def delay_recompute():
    old=OUT/'queue/standing_v55_E3_measured_brake_contact'
    rows=read(old/'standing_rgbd_result.json')['records'];examples=[]
    for row in rows[::max(1,len(rows)//12)]:
        gaps=row.get('docking_gap_each_m')
        if gaps is None:continue
        speed=.22;age=float(row['total_latency_s'])
        corrected=docking_stop_terms(speed,.065,.22,future_control_delay_s=.02,
            uncertainty_margin_m=.020,target_gap_m=.025)
        legacy=.065*(speed/.22)**2+speed*age+.015+.005+.02*speed*age+.025
        examples.append(dict(step=row['step'],sim_time_s=row['simulation_time_s'],
            measured_captured_gap_each_m=gaps,wall_processing_s=age,
            old_speed_times_wall_age_term_m=speed*age,
            old_threshold_at_assumed022_m=legacy,corrected_threshold_at_assumed022_m=corrected['stop_threshold_m'],
            assumed_speed_mps=speed,not_a_reexecuted_robot=True))
    tests=[]
    for wall_delay in [0.,.10,.50,2.0]:
        captured_gap=.30;observed_displacement=.06;current_gap=captured_gap-observed_displacement
        tests.append(dict(wall_delay_s=wall_delay,captured_gap_m=captured_gap,
            observed_displacement_m=observed_displacement,current_gap_m=current_gap,
            double_compensated_incorrect_gap_m=current_gap-.22*wall_delay,
            stale_frame=wall_delay>.30,simulated_motion_during_paused_inference_m=0.))
    payload=dict(source=str(old),source_sha256=sha(old/'standing_rgbd_result.json'),
        interpretation='Counterfactual threshold arithmetic over saved frames with explicit fixed speed assumptions. It does not prove a revised dock would succeed. Latest V58 physical test stopped on actual surface speed before braking.',
        delay_unit_cases=tests,old_frame_examples=examples)
    write(REPORT/'RGBD_DELAY_RECOMPUTE_V60.json',payload)
    return payload


def saved_depth_replay():
    source=OUT/'queue/standing_v55_E3_measured_brake_contact/rgbd_frames'
    first=np.load(source/'00000000.npz');plane=visible_plane(first['depth_m'],first['intrinsic'],first['camera_to_robot'],first['mask'])
    if plane is None:raise ValueError('NO_FIRST_FRAME_PLANE')
    initial=first['robot_to_odometry'];point=initial[:3,:3]@plane['point']+initial[:3,3]
    normal=initial[:3,:3]@plane['normal'];rows=[]
    for frame in [0,25,100,250,500,700,800]:
        path=source/f'{frame:08d}.npz'
        if not path.exists():continue
        z=np.load(path);pose=z['robot_to_odometry'];p=pose[:3,:3].T@(point-pose[:3,3]);n=pose[:3,:3].T@normal
        mask=tracked_plane_mask(z['depth_m'],z['intrinsic'],z['camera_to_robot'],p,n)
        tracked=visible_plane(z['depth_m'],z['intrinsic'],z['camera_to_robot'],mask) if mask is not None else None
        rows.append(dict(frame=frame,path=str(path),sha256=sha(path),candidate_pixels=int(mask.sum()) if mask is not None else 0,
            fitted_visible_plane_valid=tracked is not None,residual_p95_m=None if tracked is None else tracked['residual_p95_m'],
            note='Offline long-baseline match to the first visible plane; deployed tracker uses consecutive current images and self-pixel exclusion. No fabricated frame.'))
    write(REPORT/'RGBD_SAVED_DEPTH_TRACK_V60.json',dict(rows=rows))
    return rows


if __name__=='__main__':
    REPORT.mkdir(parents=True,exist_ok=True)
    failures=failure_windows();delay=delay_recompute();replay=saved_depth_replay()
    print(dict(failure_windows=len(failures),all_sha256_valid=all(r['raw_chunk_sha256_valid'] for r in failures),
               old_frames_recomputed=len(delay['old_frame_examples']),depth_replay_valid=sum(r['fitted_visible_plane_valid'] for r in replay),
               depth_replay_frames=len(replay),utc=datetime.now(timezone.utc).isoformat()))
