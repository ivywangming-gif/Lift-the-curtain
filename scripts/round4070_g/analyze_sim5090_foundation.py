"""Unfiltered 200Hz foundation skill evaluation, independent of PPO reward."""
from pathlib import Path
import csv
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.signal import welch,coherence
from run_sim5090_v1 import read,write,sha


def load_raw(run):
    paths=sorted((Path(run)/'proprio_200hz').glob('chunk_*.npz'))
    if not paths:raise ValueError('No actual 200Hz native recording')
    chunks=[np.load(p) for p in paths]
    return {k:np.concatenate([c[k] for c in chunks],axis=0) for k in chunks[0].files}


def analyze(run):
    run=Path(run);a=load_raw(run);c=read(run/'run_config.json');contract=read(run/'native_contract.json');summary=read(run/'summary.json')
    criteria_path=Path(c.get('foundation_criteria') or Path(c['foundation_bank']).with_name('foundation_acceptance_v1.json'))
    criteria=read(criteria_path)
    dt=float(np.median(np.diff(a['time'])));fs=1/dt
    if not np.allclose(np.diff(a['time']),dt,atol=1e-8) or abs(fs-200)>1e-3:raise ValueError('Raw physics timestamps not continuous200Hz')
    if summary.get('failures',0)>0:
        # A protected early stop is censored, never assigned invented late
        # motion/goal metrics or allowed to hide behind an analysis exception.
        rows=[dict(env=i,foundation_gate=False,native_completed=False,
            checks=dict(technical_safety=False),technical_failures=summary.get('actual_episode_results'),
            recorded_physics_samples=len(a['time']),late_motion_metrics='CENSORED_TECHNICAL_STOP')
            for i in range(a['root'].shape[1])]
        result=dict(schema='SIM5090_FOUNDATION_METRICS_V1',rows=rows,all_profiles_pass=False,
            criteria_sha256=sha(criteria_path),criteria_path=str(criteria_path),source_summary_sha256=sha(run/'summary.json'),
            raw_observation_filtering=False,analyzer_sha256=sha(__file__))
        write(run/'foundation_metrics.json',result)
        return result
    names=contract['joint_names'];knee=[names.index(s+'_knee_joint') for s in ('left','right')];rows=[]
    for env in range(a['root'].shape[1]):
        t=a['episode_time'][:,env];firstreset=np.flatnonzero(np.diff(t)<0);end=firstreset[0]+1 if len(firstreset) else len(t)
        t=t[:end];mask=t>=10;root=a['root'][:end,env];palm=a['palm'][:end,env];v=a['palm_velocity'][:end,env]
        rot=Rotation.from_quat(root[:,[4,5,6,3]]);rpy=rot.as_euler('xyz');yaw=rpy[:,2]
        torso=Rotation.from_quat(a['torso_quat'][:end,env][:,[1,2,3,0]]).as_euler('xyz')
        local=palm-root[:,None,:3];cy,sy=np.cos(yaw),np.sin(yaw)
        localyaw=np.stack((cy[:,None]*local[:,:,0]+sy[:,None]*local[:,:,1],-sy[:,None]*local[:,:,0]+cy[:,None]*local[:,:,1],local[:,:,2]),-1)
        ref=a['reference_local'][:end,env];err=np.linalg.norm(localyaw-ref,axis=-1);gap=localyaw[:,0,1]-localyaw[:,1,1]
        expected=root[:,None,7:10]+np.cross(np.stack((yaw*0,yaw*0,root[:,12]),-1)[:,None,:],local)
        if 'reference_velocity_local' in a:rv=a['reference_velocity_local'][:end,env]
        else:
            rv=np.zeros_like(ref)
            # Legacy commanded reference is sampled-and-held four5ms steps.
            # Its intended velocity uses actual20ms command updates, avoiding
            # an artificial200Hz derivative spike from the held target.
            starts=np.r_[0,np.flatnonzero(np.diff(a['policy_update'][:end]))+1]
            for left,right in zip(starts[1:],np.r_[starts[2:],end]):rv[left:right]=(ref[left]-ref[left-1])/.02
        expected+=np.stack((cy[:,None]*rv[:,:,0]-sy[:,None]*rv[:,:,1],sy[:,None]*rv[:,:,0]+cy[:,None]*rv[:,:,1],rv[:,:,2]),-1)
        unwanted=v-expected;acc=np.diff(v,axis=0)/dt
        command=a['base_command'][:end,env];actualbody=np.stack((cy*root[:,7]+sy*root[:,8],-sy*root[:,7]+cy*root[:,8]),-1)
        moving=(np.linalg.norm(command[:,:2],axis=1)>.01)&mask
        # Paired 1s blocks retain physical advance while allowing normal gait.
        # The original instantaneous error and all200Hz observations are kept.
        block_errors=[]
        for second in range(10,int(c['episode_s'])):
            block=(t>=second)&(t<second+1)
            if block.sum()>100 and moving[block].mean()>.8:
                block_errors.append(actualbody[block].mean(0)-command[block,:2].mean(0))
        forward=(t>=12)&(t<20);stop=t>=c['episode_s']-3
        delta=np.diff(a['q_cmd'][:end,env],axis=0)/dt;change=(a['policy_update'][1:end]!=a['policy_update'][:end-1]);actionchange=np.diff(a['action'][:end,env],axis=0)[change]/.02
        from lift_curtain.control.falcon_contract import JOINT_EFFORT_LIMIT,OFFICIAL_TO_ISAACLAB
        el=np.asarray(JOINT_EFFORT_LIMIT)[list(OFFICIAL_TO_ISAACLAB)]
        leg=a['q'][:end,env][:,knee]
        spectral=(t>=12)&(t<20)
        if spectral.sum()>256:
            f,power=welch(unwanted[spectral,0,0],fs,nperseg=min(800,spectral.sum()));valid=(f>=.4)&(f<=10)
            peak=float(f[valid][np.argmax(power[valid])]);fc,coh=coherence(unwanted[spectral,0,0],leg[spectral,0],fs,nperseg=256)
            gaitcoh=float(coh[np.argmin(abs(fc-1.58))])
        else:peak=None;gaitcoh=None
        goal=read(run/'episode_results.json');episode=next((e for e in goal if e['env']==env),{})
        released=19. if int(a['profile'][0,env])==5 else 25.
        recovery=None
        if np.linalg.norm(a['force_truth'][:end,env],axis=-1).max()>.01:
            for idx in np.flatnonzero((t>=released)&(t<released+5)):
                if idx+100<=len(t) and np.max(err[idx:idx+100])<.07:
                    recovery=float(t[idx]-released);break
        row=dict(env=env,requested_gap_m=float(ref[-1,0,1]-ref[-1,1,1]),force_profile=int(a['profile'][0,env]),
            native_completed=bool(episode.get('completed_motion_program')),technical_failure=episode.get('technical_failure'),
            pelvis_mean_m=float(root[mask,2].mean()),pelvis_p10_m=float(np.quantile(root[mask,2],.1)),height_rmse_m=float(np.sqrt(np.mean((root[mask,2]-c['height'])**2))),
            knee_mean_each_rad=leg[mask].mean(0).tolist(),knee_p95_rad=float(np.quantile(leg[mask],.95)),
            torso_roll_pitch_rms_rad=float(np.sqrt(np.mean(torso[mask,:2]**2))),torso_roll_pitch_p95_rad=float(np.quantile(abs(torso[mask,:2]),.95)),
            palm_gap_mean_m=float(gap[mask].mean()),palm_gap_rmse_m=float(np.sqrt(np.mean((gap[mask]-(ref[mask,0,1]-ref[mask,1,1]))**2))),
            hand_forward_mean_each_m=localyaw[mask,:,0].mean(0).tolist(),hand_forward_p10_each_m=np.quantile(localyaw[mask,:,0],.1,axis=0).tolist(),
            hand_world_height_mean_each_m=palm[mask,:,2].mean(0).tolist(),hand_position_rmse_m=float(np.sqrt(np.mean(err[mask]**2))),
            hand_world_speed_p99_mps=float(np.quantile(np.linalg.norm(v[mask],axis=-1),.99)),hand_unwanted_speed_rms_mps=float(np.sqrt(np.mean(np.sum(unwanted[mask]**2,axis=-1)))),
            hand_acceleration_p95_mps2=float(np.quantile(np.linalg.norm(acc[mask[1:]],axis=-1),.95)),
            policy_action_change_rms_per_s=float(np.sqrt(np.mean(actionchange**2))),pd_target_change_rms_rad_s=float(np.sqrt(np.mean(delta[mask[1:]]**2))),
            speed_tracking_rmse_mps=float(np.sqrt(np.mean((actualbody[moving]-command[moving,:2])**2))) if moving.any() else None,
            speed_1s_block_rmse_mps=float(np.sqrt(np.mean(np.asarray(block_errors)**2))) if block_errors else None,
            forward_displacement_m=float(root[forward][-1,0]-root[forward][0,0]) if forward.any() else 0.,
            lateral_goal_error_m=abs(float(episode.get('lateral_error_m',float('inf')))),
            lateral_goal_2d_error_m=float(np.linalg.norm([root[-1,0]-root[np.searchsorted(t,32),0],episode.get('lateral_error_m',float('inf'))])) if c['foundation_level']>=1 else 0.,
            force_release_recovery_s=recovery,
            stopped_drift_m=float(np.linalg.norm(root[stop][-1,:2]-root[stop][0,:2])) if stop.any() else float('inf'),
            actual_effort_ratio_p99=float(np.quantile(abs(a['effort'][:end,env][mask])/el,.99)),
            dominant_unwanted_hand_frequency_hz=peak,knee_hand_coherence_near_1p58hz=gaitcoh,
            force_peak_each_n=np.linalg.norm(a['force_truth'][:end,env],axis=-1).max(0).tolist(),
            record_hz=fs,policy_update_hz=1/float(np.median(np.diff(a['time'][:end][np.r_[True,change]]))))
        limits=criteria['limits'];checks=dict(completed=row['native_completed'] and summary['failures']==0,
            height=row['pelvis_p10_m']>=limits['pelvis_p10_min_m'] and row['height_rmse_m']<=limits['height_rmse_max_m'],
            knees=row['knee_p95_rad']<=limits['knee_p95_max_rad'],torso=row['torso_roll_pitch_rms_rad']<=limits['torso_rms_max_rad'],
            reach=min(row['hand_forward_p10_each_m'])>=limits['hand_forward_p10_min_m'],gap=row['palm_gap_rmse_m']<=limits['gap_rmse_max_m'],
            hand_tracking=row['hand_position_rmse_m']<=limits['hand_position_rmse_max_m'],
            unwanted_motion=row['hand_unwanted_speed_rms_mps']<=limits['unwanted_speed_rms_max_mps'],
            acceleration=row['hand_acceleration_p95_mps2']<=limits['acceleration_p95_max_mps2'],
            effort=row['actual_effort_ratio_p99']<=1.)
        if c['foundation_level']>=1:
            checks.update(advance=row['forward_displacement_m']>=limits['forward_min_m'],
                tracking=row['speed_tracking_rmse_mps'] is not None and row['speed_tracking_rmse_mps']<=limits['speed_rmse_max_mps'],
                goal=row['lateral_goal_error_m']<=limits['goal_error_max_m'],stop=row['stopped_drift_m']<=limits['stop_drift_max_m'])
            if 'speed_1s_block_rmse_max_mps' in limits:
                checks['tracking_1s']=row['speed_1s_block_rmse_mps'] is not None and row['speed_1s_block_rmse_mps']<=limits['speed_1s_block_rmse_max_mps']
                checks['goal_2d']=row['lateral_goal_2d_error_m']<=limits['goal_error_max_m']
        if c['foundation_level']>=3 and max(row['force_peak_each_n'])>.01:
            checks['force_release_recovery']=recovery is not None and recovery<=limits.get('force_release_recovery_max_s',5.)
        row['checks']=checks;row['foundation_gate']=all(checks.values());rows.append(row)
    result=dict(schema='SIM5090_FOUNDATION_METRICS_V1',rows=rows,all_profiles_pass=bool(rows and all(r['foundation_gate'] for r in rows)),
        criteria_sha256=sha(criteria_path),criteria_path=str(criteria_path),source_summary_sha256=sha(run/'summary.json'),
        analyzer_sha256=sha(__file__),source_raw_chunks_sha256={str(f):sha(f) for f in sorted((run/'proprio_200hz').glob('*.npz'))},
        spectral_note='Frequency/coherence is exploratory. Normal gait, controller defects, policy oscillation and contact responses are not separated by a peak alone.',raw_observation_filtering=False)
    write(run/'foundation_metrics.json',result)
    with (run/'foundation_metrics.csv').open('w',newline='') as handle:
        writer=csv.DictWriter(handle,list(rows[0]),lineterminator='\n');writer.writeheader();writer.writerows(rows)
    return result

if __name__=='__main__':
    import sys
    print(analyze(sys.argv[1]))
