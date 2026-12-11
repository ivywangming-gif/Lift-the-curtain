"""Recompute engineering recovery evidence from immutable Native telemetry."""
from __future__ import annotations
import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
import sys
import numpy as np
from scipy.spatial.transform import Rotation

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from lift_curtain.control.falcon_contract import ISAACLAB_TO_OFFICIAL, JOINT_EFFORT_LIMIT
OUT=ROOT/'outputs/round4070_comprehensive_traversability/sim5090_core_v1/core_v4/experiment_a/final_r5/r2m_final_v1/INFRASTRUCTURE_CLOSURE_20261211'
REPORT=ROOT/'research/round4070_comprehensive_traversability/sim5090_core_v1/experiment_a/infrastructure_closure_20261211'
RUNS=ROOT/'outputs/round4070_comprehensive_traversability/sim5090_skills_v1/ordinary_skills_queue'

def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load_chunks(index):
    parts=[]
    for row in read(index)['chunks']:
        p=Path(row['path'])
        if sha(p)!=row['sha256']:raise ValueError('RAW_HASH_MISMATCH:'+str(p))
        with np.load(p,allow_pickle=False) as z:parts.append({k:z[k].copy() for k in z.files})
    return {k:np.concatenate([p[k] for p in parts]) for k in parts[0]}
def rot(q):return Rotation.from_quat(np.asarray(q)[...,[1,2,3,0]]).as_matrix()
def write_csv(path,rows):
    if not rows:return
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w') as f:
        w=csv.DictWriter(f,fieldnames=fields,restval='NA',lineterminator='\n');w.writeheader()
        w.writerows({key:('NA' if value is None else value) for key,value in row.items()} for row in rows)
def f(value):return float(value)

def plot_mechanism(rows):
    """Plot synchronized native robot/cloth signals around retract onset."""
    import matplotlib.pyplot as plt
    wanted=[('EMPTY','return'),('S3','settle_boundary'),('S4','immediate_release'),
            ('S5','settle_4cm'),('S6','fine_solver16')]
    fig,ax=plt.subplots(5,1,figsize=(12,15),sharex=True)
    palette=plt.get_cmap('tab10').colors
    for color,(scene,group) in enumerate(wanted):
        entry=next((r for r in rows if r['scene']==scene and r['group']==group),None)
        if entry is None:continue
        run=RUNS/entry['run'];d=read(run/'native_contract.json')
        with np.load(run/'standing_trace.npz',allow_pickle=False) as z:
            time=z['time_s'];phase=z['phase'];root=z['root'];tip=z['tip'];ri0=np.flatnonzero(phase=='retract')
            if not len(ri0):continue
            ri=int(ri0[0]);t0=time[ri];x=time-t0;mask=(x>=-1)&(x<=12)
            spec=read(run/'effective_scene.json')['asset']['scene_config'];plane=float(spec['geometry']['center_x_m'])
            depth=(tip[:,:,0]-plane)*1000
            ax[0].plot(x[mask],depth[mask,0],color=palette[color],ls='-',label=scene+' L')
            ax[0].plot(x[mask],depth[mask,1],color=palette[color],ls='--',label=scene+' R')
            delta=(root[:,:2]-root[ri,:2])*1000
            ax[2].plot(x[mask],delta[mask,0],color=palette[color],ls='-',label=scene+' dx')
            ax[2].plot(x[mask],delta[mask,1],color=palette[color],ls='--',label=scene+' dy')
            ax[3].plot(x[mask],np.linalg.norm(root[mask,7:9],axis=1),color=palette[color],label=scene)
            legal=load_chunks(run/'legal_proprio_200hz/index.json');order=list(ISAACLAB_TO_OFFICIAL)
            qerr=(legal['q_cmd']-legal['q'])[:,order][:,15:].reshape(-1,2,7)
            effort=legal['effort'][:,order]/np.asarray(JOINT_EFFORT_LIMIT)
            tt=legal['time']-t0;km=(tt>=-1)&(tt<=12)
            ax[1].plot(tt[km],np.sqrt((qerr[km]**2).mean((1,2))),color=palette[color],ls='-',label=scene+' q err')
            ax[1].plot(tt[km],np.abs(effort[km,15:]).max(1),color=palette[color],ls=':',label=scene+' effort ratio')
            if (run/'cloth_guard_200hz/index.json').exists():
                cloth=load_chunks(run/'cloth_guard_200hz/index.json');ct=cloth['time_s']-t0;cm=(ct>=-1)&(ct<=12)
                ax[4].plot(ct[cm],cloth['speed_mps'][cm],color=palette[color],label=scene+' cloth node')
            else:ax[4].text(.02,.88-color*.14,scene+': cloth N/A (rigid/empty)',transform=ax[4].transAxes,color=palette[color])
    for a,title in zip(ax,['Hand tip depth vs initial plane (mm)','Upper joint RMS error / effort limit ratio','Body translation from retract onset (mm)','Root planar speed (m/s)','Maximum surface node speed (m/s)']):
        a.axvline(0,color='black',lw=.8,ls='--');a.set_ylabel(title);a.grid(alpha=.25);a.legend(ncol=3,fontsize=7,loc='best')
    ax[-1].set_xlabel('Time from first retract control command (s)')
    fig.suptitle('Synchronized Native telemetry; 200 Hz state sources; no contact-force inference',fontsize=12)
    fig.tight_layout();fig.savefig(REPORT/'FIGURES'/'STOP_RETRACT_MECHANISM_ALIGNED.png',dpi=150);plt.close(fig)

def analyze(run,scene,group):
    with np.load(run/'standing_trace.npz',allow_pickle=False) as z:d={k:z[k].copy() for k in z.files}
    legal=load_chunks(run/'legal_proprio_200hz/index.json')
    raw=load_chunks(run/'proprio_200hz/index.json')
    if not np.array_equal(d['step'],legal['step']):raise ValueError('PROPRIO_TIMELINE_NOT_ALIGNED')
    names=read(run/'native_body_inventory.json')['body_names'];torso=names.index('torso_link')
    time=d['time_s'];base=(time>=13)&(time<=14)
    phase=d['phase'];idx=np.flatnonzero(phase=='retract');ri=int(idx[0]) if len(idx) else len(time)-1
    settle_idx=np.flatnonzero(phase=='final_settle')
    recovery_end=int(settle_idx[-1]) if len(settle_idx) else len(time)-1
    tail=(time>=time[recovery_end]-1.)&(time<=time[recovery_end])
    rr=rot(d['body_quat'][:,torso]);relative=np.einsum('tji,thj->thi',rr,d['tip']-d['body_pos'][:,torso,None,:])
    tip_error=np.linalg.norm(relative[tail].mean(0)-relative[base].mean(0),axis=1)
    world_error=np.linalg.norm(d['tip'][tail].mean(0)-d['tip'][base].mean(0),axis=1)
    handids=[names.index(s+'_rubber_hand') for s in ('left','right')]
    orientation=[]
    for h in handids:
        r=np.einsum('tji,tjk->tik',rr,rot(d['body_quat'][:,h]))
        a=Rotation.from_matrix(r[base]).mean();b=Rotation.from_matrix(r[tail]).mean()
        orientation.append(f((a.inv()*b).magnitude()*180/np.pi))
    post=(np.arange(len(time))>=ri)&(np.arange(len(time))<=recovery_end)
    delta=d['root'][:,:3]-d['root'][ri,:3]
    largest=int(np.argmax(np.where(post,np.linalg.norm(delta[:,:2],axis=1),-1)))
    own=d['root'][:,7:10];gyro=d['root'][:,10:13]
    speed=np.linalg.norm(own[:,:2],axis=1)
    v95=f(np.quantile(speed[tail],.95));g95=f(np.quantile(np.linalg.norm(gyro[tail],axis=1),.95))
    hv95=f(np.quantile(np.linalg.norm(d['hand_link_velocity'][tail],axis=2).max(1),.95))
    span=f(np.ptp(d['root'][tail,:2],axis=0).max())
    ordinary=read(run/'ordinary_skill_result.json')
    spec=read(run/'effective_scene.json')['asset']['scene_config'];plane=spec['geometry']['center_x_m']
    depth=d['tip'][:,:,0]-plane
    probing=np.isin(phase,['extend','hold'])
    pre=(phase=='hold') | ((np.arange(len(time))>=max(0,ri-20))&(np.arange(len(time))<ri))
    qerr=(legal['q_cmd']-legal['q'])[:,list(ISAACLAB_TO_OFFICIAL)][:,15:].reshape(-1,2,7)
    effort=legal['effort'][:,list(ISAACLAB_TO_OFFICIAL)]/np.asarray(JOINT_EFFORT_LIMIT)
    rel_ok=bool(np.max(tip_error)<=.020 and max(orientation)<=5.)
    stable=bool(v95<=.05 and g95<=.15 and hv95<=.10 and span<=.010)
    clean=not ordinary.get('physical_error') and not ordinary.get('failures') and not ordinary.get('technical_error')
    row=dict(scene=scene,group=group,run=run.name,steps=len(time),native_dt_s=f(np.median(np.diff(time))),
        terminal_phase=ordinary['phase'],physical_error=ordinary.get('physical_error'),technical_error=ordinary.get('technical_error'),
        old_full_return=ordinary['acceptance']['full_return'],old_motion_quality=ordinary['acceptance']['motion_quality'],
        torso_relative_left_return_mm=1000*f(tip_error[0]),torso_relative_right_return_mm=1000*f(tip_error[1]),
        torso_relative_left_orientation_deg=orientation[0],torso_relative_right_orientation_deg=orientation[1],
        world_left_return_mm=1000*f(world_error[0]),world_right_return_mm=1000*f(world_error[1]),
        retract_start_s=f(time[ri]),max_post_retract_translation_mm=1000*f(np.linalg.norm(delta[largest,:2])),
        max_translation_time_s=f(time[largest]),max_translation_dx_mm=1000*f(delta[largest,0]),max_translation_dy_mm=1000*f(delta[largest,1]),
        final_dx_mm=1000*f(delta[tail,0].mean()),final_dy_mm=1000*f(delta[tail,1].mean()),
        peak_post_retract_root_speed_mps=f(speed[post].max()),final_root_speed_p95_mps=v95,final_root_angular_p95_rps=g95,
        final_hand_link_speed_p95_mps=hv95,final_root_xy_span_mm=1000*span,
        peak_left_depth_mm=1000*f(depth[probing,0].max()),peak_right_depth_mm=1000*f(depth[probing,1].max()),
        pre_retract_left_error_rms_rad=f(np.sqrt((qerr[pre,0]**2).mean())),pre_retract_right_error_rms_rad=f(np.sqrt((qerr[pre,1]**2).mean())),
        pre_retract_effort_ratio_peak=f(np.abs(effort[pre,15:]).max()),
        upper_reference_max_cycle_step_rad=f(np.abs(np.diff(legal['upper_ref'],axis=0)).max()),
        actual_base_command_max=f(np.abs(legal['base_command']).max()),
        post_retract_min_root_height_m=f(d['root'][post,2].min()),
        post_retract_peak_tilt_rad=f(np.max(d['tilt'][post])),
        post_retract_left_foot_shift_mm=1000*f(np.linalg.norm(d['feet'][recovery_end,0,:2]-d['feet'][ri,0,:2])),
        post_retract_right_foot_shift_mm=1000*f(np.linalg.norm(d['feet'][recovery_end,1,:2]-d['feet'][ri,1,:2])),
        new_relative_return=rel_ok,new_final_stability=stable,new_kinematic_recovery=bool(rel_ok and stable and clean),
        actual_passage_count=len(ordinary.get('full_body_passage_records',[])),passage_acceptance=ordinary['acceptance'].get('passage'),
        mobility_test='PASSAGE_EXECUTED' if ordinary.get('full_body_passage_records') else 'NOT_EXECUTED_NO_MOBILITY_CLAIM',
        release_certified='NOT_ESTABLISHED',raw_legal_chunks_sha256_verified=True)
    # A disjoint enclosing box proves separation; overlapping boxes prove
    # nothing. This is an offline certificate, never a control/termination gate.
    lib=read(ROOT/'outputs/round4070_comprehensive_traversability/sim5090_v2/native_calibration01/native_collision_library_5090.json')
    parts=[p for p in lib['parts'] if any(n in p['body_name'] for n in ('wrist','elbow','rubber_hand'))]
    clearance=[];geo=None
    if (run/'geometry_audit_states/index.json').exists():geo=load_chunks(run/'geometry_audit_states/index.json')
    if geo is not None:
        selection=np.flatnonzero((geo['time_s']>=time[recovery_end]-1.)&(geo['time_s']<=time[recovery_end]))
        for gi in selection[::20]:
            nodes=geo['positions'][gi];lo=nodes.min(0);hi=nodes.max(0)
            rotations=rot(geo['body_quat'][gi]);dist=[]
            for p in parts:
                bi=p['body_index'];v=np.asarray(p['vertices_body_m'])@rotations[bi].T+geo['body_pos'][gi,bi]
                gap=np.maximum(np.maximum(lo-v.max(0),v.min(0)-hi),0.)
                dist.append(np.linalg.norm(gap))
            clearance.append(min(dist))
    elif scene=='S3':
        wall=read(run/'core_initial_rigid_clearance.json')['actual_front_x_m']
        for ti in np.flatnonzero(tail)[::20]:
            rotations=rot(d['body_quat'][ti]);mx=[]
            for p in parts:
                bi=p['body_index'];v=np.asarray(p['vertices_body_m'])@rotations[bi].T+d['body_pos'][ti,bi];mx.append(v[:,0].max())
            clearance.append(max(0.,wall-max(mx)))
    elif scene=='EMPTY':row['release_certified']='NO_OBSTACLE_CONTROL'
    if clearance:
        row['final_forearm_cloth_or_wall_AABB_lower_bound_mm']=1000*f(min(clearance))
        row['release_certified']='DISJOINT_BOUNDING_VOLUMES' if min(clearance)>.012 else 'NOT_ESTABLISHED_BY_CONSERVATIVE_BOXES'
    if 'foot_net_force_w' in d:
        force=np.linalg.norm(d['foot_net_force_w'],axis=2)
        row.update(foot_sensor='NATIVE_TENSOR',min_left_foot_force_n=f(force[:,0].min()),min_right_foot_force_n=f(force[:,1].min()),
            post_retract_both_feet_below_1N_s=f(np.sum((force[post]<1.).all(1))*row['native_dt_s']),
            post_retract_max_left_air_time_s=f(d['foot_current_air_time'][post,0].max()),post_retract_max_right_air_time_s=f(d['foot_current_air_time'][post,1].max()))
    else:row['foot_sensor']='CALLBACK_UNAVAILABLE_DO_NOT_INFER_FLIGHT'
    timeline=[]
    order=list(ISAACLAB_TO_OFFICIAL)
    actual_q=legal['q'][:,order];command_q=legal['q_cmd'][:,order]
    commanded_velocity=np.r_[np.zeros((1,29)),np.diff(command_q,axis=0)/np.diff(time)[:,None]]
    onset=np.flatnonzero(post&(np.linalg.norm(delta[:,:2],axis=1)>.010))
    row['root_translation_10mm_onset_s']=f(time[onset[0]]) if len(onset) else None
    row['final_recovery_sample_s']=f(time[recovery_end])
    row['upper_PD_target_max_cycle_step_rad']=f(np.abs(np.diff(command_q[:,15:],axis=0)).max())
    for i in range(0,len(time),4):
        timeline.append(dict(run=run.name,time_s=f(time[i]),phase=str(phase[i]),left_depth_mm=1000*f(depth[i,0]),right_depth_mm=1000*f(depth[i,1]),
            upper_reference=json.dumps(legal['upper_ref'][i].tolist()),
            left_error_rms_rad=f(np.sqrt((qerr[i,0]**2).mean())),right_error_rms_rad=f(np.sqrt((qerr[i,1]**2).mean())),
            effort_peak_ratio=f(np.abs(effort[i,15:]).max()),root_dx_mm=1000*f(delta[i,0]),root_dy_mm=1000*f(delta[i,1]),root_speed_mps=f(speed[i]),
            root_gyro_rps=f(np.linalg.norm(gyro[i])),base_command=json.dumps(legal['base_command'][i].tolist())))
        timeline[-1].update(left_wrist_pitch_q=f(actual_q[i,20]),left_wrist_pitch_qcmd=f(command_q[i,20]),
            right_wrist_pitch_q=f(actual_q[i,27]),right_wrist_pitch_qcmd=f(command_q[i,27]),
            upper_dqcmd_peak_rps=f(np.abs(commanded_velocity[i,15:]).max()),
            left_wrist_pitch_policy_output=f(raw['action'][i].reshape(-1)[20]),right_wrist_pitch_policy_output=f(raw['action'][i].reshape(-1)[27]),
            left_wrist_pitch_effort_nm=f(legal['effort'][i,order[20]]),right_wrist_pitch_effort_nm=f(legal['effort'][i,order[27]]))
        if 'com_pos' in d:
            timeline[-1].update(com_pos=json.dumps(d['com_pos'][i].tolist()),
                com_vel=json.dumps(d['com_vel'][i].tolist()),
                foot_velocity=json.dumps(d['foot_velocity'][i].tolist()))
        if 'foot_net_force_w' in d:
            timeline[-1]['foot_net_force_w']=json.dumps(d['foot_net_force_w'][i].tolist())
    core=read(run/'core_trial_result.json')
    row['legal_motor_response_events']=core.get('blocked_reference_events',[])
    if (run/'cloth_guard_200hz/index.json').exists():
        cloth=load_chunks(run/'cloth_guard_200hz/index.json')
        peak=int(np.argmax(cloth['speed_mps']))
        row.update(cloth_initial_300ms_speed_peak_mps=f(cloth['speed_mps'][cloth['time_s']<=.3].max()),
            cloth_all_speed_peak_mps=f(cloth['speed_mps'][peak]),cloth_speed_peak_time_s=f(cloth['time_s'][peak]),
            cloth_speed_peak_phase=str(cloth['phase'][peak]),
            cloth_max_neighbor_stretch=f(cloth['stretch'].max()),
            cloth_max_attachment_drift_mm=1000*f(max(cloth['drift_top_m'].max(),cloth['drift_other_m'].max())),
            cloth_guard_chunks_sha256_verified=True)
    return row,timeline,(time,depth,delta,speed,qerr,phase,legal)

def main():
    REPORT.mkdir(parents=True,exist_ok=True);(REPORT/'FIGURES').mkdir(exist_ok=True)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    items=[]
    for p in sorted(OUT.glob('REGISTRATION_*.json')):
        reg=read(p)
        for task in reg['tasks']:items.append((Path(task['run']),task['scene_family'],reg['group']))
    for scene in ('S1','S4','S5','S6'):
        matches=list(RUNS.glob('r2m_expa_physical_modeling_infra_patch3_'+scene+'_offsets_*'))
        for p in matches:
            if (p/'core_trial_result.json').exists() and not read(p/'run_config.json').get('engineering_forced_retract_after_s'):
                # Source protocol distinguishes the registered 1.52s controls.
                protocol=read(read(p/'run_config.json')['standing_protocol'])
                if not protocol.get('engineering_forced_retract_after_s'):items.append((p,scene,'PATCH3_FULL'))
    rows=[];timeline=[]
    for run,scene,group in items:
        if not (run/'ordinary_skill_result.json').exists():continue
        row,ts,arrays=analyze(run,scene,group);rows.append(row);timeline+=ts
        t,depth,delta,speed,qerr,phase,legal=arrays
        fig,ax=plt.subplots(4,1,figsize=(11,10),sharex=True)
        ax[0].plot(t,depth*1000);ax[0].set_ylabel('Tip depth (mm)');ax[0].legend(['Left','Right'])
        ax[1].plot(t,delta[:,:3]*1000);ax[1].set_ylabel('Root delta (mm)');ax[1].legend(['X','Y','Z'])
        ax[2].plot(t,np.sqrt((qerr*qerr).mean(2)));ax[2].set_ylabel('Arm tracking RMS (rad)')
        ax[3].plot(t,speed);ax[3].set_ylabel('Root planar speed (m/s)');ax[3].set_xlabel('Native simulation time (s)')
        for a in ax:
            a.axvline(row['retract_start_s'],color='k',ls='--',lw=.7);a.grid(alpha=.25)
        fig.suptitle(scene+' / '+group+' / '+run.name,fontsize=9);fig.tight_layout()
        fig.savefig(REPORT/'FIGURES'/f'{scene}_{group}_{run.name[-16:]}.png',dpi=140);plt.close(fig)
    write_csv(REPORT/'OLD_VS_NEW_RECOVERY.csv',rows);write_csv(REPORT/'RETRACT_TIMELINE.csv',timeline)
    plot_mechanism(rows)
    (REPORT/'RECOVERY_METRICS.json').write_text(json.dumps(dict(evaluation=read(OUT/'EVALUATION_DEFINITION.json'),
        caveat='Kinematic recovery is not release or post-return mobility certification. Old acceptance preserved.',runs=rows),indent=2,allow_nan=False)+'\n')
    numerical=[]
    old=OUT.parent/'PHYSICAL_MODELING_INFRA_PATCH3_20261211'
    sources=[old/'MINIMAL_NATIVE_WALL02_MOVING_EXPLICIT_DT005_20261211',
             old/'MINIMAL_NATIVE_WALL02_MOVING_EXPLICIT_DT0025_20261211']
    sources+=sorted(OUT.glob('MINIMAL*'))
    for directory in sources:
        p=directory/'SUMMARY.json'
        if not p.exists():continue
        summary=read(p);reg=read(directory/'REGISTRATION.json')
        data=np.genfromtxt(directory/'paired_probe_telemetry.csv',delimiter=',',names=True)
        names=data.dtype.names
        def series(name):
            return np.asarray(data[name],dtype=float) if name in names else np.asarray([],dtype=float)
        cloth_speed=series('wall_cloth_max_node_speed_mps')
        numerical.append(dict(run=directory.name,status=summary['status'],steps=summary['native_steps'],
            dt_s=summary['physics_dt_s'],columns=reg.get('mesh_columns',25),rows=reg.get('mesh_rows',33),
            physx_iterations_requested=reg.get('physx_solver_iterations_requested'),
            no_wall_final_probe_vx=summary['no_wall_probe_final_speed_x_mps'],wall_final_probe_vx=summary['wall_probe_final_speed_x_mps'],
            no_wall_final_cloth_max_displacement_m=summary.get('no_wall_cloth_max_displacement_m'),
            wall_final_cloth_max_displacement_m=summary.get('wall_cloth_max_displacement_m'),
            wall_initial_max_node_speed_mps=summary.get('wall_initial_max_node_speed_mps'),
            wall_peak_node_speed_mps=max(float(cloth_speed.max()) if len(cloth_speed) else 0.,summary.get('wall_initial_max_node_speed_mps',0.)),
            wall_min_directional_node_gap_m=float(series('wall_cloth_to_wall_surface_gap_m').min()) if len(series('wall_cloth_to_wall_surface_gap_m')) else None,
            wall_max_neighbor_stretch=float(series('wall_max_neighbor_stretch').max()) if len(series('wall_max_neighbor_stretch')) else None,
            wall_max_attachment_drift_m=float(series('wall_max_attachment_drift_m').max()) if len(series('wall_max_attachment_drift_m')) else None,
            telemetry_sha256=sha(directory/'paired_probe_telemetry.csv'),
            control_frequency_confound='NO_ROBOT_OR_CONTROLLER_IN_THIS_MINIMAL_TEST'))
    write_csv(REPORT/'NUMERICAL_SENSITIVITY.csv',numerical)
    state=read(ROOT/'outputs/round4070_comprehensive_traversability/sim5090_skills_v1/ORDINARY_SKILLS_CHECKPOINT.json')
    ids={p.name for p,_,g in items if g!='PATCH3_FULL'}
    attempts={a['id']:a for a in state['attempts'] if a['id'] in ids}
    dispositions={a['id']:a for a in state['completed'] if a['id'] in ids}
    accounting=[]
    for run_id in sorted(ids):
        a=attempts.get(run_id,{});done=dispositions.get(run_id,{})
        p=RUNS/run_id
        result=read(p/'ordinary_skill_result.json') if (p/'ordinary_skill_result.json').exists() else {}
        summary=read(p/'summary.json') if (p/'summary.json').exists() else {}
        accounting.append(dict(run=run_id,kind='G1',native_started=bool(a.get('native_charged')),
            steps=a.get('native_physics_steps',0),status=done.get('status','RUNNING_OR_PENDING'),reason=done.get('reason'),
            physical_error=result.get('physical_error'),technical_error=result.get('technical_error'),
            native_guard_failure_count=len(result.get('failures',[])),
            passage=result.get('acceptance',{}).get('passage'),
            sampled_gpu_peak_mib=summary.get('resource_peak',{}).get('gpu_mib'),
            sampled_rss_peak_mib=summary.get('resource_peak',{}).get('rss_mib'),
            summary_sha256=sha(p/'summary.json') if summary else None))
    for p in sorted(OUT.iterdir()):
        if not p.is_dir() or not p.name.startswith(('MINIMAL_','PVC_')):continue
        summary=read(p/'SUMMARY.json') if (p/'SUMMARY.json').exists() else {}
        if not summary and not (p/'REGISTRATION.json').exists():continue
        accounting.append(dict(run=p.name,kind='NO_G1',native_started=True,
            steps=summary.get('native_steps',summary.get('explicit_steps_executed',0)),
            status=summary.get('status','ZERO_STEP_STARTUP_FAILURE'),
            reason=None if summary else 'PhysxSurfaceDeformableBodyAPI Python binding unavailable; corrected via generic USD ApplyAPI',
            reset_callback_count=summary.get('reset_physics_callback_count'),
            summary_sha256=sha(p/'SUMMARY.json') if summary else None))
    write_csv(REPORT/'ENGINEERING_RUN_ACCOUNTING.csv',accounting)
    totals=dict(generated_utc=datetime.now(timezone.utc).isoformat(),
        native_attempts=sum(bool(r['native_started']) for r in accounting),
        actual_physics_runs=sum(r['steps']>0 for r in accounting),
        explicit_physics_steps=sum(r['steps'] for r in accounting),
        preflight_dispositions=sum(not r['native_started'] for r in accounting),
        native_zero_step_failures=sum(r['native_started'] and r['steps']==0 and 'FAIL' in r['status'] for r in accounting),
        formal_labels_generated=0,training_updates=0,calibration_runs=0,
        central_native_used=state['native_invocations_used'],central_allocation=state['native_allocation'],
        standalone_runs_accounted_separately=True,
        state={k:state.get(k) for k in ('status','worker_pid','current_job','remaining_jobs','resources')})
    (REPORT/'ENGINEERING_RUN_ACCOUNTING.json').write_text(json.dumps(totals,indent=2)+'\n')
    print('ANALYZED',len(rows),'runs',len(timeline),'timeline rows')
if __name__=='__main__':main()
