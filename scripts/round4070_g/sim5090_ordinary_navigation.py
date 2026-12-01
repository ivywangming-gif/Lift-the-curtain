"""Normal binary-mode FALCON navigation, then the preserved stationary probe.

Commands use onboard vision, encoders/IMU and foot odometry only. Native body
positions in save_navigation are retrospective evaluation, never control input.
"""
import numpy as np


def visual_heading_command(e,goal):
    """Align the preserved reference pose to the currently observed plane."""
    angle=np.arctan2(goal['normal'][1],-goal['normal'][0])
    error=np.arctan2(np.sin(e.protocol.get('visual_heading_target_rad',0.)-angle),
                     np.cos(e.protocol.get('visual_heading_target_rad',0.)-angle))
    e.navigation_heading_integral=float(np.clip(getattr(e,'navigation_heading_integral',0.)+error*.02,-.4,.4))
    command=np.clip(.8*error+.10*e.navigation_heading_integral,-.08,.08)
    return float(command),float(error)


def visible_lateral_center(e):
    """Current visual edge(s), with initially observed width if one is cropped."""
    guidance=e.guidance;edge=guidance.live
    if edge is None or not edge.valid or guidance.capture_pose is None:return None
    normal=np.asarray(edge.plane_normal_robot);tangent=np.array([normal[1],-normal[0],0.])
    tangent/=max(np.linalg.norm(tangent),1e-9)
    if edge.left_visible and edge.right_visible:center=(edge.left_robot_m+edge.right_robot_m)/2
    elif guidance.initial_boundary is not None:
        initial=guidance.initial_boundary
        width=np.linalg.norm(initial.left_robot_m-initial.right_robot_m)
        center=edge.left_robot_m-width/2*tangent if edge.left_visible else edge.right_robot_m+width/2*tangent
    else:return None
    transform=np.linalg.inv(e.odom.pose)@guidance.capture_pose
    return transform[:3,:3]@center+transform[:3,3]


def current_visual_side_error(e,goal):
    """Current RGB-D edge residual; no accumulated world-position target."""
    center=visible_lateral_center(e);initial=e.guidance.initial_boundary
    if center is None or initial is None:return None
    width=float(np.linalg.norm(initial.left_robot_m-initial.right_robot_m))
    tangent=np.array([goal['normal'][1],-goal['normal'][0],0.])
    tangent/=max(np.linalg.norm(tangent),1e-9)
    uncertainty=float(e.guidance.live.uncertainty_m)
    allowance=(width-e.args.swept_width_m)/2-e.args.candidate_margin_m-uncertainty
    if allowance<=0:return None
    sign=1 if e.args.side=='left' else -1
    residual=float(np.dot(center,tangent)+sign*allowance)
    record=dict(time_s=e.elapsed*e.dt,error_m=residual,allowance_m=allowance,
        measured_original_width_m=width,center_robot_m=center.tolist(),
        tangent_robot=tangent.tolist(),source='Current onboard RGBD/FK/short-latency odometry transform only')
    if not hasattr(e,'visual_side_records'):e.visual_side_records=[]
    e.visual_side_records.append(record)
    return residual,tangent


def navigation_commands(e):
    t=e.elapsed*e.dt;p=e.protocol;test=e.args.ordinary_test
    if not hasattr(e,'navigation_records'):
        e.navigation_records=[];e.navigation_leg=0;e.navigation_after_stop='leg'
        e.navigation_stop_duration=0.;e.navigation_target=None
    if e.phase in ('extend','hold','retract','final_settle'):
        command=e.legacy_commands()
        if e.phase=='complete' and test=='workflow':
            e.transition('normal_side_prepare','PROBE_RETURN_COMPLETED_BEFORE_RGBD_SIDE')
        return command
    if e.phase=='protected_extend':e.transition('normal_pass_prepare','RETRACT_ARMS_BEFORE_NORMAL_GAIT_PASSAGE')
    velocity=np.zeros(3);walk=False
    goal=e.current_visible_goal() if test in ('dock','side','workflow') else None
    if e.phase=='settle' and t>=p.get('settle_s',14.):
        if test=='pass' and p.get('skip_probe_for_known_free_pass'):
            e.transition('normal_pass_prepare','CONTROLLED_KNOWN_FREE_PASS_DIAGNOSTIC_NO_SUPERVISION_LABEL')
        elif test=='pass':e.start_motion()
        else:e.transition('normal_gait_prepare','RETRACTED_REFERENCE_AND_OFFICIAL_WALK_HEIGHT')
    if e.phase=='normal_gait_prepare' and t-e.phase_entered>=3.:
        e.transition('normal_tap','OFFICIAL_BINARY_WALK_ZERO_VELOCITY_TAPPING')
    if e.phase=='normal_tap':
        walk=True
        if t-e.phase_entered>=1.:
            if test in ('dock','side','workflow') and p.get('visual_heading_before_approach'):
                e.navigation_after_align='normal_approach';e.navigation_stop_duration=0.
                e.transition('normal_visual_align','VISIBLE_PLANE_ALIGNMENT_BEFORE_APPROACH')
            else:e.transition('normal_move' if test=='locomotion' else 'normal_approach','NORMAL_TRAINING_RANGE_COMMAND')
    if e.phase=='normal_move':
        walk=True;targets=p['locomotion_targets_odom_m']
        target=np.asarray(targets[e.navigation_leg],float);delta=target-e.odom.pose[:2,3]
        distance=float(np.linalg.norm(delta));e.navigation_target=target
        if distance<=p.get('normal_brake_distance_m',.08):
            e.navigation_after_stop='leg';e.transition('normal_brake','ODOMETRY_TARGET_BRAKE')
        elif t-e.phase_entered>15.:e.abort('NORMAL_GAIT_TARGET_TIMEOUT')
        else:velocity[:2]=e.odom.pose[:2,:2].T@(delta/max(distance,1e-6)*p['normal_speed_mps'])
    if e.phase=='normal_approach':
        walk=True
        if goal is None:
            e.navigation_after_stop='abort_vision';e.transition('normal_brake','FRESH_RGBD_LOST_STOP')
        else:
            normal=np.asarray(goal['normal']);point=goal['point']
            body_gap=float(normal@(-point)/max(abs(normal[0]),.5))
            speed=max(0.,float(e.filtered_velocity[0]))
            boundary=p['dock_body_distance_m']+p.get('braking_latency_s',.25)*speed+p.get('braking_fixed_allowance_m',.02)
            e.dock_decisions.append(dict(time_s=t,body_gap_m=body_gap,brake_body_gap_m=boundary,gap_each_m=goal['gap_each_m'].tolist(),input_source='RGBD plane in current encoder/IMU robot frame'))
            if body_gap<=boundary:
                e.navigation_after_stop='probe' if test!='side' else 'side';e.transition('normal_brake','RGBD_BODY_TARGET_AND_MEASURED_SPEED_BRAKE')
                e.stop_info.update(stop_command_time_s=t,stop_command_odom=e.odom.pose.tolist(),visual_body_gap_at_stop_m=body_gap)
            else:
                velocity[0]=p['normal_speed_mps']
                center=visible_lateral_center(e)
                velocity[1]=0. if center is None else float(np.clip(.8*center[1],-.08,.08))
                velocity[2]=visual_heading_command(e,goal)[0]
    if e.phase=='normal_brake':
        velocity[:]=0.;walk=t-e.phase_entered<1.
        align=p.get('visual_heading_before_stand',False) and test in ('dock','side','workflow')
        if align and goal is not None:velocity[2]=visual_heading_command(e,goal)[0]
        if t-e.phase_entered>=1.:
            e.transition('normal_visual_align' if align else 'normal_stand','ZERO_TRANSLATION_BEFORE_VISUAL_HEADING_AND_STAND')
    if e.phase=='normal_visual_align':
        walk=True;velocity[:]=0.
        if goal is None:e.abort('VISUAL_HEADING_LOST_NO_BLIND_ROTATION')
        else:
            velocity[2],error=visual_heading_command(e,goal)
            # Plane orientation is a navigation tolerance. Gait-rate peaks
            # are monitored by the unchanged guards, not an exact-stop test
            # while the policy is deliberately in its tapping mode.
            quiet=abs(error)<p.get('visual_heading_tolerance_rad',.045)
            e.navigation_stop_duration=e.navigation_stop_duration+.02 if quiet else 0.
            if e.navigation_stop_duration>=p.get('visual_heading_hold_s',.5):
                e.navigation_stop_duration=0.;velocity[:]=0.
                destination=getattr(e,'navigation_after_align','normal_stand')
                walk=destination=='normal_approach'
                e.transition(destination,'VISIBLE_PLANE_HEADING_ALIGNED_BEFORE_NEXT_PHASE')
            elif t-e.phase_entered>p.get('visual_heading_timeout_s',14.):e.abort('VISUAL_HEADING_ALIGNMENT_TIME_BUDGET')
    if e.phase=='normal_stand':
        from sim5090_ordinary_odometry import settled_motion
        settled=settled_motion(e.filtered_velocity,e.odom.last_yaw_rate,e.last_command[0].cpu().numpy())
        e.navigation_stop_duration=e.navigation_stop_duration+.02 if settled else 0.
        if e.navigation_stop_duration>=1.5:
            e.navigation_stop_duration=0.
            if e.navigation_after_stop=='leg':
                e.navigation_records.append(dict(step=e.elapsed,time_s=t,leg=e.navigation_leg,target_odom_m=e.navigation_target.tolist(),actual_estimated_odom_m=e.odom.pose[:2,3].tolist()))
                e.navigation_leg+=1
                if e.navigation_leg==len(p['locomotion_targets_odom_m']):e.transition('complete','NORMAL_MOVEMENT_AND_SETTLED_STOP_SEQUENCE_FINISHED')
                else:e.transition('normal_gait_prepare','NEXT_GOAL_NO_FIXED_STEP_COUNT')
            elif e.navigation_after_stop=='abort_vision':
                if p.get('stationary_visual_reacquisition',False):
                    e.navigation_vision_recoveries=getattr(e,'navigation_vision_recoveries',0)+1
                    if e.navigation_vision_recoveries>2:e.abort('VISION_REACQUISITION_LIMIT_NO_BLIND_FORWARD')
                    else:e.transition('normal_vision_reacquire','VISION_LOST_BODY_STOPPED_BEFORE_FRESH_RELOCALIZATION')
                else:e.abort('VISION_LOST_BRAKED_NO_BLIND_FORWARD')
            elif e.navigation_after_stop=='side_done':
                e.transition('normal_pass_prepare' if test=='workflow' or p.get('side_then_pass',False) else 'complete','VISUAL_SIDE_POSITION_SETTLED')
            elif e.navigation_after_stop=='pass_done':e.transition('complete','ODOMETRY_STOP_FINISHED_NATIVE_FULL_BODY_AUDIT_SEPARATE')
            else:
                e.stop_info.update(stopped_sim_time_s=t,stopped_odom=e.odom.pose.tolist())
                e.transition('normal_probe_prepare' if e.navigation_after_stop=='probe' else 'normal_side_prepare','BODY_SETTLED_BEFORE_REFERENCE_CHANGE')
        elif t-e.phase_entered>8.:e.abort('NORMAL_GAIT_STOP_NOT_SETTLED')
    if e.phase=='normal_vision_reacquire':
        e.navigation_stop_duration=e.navigation_stop_duration+.02 if goal is not None else 0.
        if e.navigation_stop_duration>=.5:
            e.navigation_stop_duration=0.
            e.transition('normal_gait_prepare','FRESH_RGBD_RECOVERED_WHILE_STOPPED_REMEASURE_GOAL')
        elif t-e.phase_entered>5.:e.abort('STATIONARY_RGBD_RELOCALIZATION_FAILED')
    if e.phase=='normal_probe_prepare':
        if p.get('governed_probe_preparation',False):
            target=np.asarray(p['initial_upper_reference'])
            arrived=np.max(np.abs(e.upper[0].cpu().numpy()-target))<.015
            quiet=arrived and np.max(e.legal_surface_velocity.max_abs_x)<.10 and np.max(e.legal_surface_velocity.max_norm)<.20
            e.navigation_prepare_settled_s=getattr(e,'navigation_prepare_settled_s',0.)+.02 if quiet else 0.
            if e.navigation_prepare_settled_s>=1. and t-e.phase_entered>=10.:
                if goal is None:e.abort('NO_FRESH_RGBD_BEFORE_STATIONARY_PROBE')
                else:e.start_motion()
            elif t-e.phase_entered>p.get('probe_prepare_timeout_s',40.):e.abort('PROBE_PREPARATION_NOT_SETTLED_BOUNDED_STOP')
        elif t-e.phase_entered>=10.:
            if goal is None:e.abort('NO_FRESH_RGBD_BEFORE_STATIONARY_PROBE')
            else:e.start_motion()
    if e.phase=='normal_side_prepare':
        # Remain stationary during a short, bounded fresh-frame recovery.
        # No blind translation or rotation is permitted on visual loss.
        if goal is None:
            if t-e.phase_entered>5.:e.abort('NO_FRESH_RGBD_FOR_SIDE_TARGET')
        elif t-e.phase_entered>=4.:
            if p.get('current_rgbd_lateral_servo',False):
                if current_visual_side_error(e,goal) is not None:e.transition('normal_side_tap','FRESH_VISIBLE_LATERAL_GOAL_NO_ACCUMULATED_ODOMETRY_TARGET')
                else:e.abort('NO_LEGAL_OR_VISIBLE_SIDE_CANDIDATE')
            else:
                e.start_side_target()
                if e.phase=='side_move':e.transition('normal_side_move','VISIBLE_EDGES_AND_LEGAL_SWEPT_WIDTH')
    if e.phase=='normal_side_tap':
        walk=True
        if t-e.phase_entered>=1.:e.transition('normal_side_move','BINARY_TAPPING_BEFORE_NORMAL_LATERAL_COMMAND')
    if e.phase=='normal_side_move':
        walk=True
        if goal is None:e.navigation_after_stop='abort_vision';e.transition('normal_brake','SIDE_VISUAL_LOSS_STOP')
        elif p.get('current_rgbd_lateral_servo',False):
            visible=current_visual_side_error(e,goal)
            if visible is None:e.abort('NO_LEGAL_OR_VISIBLE_SIDE_CANDIDATE')
            else:
                error,tangent=visible
                if abs(error)<.025:e.navigation_after_stop='side_done';e.transition('normal_brake','CURRENT_RGBD_LATERAL_GOAL_BRAKE')
                elif t-e.phase_entered>20:e.abort('SIDE_NORMAL_GAIT_TIME_BUDGET')
                else:
                    velocity[:2]=np.sign(error)*p['normal_speed_mps']*tangent[:2]
                    velocity[2]=visual_heading_command(e,goal)[0]
        else:
            delta=np.asarray(e.candidate)-e.odom.pose[:2,3];distance=float(np.linalg.norm(delta))
            if distance<.08:e.navigation_after_stop='side_done';e.transition('normal_brake','SIDE_CANDIDATE_BRAKE')
            elif t-e.phase_entered>20:e.abort('SIDE_NORMAL_GAIT_TIME_BUDGET')
            else:velocity[:2]=e.odom.pose[:2,:2].T@(delta/distance*p['normal_speed_mps'])
    if e.phase=='normal_pass_prepare' and t-e.phase_entered>=10.:
        target=np.asarray(p.get('pass_upper_reference',p['initial_upper_reference']))
        arrived=np.max(np.abs(e.upper[0].cpu().numpy()-target))<.015
        quiet=np.max(e.legal_surface_velocity.max_abs_x)<.10 and np.max(e.legal_surface_velocity.max_norm)<.20
        if not p.get('governed_pass_preparation',False) or (arrived and quiet):
            e.navigation_pass_start=e.odom.pose[:2,3].copy()
            e.transition('normal_pass_tap','KNOWN_FREE_CURTAIN_INSTRUCTED_PASS_NOT_TRAVERSABILITY_DECISION')
        elif t-e.phase_entered>40.:e.abort('PROTECTIVE_PASS_REFERENCE_NOT_SETTLED')
    if e.phase=='normal_pass_tap':
        walk=True
        if t-e.phase_entered>=1.:e.transition('normal_pass_advance','PROTECTIVE_BENT_ELBOWS_NORMAL_WALK')
    if e.phase=='normal_pass_advance':
        walk=True
        distance=float(e.odom.pose[0,3]-e.navigation_pass_start[0])
        target=float(p.get('pass_forward_distance_m',e.args.cloth_stand_off_m+.75))
        if distance>=target:e.navigation_after_stop='pass_done';e.transition('normal_brake','BOUNDED_PASS_GOAL_BRAKE')
        elif t-e.phase_entered>20:e.abort('NORMAL_PASSAGE_TIME_BUDGET')
        else:velocity[0]=float(p.get('contact_walk_speed_mps',.22))
    # All native motor, contact, fall and near-surface guards remain in parents.
    if walk and velocity[2]==0:
        cap=float(p.get('pass_heading_cap_rad_s',.2)) if e.phase=='normal_pass_advance' else .2
        velocity[2]=float(np.clip(-.8*np.arctan2(e.odom.pose[1,0],e.odom.pose[0,0]),-cap,cap)) if np.linalg.norm(velocity[:2]) else 0.
    if e.phase in ('aborted','complete'):velocity[:]=0.;walk=False
    protective=e.phase.startswith('normal_pass_')
    initial_pass=e.phase=='settle' and test=='pass'
    desired=(p.get('pass_upper_reference',p['initial_upper_reference']) if protective or initial_pass
             else p['initial_upper_reference'] if e.phase in ('normal_probe_prepare','extend')
             else p['walking_upper_reference'])
    preparation_scale=1.
    if ((e.phase=='normal_probe_prepare' and p.get('governed_probe_preparation',False)) or
        (e.phase=='normal_pass_prepare' and p.get('governed_pass_preparation',False))):
        # Synchronized own encoders/IMU/FK estimate; never native scene state.
        # This limits the previously uncovered raising transition only.
        vx=float(np.max(e.legal_surface_velocity.max_abs_x));speed=float(np.max(e.legal_surface_velocity.max_norm))
        preparation_scale=float(np.clip(min((.16-vx)/.06,(.35-speed)/.15),0.,1.))
    e.governor_scale=preparation_scale
    slew=.003*preparation_scale
    e.upper+=(e.torch.tensor(desired,device=e.device)[None]-e.upper).clamp(-slew,slew)
    old=e.reference_local.clone();e.reference_local[:]=e.torch.tensor(e._fk(e.upper[0].cpu().numpy()),device=e.device)
    e.reference_velocity_local=(e.reference_local-old)/.02
    height=.75 if e.phase in ('normal_gait_prepare','normal_tap','normal_move','normal_approach','normal_side_move','normal_pass_prepare') or walk else e.args.height
    e.heights+=(height-e.heights).clamp(-.0002,.0002)
    e.command=e.torch.tensor(velocity[None],device=e.device,dtype=e.upper.dtype);e.last_command=e.command.clone()
    e.walk=e.torch.tensor([float(walk)],device=e.device);e.goal_y=e.torch.zeros(1,device=e.device)
    e.command_rows.append(dict(step=e.elapsed,time_s=t,phase=e.phase,alpha=e.alpha,body_command=velocity.tolist(),walk_binary=int(walk),height_command=float(e.heights[0]),upper_reference=e.upper[0].cpu().tolist(),odometry=e.odom.pose.tolist(),legal_surface_abs_x_mps=e.legal_surface_velocity.max_abs_x.tolist(),legal_surface_norm_mps=e.legal_surface_velocity.max_norm.tolist(),governor_scale=e.governor_scale))
    return e.command


def save_navigation(e,result):
    records=getattr(e,'navigation_records',[])
    result['normal_gait_stop_records']=records
    rows=e.standing_rows
    if not rows:return
    times=np.array([r['time_s'] for r in rows]);roots=np.array([r['root'] for r in rows])
    baseline=roots[(times>=12)&(times<14),:2].mean(0)
    if e.args.ordinary_test=='side' and e.protocol.get('current_rgbd_lateral_servo',False):
        records=getattr(e,'visual_side_records',[]);last=records[-1] if records else {}
        y=float(roots[-100:,1].mean());sign=1 if e.args.side=='left' else -1
        native_error=abs(y-sign*last.get('allowance_m',999))
        actual_motion=abs(float(y-baseline[1]))
        clean=e.phase=='complete' and not e.physical_error and not e.failures and not e.test_error
        result['visual_side_servo']=dict(records=records,native_final_y_audit_only_m=y,
            native_nominal_side_goal_error_audit_only_m=native_error,actual_lateral_motion_audit_only_m=actual_motion,
            scope='Far-field visible-edge lateral positioning only; no cloth contact, passage or traversability label')
        result['acceptance']['side']=bool(clean and records and abs(last['error_m'])<.10 and native_error<.12 and actual_motion>.05)
    if e.args.ordinary_test=='pass':
        result['acceptance']['safe_advance']=bool(e.phase=='complete' and not e.physical_error and not e.failures and not e.test_error and roots[-1,0]-baseline[0]>.5)
        result['safe_advance_definition']='Complete bounded motion, no guards, native audit forward displacement >0.5m; NOT full-body passage or a traversability label'
    if e.args.ordinary_test!='locomotion':return
    errors=[]
    for row in records:
        i=int(np.argmin(abs(times-row['time_s'])))
        actual=roots[i,:2]-baseline;error=float(np.linalg.norm(actual-np.asarray(row['target_odom_m'])))
        row.update(actual_displacement_audit_only_m=actual.tolist(),native_target_error_audit_only_m=error);errors.append(error)
    result['acceptance']['locomotion']=bool(e.phase=='complete' and not e.physical_error and not e.failures and not e.test_error and len(records)==len(e.protocol['locomotion_targets_odom_m']) and max(errors,default=999)<.12)
