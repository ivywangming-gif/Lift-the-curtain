"""Bounded original-FALCON ordinary-curtain skills; no traversability decisions.

References follow one position/orientation-constrained joint path and its exact
reverse. Native motor guards, original actor residual and PD slew remain in the
parent; the quarantined encoder-reset/Cartesian-release branch is never called.
"""
import copy
import time
from pathlib import Path
import numpy as np
from run_sim5090_v1 import ROOT,read,write,sha
from sim5090_standing_probe import StandingProbeSkills
from sim5090_falcon_foundation import FoundationSkills
from sim5090_falcon_foundation_contact import _finite_json


def walk_observation_step(previous,target,duration):
    if not duration:return target
    if previous is None:previous=target*0
    return previous+(target-previous).clamp(-.02/duration,.02/duration)


def validate_ordinary_arguments(a):
    from lift_curtain.control.falcon_contract import JOINT_POS_LOWER,JOINT_POS_UPPER
    if (a.mode!='eval' or a.checkpoint is not None or a.num_envs!=1 or not a.record_200hz
            or not a.official_upper_residual or not a.fixed_height or a.perturbation_n!=0
            or abs(a.physics_dt-.005)>1e-9 or a.foundation_contact not in ('empty','normal')):
        raise ValueError('ORDINARY_REQUIRES_ORIGINAL_ACTOR_EVAL_1ENV_RAW200HZ_NORMAL_RESIDUAL')
    for path in (a.standing_protocol,a.initial_pose,a.foundation_bank,a.foundation_criteria):
        if path is None or not path.is_file():raise ValueError('ORDINARY_REQUIRED_FILE: '+str(path))
    p=read(a.standing_protocol);q=np.asarray(p['joint_reference_path'])
    # Bounded empty-target calibration inside the original FALCON yaw-command
    # training range [-1, 1] rad/s. This is a command cap, not a motor limit.
    heading_cap=float(p.get('heading_rate_cap_rad_s',.10))
    if not np.isfinite(heading_cap) or not .10<=heading_cap<=.30:
        raise ValueError('ORDINARY_HEADING_COMMAND_CAP_OUTSIDE_CALIBRATION_RANGE')
    if not 0<=float(p.get('walk_observation_transition_s',0.))<=1.:
        raise ValueError('ORDINARY_WALK_OBSERVATION_TRANSITION_RANGE')
    if (q.ndim!=2 or q.shape[1]!=14 or len(q)<3 or not np.isfinite(q).all()
            or (q<JOINT_POS_LOWER[15:]+.025).any() or (q>JOINT_POS_UPPER[15:]-.025).any()):
        raise ValueError('ORDINARY_REFERENCE_PATH_INVALID')
    initial=read(a.initial_pose);bank=read(a.foundation_bank)
    if p.get('single_hand_nudge_v40') and p.get('nudge_controlled_start') and a.foundation_contact=='normal':
        if not all(k in initial for k in ('minimum_initial_clearance_m','chosen_stand_off_m')):raise ValueError('MISSING_RECORDED_NATIVE_INITIAL_ENVELOPE_AUDIT')
        initial_gap=initial['minimum_initial_clearance_m']+a.cloth_stand_off_m-initial['chosen_stand_off_m']
        if initial_gap<.008:raise ValueError('INITIAL_NATIVE_ENVELOPE_OVERLAPS_OR_LACKS_MARGIN:'+str(initial_gap))
    for key,shape in (('q',(29,)),('qdot',(29,)),('q_cmd',(29,)),('upper_reference',(14,)),('root_state',(13,))):
        v=np.asarray(initial[key])
        if v.shape!=shape or not np.isfinite(v).all():raise ValueError('INVALID_RECORDED_INITIAL_STATE_'+key)
    for name,digest in initial['source_sha256'].items():
        if sha(Path(name))!=digest:raise ValueError('INITIALIZATION_SOURCE_HASH_CHANGED')
    if sha(Path(bank['urdf']))!=bank['urdf_sha256']:raise ValueError('REFERENCE_URDF_CHANGED')
    if p.get('controlled_load_release',False) or p.get('encoder_cartesian_retract',False):
        raise ValueError('QUARANTINED_CONTROLLER_FORBIDDEN')
    if not .75<=a.height<=.77 or not .35<=a.cloth_stand_off_m<=1.60:raise ValueError('ORDINARY_TASK_RANGE')
    if a.ordinary_test in ('dock','side','workflow') and (a.rgbd_config is None or not a.rgbd_config.is_file()):raise ValueError('RGBD_CONFIGURATION_REQUIRED')
    if not p.get('isolated_stationary_contact',False) and (a.rgbd_config is None or not a.rgbd_config.is_file()):
        raise ValueError('RGBD_CONFIG_REQUIRED_UNLESS_ISOLATED_STATIONARY_CONTACT')
    if p.get('hand_speed_policy','absolute_world_v1') not in ('absolute_world_v1','ordinary_locomotion_relative_v2','ordinary_locomotion_yield_v3','ordinary_known_cloth_diagnostic_v34'):
        raise ValueError('UNKNOWN_HAND_SPEED_POLICY')
    if p.get('hand_speed_policy','').startswith('ordinary_locomotion_') and not p.get('normal_gait_navigation'):
        raise ValueError('RELATIVE_LOCOMOTION_POLICY_REQUIRES_NORMAL_NAVIGATION')
    if p.get('normal_gait_navigation'):
        if p.get('walk_observation_transition_s',0)!=0 or not .21<=p['normal_speed_mps']<=.4:
            raise ValueError('NORMAL_GAIT_REQUIRES_BINARY_WALK_AND_TRAINED_SPEED')
        if len(p['walking_upper_reference'])!=14 or not np.isfinite(p['walking_upper_reference']).all():raise ValueError('INVALID_WALK_REFERENCE')
        wr=np.asarray(p['walking_upper_reference'])
        if (wr<JOINT_POS_LOWER[15:]+.025).any() or (wr>JOINT_POS_UPPER[15:]-.025).any():raise ValueError('WALK_REFERENCE_OUTSIDE_LIMITS')
        if a.ordinary_test=='locomotion' and a.foundation_contact!='empty':raise ValueError('LOCOMOTION_VALIDATION_EMPTY_ONLY')
    if a.scene_config:
        source=read(a.scene_config);s=source['scene_config']
        if source['scene_id']!='BI_A01_BASIC_CLOTH' or s.get('wall') is not None:raise ValueError('ORDINARY_FREE_CURTAIN_ONLY')
        if s.get('diagnostic_width_nudge_v40'):
            if not p.get('single_hand_nudge_v40'):raise ValueError('WIDTH_ASSET_REQUIRES_NEW_NUDGE_PROTOCOL')
            base=read(ROOT/'research/round4070_comprehensive_traversability/bimanual_v1_assets/scene_specs/BI_A01_BASIC_CLOTH.json')['scene_config']
            if s['physics']!=base['physics'] or s['topology']!=base['topology']:raise ValueError('WIDTH_MATERIAL_OR_TOPOLOGY_CHANGED')
            g=s['geometry']
            if not 1.2<=g['width_m']<=1.6 or abs(g['height_m']+g['bottom_z_m']-2.02)>1e-8 or not .01<=g['bottom_z_m']<=.65:raise ValueError('WIDTH_GEOMETRY_INVALID')
            return
        if s.get('diagnostic_short_curtain'):
            base=read(ROOT/'research/round4070_comprehensive_traversability/bimanual_v1_assets/scene_specs/BI_A01_BASIC_CLOTH.json')['scene_config']
            if s['physics']!=base['physics'] or s['topology']!=base['topology']:raise ValueError('SHORT_CURTAIN_MATERIAL_TOPOLOGY_CHANGED')
            g=s['geometry'];b=base['geometry']
            if abs(g['height_m']+g['bottom_z_m']-b['height_m']-b['bottom_z_m'])>1e-8 or g['width_m']!=b['width_m'] or not ((.30<=g['bottom_z_m']<=.65 and s.get('diagnostic_knee_curtain_v34') and p.get('feedback_passage_v34')) or .65<=g['bottom_z_m']<=.85):
                raise ValueError('SHORT_CURTAIN_GEOMETRY_INVALID')


class OrdinarySkills(StandingProbeSkills):
    def build_task(self,stage):
        self.args.standing_test='contact'
        super().build_task(stage)
        self.phase='settle';self.reference_path=np.asarray(self.protocol['joint_reference_path'])
        self.motion_origin=None;self.motion_clock=0.;self.previous_legal_tips=None;self.legal_tip_velocity=np.zeros((2,3));self.governor_scale=1.;self.alpha=0.;self.command_rows=[];self.pass_audit=[]
        self.pass_stable=0;self.candidate=None;self.stopped_duration=0.;self.approach_attempts=0
        self.motion_complete=False;self.virtual_plane=None;self.last_odom_update=-1
        self.phase_before_motion='settle'
        self.goal_freshness_events=[]
        from sim5090_ordinary_odometry import FootConstrainedOdometry
        self.odom=FootConstrainedOdometry()
        if self.args.ordinary_test=='virtual_approach':
            # Known empty-scene task target relative to start, not simulator pose.
            self.virtual_plane=float(self.protocol.get('virtual_target_distance_m',self.args.cloth_stand_off_m))

    def encoder_poses(self):
        joints=dict(zip(self.robot.joint_names,self.robot.data.joint_pos[0].detach().cpu().numpy()))
        return {name:self.kinematics.pose(name,joints) for name in ('torso_link','left_ankle_roll_link','right_ankle_roll_link','left_rubber_hand','right_rubber_hand')}

    def initialize_task(self,stage):
        super().initialize_task(stage)
        if self.protocol.get('task_space_reference_speed_mps'):
            from sim5090_ordinary_path_timing import ReferencePathTiming
            self.path_timing=ReferencePathTiming(self.reference_path,self.kinematics,
                self.tip_offsets.cpu().numpy(),self.protocol['task_space_reference_speed_mps'],self.args.upper_target_rate)
            write(self.args.run_root/'path_timing_contract.json',dict(schema='EXISTING_PATH_TIME_PARAMETERIZATION_V1',
                speed_mps=self.path_timing.speed,effective_surface_arc_m=self.path_timing.length,duration_s=self.path_timing.duration,
                spatial_path_unchanged=True,physical_motor_limits_unchanged=True,reference_joint_slew_rad_s=self.args.upper_target_rate,
                note='Candidate reference speed, not certified actual speed.12cm orientation radius; half-cosine velocity ramps.'))
        from sim5090_ordinary_surface_velocity import HandSurfaceVelocity
        self.legal_surface_velocity=HandSurfaceVelocity(self.hand_vertices)
        self.settled=0
        write(self.args.run_root/'ordinary_contract.json',dict(
            protocol_sha256=sha(self.args.standing_protocol),test=self.args.ordinary_test,
            original_onnx_sha256=sha(ROOT/'external_inputs/falcon/g1_29dof.onnx'),
            learned_residual_retained=True,encoder_PD_target_reset=False,
            reference='Joint path fitted to full 3D hand point and orientation; exact reversed return',
            control_inputs='Onboard RGB-D, encoders, IMU and foot odometry only',
            geometric_truth='Initialization, unchanged safety and retrospective outcome audit only',
            controlled_initialization=self.args.ordinary_test in ('reach','pass'),
            hand_speed_policy=self.protocol.get('hand_speed_policy','absolute_world_v1'),
            stationary_hand_speed_caps=('legacy world-X .20m/s and surface norm .50m/s are read-only diagnostics'
                if self.protocol.get('deployment_consistent_online_v1') else
                'absolute world X .20m/s, total .50m/s legacy hard stop'),
            native_joint_torque_contact_fall_guards_retained=True,
            no_traversability_model=True,no_supervised_labels=True,no_PPO=True))

    def reset(self,ids):
        super().reset(ids)
        # Curriculum initial side is an explicit, visible-width task instruction;
        # never presented as autonomous visual navigation.
        if len(ids) and self.args.ordinary_test=='pass' and self.protocol.get('controlled_side_initialization',False):
            width=float(self.args.visible_width_m);swept=float(self.args.swept_width_m or .70)
            offset=(width-swept)/2-self.args.candidate_margin_m
            if offset<0:raise ValueError('NO_LEGAL_CONTROLLED_CANDIDATE')
            root=self.robot.data.root_state_w[ids].clone()
            root[:,1]=(1 if self.args.side=='left' else -1)*offset
            self.robot.write_root_state_to_sim(root,env_ids=ids)

    def constrain_upper_targets(self,target):
        return target  # Keep original actor gravity/tracking bias and normal PD slew.

    def external_forces(self):
        self.force_current=self.torch.zeros((1,2,3),device=self.device)
        return self.force_current,True

    def current_visible_goal(self):
        if self.vision_enabled:
            t=self.elapsed*self.dt
            if t>=10 and (self.elapsed-self.last_capture>=20 or time.monotonic()-self.last_capture_wall>=.20) and len(self.visual_records)<self.protocol.get('max_visual_frames',1600):
                self.capture()
            goal=self.vision_goal
            age=time.monotonic()-self.last_vision_wall
            if (self.protocol.get('bounded_fresh_goal_recapture',False) and
                    getattr(self,'frontal_observation',None) is not None and age>.30):
                # A bounded actual sensor refresh, not retimestamping old data.
                # The existing .30s gate and no-blind-forward rule remain.
                self.goal_freshness_events.append(dict(time_s=t,reason='ONE_ACTUAL_RGBD_RECAPTURE_BEFORE_CONTROL',prior_wall_age_s=age,prior_step_age=self.elapsed-self.last_vision_step))
                self.capture();goal=self.vision_goal
            if (not self.latest_vision_valid or goal is None or self.elapsed-self.last_vision_step>40
                    or time.monotonic()-self.last_vision_wall>.30):
                if self.protocol.get('bounded_fresh_goal_recapture',False):
                    self.goal_freshness_events.append(dict(time_s=t,reason='FRESHNESS_GATE_REJECT_STOP',wall_age_s=time.monotonic()-self.last_vision_wall,step_age=self.elapsed-self.last_vision_step,latest_plane_valid=bool(self.latest_vision_valid),frontal_plane_present=getattr(self,'frontal_observation',None)is not None))
                return None
            relative=np.linalg.inv(self.odom.pose)@goal['capture_odometry']
            point=relative[:3,:3]@goal['point']+relative[:3,3];normal=relative[:3,:3]@goal['normal']
            q=dict(zip(self.robot.joint_names,self.robot.data.joint_pos[0].cpu().numpy()))
            tips=[]
            for h,side in enumerate(('left','right')):
                p=self.kinematics.pose(side+'_rubber_hand',q);tips.append(p[:3,3]+p[:3,:3]@self.tip_offsets[h].cpu().numpy())
            return dict(goal,normal=normal,point=point,gap_each_m=np.array([normal@(v-point)/max(abs(normal[0]),.5) for v in tips]))
        if self.virtual_plane is not None:
            q=dict(zip(self.robot.joint_names,self.robot.data.joint_pos[0].cpu().numpy()))
            tips=[]
            for h,side in enumerate(('left','right')):
                p=self.kinematics.pose(side+'_rubber_hand',q);local=p[:3,3]+p[:3,:3]@self.tip_offsets[h].cpu().numpy()
                tips.append(self.odom.pose[:3,:3]@local+self.odom.pose[:3,3])
            normal=self.odom.pose[:3,:3].T@np.array([-1.,0.,0.])
            return dict(gap_each_m=self.virtual_plane-np.asarray(tips)[:,0],normal=normal,point=None)
        return None

    def path_reference(self,alpha):
        index=float(np.clip(alpha,0,1))*(len(self.reference_path)-1);i=min(int(index),len(self.reference_path)-2)
        return self.reference_path[i]*(1-(index-i))+self.reference_path[i+1]*(index-i)

    def commands(self):
        if self.ready and self.protocol.get('normal_gait_navigation'):
            from sim5090_ordinary_navigation import navigation_commands
            return navigation_commands(self)
        return self.legacy_commands()

    def legacy_commands(self):
        if not self.ready:return super().commands()
        t=self.elapsed*self.dt;p=self.protocol;test=self.args.ordinary_test
        vx=vy=yawrate=0.;alpha=0.;goal=None
        if test in ('virtual_approach','dock','side'):goal=self.current_visible_goal()
        if self.phase=='settle' and t>=p.get('settle_s',14.):
            if test in ('virtual_approach','dock','side'):
                if goal is not None:self.transition('approach','FRESH_VISIBLE_OR_EMPTY_TASK_TARGET')
                elif t>19:self.abort('NO_RELIABLE_RGBD')
            else:self.start_motion()
        if self.phase=='approach':
            escape=(abs(float(self.odom.pose[1,3]))>.16 or abs(float(np.arctan2(self.odom.pose[1,0],self.odom.pose[0,0])))>.45)
            if escape:
                self.stop_info['control_escape_reason']='LEGAL_ODOMETRY_CORRIDOR_OR_HEADING_ESCAPE';self.transition('brake','ODOMETRY_CORRIDOR_STOP')
            elif goal is None:self.transition('brake','VISUAL_UNRELIABLE_STOP')
            else:
                gap=float(np.min(goal['gap_each_m']));speed=max(.0,float(self.filtered_velocity[0]))
                # Body stop and remaining arm reach evaluated together. This is
                # an experimental brake boundary, never a docking certificate.
                boundary=max(float(p.get('brake_gap_m',.18)),.08+p.get('brake_tip_bound_m',.065)*(speed/.22)**2+self.odom.uncertainty_m)
                self.dock_decisions.append(dict(time_s=t,gap_m=gap,boundary_m=boundary,odom=self.odom.pose.tolist()))
                if gap<=boundary:self.transition('brake','BOUNDED_BRAKE_PLUS_REMAINING_ARM_WORKSPACE')
                else:
                    vx=p.get('approach_speed_mps',.12)
                    normal=goal['normal'];heading_cap=float(p.get('heading_rate_cap_rad_s',.10))
                    yawrate=float(np.clip(.8*np.arctan2(-normal[1],-normal[0]),-heading_cap,heading_cap))
                    vy=float(np.clip(-.5*self.odom.pose[1,3],-.05,.05))
        if self.phase=='brake':
            if 'stop_command_time_s' not in self.stop_info:
                self.stop_info.update(stop_command_time_s=t,stop_command_odom=self.odom.pose.tolist())
            from sim5090_ordinary_odometry import settled_motion
            settled=settled_motion(self.filtered_velocity,self.odom.last_yaw_rate,self.last_command[0].cpu().numpy())
            self.stopped_duration=self.stopped_duration+.02 if settled else 0.
            if self.stopped_duration>=1.:
                self.stop_info.update(stopped_sim_time_s=t,stopped_odom=self.odom.pose.tolist(),remaining_gap_each_m=None if goal is None else goal['gap_each_m'].tolist())
                if self.stop_info.get('control_escape_reason'):
                    self.abort(self.stop_info['control_escape_reason'])
                elif goal is None:
                    # Stop safely. A later fresh frame may restart, never creep.
                    if self.approach_attempts<2:self.approach_attempts+=1;self.transition('wait_visible','WAIT_FOR_FRESH_VISION')
                    else:self.abort('VISION_NOT_RELIABLE_AFTER_STOP')
                elif test=='side':self.start_side_target()
                else:self.start_motion()
            elif t-self.phase_entered>7:self.abort('STOP_NOT_SETTLED')
        if self.phase=='wait_visible':
            if goal is not None:self.stopped_duration=0.;self.transition('approach','FRESH_RELOCALIZATION_AFTER_COMPLETE_STOP')
            elif t-self.phase_entered>4:self.abort('VISION_NOT_RECOVERED')
        if self.phase=='side_move':
            if goal is None:self.abort('SIDE_VISION_UNRELIABLE_STOP')
            else:
                delta=np.asarray(self.candidate)-self.odom.pose[:2,3];distance=np.linalg.norm(delta)
                if distance<.05:self.transition('side_settle','CANDIDATE_ODOMETRY_TOLERANCE')
                elif t-self.phase_entered>18:self.abort('SIDE_GOAL_TIME_BUDGET')
                else:
                    velocity=np.clip(.7*delta,-.10,.10);r=self.odom.pose[:2,:2];local=r.T@velocity;vx,vy=map(float,local)
                    yawrate=float(np.clip(-.8*np.arctan2(self.odom.pose[1,0],self.odom.pose[0,0]),-.1,.1))
        if self.phase=='side_settle':
            from sim5090_ordinary_odometry import settled_motion
            if goal is None:self.abort('SIDE_VISION_UNRELIABLE_DURING_SETTLE')
            else:
                distance=np.linalg.norm(np.asarray(self.candidate)-self.odom.pose[:2,3])
                settled=distance<.05 and settled_motion(self.filtered_velocity,self.odom.last_yaw_rate,self.last_command[0].cpu().numpy())
                self.stopped_duration=self.stopped_duration+.02 if settled else 0.
                if self.stopped_duration>=2:self.transition('complete','LEGAL_CANDIDATE_CONTINUOUSLY_SETTLED_NO_PASSAGE_CLAIM')
                elif t-self.phase_entered>7:self.abort('SIDE_SETTLE_NOT_CONFIRMED')
        if self.motion_origin is not None and self.phase not in ('aborted','complete','side_move','side_settle','protected_extend','protected_advance'):
            if p.get('legal_velocity_reference_governor',False):
                speed=np.max(abs(self.legal_tip_velocity[:,0]));norm=np.max(np.linalg.norm(self.legal_tip_velocity,axis=1))
                if p.get('legal_surface_velocity_governor',False):
                    speed=float(np.max(self.legal_surface_velocity.max_abs_x));norm=float(np.max(self.legal_surface_velocity.max_norm))
                self.governor_scale=float(np.clip(min((.13-speed)/.07,(.32-norm)/.14),0.,1.))
                self.motion_clock+=.02*self.governor_scale
                d=self.motion_clock
            else:d=t-self.motion_origin
            ext=self.path_timing.duration if hasattr(self,'path_timing') else p.get('probe_extension_s',14.)
            hold=p.get('hold_s',2.);ret=ext if hasattr(self,'path_timing') else p.get('probe_retract_s',14.);end=ext+hold+ret
            if d<ext:self.set_motion_phase('extend');alpha=self.path_timing.progress(d) if hasattr(self,'path_timing') else self.smooth(d/ext)
            elif d<ext+hold:self.set_motion_phase('hold');alpha=1.
            elif d<end:self.set_motion_phase('retract');alpha=self.path_timing.progress(d-ext-hold,reverse=True) if hasattr(self,'path_timing') else 1-self.smooth((d-ext-hold)/ret)
            elif d<end+p.get('final_settle_s',4.):self.set_motion_phase('final_settle');alpha=0.
            else:
                self.motion_complete=True
                if test=='pass':self.transition('protected_extend','KNOWN_FREE_CURTAIN_TASK_INSTRUCTION')
                else:self.transition('complete','COMMANDED_FULL_REFERENCE_RETURN_FINISHED')
        if self.phase=='protected_extend':
            fraction=float(p.get('protective_reference_fraction',.8));alpha=fraction*self.smooth((t-self.phase_entered)/10.)
            if t-self.phase_entered>=10:
                self.stopped_duration=0.;self.transition('protected_advance','PROTECTIVE_HAND_REFERENCE_HELD_BEFORE_ADVANCE')
        if self.phase=='protected_advance':
            alpha=float(p.get('protective_reference_fraction',.8))
            goal_x=float(p.get('pass_forward_goal_odom_m',self.args.cloth_stand_off_m+.70))
            goal_reached=float(self.odom.pose[0,3])>=goal_x
            from sim5090_ordinary_odometry import settled_motion
            if goal_reached and settled_motion(self.filtered_velocity,self.odom.last_yaw_rate,self.last_command[0].cpu().numpy()):
                self.stopped_duration+=.02
                if self.stopped_duration>=1.:self.transition('complete','COMMANDED_ODOMETRY_GOAL_AND_STOP; PHYSICAL_PASS_AUDIT_IS_SEPARATE')
            elif t-self.phase_entered>p.get('pass_time_s',26.):self.abort('PASSAGE_NOT_COMPLETED_WITHIN_BOUNDED_TASK')
            else:
                self.stopped_duration=0.
                # No geometry truth used for locomotion; explicit known-free
                # task goal plus encoder/IMU odometry and unchanged protection.
                vx=0. if goal_reached else float(p.get('pass_speed_mps',.10))
                target_y=float(self.protocol.get('commanded_odom_y_m',0.))
                vy=float(np.clip(.6*(target_y-self.odom.pose[1,3]),-.05,.05))
                yawrate=float(np.clip(-.8*np.arctan2(self.odom.pose[1,0],self.odom.pose[0,0]),-.1,.1))
        self.alpha=alpha
        desired=self.torch.tensor(self.path_reference(alpha),device=self.device,dtype=self.upper.dtype)
        slew=self.args.upper_target_rate*.02 if hasattr(self,'path_timing') else .003
        self.upper+=(desired[None]-self.upper).clamp(-slew,slew)
        old=self.reference_local.clone();self.reference_local[:]=self.torch.tensor(self._fk(self.upper[0].cpu().numpy()),device=self.device)
        self.reference_velocity_local=(self.reference_local-old)/.02
        self.heights[:]=self.args.height
        wanted=self.torch.tensor([[vx,vy,yawrate]],device=self.device,dtype=self.upper.dtype)
        self.command=self.last_command+(wanted-self.last_command).clamp(-.002,.002);self.last_command=self.command.clone()
        walk_target=(self.command.norm(dim=-1)>.001).float()
        blend=float(p.get('walk_observation_transition_s',0.))
        self.walk=walk_observation_step(getattr(self,'walk',None),walk_target,blend)
        self.goal_y=self.torch.zeros(1,device=self.device)
        self.command_rows.append(dict(step=self.elapsed,time_s=t,phase=self.phase,alpha=alpha,governor_scale=self.governor_scale,legal_tip_velocity_odom_mps=self.legal_tip_velocity.tolist(),legal_surface_abs_x_mps=self.legal_surface_velocity.max_abs_x.tolist(),legal_surface_norm_mps=self.legal_surface_velocity.max_norm.tolist(),motion_clock_s=self.motion_clock,upper_reference=self.upper[0].cpu().tolist(),body_command=self.command[0].cpu().tolist(),odometry=self.odom.pose.tolist(),odometry_yaw_bias_rad_s=self.odom.yaw_bias,odometry_quiet_foot_constraint=self.odom.quiet_foot_constraint,odometry_yaw_rate_rad_s=self.odom.last_yaw_rate))
        return self.command

    @staticmethod
    def smooth(v):
        v=float(np.clip(v,0,1));r=.15
        # Acceleration/deceleration ramps in joint-arc distance keep the
        # coordinated path below the normal 0.15rad/s reference slew.
        if v<r:return .5*v*v/r/(1-r)
        if v>1-r:return 1-.5*(1-v)**2/r/(1-r)
        return (v-r/2)/(1-r)

    def start_motion(self):
        self.motion_origin=self.elapsed*self.dt;self.motion_clock=0.;self.transition('extend','PREDEFINED_TASK_EXTEND_HOLD_FULL_RETURN')

    def set_motion_phase(self,name):
        if self.phase!=name:self.transition(name,'CONTINUOUS_SHARED_REFERENCE_PATH')

    def abort(self,reason):
        self.test_error=reason;self.transition('aborted',reason)

    def start_side_target(self):
        condition=self.guidance.condition(self.odom.pose,odometry_uncertainty=self.odom.uncertainty_m)
        if condition[-2]!=1:self.abort('NO_RELIABLE_VISIBLE_GEOMETRIC_CANDIDATE: '+self.guidance.reason);return
        local=np.r_[condition[1:3],0.]
        target=self.odom.pose[:3,:3]@local+self.odom.pose[:3,3]
        self.candidate=target[:2].tolist();self.transition('side_move','RGBD_EDGES_SWEPT_BODY_MARGIN_CANDIDATE')

    def record_physics_sample(self):
        # Parent includes true 200Hz state, FK points, q_cmd and applied motor feedback.
        vision_enabled=self.vision_enabled
        self.vision_enabled=False  # One odometry update, including RGB-D runs.
        try:super().record_physics_sample()
        finally:self.vision_enabled=vision_enabled
        if self.ready:
            poses=self.encoder_poses();feet=np.array([poses[s+'_ankle_roll_link'] for s in ('left','right')])
            before=self.odom.pose.copy();d=self.robot.data
            self.odom.update_proprioception(feet,d.root_ang_vel_b[0].cpu().numpy(),d.projected_gravity_b[0].cpu().numpy(),self.command[0].cpu().numpy(),self.dt)
            self.filtered_velocity=.98*self.filtered_velocity+.02*(self.odom.pose[:2,3]-before[:2,3])/self.dt
            self.legal_surface_velocity.update(poses,self.odom.pose,d.projected_gravity_b[0].cpu().numpy(),self.dt)
            if self.protocol.get('instantaneous_qdot_surface_estimate') and float(self.command.abs().max())<.003 and float(self.walk[0])<.5:
                from sim5090_ordinary_rate_kinematics import instantaneous_surface_velocity
                vx,vnorm=instantaneous_surface_velocity(self.kinematics,dict(zip(self.robot.joint_names,d.joint_pos[0].cpu().numpy())),dict(zip(self.robot.joint_names,d.joint_vel[0].cpu().numpy())),self.hand_vertices,d.root_ang_vel_b[0].cpu().numpy(),d.projected_gravity_b[0].cpu().numpy(),self.odom.pose)
                self.legal_surface_velocity.max_abs_x=vx;self.legal_surface_velocity.max_norm=vnorm
        if self.ready and self.elapsed%4==0:
            poses=self.encoder_poses();points=[]
            for h,side in enumerate(('left','right')):
                transform=poses[side+'_rubber_hand'];local=transform[:3,3]+transform[:3,:3]@self.tip_offsets[h].cpu().numpy()
                points.append(self.odom.pose[:3,:3]@local+self.odom.pose[:3,3])
            points=np.asarray(points)
            if self.previous_legal_tips is not None:
                self.legal_tip_velocity=.5*self.legal_tip_velocity+.5*(points-self.previous_legal_tips)/.02
            self.previous_legal_tips=points
        if self.ready and self.elapsed%200==0:
            write(self.args.run_root/'ordinary_progress.json',dict(physics_steps=self.elapsed,time_s=self.elapsed*self.dt,phase=self.phase,alpha=self.alpha,wall_time_s=time.time(),no_traversability_model=True))

    def task_safety(self):
        error=super().task_safety()
        if error or not self.ready:return error
        if (self.args.ordinary_test in ('pass','workflow') or self.protocol.get('side_then_pass',False)) and self.cloth is not None:
            from collision_clearance import actual_collider_min_world_x,_rotations
            from audit_sim5090_cloth import world_aabb
            d=self.robot.data;pos=d.body_link_pos_w[0].cpu().numpy();quat=d.body_link_quat_w[0].cpu().numpy()
            clearance=actual_collider_min_world_x(self.parts,pos,quat,expected_body_indices=self.library['expected_collision_body_indices'])
            rr,_=_rotations(quat,1e-4);bounds=[world_aabb(x['geometry']['aabb'],rr[x['body_index']],pos[x['body_index']]) for x in self.parts]
            audit_width=2*self.wall_inner_y if self.protocol.get('single_hand_nudge_v40') or self.protocol.get('core_protocol')=='CORE_V1' else self.args.visible_width_m
            inside=min(x[0][1] for x in bounds)>=-audit_width/2+self.args.candidate_margin_m and max(x[1][1] for x in bounds)<=audit_width/2-self.args.candidate_margin_m
            ok=clearance['min_world_x_m']>=self.plane+.10 and inside and float(d.projected_gravity_b[0,:2].norm())<.12
            self.pass_stable=self.pass_stable+1 if ok else 0
            if self.pass_stable==100:self.pass_records.append(dict(step=self.elapsed+1,native_all_body_min_x=clearance['min_world_x_m'],inside_original_width=True,full_body=True,stable_settle_s=.5))
            if self.elapsed%20==0:self.pass_audit.append(dict(step=self.elapsed+1,min_world_x_m=clearance['min_world_x_m'],inside_original_width=bool(inside),stable=bool(ok)))
        return None

    def step(self,action,training=False):
        self.current_policy_action=action.detach().clone()
        reward,done,bad,reasons=FoundationSkills.step(self,action,training=False)
        if self.elapsed*self.dt>=self.args.episode_s and self.phase not in ('aborted','complete'):
            self.abort('FINITE_TASK_TIME_BUDGET')
        if self.phase in ('aborted','complete') and not bad.any():
            done[:]=True;self.terminal=True
            self.episode_results.append(dict(env=0,time_s=self.elapsed*self.dt,technical_failure=self.test_error,completed_motion_program=self.phase=='complete'))
        return reward,done,bad,reasons

    def save_task(self):
        super().save_task()
        write(self.args.run_root/'ordinary_commands.json',_finite_json(dict(rows=self.command_rows,events=self.dock_events)))
        if self.protocol.get('bounded_fresh_goal_recapture',False):
            write(self.args.run_root/'goal_freshness_events.json',_finite_json(dict(events=self.goal_freshness_events,wall_age_limit_s=.30,max_extra_capture_per_control_call=1,old_sensor_data_retimestamped=False)))
        rows=self.standing_rows;result=dict(schema='SIM5090_ORDINARY_SKILL_RESULT_V1',test=self.args.ordinary_test,native_steps=self.elapsed,phase=self.phase,physical_error=self.physical_error,failures=self.failures,technical_error=self.test_error,no_PPO=True,no_traversability_model=True,full_body_passage_records=self.pass_records,pass_audit=self.pass_audit,acceptance={},hand_speed_diagnostic_events=self.hand_speed_diagnostic_events,legacy_hand_speed_gate_control_effect='DIAGNOSTIC_ONLY' if self.protocol.get('deployment_consistent_online_v1') else 'LEGACY_HARD_STOP')
        if rows:
            t=np.array([r['time_s'] for r in rows]);tip=np.array([r['tip'] for r in rows]);root=np.array([r['root'] for r in rows]);phase=np.array([r['phase'] for r in rows]);palm=np.array([r['palm'] for r in rows])
            initial=(t>=max(0,(self.motion_origin or 14)-1))&(t<(self.motion_origin or 14));final=phase=='final_settle';active=np.isin(phase,['extend','hold','retract','final_settle'])
            if initial.any():
                start=tip[initial].mean(0);startroot=root[initial,:3].mean(0);finish=tip[final][-100:].mean(0) if final.any() else tip[-1]
                result.update(initial_tip_world_m=start.tolist(),peak_depth_behind_initial_plane_m=(tip[active,:,0].max(0)-self.plane).tolist() if active.any() else None,extension_world_travel_m=(tip[active,:,0].max(0)-start[:,0]).tolist() if active.any() else None,final_return_error_3d_m=np.linalg.norm(finish-start,axis=1).tolist(),initial_tip_gap_m=(self.plane-start[:,0]).tolist())
                if active.any():result.update(pelvis_delta_range_m=np.ptp(root[active,:3],axis=0).tolist(),hand_height_range_m=np.ptp(tip[active,:,2],axis=0).tolist(),minimum_actual_pelvis_height_m=float(root[active,2].min()))
                returned=final.any() and max(np.linalg.norm(finish-start,axis=1))<.06
                safe=not bool(self.failures or self.physical_error or self.test_error)
                quality=bool(active.any() and max(result.get('hand_height_range_m',[999]))<.08 and max(result.get('pelvis_delta_range_m',[999])[:2])<.08)
                result['acceptance'].update(motion_quality=bool(quality and safe),full_return=bool(returned and safe),reach=bool(returned and safe and quality and self.motion_complete and min(result.get('extension_world_travel_m') or [0])>.10),ordinary_probe=bool(returned and safe and quality and self.kind=='normal' and min(result.get('peak_depth_behind_initial_plane_m') or [0])>=.085))
        stopped=bool(self.stop_info.get('stopped_sim_time_s') is not None and self.phase=='complete' and not self.failures and not self.physical_error and not self.test_error)
        result['stop_info']=self.stop_info
        result['acceptance'].update(approach_stop=stopped,virtual_approach=bool(self.args.ordinary_test=='virtual_approach' and stopped and result['acceptance'].get('reach') and min(result.get('peak_depth_behind_initial_plane_m') or [0])>=.085))
        clean=bool(self.phase=='complete' and not self.physical_error and not self.failures and not self.test_error)
        result['acceptance'].update(docking=bool(clean and self.stop_info.get('stopped_sim_time_s') is not None and result['acceptance'].get('ordinary_probe',False)),side=bool(self.args.ordinary_test=='side' and clean),passage=bool(clean and self.pass_records))
        result['motion_quality_requires_3d_orientation_review']=True
        if self.protocol.get('normal_gait_navigation'):
            from sim5090_ordinary_navigation import save_navigation
            save_navigation(self,result)
        write(self.args.run_root/'ordinary_skill_result.json',_finite_json(result))
