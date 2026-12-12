"""Core V1: preserved standing path, per-arm bounded HOLD, direct FALCON passage.

No nudge or low-level training. Simulator geometry is construction/audit only.
"""
import copy
import numpy as np
from pathlib import Path
from run_sim5090_v1 import ROOT,read,write,sha
from sim5090_ordinary_feedback import FeedbackPassageSkills
from sim5090_falcon_foundation_contact import _finite_json


def validate_core(a):
    from sim5090_ordinary_skills import validate_ordinary_arguments
    from sim5090_cloth_step_diagnostics import record_cloth_guard,flush
    original=a.scene_config;a.scene_config=None
    try:validate_ordinary_arguments(a)
    finally:a.scene_config=original
    p=read(a.standing_protocol);asset=read(original);s=asset['scene_config'];g=s['geometry']
    execution_mode=p.get('r2m_execution_mode')
    if execution_mode not in (None,'A1-Probe','A1-Passage','A2-Autonomous'):
        raise ValueError('UNKNOWN_R2M_EXECUTION_MODE')
    if p.get('core_protocol')!='CORE_V1' or not s.get('core_protocol_asset'):raise ValueError('CORE_PROTOCOL_ASSET_REQUIRED')
    if 'core_speed_diagnostic_tail_s'in p:
        if p.get('core_gate_revision')!='CORE_EVIDENCE_GATES_V2'or not 0<float(p['core_speed_diagnostic_tail_s'])<=2.:
            raise ValueError('CORE_DIAGNOSTIC_CONTINUATION_MUST_BE_BOUNDED_2S')
    if p.get('recovery_governor') is not None:
        if (p['recovery_governor'] not in ('COUPLED_V1','COUPLED_V2','COUPLED_V3') or not p.get('recovery_trace_v1')
                or p.get('core_online_controller') or p.get('formal_eligible') is not False
                or p.get('core_rgbd_approach') or not p.get('deployment_consistent_online_v1')
                or p.get('closure_stop_revision')!='IMMEDIATE_RELEASE_NO_FIXED_HOLD_V1'
                or p.get('closure_return_revision') or not 0<p['advance_budget_s']<=5.5
                or p.get('closure_settle_revision')!='LEGAL_PROPRIO_STABILITY_V1'
                or p.get('closure_stability_timeout_s')!=12.):
            raise ValueError('RECOVERY_REQUIRES_CONTROLLED_ENGINEERING_PROTOCOL')
    if p.get('single_hand_nudge_v40') or p.get('diagonal_task_residual_v48') or a.checkpoint:raise ValueError('CORE_NO_NUDGE_OR_PPO')
    if 'core_v4_first_response_hold_grace_s'in p and not 0<float(p['core_v4_first_response_hold_grace_s'])<=1.:
        raise ValueError('CORE_V4_RESPONSE_INFORMATION_GRACE_MUST_BE_BOUNDED_1S')
    if p.get('expa_reference_response_revision') not in (None,'EXPA_R4_EARLY_REFERENCE_HOLD_V1','R2M_FREE_RESPONSE_ENVELOPE_V2'):
        raise ValueError('UNKNOWN_EXPA_REFERENCE_RESPONSE_REVISION')
    if p.get('expa_reference_response_revision')=='R2M_FREE_RESPONSE_ENVELOPE_V2':
        envelope=np.asarray(p.get('free_response_envelope_rad',[]),dtype=float)
        margin=float(p.get('free_response_margin_rad',0.))
        if envelope.shape!=(2,) or not np.isfinite(envelope).all() or np.any(envelope<0) or np.any(envelope>=.08) or not 0<margin<=.03:
            raise ValueError('INVALID_MEASURED_FREE_RESPONSE_ENVELOPE')
        if p.get('core_v4_first_response_hold_grace_s') is not None:
            raise ValueError('REPAIRED_PROTOCOL_CANNOT_RETAIN_OLD_GLOBAL_FIRST_HOLD_TRUNCATION')
    if p.get('standing_retreat_response_revision') is not None:
        if (p['standing_retreat_response_revision']!='R2M_LEGAL_STANCE_RESPONSE_V1'
                or p.get('expa_reference_response_revision')!='R2M_FREE_RESPONSE_ENVELOPE_V2'
                or p.get('standing_retreat_reference_limit_m')!=.04
                or p.get('standing_retreat_persistence_s')!=.15):
            raise ValueError('INVALID_LEGAL_STANCE_REFERENCE_RESPONSE')
    if p.get('expa_rail_mobility_diagnostic') not in (None,'EXPA_R4_RAIL_FORCE_V1'):
        raise ValueError('UNKNOWN_EXPA_RAIL_DIAGNOSTIC')
    if not .2<=p['hold_s']<=.5 or not 1.2<=g['width_m']<=1.6:raise ValueError('CORE_HOLD_OR_WIDTH_RANGE')
    if g['kind']=='surface':
        areal=s['physics']['density_kg_m3']*s['physics']['thickness_m']
        engineering_proxy=bool(
            (execution_mode=='A1-Probe' or
             (execution_mode=='A1-Passage' and p.get('infrastructure_closure_diagnostics') is True))
            and p.get('engineering_material_smoke') is True
            and p.get('formal_eligible') is False and asset.get('r5_material_proxy') is True
            and asset.get('core_material',{}).get('source_base_then_bounded_R5_physical_DR'))
        proxy=bool((p.get('experiment_a_fast_mode') and asset['scene_id'] in ('BI_E_PVC_INDEPENDENT_PROXY','BI_E_OPEN_MESH_PROXY') and (asset.get('core_material',{}).get('source_physics_preserved') or (p.get('expa_r5_revision')=='EXPA_R5_FINAL_V1' and asset.get('core_material',{}).get('source_base_then_bounded_R5_physical_DR'))))
                   or (asset['scene_id'] in ('BI_E_PVC_INDEPENDENT_PROXY','BI_E_OPEN_MESH_PROXY') and engineering_proxy))
        if not proxy and not .2<=areal<=.400001:raise ValueError('CORE_AREAL_MASS_MUST_BE_PHYSICAL_200_400G')
        if proxy and (not np.isfinite(areal) or areal<=0):raise ValueError('CORE_PROXY_INVALID_MASS')
    if asset['scene_id']!=s['scene_id']:raise ValueError('CORE_PARENT_SCENE_ID_MISMATCH')


class CoreProbeSkills(FeedbackPassageSkills):
    def build_task(self,stage):
        super().build_task(stage)
        geometry_kind=read(self.args.scene_config)['scene_config']['geometry']['kind']
        if geometry_kind in ('rigid_board','empty'):
            self.kind={'rigid_board':'rigid','empty':'empty'}[geometry_kind]
        self.core_docked=not self.protocol.get('core_rgbd_approach',False)
        self.core_docking=False
        self.core_navigation_map=None
        self.core_rows=[];self.core_chunks=[];self.core_part=0;self.core_progress=np.zeros(2);self.core_stall=np.zeros(2)
        self.core_frozen=np.zeros(2,bool);self.core_baseline=None;self.core_phase='STAND_SETTLE';self.core_prev_fk=None
        self.core_peak_progress=np.zeros(2);self.core_quiet_bias=None
        self.core_probe_done=False;self.core_cutoff_step=None;self.core_block_events=[];self.core_settled=0.
        self.core_alignment_rows=[];self.core_alignment_quiet=0.;self.core_alignment_started=None;self.core_yaw_command=0.;self.core_heading_integral=0.;self.core_redock_attempts=0;self.core_heading_filtered_rate=0.
        self.core_trim_offset=np.zeros(14);self.core_trim_rows=[]
        self.core_online=None;self.core_online_stop_event=None;self.core_online_retract_complete_pending=False
        self.core_record_dir=self.args.run_root/'legal_proprio_200hz';self.core_record_dir.mkdir()
        from pxr import UsdPhysics
        attrs={}
        for prim in stage.Traverse():
            values={a.GetName():str(a.Get())for a in prim.GetAttributes()if a.GetName().startswith(('omniphysics:','physx','physics:mass'))and any(k in a.GetName().lower()for k in ('density','thickness','stiffness','damping','friction','mass'))}
            if values:attrs[str(prim.GetPath())]=values
        from pxr import UsdGeom
        geometry=[]
        for info in getattr(getattr(self,'bundle',None),'infos',[]):
            mesh=UsdGeom.Mesh(stage.GetPrimAtPath(info.prim_path));points=np.asarray(mesh.GetPointsAttr().Get())
            geometry.append(dict(path=info.prim_path,authored_local_min=points.min(0).tolist(),authored_local_max=points.max(0).tolist(),note='Authored geometry before simulation settling; native nodal motion may sag.'))
        write(self.args.run_root/'core_native_material_readback.json',dict(actual_attributes=attrs,authored_meshes=geometry,source_sha256=sha(self.args.scene_config),nominal=read(self.args.scene_config).get('core_material'),native_sheet_total_mass_read_back=False,no_assumed_native_mass=True))

    def initialize_task(self,stage):
        super().initialize_task(stage)
        online_spec=self.protocol.get('core_online_controller')
        if online_spec is not None:
            from sim5090_core_v4_online import CoreV4OnlineRuntime
            if self.protocol.get('expa_r5_revision')=='EXPA_R5_FINAL_V1':
                from sim5090_expa_r5_online import R5OnlineRuntime as CoreV4OnlineRuntime
            self.core_online=CoreV4OnlineRuntime(online_spec,self.args.run_root,self.robot.joint_names,
                                                  self.kinematics,self.protocol)
            write(self.args.run_root/'online_controller_manifest.json',dict(
                protocol_sha256=sha(self.args.standing_protocol),**self.core_online.metadata(),
                source_sha256=sha(__file__),no_rgbd_class_or_simulator_truth_input=True))
        # Real initialization check uses native geometry; never supplied to rules.
        from audit_sim5090_cloth import world_aabb
        from collision_clearance import _rotations
        d=self.robot.data;pos=d.body_link_pos_w[0].cpu().numpy();quat=d.body_link_quat_w[0].cpu().numpy();rr,_=_rotations(quat,1e-4)
        if self.protocol.get('experiment_a_fast_mode') and self.kind not in ('empty','rigid'):
            # Check the reset pose before the first physical step. An invalid
            # reset must not be multiplied across the shared method panel.
            plane=float(self.plane)
            bounds=[world_aabb(x['geometry']['aabb'],rr[x['body_index']],pos[x['body_index']])for x in self.parts]
            gap=plane-max(b[1][0]for b in bounds)
            write(self.args.run_root/'experiment_a_initial_cloth_envelope.json',dict(
                minimum_native_AABB_plane_gap_m=float(gap),plane_x_m=plane,
                scope='Conservative reset-pose screening only; not penetration truth, controller input, or B evidence'))
            if gap<0:raise ValueError('EXPERIMENT_A_RESET_ENVELOPE_REQUIRES_REVIEW')
        wall=self.bundle.evaluation_metadata.get('wall')if self.kind!='empty'else None
        if wall:
            center=np.asarray(wall['center_xyz']);size=np.asarray(wall['size_xyz']);front=float(center[0]-size[0]/2)
            bounds=[world_aabb(x['geometry']['aabb'],rr[x['body_index']],pos[x['body_index']])for x in self.parts]
            relevant=[b for b in bounds if b[1][1]>=center[1]-size[1]/2 and b[0][1]<=center[1]+size[1]/2 and b[1][2]>=center[2]-size[2]/2 and b[0][2]<=center[2]+size[2]/2]
            gap=front-max(b[1][0]for b in relevant)
            write(self.args.run_root/'core_initial_rigid_clearance.json',dict(actual_front_x_m=front,minimum_native_AABB_gap_m=float(gap),contact_offset_m=.005,scope='Initialization validity only; not a controller or classification input'))
            expected=self.protocol.get('recovery_wall_front_m')
            if expected is not None and abs(front-expected)>1e-7:
                raise ValueError('RECOVERY_ACTUAL_FRONT_MISMATCH')
            if gap<.005:raise ValueError('CORE_INITIAL_RIGID_GEOMETRY_CLEARANCE_INVALID')
        from sim5090_expa_geometry_record import capture
        capture(self,event='initialized_native_state')

    def accept_visual_map_candidate(self,candidate):
        # The task's obstacle and behind-plane goal are identified before
        # contact. A backside depth fit after crossing can reverse the fitted
        # normal; it must never redefine that original navigation task.
        return getattr(self,'core_navigation_map',None) is None

    def capture(self):
        stationary=self.protocol.get('recovery_stationary_map_v1')
        if stationary:
            if (self.protocol.get('r2m_execution_mode')!='A1-Passage' or self.core_online is not None
                    or self.protocol.get('passage_side')!='center' or not self.protocol.get('recovery_sensor_mount_v1')
                    or self.protocol.get('core_rgbd_approach') or self.args.ordinary_test!='workflow'):
                raise ValueError('STATIONARY_RGBD_MAP_REQUIRES_CONTROLLED_CENTER_PASSAGE')
            # Once frozen, accept_visual_map_candidate rejects all replacements.
            # Suppress only redundant audit renders on this constrained host.
            if self.core_navigation_map is not None:
                return
        super().capture()
        if stationary and getattr(self,'perception_frame_metadata',{}).get('warmup'):
            # Ignore the transport priming sample. Never use it as a target.
            self.visual_map=None
            return
        # A docked camera cannot see both aperture edges. For the explicitly
        # controlled center route, use its real local depth plane for heading
        # and the 3m target; do not invent clipped edges or lateral candidates.
        controlled_visible_map = (
            self.protocol.get('r2m_execution_mode') == 'A1-Passage'
            and self.protocol.get('deployment_consistent_online_v1')
            and self.args.ordinary_test == 'workflow'
        )
        legacy_visible_map = (self.protocol.get('experiment_a_fast_mode')
                and self.protocol.get('experiment_a_controlled_alignment'))
        if (self.visual_map is None and (controlled_visible_map or legacy_visible_map)
                and self.phase=='settle' and self.protocol['passage_side']=='center'
                and getattr(self,'frontal_observation',None) is not None
                and np.linalg.norm(self.filtered_velocity)<.03):
            from sim5090_experiment_a_geometry import center_plane_map
            self.visual_map=center_plane_map(self.frontal_observation,self.odom.pose,
                self.robot.data.projected_gravity_b[0].cpu().numpy(),self.elapsed,
                self.args.run_root/'rgbd_frames'/f'{len(self.visual_records)-1:08d}.npz')
            self.map_history.append(copy.deepcopy(self.visual_map))
        if stationary and self.phase=='settle' and self.visual_map is not None:
            self.freeze_navigation_map()

    def freeze_navigation_map(self):
        if self.core_navigation_map is None and self.visual_map is not None:
            self.core_navigation_map=copy.deepcopy(self.visual_map)
            write(self.args.run_root/'core_navigation_map.json',dict(
                revision='PRECONTACT_RGBD_MAP_V1',frozen_at_step=self.elapsed,
                map=self.core_navigation_map,source='Onboard RGB-D and legal foot odometry',
                reason='Keep the original obstacle normal and PointGoal after contact/crossing; never use simulator geometry.'))

    def refresh_feedback_target(self):
        if self.visual_map is None:return
        m=self.visual_map;p=np.asarray(m['point']);n=np.asarray(m['normal']);tan=np.asarray(m['tangent']);side=self.protocol['passage_side']
        offset=(1 if side=='left'else -1 if side=='right'else 0)*m['allowance_m']
        target=(p+n*self.protocol.get('core_dock_stand_off_m',.405) if self.feedback_leg=='dock' else p+n*self.side_normal_offset+tan*offset if self.feedback_leg=='side' else p-n*self.protocol['goal_behind_visible_plane_m']+tan*offset)
        self.feedback_target=target[:2];self.feedback_yaw=float(np.arctan2(-n[1],-n[0]))

    def set_feedback_target(self,which):
        if which!='dock' and self.core_probe_done:self.freeze_navigation_map()
        if which=='side':self.side_normal_offset=float((self.odom.pose[:3,3]-np.asarray(self.visual_map['point']))@np.asarray(self.visual_map['normal']))
        self.feedback_leg=which;self.refresh_feedback_target();self.transition('normal_side_tap'if which=='side'else'normal_pass_tap','CORE_VISIBLE_GEOMETRY_DIRECT_REFERENCE')

    def start_motion(self):
        self.core_docking=False
        self.freeze_navigation_map()
        self.motion_origin=self.elapsed*self.dt;self.core_progress[:]=0.;self.core_stall[:]=0.;self.core_frozen[:]=False
        self.core_stance_origin=self.odom.pose[:2,3].copy();self.core_retreat_quiet=0.
        normal=(-self.odom.pose[:2,0] if self.core_navigation_map is None else np.asarray(self.core_navigation_map['normal'])[:2])
        self.core_stance_backward=normal/max(np.linalg.norm(normal),1e-9)
        self.transition('extend','CORE_BOUNDED_STANDING_ADVANCE');self.core_phase='ADVANCE'

    def begin_precontact_alignment(self):
        self.core_docking=False
        self.freeze_navigation_map()
        if self.protocol.get('experiment_a_controlled_alignment') and self.feedback_target is None:
            # The approach controller normally sets this readiness reference.
            # Controlled initialization skips that leg; use the current legal
            # odometry position for drift checking, not a simulator root pose.
            self.feedback_target=self.odom.pose[:2,3].copy()
        self.core_alignment_started=self.elapsed*self.dt
        self.core_alignment_quiet=0.
        if self.protocol.get('core_alignment_readiness_revision')=='R2M_STANDING_SHOULDER_TARGET_V1':
            torso=self.encoder_poses()['torso_link'][:3,:3]
            self.core_standing_shoulder_yaw=float(np.arctan2(torso[1,0],torso[0,0]))
        if self.protocol.get('core_alignment_reset_command_state'):
            self.core_yaw_command=float(self.command[0,2])
            self.core_heading_filtered_rate=float(self.odom.last_yaw_rate)
        self.transition('core_precontact_align','RGBD_PLANE_AND_ENCODER_SHOULDER_ALIGNMENT_V3')

    def calibrated_heading_command(self,error,rate):
        """Measured legal-sensor feedforward + same bounded heading feedback."""
        c=self.protocol['core_heading_legal_calibration']
        self.core_heading_filtered_rate=.9*self.core_heading_filtered_rate+.1*rate
        candidate=float(np.clip(self.core_heading_integral+error*.02,-.3,.3))
        wanted=.9*error+.1*candidate-.3*self.core_heading_filtered_rate
        raw=(wanted-c['bias_rad_s'])/c['gain']
        if abs(raw)<=.30 or np.sign(raw)!=np.sign(error):self.core_heading_integral=candidate
        return float(np.clip((.9*error+.1*self.core_heading_integral-.3*self.core_heading_filtered_rate-c['bias_rad_s'])/c['gain'],-.30,.30))

    def precontact_alignment_command(self):
        """Existing yaw P/rate control, onboard map + encoders only.

        Alignment quality is a task readiness test, not a motor protection
        threshold. Actual contact remains independently guarded by the parent.
        """
        t=self.elapsed*self.dt;p=self.protocol
        if self.core_navigation_map is None:
            self.abort('CORE_ALIGNMENT_NO_VISIBLE_PLANE');return self.stationary_command(self.initial_reference.cpu().numpy())
        from sim5090_ordinary_feedback import wrap
        poses=self.encoder_poses();torso=poses['torso_link'][:3,:3]
        shoulder_yaw=float(np.arctan2(torso[1,0],torso[0,0]))
        own_yaw=float(np.arctan2(self.odom.pose[1,0],self.odom.pose[0,0]))
        normal=np.asarray(self.core_navigation_map['normal']);target=float(np.arctan2(-normal[1],-normal[0]))
        error=wrap(target-own_yaw-shoulder_yaw)
        actual_error=error
        fixed_shoulder=self.protocol.get('core_alignment_readiness_revision')=='R2M_STANDING_SHOULDER_TARGET_V1'
        if fixed_shoulder and self.phase=='core_precontact_align':
            # A gait can yaw the torso several degrees without completing the
            # requested body turn. Target the last stopped shoulder offset;
            # after stopping the actual shoulders are still rechecked below.
            error=wrap(target-own_yaw-self.core_standing_shoulder_yaw)
        # Approximate readiness targets are not motor safety limits. Avoid
        # restarting a learned gait for a 2.2-degree settled heading error.
        readiness=float(p.get('core_alignment_heading_readiness_rad',.035))
        rate=float(self.odom.last_yaw_rate)
        if fixed_shoulder and self.phase!='core_precontact_align':
            desired=0.  # No integral accumulation while the gait is stopped.
        elif p.get('core_heading_legal_calibration'):
            desired=self.calibrated_heading_command(error,rate)
        elif p.get('core_alignment_heading_controller')=='BOUNDED_PI_V3R2':
            candidate=float(np.clip(self.core_heading_integral+error*.02,-.5,.5))
            raw=.8*error+.5*candidate-.15*rate
            if abs(raw)<=.30 or np.sign(raw)!=np.sign(error):self.core_heading_integral=candidate
            desired=float(np.clip(.8*error+.5*self.core_heading_integral-.15*rate,-.30,.30))
        else:desired=float(np.clip(p['yaw_kp']*error-p['yaw_rate_kd']*rate,-.15,.15))
        active=self.phase=='core_precontact_align'
        stationary_initial=p.get('core_controlled_stationary_alignment_revision')=='EXPA_CONTROLLED_STATIONARY_ALIGNMENT_V2'
        if active and (p.get('core_alignment_position_closure') or stationary_initial) and t-self.core_alignment_started<.03 and abs(error)<readiness:
            self.transition('core_alignment_settle','HEADING_ALREADY_READY_STOP_RECHECK_POSITION');active=False;desired=0.
            if stationary_initial:self.core_yaw_command=0.
        if active:
            stop_then_check=p.get('core_alignment_readiness')=='STOP_THEN_WINDOW_RECHECK_V3R3'
            ready=abs(error)<readiness if stop_then_check else abs(error)<.018 and abs(rate)<.045
            self.core_alignment_quiet=self.core_alignment_quiet+.02 if ready else 0.
            if self.core_alignment_quiet>=(.08 if stop_then_check else .5):
                self.transition('core_alignment_settle','LEGAL_SHOULDER_HEADING_ALIGNED_STOP_AND_RECHECK');desired=0.;active=False
        else:
            desired=0.
            if t-self.phase_entered>=p.get('core_alignment_standing_settle_s',2.5):
                if abs(error)<=readiness:
                    position_error=float(np.linalg.norm(self.feedback_target-self.odom.pose[:2,3]))
                    if p.get('core_alignment_position_closure') and position_error>.055:
                        self.core_redock_attempts+=1
                        self.core_alignment_rows.append(dict(time_s=t,phase='REDOCK_REQUIRED',position_error_odom_m=position_error,attempt=self.core_redock_attempts))
                        if self.core_redock_attempts>2:
                            self.abort('CORE_ALIGNMENT_POSITION_RECOVERY_BUDGET');return self.stationary_command(self.initial_reference.cpu().numpy())
                        self.core_docking=True;self.set_feedback_target('dock')
                        return self.stationary_command(self.initial_reference.cpu().numpy())
                    write(self.args.run_root/'precontact_alignment.json',dict(revision=p['core_alignment_revision'],rows=self.core_alignment_rows,completed=True,final_legal_yaw_error_rad=error,truth_used_for_control=False,quality_not_a_physical_hard_guard=True))
                    if p.get('core_precontact_encoder_trim'):
                        self.core_trim_origin=t;self.core_trim_base=self.initial_reference.cpu().numpy().copy()
                        self.transition('core_precontact_hand_trim','LEGAL_ENCODER_FK_PRECONTACT_INITIALIZATION')
                        return self.precontact_hand_trim()
                    self.core_docked=True;self.start_motion();return self.standing_commands()
                self.core_alignment_quiet=0.;self.transition('core_precontact_align','RECHECK_HEADING_DRIFT_BEFORE_CONTACT');active=True
                if fixed_shoulder:self.core_standing_shoulder_yaw=shoulder_yaw
        if t-self.core_alignment_started>25.:
            self.abort('CORE_PRECONTACT_ALIGNMENT_TASK_TIMEOUT');active=False;desired=0.
        self.core_yaw_command+=float(np.clip(desired-self.core_yaw_command,-.025,.025))
        self.stationary_command(self.initial_reference.cpu().numpy())
        self.command[0,2]=self.core_yaw_command;self.last_command=self.command.clone()
        self.walk[:]=float(active or abs(self.core_yaw_command)>.001)
        self.heights+=((.75 if bool(self.walk[0]) else self.args.height)-self.heights).clamp(-.0004,.0004)
        self.core_phase='PRECONTACT_ALIGNMENT'
        self.core_alignment_rows.append(dict(time_s=t,phase=self.phase,heading_error_rad=error,heading_integral_rad_s=self.core_heading_integral,own_yaw_rad=own_yaw,shoulder_body_yaw_rad=shoulder_yaw,plane_heading_odom_rad=target,yaw_rate_rad_s=rate,yaw_command_rad_s=self.core_yaw_command,walk_binary=int(self.walk[0])))
        if fixed_shoulder:self.core_alignment_rows[-1].update(actual_shoulder_heading_error_rad=actual_error,
            stopped_shoulder_reference_rad=self.core_standing_shoulder_yaw,
            alignment_readiness_revision=p['core_alignment_readiness_revision'])
        # Replace the just-written standing command row with the actual command.
        self.command_rows[-1].update(body_command=self.command[0].cpu().tolist(),walk_binary=int(self.walk[0]),legal_heading_error_rad=error)
        return self.command

    def precontact_hand_trim(self):
        from sim5090_core_precontact_trim import trim_reference
        age=self.elapsed*self.dt-self.core_trim_origin
        # Four slow reference updates, followed by a real settled recheck.
        slot=min(3,int(age/.5))
        if age<2. and len(self.core_trim_rows)<=slot:self.core_trim_rows.append(trim_reference(self))
        self.core_phase='PRECONTACT_HAND_ALIGNMENT'
        self.stationary_command(self.core_trim_base+self.core_trim_offset)
        if age>=3.5:
            check=trim_reference(self,read_only=True)
            write(self.args.run_root/'precontact_hand_alignment.json',dict(rows=self.core_trim_rows,final_check=check,offset_rad=self.core_trim_offset.tolist(),truth_used=False,post_contact_synchronization=False,offset_frozen_through_interaction=True))
            self.reference_path=self.reference_path+self.core_trim_offset[None,:]
            self.initial_reference.copy_(self.torch.as_tensor(self.core_trim_base+self.core_trim_offset,device=self.device,dtype=self.initial_reference.dtype))
            self.core_docked=True;self.start_motion()
            return self.standing_commands()
        return self.command

    def commands(self):
        if not self.ready:return super().commands()
        t=self.elapsed*self.dt;p=self.protocol
        if p.get('core_heading_response_diagnostic'):
            self.core_phase='HEADING_DIAGNOSTIC';self.stationary_command(self.initial_reference.cpu().numpy())
            elapsed=t-p['settle_s'];segments=p['core_heading_diagnostic_segments']
            cursor=0.;value=0.;linear=0.
            for segment in segments:
                cursor+=segment['duration_s']
                if 0<=elapsed<cursor:
                    value=segment['yaw_command_rad_s'];linear=segment.get('forward_command_mps',0.);break
            if elapsed>=cursor:
                self.motion_complete=True;self.transition('complete','FINITE_EMPTY_YAW_RESPONSE_DIAGNOSTIC_NOT_A_LABEL')
            self.command[0,:]=self.torch.tensor([linear,0.,value],device=self.device);self.last_command=self.command.clone()
            self.walk[:]=float(value!=0 or linear!=0);self.heights[:]=.75
            self.command_rows[-1].update(body_command=self.command[0].cpu().tolist(),walk_binary=int(self.walk[0]),heading_response_diagnostic=True)
            return self.command
        if self.phase=='settle':
            if self.vision_enabled and t>=10 and self.elapsed-self.last_capture>=40:self.capture()
            if t>=p['settle_s']:
                if self.core_docked:
                    if p.get('experiment_a_controlled_alignment'):self.begin_precontact_alignment()
                    else:self.start_motion()
                elif self.visual_map is not None:self.core_docking=True;self.set_feedback_target('dock')
                elif t>23:self.abort('CORE_FAR_RGBD_MAP_UNAVAILABLE')
        if self.phase=='core_dock_settle':
            if t-self.phase_entered>=6.:
                if p.get('core_alignment_revision','').startswith('RGBD_MIRROR_ALIGNMENT_V3'):self.begin_precontact_alignment()
                else:self.core_docked=True;self.start_motion()
            else:return self.stationary_command(self.initial_reference.cpu().numpy())
        if self.phase in ('core_precontact_align','core_alignment_settle'):
            return self.precontact_alignment_command()
        if self.phase=='core_precontact_hand_trim':return self.precontact_hand_trim()
        if self.phase in ('extend','hold','retract','final_settle'):
            return self.standing_commands()
        if self.phase=='core_map_prepare':
            self.capture()
            if self.visual_map is not None:
                if self.core_online is not None:
                    decision=None if self.core_online.committed is None else self.core_online.committed['decision']
                    if decision=='PASSABLE':self.set_feedback_target('pass')
                    elif decision=='BLOCKED':self.set_feedback_target('side')
                    else:self.abort('ONLINE_NO_VALID_DECISION_NO_NAVIGATION_LABEL')
                elif p.get('r2m_execution_mode') == 'A1-Probe':
                    self.motion_complete=True
                    self.transition('complete','A1_PROBE_COMPLETE_VISIBLE_MAP_NOT_REQUIRED_FOR_NAVIGATION')
                else:self.set_feedback_target('pass'if p['passage_side']=='center'else'side')
            elif p.get('r2m_execution_mode') == 'A1-Probe':
                # A1-Probe deliberately ends after physical probing and return.
                # It does not claim passage and therefore has no navigation-map
                # requirement. A1-Passage and A2 remain map-gated below.
                self.motion_complete=True
                self.transition('complete','A1_PROBE_COMPLETE_NO_PASSAGE_MAP_CLAIM')
            elif t-self.phase_entered>5:self.abort('CORE_NO_REAL_VISIBLE_PASSAGE_MAP')
            else:return self.stationary_command(self.initial_reference.cpu().numpy())
        if self.phase=='recover_walk':
            duration=float(p.get('closure_recovery_walk_s',0.))
            stop_s=float(p.get('closure_recovery_walk_stop_s',1.))
            elapsed=t-self.phase_entered
            if elapsed<duration:
                self.stationary_command(self.initial_reference.cpu().numpy())
                speed=float(p.get('closure_recovery_walk_speed_mps',.25))
                direction=float(p.get('closure_recovery_walk_direction',-1.))
                self.command[0,:]=self.torch.tensor([direction*speed,0.,0.],device=self.device)
                self.last_command=self.command.clone();self.walk[:]=1.;self.heights[:]=.75
                self.command_rows[-1].update(body_command=self.command[0].cpu().tolist(),
                    walk_binary=1,recovery_walk=True)
                return self.command
            self.stationary_command(self.initial_reference.cpu().numpy())
            quiet=(float(np.linalg.norm(self.filtered_velocity))<=.05
                   and float(self.robot.data.root_ang_vel_b[0].norm())<=.15)
            self.recovery_walk_quiet_s=getattr(self,'recovery_walk_quiet_s',0.)+.02 if quiet else 0.
            if self.recovery_walk_quiet_s>=stop_s:
                write(self.args.run_root/'recovery_walk_result.json',dict(
                    schema='CLOSURE_RECOVERY_WALK_V1',direction=float(p.get('closure_recovery_walk_direction',-1.)),
                    speed_mps=float(p.get('closure_recovery_walk_speed_mps',.25)),
                    commanded_duration_s=duration,stop_quiet_s=stop_s,completed=True,
                    proprioceptive_stop=True,geometry_not_used=True))
                self.motion_complete=True
                self.transition('complete','CLOSURE_RECOVERY_WALK_AND_PROPRIO_STOP_COMPLETE')
            elif elapsed>=duration+max(2.,stop_s+2.):
                write(self.args.run_root/'recovery_walk_result.json',dict(
                    schema='CLOSURE_RECOVERY_WALK_V1',direction=float(p.get('closure_recovery_walk_direction',-1.)),
                    speed_mps=float(p.get('closure_recovery_walk_speed_mps',.25)),
                    commanded_duration_s=duration,stop_quiet_s=stop_s,completed=False,
                    proprioceptive_stop=False,geometry_not_used=True))
                self.abort('CLOSURE_RECOVERY_WALK_STOP_NOT_QUIET')
            return self.command
        if self.phase in ('normal_side_tap','normal_side_move','normal_pass_tap','normal_pass_advance','normal_brake'):
            self.core_phase='APPROACH'if self.core_docking else'REFERENCE_PASSAGE'
            command=super().commands()
            if self.core_docking and p.get('core_alignment_position_closure') and self.phase in('normal_side_tap','normal_side_move','normal_pass_tap','normal_pass_advance'):
                from sim5090_ordinary_feedback import wrap
                tr=self.encoder_poses()['torso_link'];shoulder=float(np.arctan2(tr[1,0],tr[0,0]));yaw=float(np.arctan2(self.odom.pose[1,0],self.odom.pose[0,0]))
                error=wrap(self.feedback_yaw-yaw-shoulder);rate=self.odom.last_yaw_rate
                if p.get('core_heading_legal_calibration'):target=self.calibrated_heading_command(error,rate)
                else:
                    candidate=float(np.clip(self.core_heading_integral+error*.02,-.5,.5));raw=.8*error+.5*candidate-.15*rate
                    if abs(raw)<=.30 or np.sign(raw)!=np.sign(error):self.core_heading_integral=candidate
                    target=float(np.clip(.8*error+.5*self.core_heading_integral-.15*rate,-.30,.30))
                self.core_yaw_command+=float(np.clip(target-self.core_yaw_command,-.025,.025))
                self.command[0,2]=self.core_yaw_command;self.previous_feedback[2]=self.core_yaw_command;self.last_command=self.command.clone()
                self.command_rows[-1].update(body_command=self.command[0].cpu().tolist(),legal_heading_error_rad=error,heading_integral_rad_s=self.core_heading_integral)
                command=self.command
            if self.core_docking and self.phase=='complete':self.transition('core_dock_settle','CORE_RGBD_NORMAL_GAIT_STOP_THEN_STANDING_PROBE')
            if self.core_online is not None and self.phase=='complete':
                self.core_online.observe_phase('complete',self.elapsed*self.dt,self.core_progress.tolist())
            return command
        return self.stationary_command(self.initial_reference.cpu().numpy())

    def standing_commands(self):
        t=self.elapsed*self.dt;p=self.protocol;q=self.robot.data.joint_pos[0,self.to_official]
        if (self.core_online is not None and self.core_online.committed is not None
                and not self.core_online.applied and self.phase in ('extend','hold')):
            self.core_online_stop_event=self.core_online.mark_control_command(t)
            self.core_cutoff_step=self.elapsed
            decision=self.core_online.committed['decision']
            self.transition('retract','ONLINE_'+decision+'_STOP_ADVANCE_UNLOAD_AND_CONTINUOUS_RETRACT')
        err=(self.target[0,15:]-q[15:]).reshape(2,7).square().mean(-1).sqrt().cpu().numpy()
        load=(self.robot.data.applied_torque[0,self.to_official].abs()/self.elim)[15:].reshape(2,7).max(-1).values.cpu().numpy()
        if self.core_baseline is None:
            self.core_baseline=err.copy();self.core_quiet_bias=(self.target[0,15:]-q[15:]).detach().clone()
        duration=self.path_timing.duration;desired=self.upper[0].cpu().numpy().copy()
        speed=float(np.max(self.legal_surface_velocity.max_abs_x));norm=float(np.max(self.legal_surface_velocity.max_norm))
        self.governor_scale=float(np.clip(min((.13-speed)/.07,(.32-norm)/.14),0.,1.))
        if self.phase=='extend':
            diagnostic_cutoff=p.get('engineering_forced_retract_after_s')
            if diagnostic_cutoff is not None and t-self.motion_origin>=float(diagnostic_cutoff):
                self.core_cutoff_step=self.elapsed
                self.transition('retract','ENGINEERING_PAIRED_FIXED_TIME_CUTOFF')
        if p.get('recovery_governor') in ('COUPLED_V1','COUPLED_V2','COUPLED_V3') and self.phase in ('extend','retract'):
            from recovery_governor import reference
            return self.stationary_command(reference(self,err,load,t,.02/duration))
        if self.phase=='extend':
            self.core_phase='ADVANCE'
            if p.get('standing_retreat_response_revision')=='R2M_LEGAL_STANCE_RESPONSE_V1':
                # Legal odometry detects body retreat that can hide a stalled
                # world hand behind continued arm-relative progress. Half the
                # existing 8cm return-quality envelope leaves stopping margin.
                # This only freezes references; it is neither a hard physical
                # stop nor evidence that the obstacle is BLOCKED.
                retreat=float((self.odom.pose[:2,3]-self.core_stance_origin)@self.core_stance_backward)
                self.core_retreat_quiet=self.core_retreat_quiet+.02 if retreat>p['standing_retreat_reference_limit_m'] else 0.
                if self.core_retreat_quiet>=p['standing_retreat_persistence_s']:
                    for h in range(2):
                        if not self.core_frozen[h]:
                            self.core_frozen[h]=True
                            self.core_block_events.append(dict(step=self.elapsed,time_s=t,hand=h,reason='LEGAL_STANCE_RETREAT_REFERENCE_HOLD_NOT_REFERENCE_LABEL',legal_retreat_m=retreat,response_revision=p['standing_retreat_response_revision']))
            for h in range(2):
                ahead=min(1.,self.core_progress[h]+.02/duration)
                now_tip=self._fk(self.path_reference(self.core_progress[h]))[h,0]
                next_tip=self._fk(self.path_reference(ahead))[h,0]
                ref_velocity=(next_tip-now_tip)/.02
                actual_velocity=float(self.legal_tip_velocity[h,0])
                lag=ref_velocity>.012 and actual_velocity<.012 and err[h]-self.core_baseline[h]>.012
                response=lag or err[h]-self.core_baseline[h]>.08 or load[h]>.70
                # New reference-only protocol: stop accumulating an infeasible
                # target sooner. This never changes a motor/physics protection
                # or generates a traversability label, and applies to P/B alike.
                early_reference=p.get('expa_reference_response_revision')=='EXPA_R4_EARLY_REFERENCE_HOLD_V1'
                if early_reference:response=response or err[h]-self.core_baseline[h]>.03
                repaired_response=p.get('expa_reference_response_revision')=='R2M_FREE_RESPONSE_ENVELOPE_V2'
                persistence=.04 if early_reference else .15
                if repaired_response:
                    # The old .012rad lag trigger lies inside the independently
                    # observed empty-scene tracking envelope (~.024rad rise).
                    # This is a soft reference governor, NOT a motor protection.
                    # Keep the pre-existing .08rad/.70 strong-response bounds.
                    envelope=float(p['free_response_envelope_rad'][h])
                    residual=float(err[h]-self.core_baseline[h]-envelope)
                    lag=(ref_velocity>.012 and actual_velocity<.25*ref_velocity
                         and residual>float(p.get('free_response_margin_rad',.012)))
                    response=lag or err[h]-self.core_baseline[h]>.08 or load[h]>.70
                    persistence=.04 if load[h]>.70 else .15
                self.core_stall[h]=self.core_stall[h]+.02 if response else 0.
                if self.core_stall[h]>=persistence and not self.core_frozen[h]:
                    self.core_frozen[h]=True;self.core_block_events.append(dict(step=self.elapsed,time_s=t,hand=h,reason='BOUNDED_MOTOR_RESPONSE_HOLD_NOT_REFERENCE_LABEL',error_increase_rad=float(err[h]-self.core_baseline[h]),load_ratio=float(load[h]),response_revision=p.get('expa_reference_response_revision'),free_response_residual_rad=float(residual) if repaired_response else None))
                if not self.core_frozen[h]:self.core_progress[h]=min(1.,self.core_progress[h]+.02*self.governor_scale/duration)
                desired[h*7:h*7+7]=self.path_reference(self.core_progress[h])[h*7:h*7+7]
            self.core_peak_progress=np.maximum(self.core_peak_progress,self.core_progress)
            # V4 revision: after a legal motor-response HOLD on either hand,
            # the other hand has only a registered finite information budget.
            # This does not label the obstacle or force actual hand symmetry.
            # The original motor/collision/velocity protections stay intact.
            grace=p.get('core_v4_first_response_hold_grace_s')
            response_budget_end=(grace is not None and bool(self.core_block_events)
                                 and t-self.core_block_events[0]['time_s']>=float(grace))
            if np.all(self.core_frozen|(self.core_progress>=1.)) or response_budget_end or t-self.motion_origin>=p.get('advance_budget_s',35.):
                self.core_cutoff_step=self.elapsed
                if p.get('closure_stop_revision')=='IMMEDIATE_RELEASE_NO_FIXED_HOLD_V1':
                    self.transition('retract','LEGAL_RESPONSE_STOP_NO_ADDITIONAL_FIXED_LOAD_HOLD')
                else:
                    self.transition('hold','CORE_V4_FIRST_RESPONSE_BOUNDED_INFORMATION_END'if response_budget_end else'CORE_ADVANCE_BUDGET_OR_BOUNDED_PER_ARM_HOLD')
        elif self.phase=='hold':
            self.core_phase='HOLD'
            for h in range(2):desired[h*7:h*7+7]=self.path_reference(self.core_progress[h])[h*7:h*7+7]
            if t-self.phase_entered>=p['hold_s']:
                if self.core_online is not None:
                    self.core_online.finish_budget(t)
                    self.core_online_stop_event=self.core_online.mark_control_command(t)
                self.core_cutoff_step=self.elapsed;self.transition('retract','CORE_CONTINUOUS_SUPPORTED_RETURN')
        elif self.phase=='retract':
            self.core_phase='RETRACT'
            # ADVANCE governor is based on legal FK/odometry velocity and may
            # correctly pause forward reference accumulation. Reusing it for
            # the reverse path could pin RETRACT at zero progress. The same
            # bounded path parameter and stationary_command joint slew remain
            # active, so reverse motion stays continuous and motor limits stay
            # native.
            if p.get('closure_return_revision')=='MEASURED_ANCHOR_RETURN_V1':
                desired,returned=self.closure_return_reference(q)
            else:
                retract_scale=1.0 if p.get('deployment_consistent_online_v1') else self.governor_scale
                self.core_progress=np.maximum(0.,self.core_progress-.02*retract_scale/duration)
                self.core_retract_scale=float(retract_scale)
                for h in range(2):desired[h*7:h*7+7]=self.path_reference(self.core_progress[h])[h*7:h*7+7]
                returned=np.max(self.core_progress)<=1e-6
            if returned:self.transition('final_settle','CORE_REFERENCE_FULL_RETURN')
            elif t-self.phase_entered>45:self.abort('CORE_RETRACT_REFERENCE_TIMEOUT')
        elif self.phase=='final_settle':
            self.core_phase='RETRACT';desired=self.initial_reference.cpu().numpy()
            settled=t-self.phase_entered>=p['final_settle_s']
            if p.get('closure_settle_revision')=='LEGAL_PROPRIO_STABILITY_V1':
                gyro=float(self.robot.data.root_ang_vel_b[0].norm())
                joint_speed=float(self.robot.data.joint_vel[0,self.to_official][15:].abs().max())
                own_speed=float(np.linalg.norm(self.filtered_velocity))
                hand_speed=float(np.linalg.norm(self.legal_tip_velocity,axis=1).max())
                quiet=gyro<=.15 and joint_speed<=.30 and own_speed<=.05 and hand_speed<=.10
                self.closure_stable_s=getattr(self,'closure_stable_s',0.)+.02 if quiet else 0.
                settled=self.closure_stable_s>=1.
                if p.get('recovery_governor') in ('COUPLED_V2','COUPLED_V3'):
                    from recovery_governor import odometry_settled
                    if not hasattr(self,'recovery_odom_window'):
                        self.recovery_odom_window=[]
                    stable_xy=odometry_settled(self.recovery_odom_window,self.odom.pose[:2,3])
                    settled=settled and stable_xy
                if not settled and t-self.phase_entered>=float(p.get('closure_stability_timeout_s',8.)):
                    self.abort('LEGAL_PROPRIO_POST_RETRACT_STABILITY_TIMEOUT')
            if settled:
                self.motion_complete=True;self.core_probe_done=True
                if p.get('closure_recovery_walk_s') is not None:
                    self.transition('recover_walk','CLOSURE_STABLE_BEFORE_RECOVERY_WALK')
                    return self.stationary_command(self.initial_reference.cpu().numpy())
                if self.core_online is not None:
                    if self.core_online.committed is None:self.core_online.finish_budget(t)
                    if self.core_online.committed['decision'] not in ('PASSABLE','BLOCKED'):
                        self.abort('ONLINE_NO_VALID_DECISION_NO_NAVIGATION_LABEL')
                    elif (self.core_online.committed['decision']=='BLOCKED'
                          and p.get('r2m_execution_mode') in ('A1-Probe','A1-Passage','A2-Autonomous')):
                        self.core_online_retract_complete_pending=True
                        self.transition('complete','BLOCKED_RETRACTED_STAND_SETTLED_NO_BYPASS')
                    elif (self.core_online.committed['decision']=='PASSABLE'
                          and p.get('r2m_execution_mode')=='A1-Probe'):
                        self.core_online_retract_complete_pending=True
                        self.transition('complete','PASSABLE_PROBE_ONLY_NO_PASSAGE_CLAIM')
                    else:
                        self.core_online_retract_complete_pending=True
                        if p.get('experiment_a_fast_mode') and self.core_online.committed['decision']=='BLOCKED':
                            self.transition('complete','DECISION_COMPLETE_AND_RETRACTED')
                        else:self.transition('core_map_prepare','ONLINE_DECISION_AFTER_FULL_RETURN')
                elif p['core_role']=='reference_pass':self.transition('core_map_prepare','CORE_REFERENCE_AFTER_FULL_PROBE_AND_RETURN')
                else:self.transition('complete','CORE_STANDING_PROBE_RETURN_COMPLETE')
        return self.stationary_command(desired)

    def closure_return_reference(self,q):
        """Unload the measured PD error continuously, then return the arms.

        Encoder state, quiet gravity bias and the executed policy residual are
        available on the robot. No collision geometry enters this reference.
        Both reference and motor targets keep their existing slew limits.
        """
        t=self.elapsed*self.dt
        current=self.upper[0].cpu().numpy().copy()
        if not hasattr(self,'closure_unload_anchor'):
            residual=(.25*self.current_policy_action[0,15:]).clamp(
                -self.args.upper_residual_bound,self.args.upper_residual_bound)
            self.closure_unload_anchor=(q[15:]+self.core_quiet_bias-residual).detach().cpu().numpy()
            self.closure_return_events=[dict(time_s=t,event='STOP_ADVANCE_MEASURED_UNLOAD',
                actual_q=q[15:].detach().cpu().tolist(),upper_before=current.tolist(),
                anchor=self.closure_unload_anchor.tolist(),
                quiet_pd_bias=self.core_quiet_bias.detach().cpu().tolist(),
                policy_residual=residual.detach().cpu().tolist())]
        if not hasattr(self,'closure_return_start'):
            if np.max(np.abs(current-self.closure_unload_anchor))>1.e-5:
                return self.closure_unload_anchor,False
            self.closure_return_start=current
            self.closure_return_origin=t
            goal=self.initial_reference.cpu().numpy()
            # Quintic interpolation has maximum derivative 1.875. Preserve
            # the existing joint reference rate and nominal Cartesian rate.
            joint_time=1.875*np.max(np.abs(goal-current))/self.args.upper_target_rate
            points=np.asarray([self._fk(current+(goal-current)*a) for a in np.linspace(0.,1.,33)])
            arc=np.linalg.norm(np.diff(points,axis=0),axis=2).sum(0).max()
            self.closure_return_duration=max(.02,joint_time,1.875*arc/.05)
            self.closure_return_events.append(dict(time_s=t,event='UNLOADED_CONTINUOUS_RETURN',
                duration_s=float(self.closure_return_duration),arm_arc_m=float(arc)))
        x=float(np.clip((t-self.closure_return_origin)/self.closure_return_duration,0.,1.))
        alpha=x*x*x*(10.+x*(-15.+6.*x))
        goal=self.initial_reference.cpu().numpy()
        desired=self.closure_return_start+(goal-self.closure_return_start)*alpha
        self.core_progress[:]=1.-alpha
        return desired,x>=1.

    def constrain_upper_targets(self,target):
        target=super().constrain_upper_targets(target)
        delta=getattr(self,'recovery_reverse_delta',None)
        if delta is not None and self.phase=='retract':
            old=self.target[0,15:]
            dq=self.torch.as_tensor(delta,device=self.device,dtype=old.dtype)
            oppose=((target[0,15:]-old)*dq<0)&(dq.abs()>1.e-5)
            target[0,15:]=self.torch.where(oppose,old,target[0,15:])
        return target

    def stationary_command(self,desired):
        self.upper+=(self.torch.as_tensor(np.asarray(desired),device=self.device)[None]-self.upper).clamp(-self.args.upper_target_rate*.02,self.args.upper_target_rate*.02)
        old=self.reference_local.clone();self.reference_local[:]=self.torch.tensor(self._fk(self.upper[0].cpu().numpy()),device=self.device)
        self.reference_velocity_local=(self.reference_local-old)/.02
        self.heights+=(self.args.height-self.heights).clamp(-.0002,.0002)
        self.command=self.torch.zeros((1,3),device=self.device);self.last_command=self.command.clone();self.walk=self.torch.zeros(1,device=self.device);self.goal_y=self.torch.zeros(1,device=self.device)
        self.command_rows.append(dict(step=self.elapsed,time_s=self.elapsed*self.dt,phase=self.phase,alpha=self.core_progress.tolist(),body_command=[0.,0.,0.],upper_reference=self.upper[0].cpu().tolist(),odometry=self.odom.pose.tolist()))
        return self.command

    def external_forces(self):
        result=super().external_forces()
        if self.protocol.get('expa_rail_mobility_diagnostic'):
            from sim5090_expa_rail_diagnostic import apply_force
            apply_force(self)
        return result

    def task_safety(self):
        error=super().task_safety()
        if self.ready and self.cloth is not None and getattr(self,'audit_nodes',None)is not None:
            from physics_scene_builder import array
            from sim5090_cloth_step_diagnostics import record_cloth_guard
            nodes=self.audit_nodes;velocity=array(self.cloth.get_nodal_velocities())[0]
            edge=self.bundle.edges
            stretch=float(np.max(np.linalg.norm(nodes[edge[:,0]]-nodes[edge[:,1]],axis=1)/np.maximum(np.linalg.norm(self.rest[edge[:,0]]-self.rest[edge[:,1]],axis=1),1e-9)))
            drift=self.bundle.constraint_drifts(nodes,self.rest)
            record_cloth_guard(self,nodes,velocity,drift,stretch)
            if (self.protocol.get('core_gate_revision')=='CORE_EVIDENCE_GATES_V2'
                    and not self.protocol.get('deployment_consistent_online_v1')):
                peak=float(np.linalg.norm(velocity,axis=1).max())
                if peak>5 and not hasattr(self,'core_speed_alert_step'):
                    self.core_speed_alert_step=self.elapsed+1
                tail=self.protocol.get('core_speed_diagnostic_tail_s')
                if tail is not None and hasattr(self,'core_speed_alert_step') and (self.elapsed+1-self.core_speed_alert_step)*self.dt>=tail and not error:
                    self.physical_error='CORE_BOUNDED_SPEED_DIAGNOSTIC_ENDED_NOT_A_LABEL'
                    return self.physical_error
        return error

    def record_physics_sample(self):
        super().record_physics_sample()
        if not self.ready:return
        d=self.robot.data;poses=self.encoder_poses();fk=[]
        for h,side in enumerate(('left','right')):
            tt=poses[side+'_rubber_hand'];fk.append(tt[:3,3]+tt[:3,:3]@self.tip_offsets[h].cpu().numpy())
        fk=np.asarray(fk);velocity=np.zeros_like(fk)if self.core_prev_fk is None else(fk-self.core_prev_fk)/self.dt;self.core_prev_fk=fk.copy()
        plan=[]
        for horizon in (.1,.25,.5):
            progress=self.core_progress.copy()
            if self.phase=='extend':
                budget=horizon
                grace=self.protocol.get('core_v4_first_response_hold_grace_s')
                if grace is not None and self.core_block_events:
                    budget=min(budget,max(0.,float(grace)-(self.elapsed*self.dt-self.core_block_events[0]['time_s'])))
                progress=np.minimum(1.,progress+budget/self.path_timing.duration*(~self.core_frozen))
            elif self.phase=='retract':progress=np.maximum(0.,progress-horizon/self.path_timing.duration)
            ref=self.upper[0].cpu().numpy().copy()
            if self.phase in ('extend','hold','retract'):
                for h in range(2):ref[h*7:h*7+7]=self.path_reference(progress[h])[h*7:h*7+7]
            plan.append(ref)
        self.core_rows.append(dict(step=np.int64(self.elapsed),time=np.float64(self.elapsed*self.dt),phase=self.core_phase,legacy_phase=self.phase,q=d.joint_pos[0].cpu().numpy().copy(),qdot=d.joint_vel[0].cpu().numpy().copy(),q_cmd=self.target[0,self.to_isaac].cpu().numpy().copy(),effort=d.applied_torque[0].cpu().numpy().copy(),fk=fk,fk_velocity=velocity,imu_ang_vel=d.root_ang_vel_b[0].cpu().numpy().copy(),gravity=d.projected_gravity_b[0].cpu().numpy().copy(),own_velocity=self.filtered_velocity.copy(),own_pose=self.odom.pose.copy(),own_height=np.float64(-min(poses[s+'_ankle_roll_link'][2,3]for s in ('left','right'))),base_command=self.command[0].cpu().numpy().copy(),upper_ref=self.upper[0].cpu().numpy().copy(),planned_upper=np.asarray(plan),candidate=np.int64(0 if self.core_phase!='REFERENCE_PASSAGE'else 1 if self.protocol['passage_side']=='left'else 2 if self.protocol['passage_side']=='right'else 0),reference_update=np.int64((self.elapsed-1)//4),valid=np.bool_(True)))
        if self.core_online is not None:
            online_row=self.core_online.observe(self.core_rows[-1])
            self.core_online.observe_physics(self.core_rows[-1])
            if self.core_online_retract_complete_pending:
                self.core_online.observe_phase('RETRACT_COMPLETE',self.elapsed*self.dt,self.core_progress.tolist())
                self.core_online_retract_complete_pending=False
            self.core_online.observe_phase(self.phase,self.elapsed*self.dt,self.core_progress.tolist())
            if online_row is not None and self.elapsed%200==0:
                write(self.args.run_root/'ordinary_progress.json',dict(physics_steps=self.elapsed,time_s=self.elapsed*self.dt,
                    phase=self.phase,online_method=self.core_online.method,online_decision=self.core_online.committed,
                    no_traversability_model=False))
        from sim5090_expa_geometry_record import capture
        capture(self)
        if len(self.core_rows)>=400:self.flush_core()

    def flush_core(self):
        if not self.core_rows:return
        path=self.core_record_dir/f'chunk_{self.core_part:05d}.npz';tmp=path.with_suffix('.tmp')
        with tmp.open('wb')as f:np.savez_compressed(f,**{k:np.stack([r[k]for r in self.core_rows])for k in self.core_rows[0]})
        tmp.replace(path);self.core_chunks.append(dict(path=str(path),samples=len(self.core_rows),sha256=sha(path)));self.core_part+=1;self.core_rows=[]
        write(self.core_record_dir/'index.json',dict(schema='CORE_V1_LEGAL_PROPRIO',physics_hz=200,policy_hz=50,joint_names=self.robot.joint_names,chunks=self.core_chunks,forbidden_fields_excluded=['root_truth','cloth_nodes','wall_geometry','RGB','depth','contact_truth','future_events'],command_repeats_are_not_independent_observations=True))

    def save_task(self):
        super().save_task();self.flush_core();
        if hasattr(self,'closure_return_events'):
            write(self.args.run_root/'closure_return_events.json',dict(
                revision=self.protocol['closure_return_revision'],
                events=self.closure_return_events,geometry_feedback=False,
                motor_limits_and_policy_unchanged=True))
        if self.protocol.get('expa_rail_mobility_diagnostic'):
            from sim5090_expa_rail_diagnostic import save
            save(self)
        from sim5090_expa_geometry_record import flush as flush_geometry
        flush_geometry(self)
        if hasattr(self,'cloth_guard_rows'):
            from sim5090_cloth_step_diagnostics import flush
            flush(self)
        if self.protocol.get('core_alignment_revision','').startswith('RGBD_MIRROR_ALIGNMENT_V3') and not (self.args.run_root/'precontact_alignment.json').exists():
            write(self.args.run_root/'precontact_alignment.json',dict(revision=self.protocol['core_alignment_revision'],rows=self.core_alignment_rows,completed=False,probe_completed=self.core_probe_done,alignment_performed=bool(self.core_alignment_rows),truth_used_for_control=False))
        raw=read(self.args.run_root/'ordinary_skill_result.json')
        online_metadata=self.core_online.metadata()if self.core_online is not None else None
        if online_metadata is not None:
            write(self.args.run_root/'online_decision_trace.json',_finite_json(online_metadata))
        write(self.args.run_root/'core_trial_result.json',_finite_json(dict(schema='CORE_V1_PHYSICAL_TRIAL',role=self.protocol['core_role'],controller=('Frozen FALCON + controlled start + legal proprioception' if self.protocol.get('recovery_trace_v1') and not self.vision_enabled else 'Frozen original FALCON + preserved standing path + direct RGBD/foot-odom feedback'),no_nudge=True,no_low_level_training=True,no_traversability_model=True,probe_complete=self.core_probe_done,observation_cutoff_step=self.core_cutoff_step,per_hand_peak_reference_fraction=self.core_peak_progress,blocked_reference_events=self.core_block_events,raw_result_sha256=sha(self.args.run_root/'ordinary_skill_result.json'),legal_index=str(self.core_record_dir/'index.json'),initial_stance='RGBD_APPROACHED_AND_DOCKED'if self.protocol.get('core_rgbd_approach')else'CONTROLLED_INITIAL_STANCE',reference_label='U',reference_label_generated_independently=True)))
        if online_metadata is not None:
            core=read(self.args.run_root/'core_trial_result.json')
            core.update(no_traversability_model=False,online_method=self.core_online.method,
                        online_status=online_metadata['scope'],online_decision=online_metadata['committed_decision'],
                        online_controller_sha256=sha(Path(__file__).with_name('sim5090_core_v4_online.py')))
            write(self.args.run_root/'core_trial_result.json',_finite_json(core))
            if self.protocol.get('experiment_a_fast_mode'):
                result=raw
                decision=online_metadata['committed_decision']
                clean=not any(result.get(k) for k in ('physical_error','technical_error','failures'))
                finished=bool(clean and self.phase=='complete' and self.core_probe_done)
                blocked=bool(decision and decision['decision']=='BLOCKED')
                timing={} if decision is None else decision.get('control_timing',{})
                status=('DECISION_COMPLETE_AND_RETRACTED' if blocked else 'DIRECT_PASSAGE_COMPLETE') if finished else 'INCOMPLETE_OR_TECHNICAL_STOP'
                write(self.args.run_root/'experiment_a_execution.json',_finite_json(dict(
                    schema='CORE_V4_EXPERIMENT_A_EXECUTION_V1',status=status,
                    initial_stance=core['initial_stance'],decision=decision,
                    decision_source=(decision.get('decision_source') if decision else 'SAFETY_OVERRIDE' if self.physical_error else 'TECHNICAL_INVALID'),
                    retract_complete=bool(timing.get('t_retract_complete') is not None),
                    bypass_status='NOT_REQUIRED_IN_FAST_MODE',
                    full_passage=bool(result.get('acceptance',{}).get('passage')),
                    goal_behind_plane_m=self.protocol['goal_behind_visible_plane_m'],
                    physical_error=result.get('physical_error'),technical_error=result.get('technical_error'),
                    classifier_reference_label='U_INDEPENDENT_EVIDENCE_REQUIRED')))
            result=read(self.args.run_root/'ordinary_skill_result.json')
            result.update(no_traversability_model=False,online_method=self.core_online.method,
                          online_status=online_metadata['scope'],online_decision=online_metadata['committed_decision'],
                          online_control_timing=None if online_metadata['committed_decision'] is None else online_metadata['committed_decision'].get('control_timing'))
            write(self.args.run_root/'ordinary_skill_result.json',_finite_json(result))
            core['raw_result_sha256']=sha(self.args.run_root/'ordinary_skill_result.json')
            write(self.args.run_root/'core_trial_result.json',_finite_json(core))
