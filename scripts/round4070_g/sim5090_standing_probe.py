"""Versioned standing-only probe. Original FALCON, no PPO and no root lifting."""
import numpy as np
import time
from sim5090_falcon_foundation import FoundationSkills
from sim5090_falcon_foundation_contact import FoundationContactSkills,_finite_json
from run_sim5090_v1 import ROOT,read,write,sha

class StandingProbeSkills(FoundationContactSkills):
    def build_task(self,stage):
        self.protocol=read(self.args.standing_protocol)
        if self.args.checkpoint or self.args.mode!='eval':raise ValueError('ORIGINAL_FALCON_EVAL_ONLY')
        self.standing_rows=[];self.phase='settle';self.phase_entered=0.;self.stop_info={}
        self.filter_robot_detections=True;self.lightweight_progress=True
        self.ready=False;self.reached=False;self.test_error=None
        self.blocked_upper=None;self.motor_baseline=None
        self.isolated_contact=bool(self.args.standing_test=='contact' and self.protocol.get('isolated_stationary_contact',False))
        self.vision_goal=None;self.odom=None;self.latest_vision_valid=False
        self.visual_records=[];self.dock_events=[];self.dock_decisions=[];self.stop_info={}
        self.last_capture=-10000;self.last_capture_wall=0.;self.last_vision_step=-1;self.last_vision_wall=0.
        self.filtered_velocity=np.zeros(2);self.stable_duration=0.;self.response_duration=np.zeros(2)
        self.blocked_each=np.zeros(2,bool);self.probe_end_reference=None
        self.budget_stop_each=np.zeros(2,bool)
        self.fresh_duration=0.;self.approach_resumes=0
        super().build_task(stage)
        self.vision_enabled=self.args.standing_test in ('dock','contact') and not self.isolated_contact
        self.rgbd_enabled=self.vision_enabled
        if self.vision_enabled:self.build_vision()
    def build_vision(self):
        from concurrent.futures import ThreadPoolExecutor
        from sim5090_rgbd_validation import RGBDValidationSkills,GroundedMask,RGBDGuidance,ProprioceptiveOdometry
        from isaaclab.sensors import Camera,CameraCfg
        from isaaclab.sim import PinholeCameraCfg,DomeLightCfg
        self.evidence_writer=ThreadPoolExecutor(max_workers=1,thread_name_prefix='standing-rgbd')
        self.evidence_jobs=[];self.last_capture_wall=0.;self.last_capture=-10000;self.visual_records=[]
        self.camera_config=c=read(self.args.rgbd_config);self.odom=ProprioceptiveOdometry()
        self.guidance=RGBDGuidance(c,self.args.side)
        self.masker=GroundedMask(c['grounding_dino_local_path'],c['sam_local_path'],c.get('python_overlay_path'),c.get('vision_device','cuda:0'))
        DomeLightCfg(intensity=1800).func('/World/StandingLight',DomeLightCfg(intensity=1800))
        camera_path='/World/envs/env_0/Robot/'+c['parent_link']+'/StandingRGBD'
        if self.protocol.get('recovery_sensor_mount_v1'):
            # A separate sensor prim avoids the stale reset transform of the
            # nested USD camera in the local Windows headless experience.
            camera_path='/World/envs/env_0/StandingRGBD'
        self.camera=Camera(CameraCfg(prim_path=camera_path,
            width=c['width'],height=c['height'],data_types=['rgb','distance_to_image_plane'],update_period=.1,
            offset=CameraCfg.OffsetCfg(pos=tuple(c['position_link_m']),rot=tuple(c['orientation_world_convention_wxyz']),convention='world'),
            spawn=PinholeCameraCfg(focal_length=c['focal_length_mm'],horizontal_aperture=c['horizontal_aperture_mm'],clipping_range=tuple(c['clipping_range_m'])),update_latest_camera_pose=True))
        self.vision_goal=None;self.last_vision_step=-1;self.last_vision_wall=0.;self.initial_visible_plane_odom=None
        self.tracked_plane_odom=None
        self.detected_region_odom=None
        self.latest_vision_valid=False
        self.phase='settle';self.dock_events=[];self.probe_origin=None;self.blocked_each=np.zeros(2,bool)
        self.probe_end_reference=None
        self.response_duration=np.zeros(2)
        self.filtered_velocity=np.zeros(2);self.previous_odom=None;self.stable_duration=0.;self.invalid_since=None
        self.approach_resumes=0;self.fresh_duration=0.
    def encoder_poses(self):
        from sim5090_falcon_rgbd_skills import RGBDClothSkills
        return RGBDClothSkills.encoder_poses(self)
    def camera_extrinsic(self,pose):
        from sim5090_falcon_rgbd_skills import RGBDClothSkills
        return RGBDClothSkills.camera_extrinsic(self,pose)
    def select_current_mask(self,rgb,depth,k,extrinsic,joints,selector):
        from sim5090_standing_surface import tracked_plane_mask
        tracked=self.tracked_plane_odom
        region=getattr(self,'detected_region_odom',None)
        if (tracked is not None and region is not None and self.elapsed-tracked['step']<=40
                and time.monotonic()-tracked['wall_time_s']<=.30):
            robot_to_odom=self.odom.pose
            rotation=robot_to_odom[:3,:3]
            point_robot=rotation.T@(tracked['point']-robot_to_odom[:3,3])
            normal_robot=rotation.T@tracked['normal']
            mask=tracked_plane_mask(depth,k,extrinsic,point_robot,normal_robot,
                region_robot_to_frame=robot_to_odom,region_bounds_m=region)
            if mask is not None:
                self.current_mask_source='DEPTH_PLANE_TRACK'
                return mask,self.current_mask_source
        mask=self.masker(rgb,depth,box_filter=selector) if selector is not None else self.masker(rgb,depth)
        self.current_mask_source='DINO_SAM_RELOCALIZE'
        return mask,self.current_mask_source
    def capture(self):
        from sim5090_rgbd_validation import RGBDValidationSkills
        RGBDValidationSkills.capture(self)
        row=self.visual_records[-1];v=self.guidance.live
        # Stop distance needs the current visible frontal surface only; the
        # robot may occlude lateral curtain edges without occluding this plane.
        frontal=self.frontal_observation
        valid=bool(frontal is not None and time.monotonic()-row['wall_time_s']<=.30)
        self.latest_vision_valid=valid
        if valid:
            normal=frontal['normal'];point=frontal['point']
            if point is None or not np.isfinite(point).all() or not np.isfinite(normal).all():
                self.latest_vision_valid=False;row['docking_surface_fresh']=False;row['phase']=self.phase;return
            q=dict(zip(self.robot.joint_names,self.robot.data.joint_pos[0].cpu().numpy()))
            tips=[]
            for h,side in enumerate(('left','right')):
                t=self.kinematics.pose(side+'_rubber_hand',q);tips.append(t[:3,3]+t[:3,:3]@self.tip_offsets[h].cpu().numpy())
            gaps=np.array([np.dot(normal,tip-point)/max(abs(normal[0]),.5) for tip in tips])
            self.vision_goal=dict(gap_each_m=gaps,normal=normal,point=point,sim_time_s=self.elapsed*self.dt,wall_time_s=row['wall_time_s'],capture_odometry=self.odom.pose.copy())
            if self.initial_visible_plane_odom is None:
                p=self.odom.pose[:3,:3]@point+self.odom.pose[:3,3]
                self.initial_visible_plane_odom=dict(point=p.tolist(),normal=(self.odom.pose[:3,:3]@normal).tolist(),source_step=self.elapsed)
            self.last_vision_step=self.elapsed;self.last_vision_wall=row['wall_time_s']
        row['docking_surface_fresh']=valid
        row['docking_gap_each_m']=self.vision_goal['gap_each_m'].tolist() if valid else None
        row['visible_plane']=None if frontal is None else _finite_json(frontal)
        row['phase']=self.phase
        write(self.args.run_root/'rgbd_validation_progress.json',dict(record_count=len(self.visual_records),latest=row))
    def observe_surface(self,depth,k,extrinsic,mask):
        if self.protocol.get('core_visible_plane_adapter')=='ONBOARD_MASK_DEPTH_FRONTAL_CONSENSUS_V1':
            from sim5090_expa_robust_plane import visible_plane
        else:
            from sim5090_standing_surface import visible_plane
        self.frontal_observation=visible_plane(depth,k,extrinsic,mask)
        if self.frontal_observation is not None:
            point=self.frontal_observation['point'];normal=self.frontal_observation['normal']
            rotation=self.odom.pose[:3,:3];translation=self.odom.pose[:3,3]
            self.tracked_plane_odom=dict(point=rotation@point+translation,normal=rotation@normal,
                                         step=self.elapsed,wall_time_s=time.monotonic())
            if getattr(self,'current_mask_source',None)=='DINO_SAM_RELOCALIZE':
                y,x=np.where(mask & np.isfinite(depth) & (depth>.1) & (depth<8.))
                d=depth[y,x];camera=np.c_[(x-k[0,2])*d/k[0,0],(y-k[1,2])*d/k[1,1],d]
                robot=camera@extrinsic[:3,:3].T+extrinsic[:3,3]
                observed=robot@rotation.T+translation
                self.detected_region_odom=np.array([observed.min(0),observed.max(0)])
    def transition(self,phase,reason):
        self.dock_events.append(dict(time_s=self.elapsed*self.dt,previous=self.phase,phase=phase,reason=reason,
            odometry=None if self.odom is None else self.odom.pose.tolist(),filtered_velocity=self.filtered_velocity.tolist(),
            vision_gap_each_m=None if self.vision_goal is None else self.vision_goal['gap_each_m'].tolist()))
        self.phase=phase;self.phase_entered=self.elapsed*self.dt
    def initialize_task(self,stage):
        super().initialize_task(stage)
        self.target_height=float(self.args.height);self.heights[:]=.75
        if self.protocol.get('consistent_initial_height',False):self.heights[:]=self.args.height
        if self.isolated_contact:
            from sim5090_standing_surface import controlled_initial_clearance
            wall=self.bundle.evaluation_metadata.get('wall') if self.kind!='empty' else None
            barrier_front=None if wall is None else wall['center_xyz'][0]-wall['size_xyz'][0]/2
            gaps=controlled_initial_clearance(self.initial_pose or {},self.args.cloth_stand_off_m,
                self.plane,barrier_front)
            write(self.args.run_root/'controlled_initial_clearance.json',dict(
                gap_each_native_body_m=gaps,barrier_front_m=barrier_front,
                source_initialization_sha256=sha(self.args.initial_pose),scope='Controlled initialization audit only'))
        self.initial_reference=self.torch.tensor(self.protocol['initial_upper_reference'],device=self.device)
        self.end_reference=self.torch.tensor(self.protocol['extended_upper_reference'],device=self.device)
        lib=read(ROOT/'outputs/round4070_comprehensive_traversability/sim5090_v2/native_calibration01/native_collision_library_5090.json')
        self.hand_vertices=[np.asarray(next(p for p in lib['parts'] if p['body_name']==s+'_rubber_hand')['vertices_body_m']) for s in ('left','right')]
        self.tip_offsets=[]
        from lift_curtain.control.falcon_contract import OFFICIAL_POLICY_JOINT_ORDER
        for h,side in enumerate(('left','right')):
            t=self.kinematics.pose(side+'_rubber_hand',dict(zip(OFFICIAL_POLICY_JOINT_ORDER[15+7*h:22+7*h],self.initial_reference[7*h:7*h+7].cpu().numpy())))
            self.tip_offsets.append(self.hand_vertices[h][np.argmax((self.hand_vertices[h]@t[:3,:3].T)[:,0])])
        self.tip_offsets=self.torch.tensor(np.asarray(self.tip_offsets),device=self.device,dtype=self.upper.dtype)
        if 'fixed_tip_offsets_m' in self.protocol:
            self.tip_offsets=self.torch.tensor(self.protocol['fixed_tip_offsets_m'],device=self.device,dtype=self.upper.dtype)
        self.knee_indices=[self.robot.body_names.index(s+'_knee_link') for s in ('left','right')]
        self.foot_indices=[self.robot.body_names.index(s+'_ankle_roll_link') for s in ('left','right')]
        if self.vision_enabled:
            from sim5090_rgbd_self_mask import EncoderSelfMask
            self.self_mask=EncoderSelfMask(self.bank,ROOT/'outputs/round4070_comprehensive_traversability/sim5090_v2/native_calibration01/native_collision_library_5090.json')
        self.ready=True
        self._write_cloth_initialization_audit(stage)
        write(self.args.run_root/'standing_contract.json',dict(protocol_sha256=sha(self.args.standing_protocol),test=self.args.standing_test,
            height=f'Original absolute command; initial {self.args.height if self.protocol.get("consistent_initial_height",False) else .75:.3f}m, target {self.args.height:.3f}m. No root-z override after recorded reset.',
            base='Standing probe has zero locomotion command and stand mode. Balance remains learned.',
            actual_independent_finger_dofs=False,tip_reference='Fixed native convex vertex, selected once from initial legal FK reference',
            hidden_geometry='Audit/unchanged safety only',no_traversability_model=True,no_PPO=True))

    def _write_cloth_initialization_audit(self, stage):
        if self.cloth is None:
            return
        wall_config = getattr(self.bundle, 'wall', None)
        if wall_config is None:
            wall_config = getattr(self.bundle, 'evaluation_metadata', {}).get('wall')
        audit = dict(schema='SIM5090_CLOTH_INITIALIZATION_AUDIT_V2',
            source_scene=str(self.args.scene_config), physics_dt_s=float(self.dt),
            solver_position_iterations=int(self.args.solver_position_iterations),
            solver_velocity_iterations=int(self.args.solver_velocity_iterations),
            scene_physics=self.asset.get('scene_config', {}).get('physics'),
            wall=wall_config, constraints=getattr(self.bundle, 'constraints', None),
            collision_offset_readback=[], capture_error=None,
            scope='Read-only initialization and numerical validity evidence')
        for prim in stage.Traverse():
            if '/Bimanual/' not in str(prim.GetPath()):
                continue
            for attr in prim.GetAttributes():
                if 'contactOffset' in attr.GetName() or 'restOffset' in attr.GetName():
                    try:
                        audit['collision_offset_readback'].append(dict(
                            prim=str(prim.GetPath()), attribute=attr.GetName(), value=attr.Get()))
                    except Exception:
                        pass
        try:
            from physics_scene_builder import array
            nodes = array(self.cloth.get_nodal_positions()[0])[0].copy()
            velocities = array(self.cloth.get_nodal_velocities())[0].copy()
            edges = np.asarray(self.bundle.edges, dtype=np.int64)
            rest = np.asarray(self.rest)
            edge_lengths = np.linalg.norm(rest[edges[:, 0]] - rest[edges[:, 1]], axis=1) if len(edges) else np.empty(0)
            drift = np.asarray(self.bundle.constraint_drifts(nodes, rest), dtype=float)
            ratios = (np.linalg.norm(nodes[edges[:, 0]] - nodes[edges[:, 1]], axis=1)
                      / np.maximum(edge_lengths, 1.e-9)) if len(edges) else np.ones(1)
            wall = getattr(self.bundle, 'wall', None)
            if wall is None:
                wall = getattr(self.bundle, 'evaluation_metadata', {}).get('wall')
            wall_front = None
            minimum_wall_gap = None
            wall_geometry_readback = None
            cloth_x_min = float(np.min(nodes[:, 0]))
            cloth_x_max = float(np.max(nodes[:, 0]))
            nominal_plane_x = float(self.bundle.spec['geometry']['center_x_m'])
            if wall:
                center = wall.get('center_xyz', wall.get('center_xyz_m'))
                size = wall.get('size_xyz', wall.get('size_xyz_m'))
                if center is not None and size is not None:
                    wall_front = float(center[0] - size[0] / 2)
                    minimum_wall_gap = float(wall_front - cloth_x_max)
                try:
                    from physics_scene_builder import read_wall_geometry
                    wall_geometry_readback = read_wall_geometry(
                        stage, wall.get('prim_path', '/World/Bimanual/RigidBarrier'))
                    bounds = wall_geometry_readback.get('world_bounds_m') or {}
                    if bounds.get('min') is not None:
                        wall_front = float(bounds['min'][0])
                        minimum_wall_gap = float(wall_front - cloth_x_max)
                except Exception as exc:
                    wall_geometry_readback = dict(
                        found=False, readback_error=f'{type(exc).__name__}: {exc}')
            requested_gap = None if not wall else wall.get(
                'requested_wall_gap_m', wall.get('wall_gap_m', wall.get('initial_gap_m')))
            built_gap = None if not wall else wall.get('built_wall_gap_m')
            audit.update(node_count=int(len(nodes)), edge_count=int(len(edges)),
                median_rest_edge_spacing_m=float(np.median(edge_lengths)) if len(edge_lengths) else None,
                minimum_rest_edge_spacing_m=float(np.min(edge_lengths)) if len(edge_lengths) else None,
                initial_max_node_speed_mps=float(np.linalg.norm(velocities, axis=1).max()),
                initial_attachment_drift_m=drift.tolist(),
                initial_max_neighbor_stretch=float(np.max(ratios)),
                cloth_initial_x_min_m=cloth_x_min, cloth_initial_x_max_m=cloth_x_max,
                wall_gap_contract=dict(direction='+X', nominal_initial_cloth_plane_x_m=nominal_plane_x,
                    requested_wall_gap_m=requested_gap, builder_built_wall_gap_m=built_gap,
                    readback_wall_front_x_m=wall_front,
                    readback_wall_gap_m=None if wall_front is None else float(wall_front-nominal_plane_x),
                    initial_directional_surface_clearance_m=minimum_wall_gap,
                    geometric_overrun_m=None if minimum_wall_gap is None else float(max(0.,-minimum_wall_gap))),
                wall_geometry_readback=wall_geometry_readback,
                wall_front_x_m=wall_front, initial_minimum_cloth_to_wall_gap_m=minimum_wall_gap,
                legacy_wrong_direction_nodes_min_x_minus_wall_front_m=None if wall_front is None else float(np.min(nodes[:,0]-wall_front)),
                initial_geometry_finite=bool(np.isfinite(nodes).all() and np.isfinite(velocities).all()))
            self.cloth_initial_window.append((0, nodes.copy(), velocities.copy()))
            np.savez_compressed(self.args.run_root/'cloth_initial_state.npz',
                positions=nodes, velocities=velocities, rest=rest, edges=edges)
        except Exception as exc:
            audit['capture_error'] = f'{type(exc).__name__}: {exc}'
        write(self.args.run_root/'S4_CLOTH_INITIALIZATION_AUDIT.json', _finite_json(audit))
    def commands(self):
        if not self.ready:return super().commands()
        t=self.elapsed*self.dt
        if t>=6:self.heights+=(self.target_height-self.heights).clamp(-.0001,.0001)
        desired=self.initial_reference
        if self.vision_enabled or self.isolated_contact:
            return self.docking_commands()
        if self.args.standing_test=='reach':
            extension=float(self.protocol.get('probe_extension_s',8.));retraction=float(self.protocol.get('probe_retract_s',8.))
            hold_end=14+extension+3
            alpha=np.clip((t-14)/extension,0,1) if t<hold_end else 1-np.clip((t-hold_end)/retraction,0,1)
            alpha=alpha*alpha*(3-2*alpha)
            desired=self.initial_reference+float(alpha)*(self.end_reference-self.initial_reference)
            self.phase='settle' if t<14 else 'extend' if t<14+extension else 'hold' if t<hold_end else 'retract' if t<hold_end+retraction else 'recovered'
        else:self.phase='settle' if t<14 else 'standing_hold'
        self.upper+=(desired[None]-self.upper).clamp(-.003,.003)
        self.reference_local[:]=self.torch.tensor(self._fk(self.upper[0].cpu().numpy()),device=self.device)
        self.command=self.torch.zeros((1,3),device=self.device);self.last_command=self.command.clone()
        self.walk=self.torch.zeros(1,device=self.device);self.goal_y=self.torch.zeros(1,device=self.device)
        return self.command
    def external_forces(self):
        # Optional small, asymmetric Stage1 disturbance, separate from scene
        # contact truth. Original actuator/pose/hand-speed guards still run.
        force=self.torch.zeros((1,2,3),device=self.device)
        strength=float(self.protocol.get('asymmetric_force_n',0.))
        if strength and 18<=self.elapsed*self.dt<20:
            force[0,0,0]=-strength;force[0,1,0]=-strength/6
        self.force_current=force.clone();return force,True
    def docking_commands(self):
        t=self.elapsed*self.dt;duration=t-self.phase_entered
        moving_phase=self.phase in ('settle','approach','brake','docked')
        if self.rgbd_enabled and t>=10 and (self.elapsed-self.last_capture>=20 or (moving_phase and time.monotonic()-self.last_capture_wall>=.20)) and len(self.visual_records)<1000:
            self.capture()
        goal=self.vision_goal
        fresh=bool(self.rgbd_enabled and self.latest_vision_valid and goal is not None and self.last_vision_step==self.elapsed and time.monotonic()-goal['wall_time_s']<=.30)
        # Between images, use only odometry-propagated recent local estimates.
        if self.rgbd_enabled and self.latest_vision_valid and goal is not None and self.elapsed-self.last_vision_step<=40 and time.monotonic()-self.last_vision_wall<=.30:
            fresh=True
            relative=np.linalg.inv(self.odom.pose)@goal['capture_odometry']
            point=relative[:3,:3]@goal['point']+relative[:3,3];normal=relative[:3,:3]@goal['normal']
            q_now=dict(zip(self.robot.joint_names,self.robot.data.joint_pos[0].cpu().numpy()))
            tips=[]
            for h,side in enumerate(('left','right')):
                pose=self.kinematics.pose(side+'_rubber_hand',q_now);tips.append(pose[:3,3]+pose[:3,:3]@self.tip_offsets[h].cpu().numpy())
            goal=dict(goal,normal=normal,gap_each_m=np.array([normal@(tip-point)/max(abs(normal[0]),.5) for tip in tips]))
        self.fresh_duration=self.fresh_duration+.02 if fresh else 0.
        desired=self.initial_reference.clone();vx=0.;vy=0.;yawrate=0.
        q=self.robot.data.joint_pos[0,self.to_official]
        error=(self.target[0,15:]-q[15:]).reshape(2,7).square().mean(-1).sqrt().cpu().numpy()
        effort=(self.robot.data.applied_torque[0,self.to_official].abs()/self.elim)[15:].reshape(2,7).max(-1).values.cpu().numpy()
        if self.motor_baseline is None and t>=13:self.motor_baseline=error.copy()
        if self.phase=='settle' and t>=13:
            self.quiet_pd_bias=(self.target[0,15:]-q[15:]).detach().clone()
        motor_response=(self.motor_baseline is not None and (np.any(error-self.motor_baseline>.10) or np.any(effort>.70)))
        if self.phase=='settle' and t>=14:
            if self.protocol.get('isolated_stationary_contact',False):
                self.probe_origin=self.upper[0].clone();self.transition('extend','ISOLATED_STANDING_CONTACT_NOT_DOCK_CERTIFICATION')
            elif fresh:self.transition('approach','FRESH_ONBOARD_RGBD')
            elif t>18:self.test_error='NO_RELIABLE_INITIAL_RGBD';self.transition('aborted',self.test_error)
        if self.phase=='approach':
            if motor_response:self.transition('brake','PROPRIOCEPTIVE_CONTACT_RESPONSE')
            elif not fresh:
                self.transition('brake','VISUAL_UNRELIABLE_STOP')
            else:
                gap=float(np.min(goal['gap_each_m']))
                # Original ordinary walking request, never a tiny crawl. Stop
                # before contact with measured velocity, latency and margin.
                from sim5090_standing_surface import docking_stop_terms
                speed=max(0.,float(self.filtered_velocity[0]))
                image_wall_age=max(0.,time.monotonic()-goal['wall_time_s'])
                image_sim_age=max(0.,t-goal['sim_time_s'])
                terms=docking_stop_terms(speed,
                    self.protocol.get('measured_tip_braking_bound_m_at_022',.065),.22,
                    future_control_delay_s=self.protocol.get('future_control_delay_s',.02),
                    uncertainty_margin_m=self.protocol.get('stop_uncertainty_margin_m',.005)+self.odom.uncertainty_m,
                    target_gap_m=self.protocol.get('target_stand_off_gap_m',.025))
                decision=dict(time_s=t,current_gap_m=gap,speed_mps=speed,
                    image_wall_age_s=image_wall_age,image_sim_age_s=image_sim_age,
                    already_observed_odometry_propagated=True,**terms)
                self.dock_decisions.append(decision)
                boundary=self.protocol.get('walking_brake_before_nearfield_gap_m',0.)
                if gap<=max(terms['stop_threshold_m'],boundary):self.transition('brake','PREDICTED_BRAKING_DISTANCE')
                else:
                    vx=float(self.protocol.get('approach_speed_mps',.22))
                    normal=goal['normal'];heading_error=float(np.arctan2(-normal[1],-normal[0]))
                    yawrate=float(np.clip(.8*heading_error,-.10,.10));vy=float(np.clip(-.5*self.odom.pose[1,3],-.05,.05))
        if self.phase=='brake':
            speed=float(np.linalg.norm(self.filtered_velocity));self.stable_duration=self.stable_duration+.02 if speed<.025 else 0.
            if self.stable_duration>=1.:
                self.stop_info['stopped_sim_time_s']=t;self.stop_info['stopped_odom']=self.odom.pose.tolist()
                self.transition('docked','ENCODER_IMU_ODOMETRY_STABLE')
            elif t-self.phase_entered>6:
                self.test_error='STOP_NOT_SETTLED';self.transition('aborted',self.test_error)
        if self.phase=='docked' and t-self.phase_entered>=1:
            remaining_gap=float(np.min(goal['gap_each_m'])) if fresh else float('inf')
            docked_extension_limit=float(self.protocol.get('docked_extension_start_gap_m',.12))
            if remaining_gap>docked_extension_limit:
                if fresh and self.fresh_duration>=.25 and self.approach_resumes<2:
                    self.approach_resumes+=1;self.stable_duration=0.
                    self.transition('approach','FRESH_VISION_AFTER_COMPLETE_STOP_REAPPROACH')
                elif t-self.phase_entered>3:
                    self.test_error='STOPPED_TOO_FAR_OR_VISION_UNRELIABLE';self.transition('aborted',self.test_error)
            elif self.args.standing_test=='dock':self.transition('complete','NEAR_HAND_DOCK_DIAGNOSTIC_END')
            else:
                self.probe_origin=self.upper[0].clone();self.transition('extend','STANDING_ONLY_PROBE')
        if self.phase in ('extend','hold','retract','recovered'):
            extension=float(self.protocol.get('probe_extension_s',8.));retraction=float(self.protocol.get('probe_retract_s',8.))
            alpha=np.clip((t-self.phase_entered)/extension,0,1) if self.phase=='extend' else 1. if self.phase=='hold' else 1-np.clip((t-self.phase_entered)/retraction,0,1) if self.phase=='retract' else 0.
            alpha=alpha*alpha*(3-2*alpha)
            endpoint=self.probe_end_reference if self.probe_end_reference is not None else self.end_reference
            desired=self.initial_reference+float(alpha)*(endpoint-self.initial_reference)
            if self.phase=='extend':
                if self.blocked_upper is None:self.blocked_upper=self.upper[0].clone()
                ceiling=self.protocol.get('simulation_safety_depth_ceiling_m')
                if ceiling is not None:
                    # Simulation-only bounded-exploration guard, alongside the
                    # existing native speed/penetration guards. Never a label,
                    # material response, learned input or hidden-wall action.
                    from isaaclab.utils.math import quat_apply
                    d=self.robot.data
                    tips=d.body_link_pos_w[0,self.hands]+quat_apply(d.body_link_quat_w[0,self.hands],self.tip_offsets)
                    hit=(tips[:,0]-self.plane>=float(ceiling)).cpu().numpy()
                    for h in range(2):
                        if hit[h] and not self.budget_stop_each[h]:
                            self.budget_stop_each[h]=True
                            self.blocked_upper[h*7:h*7+7]=self.upper[0,h*7:h*7+7]
                            self.dock_events.append(dict(time_s=t,phase=self.phase,side=h,
                                reason='SIMULATION_SAFETY_DEPTH_BUDGET_NOT_MATERIAL_LABEL',ceiling_m=float(ceiling)))
                for h in range(2):
                    response=error[h]-(self.motor_baseline[h] if self.motor_baseline is not None else 0)>.03 or effort[h]>.70
                    if self.protocol.get('controlled_load_release',False):
                        joint_error=(self.target[0,15+7*h:22+7*h]-q[15+7*h:22+7*h]).abs()
                        response=response or bool(joint_error[4:].max()>.10)
                    self.response_duration[h]=self.response_duration[h]+.02 if response else 0.
                    blocked=self.response_duration[h]>=(.04 if self.protocol.get('controlled_load_release',False) else .10)
                    if blocked and not self.blocked_each[h]:
                        self.blocked_each[h]=True;self.blocked_upper[h*7:h*7+7]=self.upper[0,h*7:h*7+7]
                    if self.blocked_each[h] or self.budget_stop_each[h]:desired[h*7:h*7+7]=self.blocked_upper[h*7:h*7+7]
                if (self.blocked_each|self.budget_stop_each).all():
                    self.probe_end_reference=self.upper[0].clone();desired=self.probe_end_reference.clone()
                    self.transition('hold','BOTH_HANDS_MOTOR_RESPONSE_STOP_NO_TRAVERSABILITY_LABEL' if self.blocked_each.all() else 'BOUNDED_SIDES_STOP_NO_TRAVERSABILITY_LABEL')
            if self.phase=='extend' and t-self.phase_entered>=extension:
                self.probe_end_reference=self.upper[0].clone();self.transition('hold','BOUNDED_REFERENCE_OR_SIDE_STOP')
            elif self.phase=='hold' and t-self.phase_entered>=(.20 if (self.blocked_each|self.budget_stop_each).any() else 2):self.transition('retract','BOUNDED_PROBE_END')
            elif self.phase=='retract' and t-self.phase_entered>=retraction:self.transition('recovered','ARMS_RETURNED')
            elif self.phase=='recovered' and t-self.phase_entered>=3:self.transition('complete','STANDING_RETRACT_END')
        self.upper+=(desired[None]-self.upper).clamp(-.003,.003)
        self.reference_local[:]=self.torch.tensor(self._fk(self.upper[0].cpu().numpy()),device=self.device)
        target=self.torch.tensor([[vx,vy,yawrate]],device=self.device)
        # Invalid vision requests zero immediately; motion is never continued
        # just to finish an acceleration ramp.
        self.command=self.last_command+(target-self.last_command).clamp(-.012,.012) if vx else target
        self.last_command=self.command.clone();self.walk=(self.command.norm(dim=-1)>.001).float();self.goal_y=self.torch.zeros(1,device=self.device)
        if self.phase=='brake' and 'stop_command_sim_time_s' not in self.stop_info:
            self.stop_info.update(stop_command_sim_time_s=t,stop_command_odom=self.odom.pose.tolist(),stop_reason=self.dock_events[-1]['reason'])
        return self.command
    def constrain_upper_targets(self,target):
        if not self.protocol.get('controlled_load_release',False) or not getattr(self,'ready',False):return target
        q=self.robot.data.joint_pos[0,self.to_official]
        if self.protocol.get('encoder_cartesian_retract',False):
            from sim5090_standing_retract import retreat_increment
            from lift_curtain.control.falcon_contract import OFFICIAL_POLICY_JOINT_ORDER
            joints=dict(zip(OFFICIAL_POLICY_JOINT_ORDER,q.cpu().numpy()))
            if self.phase=='settle' and self.elapsed*self.dt>=13:
                # Retain the measured quiet-hold PD tracking offset needed to
                # support gravity. Zeroing this offset lets both arms sag even
                # when encoder FK and DLS direction are correct.
                self.encoder_quiet_pd_bias=(self.target[0,15:]-q[15:]).detach().clone()
            if self.phase=='extend' and not hasattr(self,'encoder_probe_anchor'):
                self.encoder_probe_anchor=[]
                for h,side in enumerate(('left','right')):
                    p=self.kinematics.pose(side+'_rubber_hand',joints)
                    self.encoder_probe_anchor.append(p[:3,3]+p[:3,:3]@self.tip_offsets[h].cpu().numpy())
            if self.phase in ('retract','recovered'):
                if not hasattr(self,'encoder_retreat_goals'):self.encoder_retreat_goals=[]
                for h,side in enumerate(('left','right')):
                    names=OFFICIAL_POLICY_JOINT_ORDER[15+7*h:22+7*h];section=slice(15+7*h,22+7*h)
                    offset=self.tip_offsets[h].cpu().numpy();p=self.kinematics.pose(side+'_rubber_hand',joints)
                    point=p[:3,3]+p[:3,:3]@offset
                    if len(self.encoder_retreat_goals)<=h:
                        anchor=self.encoder_probe_anchor[h] if hasattr(self,'encoder_probe_anchor') else point
                        distance=float(np.clip(point[0]-anchor[0]+.05,.04,.18))
                        self.encoder_retreat_goals.append(dict(start=point.copy(),rotation=p[:3,:3].copy(),distance=distance,travel=0.))
                    goal=self.encoder_retreat_goals[h]
                    goal['travel']=min(goal['distance'],goal['travel']+.025*.02)
                    desired=goal['start'].copy();desired[0]-=goal['travel']
                    delta,_=retreat_increment(self.kinematics,side+'_rubber_hand',joints,names,offset,desired,goal['rotation'])
                    bias=getattr(self,'encoder_quiet_pd_bias',self.torch.zeros(14,device=self.device))[h*7:h*7+7]
                    increment=self.torch.tensor(delta,device=self.device,dtype=q.dtype)
                    if self.protocol.get('integrating_cartesian_servo',False):
                        # Integrate bounded Cartesian corrections into the PD
                        # reference, rather than resetting reference to encoder
                        # state every cycle. That reset creates a weak virtual
                        # spring incapable of retaining arm height under gravity.
                        requested=self.target[0,section]+increment
                        requested=self.torch.maximum(self.torch.minimum(requested,q[section]+bias+.12),q[section]+bias-.12)
                    else:requested=q[section]+bias+increment
                    step=self.args.upper_target_rate*.02
                    target[0,section]=self.target[0,section]+(requested-self.target[0,section]).clamp(-step,step)
                    residual=(.25*self.current_policy_action[0,section]).clamp(-self.args.upper_residual_bound,self.args.upper_residual_bound)
                    self.upper[0,h*7:h*7+7]=target[0,section]-residual
                self.reference_local[:]=self.torch.tensor(self._fk(self.upper[0].cpu().numpy()),device=self.device)
                return target
        for h in range(2):
            stopped=self.blocked_each[h] or getattr(self,'budget_stop_each',np.zeros(2,bool))[h]
            if not stopped or self.phase not in ('extend','hold'):continue
            section=slice(15+7*h,22+7*h)
            # Slew the actual PD target toward the current encoder position,
            # removing accumulated spring load despite changing Actor residual.
            bias=getattr(self,'quiet_pd_bias',self.torch.zeros(14,device=self.device))[h*7:h*7+7] if self.protocol.get('integrating_cartesian_servo',False) else 0.
            target[0,section]=self.target[0,section]+(q[section]+bias-self.target[0,section]).clamp(-.0012,.0012)
            residual=(.25*self.current_policy_action[0,section]).clamp(-self.args.upper_residual_bound,self.args.upper_residual_bound)
            self.blocked_upper[h*7:h*7+7]=target[0,section]-residual
            self.upper[0,h*7:h*7+7]=self.blocked_upper[h*7:h*7+7]
            if self.probe_end_reference is not None:
                self.probe_end_reference[h*7:h*7+7]=self.upper[0,h*7:h*7+7]
        self.reference_local[:]=self.torch.tensor(self._fk(self.upper[0].cpu().numpy()),device=self.device)
        return target
    def task_safety(self):
        error=super().task_safety()
        if error:
            if getattr(self,'ready',False):self.capture_surface_failure(error)
            return error
        if not self.ready:return error
        # Keep the original link guard and also cover native surface rotation
        # and offsets. Native geometry is safety/evaluation only.
        from isaaclab.utils.math import quat_apply
        d=self.robot.data
        for h,body in enumerate(self.hands):
            vertices=self.torch.tensor(self.hand_vertices[h],device=self.device,dtype=d.body_link_pos_w.dtype)
            offset=quat_apply(d.body_link_quat_w[0,body].expand(len(vertices),4),vertices)
            world=d.body_link_pos_w[0,body]+offset
            if ((world[:,0]-self.plane).abs()<.15).any():
                velocity=d.body_link_lin_vel_w[0,body]+self.torch.cross(d.body_link_ang_vel_w[0,body].expand_as(offset),offset,dim=-1)
                world_np=world.cpu().numpy();velocity_np=velocity.cpu().numpy()
                if not np.isfinite(world_np).all() or not np.isfinite(velocity_np).all():
                    self.physical_error='NONFINITE_HAND_SURFACE_STATE'
                    self.failure_sample=dict(completed_physics_step=self.elapsed+1,reason=self.physical_error,hand=int(h))
                    self.capture_surface_failure(self.physical_error,hand=h,surface_velocity=velocity)
                    return self.physical_error
                from sim5090_ordinary_speed_policy import hand_speed_violation
                if hand_speed_violation(self,world_np,velocity_np):
                    self._record_hand_speed_gate(world_np, velocity_np, f'STANDING_PROBE_HAND_SURFACE_{h}')
                    if not self.protocol.get('deployment_consistent_online_v1'):
                        self.physical_error='HAND_SURFACE_NEARFIELD_SPEED_LIMIT'
                        self.failure_sample=dict(completed_physics_step=self.elapsed+1,reason=self.physical_error,hand=int(h),surface_velocity_mps=velocity.cpu().tolist())
                        self.capture_surface_failure(self.physical_error,hand=h,surface_velocity=velocity)
                        return self.physical_error
        return None
    def capture_surface_failure(self,reason,hand=None,surface_velocity=None):
        from isaaclab.utils.math import quat_apply
        d=self.robot.data;body=d.body_link_pos_w[0,self.hands];quat=d.body_link_quat_w[0,self.hands]
        vertices=[];velocities=[]
        for h,body_id in enumerate(self.hands):
            local=self.torch.tensor(self.hand_vertices[h],device=self.device,dtype=body.dtype)
            offset=quat_apply(quat[h].expand(len(local),4),local)
            vertices.append(body[h]+offset)
            velocities.append(d.body_link_lin_vel_w[0,body_id]+self.torch.cross(
                d.body_link_ang_vel_w[0,body_id].expand_as(offset),offset,dim=-1))
        sample=dict(completed_physics_step=self.elapsed+1,time_s=(self.elapsed+1)*self.dt,reason=reason,
            hand=hand,root_state=d.root_state_w[0].cpu().tolist(),
            hand_link_pos_w=body.cpu().tolist(),hand_link_quat_w=quat.cpu().tolist(),
            hand_surface_vertices_w=[v.cpu().tolist() for v in vertices],
            hand_surface_velocity_mps=[v.cpu().tolist() for v in velocities],
            hand_surface_max_speed_mps=[float(v.norm(dim=-1).max()) for v in velocities],
            hand_surface_max_abs_x_speed_mps=[float(v[:,0].abs().max()) for v in velocities],
            q=d.joint_pos[0].cpu().tolist(),qdot=d.joint_vel[0].cpu().tolist(),
            q_cmd=self.target[0,self.to_isaac].cpu().tolist(),
            applied_torque=d.applied_torque[0,self.to_official].cpu().tolist(),
            policy_action=None if getattr(self,'current_policy_action',None) is None else self.current_policy_action[0].cpu().tolist(),
            base_command=self.command[0].cpu().tolist(),phase=self.phase,
            phase_elapsed_s=(self.elapsed*self.dt-self.phase_entered),upper_reference=self.upper[0].cpu().tolist(),
            reference_local=self.reference_local[0].cpu().tolist())
        if surface_velocity is not None:sample['trigger_surface_velocity_mps']=surface_velocity.cpu().tolist()
        if getattr(self,'audit_nodes',None) is not None:
            sample['actual_cloth_nodes_at_guard_m']=self.audit_nodes.tolist()
        sample['blocked_each']=self.blocked_each.tolist()
        sample['budget_stop_each']=self.budget_stop_each.tolist()
        sample['response_duration_s']=self.response_duration.tolist()
        self.failure_sample=_finite_json(sample)
    def record_physics_sample(self):
        FoundationSkills.record_physics_sample(self)
        if not self.ready:return
        from isaaclab.utils.math import quat_apply
        d=self.robot.data;palm,v=self.centroids()
        if self.vision_enabled:
            poses=self.encoder_poses();feet=np.array([poses[s+'_ankle_roll_link'][:3,3] for s in ('left','right')])
            previous=self.odom.pose.copy();self.odom.update(feet,float(d.root_ang_vel_b[0,2]),self.dt)
            velocity=(self.odom.pose[:2,3]-previous[:2,3])/self.dt
            self.filtered_velocity=.98*self.filtered_velocity+.02*velocity
        tip=d.body_link_pos_w[:,self.hands]+quat_apply(d.body_link_quat_w[:,self.hands],self.tip_offsets[None])
        self.standing_rows.append(dict(step=self.elapsed,time_s=self.elapsed*self.dt,phase=self.phase,
            root=d.root_state_w[0].cpu().numpy().copy(),palm=palm[0].cpu().numpy(),palm_velocity=v[0].cpu().numpy(),
            tip=tip[0].cpu().numpy(),reference_local=self.reference_local[0].cpu().numpy().copy(),
            upper_reference=self.upper[0].cpu().numpy().copy(),height_command=float(self.heights[0]),
            command=self.command[0].cpu().numpy().copy(),walk=float(self.walk[0]),
            knees=d.body_link_pos_w[0,self.knee_indices].cpu().numpy(),feet=d.body_link_pos_w[0,self.foot_indices].cpu().numpy(),
            body_pos=d.body_link_pos_w[0].cpu().numpy(),body_quat=d.body_link_quat_w[0].cpu().numpy(),
            hand_link_velocity=d.body_link_lin_vel_w[0,self.hands].cpu().numpy(),
            hand_link_angular_velocity=d.body_link_ang_vel_w[0,self.hands].cpu().numpy(),
            tilt=float(d.projected_gravity_b[0,:2].norm())))
        if self.protocol.get('infrastructure_closure_diagnostics'):
            if not hasattr(self,'closure_masses'):
                self.closure_masses=self.robot.root_physx_view.get_masses()[0].to(self.device)
            m=self.closure_masses
            contacts=self.closure_foot_contact_ticks.pop(self.elapsed,{})
            self.standing_rows[-1].update(
                com_pos=((d.body_com_pos_w[0]*m[:,None]).sum(0)/m.sum()).cpu().numpy(),
                com_vel=((d.body_com_vel_w[0,:,:3]*m[:,None]).sum(0)/m.sum()).cpu().numpy(),
                foot_velocity=d.body_link_lin_vel_w[0,self.foot_indices].cpu().numpy(),
                foot_ground_points=np.asarray([contacts.get(s,{}).get('points',0) for s in ('left','right')]),
                foot_ground_impulse=np.asarray([contacts.get(s,{}).get('impulse',[0.,0.,0.]) for s in ('left','right')]),
                foot_ground_separation=np.asarray([contacts.get(s,{}).get('minimum_separation_m',0.) for s in ('left','right')]))
            if getattr(self,'recovery_hand_sensor',None) is not None:
                self.recovery_hand_sensor.update(self.dt,force_recompute=True)
                sensor=self.recovery_hand_sensor
                ids=[sensor.body_names.index(h+'_rubber_hand') for h in ('left','right')]
                self.standing_rows[-1]['hand_net_normal_force_w']=sensor.data.net_forces_w[0,ids].cpu().numpy().copy()
            if self.closure_foot_sensor is not None:
                self.closure_foot_sensor.update(self.dt, force_recompute=True)
                sensor=self.closure_foot_sensor.data
                self.standing_rows[-1].update(
                    foot_net_force_w=sensor.net_forces_w[0].cpu().numpy().copy(),
                    foot_current_air_time=sensor.current_air_time[0].cpu().numpy().copy(),
                    foot_current_contact_time=sensor.current_contact_time[0].cpu().numpy().copy())
    def step(self,action,training=False):
        self.current_policy_action=action.detach().clone()
        result=FoundationSkills.step(self,action,training=False);reward,done,bad,reasons=result
        programmed=self.vision_enabled or self.isolated_contact
        end=60 if programmed else 22+float(self.protocol.get('probe_extension_s',8.))+float(self.protocol.get('probe_retract_s',8.)) if self.args.standing_test=='reach' else 24
        if programmed and self.elapsed*self.dt>=min(end,self.args.episode_s) and self.phase not in ('complete','aborted'):
            self.test_error='STANDING_PROGRAM_TIME_BUDGET';self.transition('aborted',self.test_error)
        if (self.elapsed*self.dt>=end or (programmed and self.phase in ('complete','aborted'))) and not bad.any():
            done[:]=True;self.terminal=True
            self.episode_results.append(dict(env=0,policy_steps=int(self.age[0]),time_s=self.elapsed*self.dt,
                technical_failure=self.test_error,completed_motion_program=self.phase!='aborted',interpretation='Actual standing evaluation; see independent standing metrics'))
        return reward,done,bad,reasons
    def save_task(self):
        if self.rgbd_enabled:
            self.evidence_writer.shutdown(wait=True)
            for job in self.evidence_jobs:job.result()
            write(self.args.run_root/'standing_rgbd_result.json',_finite_json(dict(records=self.visual_records,events=self.dock_events,
                stop=self.stop_info,error=self.test_error,initial_plane=self.initial_visible_plane_odom,
                self_mask_online=True,world_truth_in_controls=False)))
        FoundationSkills.save_task(self)
        if self.cloth is not None:
            from sim5090_falcon_cloth_skills import ClothSkills
            ClothSkills.save_task(self)
            self.persist_contact_diagnostics()
            # FoundationContact is reached through this class's explicit save
            # path. Preserve its read-only geometry diagnostics without making
            # them part of the ordinary physical-error result.
            if getattr(self, 'privileged_geometry_events', None) is not None:
                cloth_result = read(self.args.run_root/'cloth_skill_result.json')
                cloth_result.update(
                    privileged_geometry_diagnostic_events=self.privileged_geometry_events,
                    privileged_geometry_control_disabled=bool(
                        self.protocol.get('deployment_consistent_online_v1')),
                    deployment_consistency_revision=self.protocol.get(
                        'core_protocol_data_version'),
                )
                write(self.args.run_root/'cloth_skill_result.json',
                      _finite_json(cloth_result))
        if self.standing_rows:
            np.savez_compressed(self.args.run_root/'standing_trace.npz',**{k:np.asarray([r[k] for r in self.standing_rows]) for k in self.standing_rows[0]})
        write(self.args.run_root/'standing_result.json',_finite_json(dict(test=self.args.standing_test,
            native_steps=self.elapsed,physical_error=self.physical_error,failures=self.failures,
            full_task_certified=False,program_complete=bool(self.phase=='complete' if (self.vision_enabled or self.isolated_contact) else self.elapsed*self.dt>=24),
            technical_incomplete_reason=self.test_error,failure_sample=self.failure_sample,
            board_contact_records=self.board_contacts,
            blocked_each=self.blocked_each.tolist(),budget_stop_each=self.budget_stop_each.tolist(),
            dock_events=self.dock_events,dock_decisions=self.dock_decisions,
            hand_speed_diagnostic_events=self.hand_speed_diagnostic_events,
            legacy_hand_speed_gate_control_effect='DIAGNOSTIC_ONLY' if self.protocol.get('deployment_consistent_online_v1') else 'LEGACY_HARD_STOP',
            root_z_modified_after_reset=False,no_PPO=True,no_traversability_model=True)))
