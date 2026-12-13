"""V34 instructed ordinary-cloth passage. RGBD map + foot/IMU odometry only.

The original stationary probe and all previous protocols are unchanged. Native
pose/cloth geometry occurs only in construction, independent safety and audit.
No material/traversability decision, learned residual controller or new PPO.
"""
import numpy as np
from sim5090_expa_route_budget import leg_budget_s
from run_sim5090_v1 import read,write
from sim5090_ordinary_skills import OrdinarySkills
from sim5090_falcon_foundation_contact import _finite_json


def wrap(a):return float(np.arctan2(np.sin(a),np.cos(a)))


def feedback_command(error,velocity,error_yaw,yaw_rate,rotation,previous,p,braking=False):
    """Odom-plane P + bounded velocity error; output in robot yaw coordinates.

    Normal FALCON binary gait: away from the braking boundary the linear norm
    is at least .21. No command*time integration is used for arrival.
    """
    desired=p['position_kp']*np.asarray(error)
    dist=float(np.linalg.norm(error));speed=p['normal_speed_mps']
    if dist>1e-8:desired+=p.get('velocity_ff_mps',.08)*np.asarray(error)/dist
    desired+=p['velocity_kd']*(desired-np.asarray(velocity))
    n=float(np.linalg.norm(desired))
    if n>1e-8:desired*=min(speed,max(.21,n))/n
    if braking:desired[:]=0.
    local=rotation.T@desired
    wz=np.clip(p['yaw_kp']*error_yaw-p['yaw_rate_kd']*yaw_rate,-p['heading_rate_cap_rad_s'],p['heading_rate_cap_rad_s'])
    if braking:wz=0.
    target=np.r_[local,wz]
    return previous+np.clip(target-previous,-np.array([.04,.04,.025]),np.array([.04,.04,.025]))


class FeedbackPassageSkills(OrdinarySkills):
    def build_task(self,stage):
        super().build_task(stage)
        if not self.vision_enabled and not (
            self.protocol.get('recovery_trace_v1') and self.isolated_contact
            and self.protocol.get('core_role') == 'probe'
            and self.protocol.get('r2m_execution_mode') == 'A1-Probe'
            and not self.protocol.get('core_rgbd_approach')
            and not self.protocol.get('core_online_controller')
            and self.args.ordinary_test == 'reach' and self.args.initial_pose is not None
        ):
            raise ValueError('V34_REQUIRES_REAL_ONBOARD_RGBD')
        self.feedback_rows=[];self.wall_audit=[];self.visual_map=None;self.map_history=[]
        if self.protocol.get('gravity_aligned_foot_odometry_v37'):
            from sim5090_feedback_odometry import GravityAlignedFootOdometry
            self.odom=GravityAlignedFootOdometry()
        self.previous_feedback=np.zeros(3);self.feedback_target=None
        self.brake_next=None;self.feedback_settle=0.;self.wall_min_clearance=np.inf
        self.side_reached=False;self.start_audit_root=None;self.stop_window=[];self.stop_window_records=[];self.sidewall_contacts=[];self.refined_wall_min=np.inf
        # Actual visible, fixed colliders; their transforms are NEVER controller inputs.
        from pxr import UsdGeom,UsdPhysics,Gf
        w=float(read(self.args.scene_config)['scene_config']['geometry']['width_m']) if (self.protocol.get('single_hand_nudge_v40') or self.protocol.get('core_protocol')=='CORE_V1') and self.args.scene_config else 1.2;self.wall_inner_y=w/2
        wall_height=2.1
        if self.protocol.get('core_protocol')=='CORE_V1'and self.args.scene_config:
            topology=read(self.args.scene_config)['scene_config']['topology']
            if 'rail_jamb_height_m'in topology:
                if topology.get('suspension')!='WHOLE_RAIL'or topology['rail_jamb_height_m']!=2.:raise ValueError('UNREGISTERED_RAIL_JAMB_GEOMETRY')
                # New physically hashed S9 variant: jambs end below the moving
                # overhead support. All rigid wall collisions remain enabled.
                wall_height=2.
        for sign,name in ((-1,'Right'),(1,'Left')):
            wall=UsdGeom.Cube.Define(stage,'/World/OrdinarySideWall'+name)
            wall.CreateSizeAttr(1.)
            wall.AddTranslateOp().Set(Gf.Vec3d(self.plane,sign*(w/2+.60),wall_height/2))
            wall.AddScaleOp().Set(Gf.Vec3d(.16,1.20,wall_height))
            wall.CreateDisplayColorAttr([Gf.Vec3f(.42,.48,.54)])
            UsdPhysics.CollisionAPI.Apply(wall.GetPrim())
        # Native contact reports on actual articulation rigid links, no asset
        # files changed. Wall contacts have their own retained actor paths.
        from pxr import PhysxSchema,PhysicsSchemaTools,Usd
        for prim in Usd.PrimRange(stage.GetPrimAtPath('/World/envs'),Usd.TraverseInstanceProxies()):
            if prim.HasAPI(UsdPhysics.RigidBodyAPI):
                PhysxSchema.PhysxContactReportAPI.Apply(prim).CreateThresholdAttr(0.)
        from omni.physx import get_physx_simulation_interface
        def wall_contact(headers,data):
            for h in headers:
                actors=[str(PhysicsSchemaTools.intToSdfPath(a)) for a in (h.actor0,h.actor1)]
                if not any('OrdinarySideWall' in a for a in actors):continue
                for i in range(h.contact_data_offset,h.contact_data_offset+h.num_contact_data):
                    self.sidewall_contacts.append(dict(step=int(self.elapsed),actors=actors,separation_m=float(data[i].separation),impulse=np.asarray(data[i].impulse).tolist()))
        self.wall_contact_subscription=get_physx_simulation_interface().subscribe_contact_report_events(wall_contact)
        write(self.args.run_root/'side_wall_construction.json',dict(inner_y_m=[-self.wall_inner_y,self.wall_inner_y],x_extent_m=[self.plane-.08,self.plane+.08],height_m=wall_height,cloth_side_anchors_added=False,control_reads_wall_truth=False))

    def initialize_task(self,stage):
        super().initialize_task(stage)
        stage.GetRootLayer().Export(str(self.args.run_root/'g1_safety_scene.usd'))

    def select_current_mask(self,rgb,depth,k,extrinsic,joints,selector):
        from lift_curtain.perception.rgbd_skill_targets import extract_edges
        mask,source=super().select_current_mask(rgb,depth,k,extrinsic,joints,selector)
        edge=extract_edges(rgb,depth,k,extrinsic,mask,now=0,stamp=0)
        if edge.valid and .95<float(edge.width_m or 0)<(1.75 if self.protocol.get('single_hand_nudge_v40') or self.protocol.get('core_protocol')=='CORE_V1' else 1.4) and (not hasattr(self,'edge_matches_tracked_obstacle') or self.edge_matches_tracked_obstacle(edge)):return mask,source
        # The task explicitly instructs the central visible corridor. A 2D
        # central image point is an image-only SAM prompt, not scene geometry.
        # DINO's side-wall false detection is preserved in the raw evidence.
        import torch
        from PIL import Image
        if self.masker.loaded is None:raise RuntimeError('SAM_NOT_LOADED')
        _,_,processor,sam=self.masker.loaded
        h,w=depth.shape
        prompt=self.tracked_obstacle_prompt(k,extrinsic,w,h) if hasattr(self,'tracked_obstacle_prompt') else [w*.5,h*.375]
        inputs=processor(images=Image.fromarray(rgb),input_points=[[prompt]],input_labels=[[1]],return_tensors='pt').to(self.masker.vision_device)
        with torch.no_grad():output=sam(**inputs)
        masks=processor.image_processor.post_process_masks(output.pred_masks.cpu(),inputs['original_sizes'].cpu(),inputs['reshaped_input_sizes'].cpu())[0]
        for index in output.iou_scores[0,0].argsort(descending=True).cpu().tolist():
            candidate=masks[0,index].numpy().astype(bool)
            e=extract_edges(rgb,depth,k,extrinsic,candidate,now=0,stamp=0)
            if e.valid and .95<float(e.width_m or 0)<(1.75 if self.protocol.get('single_hand_nudge_v40') or self.protocol.get('core_protocol')=='CORE_V1' else 1.4) and (not hasattr(self,'edge_matches_tracked_obstacle') or self.edge_matches_tracked_obstacle(e)):
                self.current_mask_source='SAM_TASK_DIRECTION_IMAGE_POINT_AFTER_DINO_EDGE_REJECTION'
                return candidate,self.current_mask_source
        return mask,source

    def capture(self):
        super().capture()
        if not getattr(self,'guidance',None):return
        edge=self.guidance.live
        if edge is None or not edge.valid or not edge.left_visible or not edge.right_visible:return
        # Measured sensor points, encoder camera extrinsic. No scene query.
        c=self.camera_config
        if self.protocol.get('r2m_final_dr'):
            # Use the identical delayed/noisy exposure as DINO/SAM and docking;
            # reading native depth again would silently bypass visual DR.
            z,k,fk=self.perception_rgbd
            if self.perception_frame_metadata.get('stale',False):return
        else:
            z=self.camera.data.output['distance_to_image_plane'][0].cpu().numpy().squeeze()
            k=self.camera.data.intrinsic_matrices[0].cpu().numpy()
            fk=self.camera_extrinsic(self.encoder_poses()[c['parent_link']])
        yy,xx=np.indices(z.shape);valid=np.isfinite(z)&(z>.15)&(z<4.)&(yy%4==0)&(xx%4==0)
        yy=yy[valid];xx=xx[valid];d=z[valid]
        pc=np.c_[(xx-k[0,2])*d/k[0,0],(yy-k[1,2])*d/k[1,1],d]@fk[:3,:3].T+fk[:3,3]
        normal=np.asarray(edge.plane_normal_robot);normal=normal/np.linalg.norm(normal)
        if normal[0]>0:normal=-normal
        tangent=np.array([normal[1],-normal[0],0.]);tangent/=np.linalg.norm(tangent)
        center=(edge.left_robot_m+edge.right_robot_m)/2
        left=float(tangent@edge.left_robot_m);right=float(tangent@edge.right_robot_m)
        lo,hi=sorted([left,right]);lateral=pc@tangent
        plane_dist=(pc-center)@normal
        frontal=(abs(plane_dist)<.14)&(pc[:,2]>.05)&(pc[:,2]<1.35)
        wall_right=pc[frontal&(lateral<lo-.025)&(lateral>lo-.65)]
        wall_left=pc[frontal&(lateral>hi+.025)&(lateral<hi+.65)]
        if min(len(wall_right),len(wall_left))<8:return
        width=float(hi-lo)
        if not .95<width<(1.75 if self.protocol.get('single_hand_nudge_v40') or self.protocol.get('core_protocol')=='CORE_V1' else 1.4):return
        transform=self.odom.pose.copy()
        tilt=np.eye(3)
        if self.protocol.get('gravity_aligned_foot_odometry_v37'):
            from scipy.spatial.transform import Rotation
            g=self.robot.data.projected_gravity_b[0].cpu().numpy()
            tilt=Rotation.from_euler('xyz',[np.arctan2(-g[1],-g[2]),np.arcsin(np.clip(g[0],-1,1)),0.]).as_matrix()
        n=transform[:3,:3]@tilt@normal
        aligned_normal=tilt@normal
        aligned_tangent=np.array([aligned_normal[1],-aligned_normal[0],0.]);aligned_tangent/=np.linalg.norm(aligned_tangent)
        tan=transform[:3,:3]@aligned_tangent
        point=transform[:3,:3]@tilt@center+transform[:3,3]
        allowance=(width-self.args.swept_width_m)/2-self.args.candidate_margin_m-float(edge.uncertainty_m)-.025
        if self.protocol.get('live_visual_map_feedback_v37'):
            # Actual RGB-D wall samples independently restrict the same body
            # target; no constructed wall transform is read by the controller.
            observed_right=float(np.max(wall_right@tangent))
            observed_left=float(np.min(wall_left@tangent))
            half=self.args.swept_width_m/2+self.args.candidate_margin_m+.025+float(edge.uncertainty_m)
            wall_allowance=min(float(center@tangent)-observed_right-half,observed_left-float(center@tangent)-half)
            allowance=min(allowance,wall_allowance)
        if self.protocol.get('single_hand_nudge_v40'):allowance=max(0.,allowance-.04)*self.protocol.get('candidate_fraction',.5)
        if allowance<=.02:return
        # Freeze a real visible map before contact; update in far-field stand.
        refresh=(self.protocol.get('live_visual_map_feedback_v37') and float(center[0])>.45)
        if self.visual_map is None or self.phase=='settle' or refresh:
            candidate=dict(point=point.tolist(),normal=n.tolist(),tangent=tan.tolist(),width_m=width,allowance_m=allowance,wall_points_right=len(wall_right),wall_points_left=len(wall_left),wall_right_inner_projection_m=float(np.max(wall_right@tangent)),wall_left_inner_projection_m=float(np.min(wall_left@tangent)),source_step=self.elapsed,source_rgbd=str(self.args.run_root/'rgbd_frames'/f'{len(self.visual_records)-1:08d}.npz'),capture_odometry=transform.tolist(),source='Actual onboard RGBD/DINO/SAM/depth + encoder FK/IMU/foot odometry; no simulator truth')
            if hasattr(self,'accept_visual_map_candidate') and not self.accept_visual_map_candidate(candidate):return
            self.visual_map=candidate
            self.map_history.append(dict(self.visual_map))
            if refresh and self.feedback_target is not None:
                self.refresh_feedback_target()

    def refresh_feedback_target(self):
        m=self.visual_map;point=np.array(m['point']);normal=np.array(m['normal']);tan=np.array(m['tangent'])
        side=(-1 if self.protocol['passage_side']=='right' else 1 if self.protocol.get('single_hand_nudge_v40') and self.protocol['passage_side']=='left' else 0)*m['allowance_m']
        if self.feedback_leg=='side':target=point+normal*self.side_normal_offset+tan*side
        else:target=point-normal*self.protocol['goal_behind_visible_plane_m']+tan*side
        self.feedback_target=target[:2]
        self.feedback_yaw=float(np.arctan2(-normal[1],-normal[0]))

    def set_feedback_target(self,which):
        m=self.visual_map;point=np.array(m['point']);normal=np.array(m['normal']);tan=np.array(m['tangent'])
        side=(-1 if self.protocol['passage_side']=='right' else 1 if self.protocol.get('single_hand_nudge_v40') and self.protocol['passage_side']=='left' else 0)*m['allowance_m']
        if which=='side':
            # Keep current forward distance while moving to the visual centerline.
            offset=float((self.odom.pose[:3,3]-point)@normal)
            self.side_normal_offset=offset
            target=point+normal*offset+tan*side
        else:target=point-normal*self.protocol['goal_behind_visible_plane_m']+tan*side
        self.feedback_target=target[:2]
        self.feedback_yaw=float(np.arctan2(-normal[1],-normal[0]))
        self.feedback_leg=which
        self.transition('normal_side_tap' if which=='side' else 'normal_pass_tap','VISIBLE_MAP_POSITION_TARGET')

    def commands(self):
        if not self.ready:return super().commands()
        t=self.elapsed*self.dt;p=self.protocol;velocity=np.zeros(3);walk=False
        if self.phase=='settle':
            if t>=10 and self.elapsed-self.last_capture>=40:self.capture()
            if t>=p.get('settle_s',14.):
                if self.visual_map is not None:self.set_feedback_target('side' if p['passage_side']=='right' or (p.get('single_hand_nudge_v40') and p['passage_side']=='left') else 'pass')
                elif t>23:self.abort('NO_VALID_RGBD_CURTAIN_AND_TWO_WALLS_MAP')
        if self.phase=='normal_pass_tap' and p.get('passage_odometry'):
            from v3_passage import enable
            enable(self)
        if self.phase in ('normal_side_tap','normal_pass_tap'):
            walk=True
            if t-self.phase_entered>=1.:self.transition('normal_side_move' if self.feedback_leg=='side' else 'normal_pass_advance','NORMAL_BINARY_GAIT_AFTER_STAND')
        if self.phase in ('normal_side_move','normal_pass_advance'):
            walk=True
            # Keep real sensor evidence even if cloth later obscures the camera.
            if self.elapsed-self.last_capture>=40:self.capture()
            pos=self.odom.pose[:2,3];yaw=float(np.arctan2(self.odom.pose[1,0],self.odom.pose[0,0]));rot=self.odom.pose[:2,:2]
            error=self.feedback_target-pos;distance=float(np.linalg.norm(error));vyaw=wrap(self.feedback_yaw-yaw)
            speed=float(np.linalg.norm(self.filtered_velocity))
            arrival_tolerance=p.get('side_arrival_tolerance_m',p['arrival_tolerance_m']) if self.feedback_leg=='side' else p['arrival_tolerance_m']
            boundary=max(arrival_tolerance,speed*speed/(2*p['brake_deceleration_mps2'])+speed*.15+.025)
            if distance<boundary:
                self.brake_next='pass' if self.feedback_leg=='side' else 'done'
                self.transition('normal_brake','ESTIMATED_POSITION_VELOCITY_BRAKING_BOUNDARY')
                self.feedback_settle=0.;self.stop_window=[]
            elif t-self.phase_entered>leg_budget_s(p):self.abort('FEEDBACK_LEG_TIME_BUDGET')
            else:
                tracking_error=error
                if p.get('passage_odometry'):
                    from v3_passage import segment_error
                    tracking_error=segment_error(error,self.feedback_yaw)
                velocity=feedback_command(tracking_error,self.filtered_velocity,vyaw,self.odom.last_yaw_rate,rot,self.previous_feedback,p)
            self.feedback_rows.append(dict(time_s=t,phase=self.phase,target_odom_m=self.feedback_target.tolist(),position_odom_m=pos.tolist(),error_odom_m=error.tolist(),yaw_error_rad=vyaw,velocity_odom_mps=self.filtered_velocity.tolist(),yaw_rate_rad_s=self.odom.last_yaw_rate,braking_boundary_m=boundary,command=velocity.tolist(),map_source_step=None if self.visual_map is None else self.visual_map['source_step']))
        if self.phase=='normal_brake':
            velocity=self.previous_feedback+np.clip(-self.previous_feedback,-.04,.04)
            walk=bool(np.linalg.norm(velocity)>.001)
            # Balance oscillation is assessed over a complete 2s window,
            # not by demanding every 20ms velocity sample stay below a cap.
            # These are task arrival tolerances, not physical guard changes.
            pose=self.odom.pose;angle=float(np.arctan2(pose[1,0],pose[0,0]))
            self.stop_window.append((t,pose[0,3],pose[1,3],angle))
            self.stop_window=[r for r in self.stop_window if r[0]>=t-2.02]
            span=np.array(self.stop_window)
            ready=len(span)>=100 and t-self.phase_entered>=2.5 and not walk
            net=float(np.linalg.norm(span[-1,1:3]-span[0,1:3]))
            box=float(np.max(np.ptp(span[:,1:3],axis=0)))
            turn=abs(wrap(span[-1,3]-span[0,3]))
            settled=ready and net<.06 and box<.10 and turn<.10
            self.stop_window_records.append(dict(time_s=t,window_s=float(span[-1,0]-span[0,0]),net_own_displacement_m=net,box_span_m=box,yaw_change_rad=turn,settled=bool(settled)))
            if settled:
                if self.brake_next=='pass':self.side_reached=True;self.set_feedback_target('pass')
                else:self.transition('complete','ESTIMATED_GOAL_AND_STABLE_STOP')
            elif t-self.phase_entered>14:self.abort('FEEDBACK_STOP_NOT_SETTLED')
        if self.phase in ('aborted','complete'):velocity[:]=0.;walk=False
        self.previous_feedback=velocity.copy()
        # Exactly the already successful initial bent-elbow reference.
        desired=np.asarray(self.desired_upper_reference() if hasattr(self,'desired_upper_reference') else p['initial_upper_reference'])
        self.upper+=(self.torch.tensor(desired,device=self.device)[None]-self.upper).clamp(-.003,.003)
        old=self.reference_local.clone();self.reference_local[:]=self.torch.tensor(self._fk(self.upper[0].cpu().numpy()),device=self.device)
        self.reference_velocity_local=(self.reference_local-old)/.02
        height=.75 if walk else self.args.height
        self.heights+=(height-self.heights).clamp(-.0002,.0002)
        self.command=self.torch.tensor(velocity[None],device=self.device,dtype=self.upper.dtype);self.last_command=self.command.clone()
        self.walk=self.torch.tensor([float(walk)],device=self.device);self.goal_y=self.torch.zeros(1,device=self.device)
        from scipy.spatial.transform import Rotation
        g=self.robot.data.projected_gravity_b[0].cpu().numpy()
        tilt=Rotation.from_euler('xyz',[np.arctan2(-g[1],-g[2]),np.arcsin(np.clip(g[0],-1,1)),0.]).as_matrix() if p.get('gravity_aligned_foot_odometry_v37') else np.eye(3)
        self.command_rows.append(dict(body_to_gravity=tilt.tolist(),step=self.elapsed,time_s=t,phase=self.phase,alpha=0.,body_command=velocity.tolist(),walk_binary=int(walk),height_command=float(self.heights[0]),upper_reference=self.upper[0].cpu().tolist(),odometry=self.odom.pose.tolist(),visual_target_odom_m=None if self.feedback_target is None else self.feedback_target.tolist(),visual_map_source_step=None if self.visual_map is None else self.visual_map['source_step']))
        return self.command

    def task_safety(self):
        error=super().task_safety()
        if error or not self.ready:return error
        from audit_sim5090_cloth import world_aabb
        from collision_clearance import _rotations
        d=self.robot.data;pos=d.body_link_pos_w[0].cpu().numpy();quat=d.body_link_quat_w[0].cpu().numpy();rr,_=_rotations(quat,1e-4)
        bounds=[world_aabb(x['geometry']['aabb'],rr[x['body_index']],pos[x['body_index']]) for x in self.parts]
        # Only rigid wall x/z span matters, not an infinite plane in free space.
        relevant=[b for b in bounds if b[1][0]>=self.plane-.08 and b[0][0]<=self.plane+.08 and b[1][2]>=0 and b[0][2]<=2.1]
        clearance=min([min(self.wall_inner_y-b[1][1],b[0][1]+self.wall_inner_y) for b in relevant],default=np.inf)
        self.wall_min_clearance=min(self.wall_min_clearance,clearance)
        if clearance<.025:
            from sim5090_sidewall_geometry import exact_wall_clearance
            refined,witness=exact_wall_clearance(self.parts,pos,quat,self.plane,inner=self.wall_inner_y)
            self.refined_wall_min=min(self.refined_wall_min,refined)
            if refined<.005:
                self.wall_audit.append(dict(time_s=self.elapsed*self.dt,refined_clearance_m=refined,witness=witness,reason='CONSERVATIVE_WALL_MARGIN_STOP_NOT_BLOCKED_LABEL'))
                return 'SIDEWALL_NATIVE_GEOMETRY_MARGIN_STOP'

        if self.elapsed%20==0:self.wall_audit.append(dict(time_s=self.elapsed*self.dt,min_aabb_wall_clearance_m=clearance if np.isfinite(clearance) else None,actual_root=pos[0].tolist()))
        # Conservative bound below zero alone is not an actual penetration proof;
        # native callback still stops real 5mm penetrations. Audit remains explicit.
        return None

    def save_task(self):
        super().save_task()
        target=self.args.run_root/'ordinary_skill_result.json';r=read(target)
        clean=self.phase=='complete' and not self.failures and not self.physical_error and not self.test_error
        r['acceptance']['side']=bool(clean and (self.protocol['passage_side']=='center' or self.side_reached) and self.pass_records)
        r['acceptance']['passage']=bool(clean and self.pass_records)
        r['feedback_v34']=dict(map=self.visual_map,side_reached=self.side_reached,min_wall_aabb_clearance_m=self.wall_min_clearance,reference='Frozen probe-initial bent elbows; no additional pass preparation',native_sidewall_contact_points=len(self.sidewall_contacts),minimum_refined_wall_clearance_m=self.refined_wall_min,controller='Odom-plane P + bounded velocity error, yaw P/rate damping; same center/right',no_traversability_model=True)
        write(target,_finite_json(r));write(self.args.run_root/'feedback_navigation.json',_finite_json(dict(records=self.feedback_rows,map=self.visual_map,map_history=self.map_history,wall_audit=self.wall_audit,stop_window_records=self.stop_window_records,sidewall_contacts=self.sidewall_contacts,minimum_refined_wall_clearance_m=self.refined_wall_min)))
        rows=list(getattr(self,'hand_speed_diagnostics',{}).values())
        write(self.args.run_root/'hand_speed_gate_diagnostics.json',_finite_json(dict(policy=self.protocol['hand_speed_policy'],records=rows,legacy_crossing_samples=sum(x['legacy_gate_would_stop'] for x in rows),motor_guards_unchanged=True)))
