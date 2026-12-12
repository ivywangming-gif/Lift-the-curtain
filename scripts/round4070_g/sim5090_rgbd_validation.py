"""Independent mounted RGB-D validation, with no opening/PPO capability bypass."""
import time
import numpy as np
from sim5090_falcon_foundation import FoundationSkills, ArmKinematics
from sim5090_falcon_foundation_contact import FoundationContactSkills
from sim5090_falcon_rgbd_skills import RGBDClothSkills
from run_sim5090_v1 import read,write,sha
try:
    from rgbd_skill_targets import GroundedMask,RGBDGuidance,ProprioceptiveOdometry,save_rgbd_evidence,extract_edges
except ModuleNotFoundError:
    from lift_curtain.perception.rgbd_skill_targets import GroundedMask,RGBDGuidance,ProprioceptiveOdometry,save_rgbd_evidence,extract_edges

class RGBDValidationSkills(FoundationContactSkills):
    encoder_poses=RGBDClothSkills.encoder_poses
    camera_extrinsic=RGBDClothSkills.camera_extrinsic
    def reset(self,ids):
        super().reset(ids)
        if len(ids) and self.args.visual_validation=='lateral':
            root=self.robot.data.root_state_w[ids].clone()
            root[:,1]=.10 if self.args.side=='right' else -.10
            self.robot.write_root_state_to_sim(root,env_ids=ids)
    def build_task(self,stage):
        from concurrent.futures import ThreadPoolExecutor
        self.evidence_writer=ThreadPoolExecutor(max_workers=1,thread_name_prefix='rgbd-evidence')
        self.evidence_jobs=[];self.last_capture_wall=0.
        self.camera_config=c=read(self.args.rgbd_config)
        self.visual_records=[];self.last_capture=-10000;self.odom=ProprioceptiveOdometry();self.visual_ready=False
        self.last_odom_step=-1;self.vision_error=None
        super().build_task(stage)
        from isaaclab.sensors import Camera,CameraCfg
        from isaaclab.sim import PinholeCameraCfg,DomeLightCfg
        DomeLightCfg(intensity=1800).func('/World/DiagnosticLight',DomeLightCfg(intensity=1800))
        self.camera=Camera(CameraCfg(prim_path='/World/envs/env_0/Robot/'+c['parent_link']+'/DiagnosticRGBD',
            width=c['width'],height=c['height'],data_types=['rgb','distance_to_image_plane'],update_period=.1,
            offset=CameraCfg.OffsetCfg(pos=tuple(c['position_link_m']),rot=tuple(c['orientation_world_convention_wxyz']),convention='world'),
            spawn=PinholeCameraCfg(focal_length=c['focal_length_mm'],horizontal_aperture=c['horizontal_aperture_mm'],clipping_range=tuple(c['clipping_range_m'])),update_latest_camera_pose=True))
        self.masker=GroundedMask(c['grounding_dino_local_path'],c['sam_local_path'],c.get('python_overlay_path'),c.get('vision_device','cuda:0'))
        self.guidance=RGBDGuidance(c,self.args.side)
    def initialize_task(self,stage):
        super().initialize_task(stage)
        self.visual_ready=True
        write(self.args.run_root/'vision_validation_contract.json',dict(mode=self.args.visual_validation,
            actual_mounted_camera=True,opening_or_ppo=False,stage1_certification=False,
            controls='Original frozen FALCON only; static or bounded no-contact guidance',
            config_sha256=sha(self.args.rgbd_config),actor_has_vision_inputs=False,
            true_world_poses='Audit only, never guidance or deployed perception'))
    def commands(self):
        if not self.visual_ready:return super().commands()
        torch=self.torch
        self.upper+=(self.hold_reference[None]-self.upper).clamp(-.003,.003)
        self.reference_local[:]=torch.tensor(self._fk(self.upper[0].cpu().numpy()),device=self.device)
        self.command=torch.zeros((1,3),device=self.device);self.walk=torch.zeros(1,device=self.device);self.goal_y=torch.zeros(1,device=self.device)
        due=(self.elapsed-self.last_capture>=20 or time.monotonic()-self.last_capture_wall>=.22)
        if self.elapsed*self.dt>=8 and due and len(self.visual_records)<(160 if self.args.visual_validation=='lateral' else 10):
            self.capture()
        if self.args.visual_validation=='lateral' and self.visual_records:
            values=self.guidance.condition(self.odom.pose,odometry_uncertainty=self.odom.uncertainty_m)
            if values[19]>.5:
                error=float(values[2])
                self.command[0,1]=float(np.clip(.5*error,-.06,.06)) if abs(error)>.025 else 0.
                self.command=self.last_command+(self.command-self.last_command).clamp(-.002,.002)
                self.walk[:]=float(abs(self.command[0,1])>.001)
        self.last_command=self.command.clone()
        return self.command
    def capture(self):
        c=self.camera_config;t0=time.monotonic()
        if getattr(self,'protocol',{}).get('recovery_sensor_mount_v1'):
            # Native renderer only. No world pose is returned to perception.
            from recovery_sensor import bind_camera_for_exposure
            bind_camera_for_exposure(self.camera,self.robot,c)
        self.sim.render();self.camera.update(.1,force_recompute=True)
        rgb=self.camera.data.output['rgb'][0,:,:,:3].cpu().numpy().copy()
        depth=self.camera.data.output['distance_to_image_plane'][0].cpu().numpy().squeeze().copy()
        k=self.camera.data.intrinsic_matrices[0].cpu().numpy().copy();poses=self.encoder_poses();fk=self.camera_extrinsic(poses[c['parent_link']])
        if hasattr(self,'transform_sensor_observation'):
            rgb,depth,k,fk=self.transform_sensor_observation(rgb,depth,k,fk)
        # Optional versioned camera transport: the supplied transform already
        # compensates the old exposure using encoder/IMU/foot odometry only.
        # Wall time and simulation time are distinct when PhysX runs slowly.
        frame_meta=getattr(self,'perception_frame_metadata',{})
        frame_age=float(frame_meta.get('simulation_age_s',0.))
        perception_stamp=t0-frame_age
        if getattr(self,'protocol',{}).get('r2m_final_dr'):
            self.perception_rgbd=(depth,k,fk)
        acquired=time.monotonic();mask=np.zeros(depth.shape,bool);error=None;mask_source='DINO_SAM'
        joints=dict(zip(self.robot.joint_names,self.robot.data.joint_pos[0].cpu().numpy()))
        try:
            selector=self.self_mask.box_selector(depth,k,fk,joints) if getattr(self,'filter_robot_detections',False) else None
            if hasattr(self,'select_current_mask'):
                mask,mask_source=self.select_current_mask(rgb,depth,k,fk,joints,selector)
            else:
                mask=self.masker(rgb,depth,box_filter=selector) if selector is not None else self.masker(rgb,depth)
        except Exception as exc:error=f'{type(exc).__name__}: {exc}'
        raw_sam_mask=mask.copy();removed_robot_pixels=0
        if hasattr(self,'self_mask'):
            joints=dict(zip(self.robot.joint_names,self.robot.data.joint_pos[0].cpu().numpy()))
            mask,removed_robot_pixels=self.self_mask(depth,k,fk,mask,joints)
        removed_island_pixels=0
        if getattr(self,'protocol',{}).get('reject_tiny_disconnected_mask_islands',False):
            from sim5090_rgbd_mask_components import remove_tiny_mask_islands
            mask,removed_island_pixels=remove_tiny_mask_islands(mask)
        if frame_meta.get('stale',False):
            mask[:]=False;error='STALE_RGBD_SIMULATION_EXPOSURE'
        inference=time.monotonic();visual=self.guidance.observe(rgb,depth,k,fk,mask,self.odom.pose,stamp=perception_stamp)
        if hasattr(self,'observe_surface'):self.observe_surface(depth,k,fk,mask)
        # Native sensor pose is retained only as an independent audit of FK.
        from scipy.spatial.transform import Rotation
        q=self.camera.data.quat_w_ros[0].cpu().numpy();cam_rot=Rotation.from_quat(q[[1,2,3,0]]).as_matrix()
        root=self.robot.data.root_state_w[0].cpu().numpy();root_rot=Rotation.from_quat(root[[4,5,6,3]]).as_matrix()
        native_pos=self.camera.data.pos_w[0].cpu().numpy()
        predicted_pos=root[:3]+root_rot@fk[:3,3];predicted_rot=root_rot@fk[:3,:3]
        frame_id=len(self.visual_records);directory=self.args.run_root/'rgbd_frames'
        evidence=directory/f'{frame_id:08d}.npz'
        meta=dict(capture_monotonic_s=t0,capture_complete_monotonic_s=time.monotonic(),
            simulation_time_s=self.elapsed*self.dt,physics_step=self.elapsed,
            joint_pos=self.robot.data.joint_pos[0].cpu().numpy().copy(),joint_names=np.array(self.robot.joint_names),
            valid=visual.valid,reason=error or visual.reason,robot_to_odometry=self.odom.pose.copy(),
            raw_sam_mask=raw_sam_mask,removed_robot_pixels=removed_robot_pixels,
            removed_mask_island_pixels=removed_island_pixels,mask_source=mask_source)
        if frame_meta:meta['camera_transport']=frame_meta
        # PNG/NPZ compression is not permitted to hold a motion command stale.
        # Only copied CPU sensor arrays are passed to the single writer thread.
        def save_images():
            saved=save_rgbd_evidence(directory,frame_id,rgb,depth,k,fk,mask,**meta)
            if frame_id<3 or frame_id%40==0:
                import cv2
                overlay=rgb.copy();overlay[mask]=(overlay[mask]*.5+np.array([0,255,0])*.5).astype(np.uint8)
                cv2.imwrite(str(saved.with_name(saved.stem+'_segmentation.png')),cv2.cvtColor(overlay,cv2.COLOR_RGB2BGR))
            return str(saved)
        self.evidence_jobs.append(self.evidence_writer.submit(save_images))
        edges={key:(getattr(visual,key).tolist() if getattr(visual,key,None) is not None and hasattr(getattr(visual,key),'tolist') else getattr(visual,key,None)) for key in ['left_robot_m','right_robot_m','width_m','uncertainty_m']}
        torso=poses[c['parent_link']]
        actual_torso_pos=self.robot.data.body_link_pos_w[0,self.torso].cpu().numpy()
        actual_torso_q=self.robot.data.body_link_quat_w[0,self.torso].cpu().numpy()
        actual_torso_rot=Rotation.from_quat(actual_torso_q[[1,2,3,0]]).as_matrix()
        yy,xx=np.where(mask & np.isfinite(depth))
        points=np.c_[(xx-k[0,2])*depth[yy,xx]/k[0,0],(yy-k[1,2])*depth[yy,xx]/k[1,1],depth[yy,xx]]
        robot_points=points@fk[:3,:3].T+fk[:3,3]
        world_points=robot_points@root_rot.T+root[:3]  # evaluation ONLY
        self.visual_records.append(dict(step=self.elapsed,simulation_time_s=self.elapsed*self.dt,wall_time_s=perception_stamp,
            rgb_mean=float(rgb.mean()),rgb_std=float(rgb.std()),finite_depth_fraction=float(np.isfinite(depth).mean()),mask_pixels=int(mask.sum()),
            capture_latency_s=acquired-t0,inference_latency_s=inference-acquired,total_latency_s=time.monotonic()-t0,
            valid=visual.valid,reason=error or visual.reason,edges=edges,mask_source=mask_source,
            simulation_frame_age_s=frame_age,
            camera_transport=frame_meta,
            simulation_capture_interval_s=max(0.,(self.elapsed-self.last_capture)*self.dt) if self.last_capture>=0 else None,
            wall_frame_age_s=max(0.,time.monotonic()-perception_stamp),
            removed_robot_pixels=removed_robot_pixels,
            removed_mask_island_pixels=removed_island_pixels,
            box_candidates=getattr(self.masker,'last_box_candidates',None),
            native_audit_fk_position_error_m=float(np.linalg.norm(predicted_pos-native_pos)),
            native_audit_fk_rotation_error_rad=float(Rotation.from_matrix(predicted_rot.T@cam_rot).magnitude()),
            sensor_pose_view_audit_only=dict(native_pos=native_pos.tolist(),fk_predicted_pos=predicted_pos.tolist(),
                note='Camera XForm view may be stale under Fabric; not used by perception/control or certification'),
            encoder_torso_fk_position_error_m=float(np.linalg.norm(root[:3]+root_rot@torso[:3,3]-actual_torso_pos)),
            encoder_torso_fk_rotation_error_rad=float(Rotation.from_matrix((root_rot@torso[:3,:3]).T@actual_torso_rot).magnitude()),
            depth_plane_audit_median_abs_error_m=float(np.median(abs(world_points[:,0]-self.plane))) if len(world_points) else None,
            evidence=str(evidence),condition21=self.guidance.condition(self.odom.pose,odometry_uncertainty=self.odom.uncertainty_m).tolist()))
        self.last_capture=self.elapsed;self.last_capture_wall=t0
        if not getattr(self,'lightweight_progress',False):
            write(self.args.run_root/'rgbd_validation_progress.json',dict(records=self.visual_records))
    def record_physics_sample(self):
        FoundationSkills.record_physics_sample(self)
        if not self.visual_ready:return
        poses=self.encoder_poses();feet=np.array([poses[s+'_ankle_roll_link'][:3,3] for s in ('left','right')])
        self.odom.update(feet,float(self.robot.data.root_ang_vel_b[0,2]),self.dt)
    def step(self,action,training=False):
        result=super().step(action,training)
        reward,done,bad,reasons=result
        if self.elapsed*self.dt>=(22 if self.args.visual_validation=='lateral' else 14) and not bad.any():
            done[:]=True;self.terminal=True
        return reward,done,bad,reasons
    def save_task(self):
        self.evidence_writer.shutdown(wait=True)
        for job in self.evidence_jobs:job.result()
        FoundationSkills.save_task(self)
        if self.cloth is not None:
            from sim5090_falcon_cloth_skills import ClothSkills
            ClothSkills.save_task(self)
        rows=self.visual_records
        write(self.args.run_root/'rgbd_validation_result.json',dict(schema='SIM5090_INDEPENDENT_RGBD_VALIDATION_V1',
            records=rows,actual_frames=len(rows),valid_frames=sum(r['valid'] for r in rows),
            achieved_wall_fps=((len(rows)-1)/(rows[-1]['wall_time_s']-rows[0]['wall_time_s']) if len(rows)>1 else 0),
            no_contact=not bool(self.failures or self.physical_error),opening_ppo_started=False,
            stage1_certified=False,hardware_calibrated=False,no_traversability_model=True))
