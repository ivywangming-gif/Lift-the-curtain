"""Stage2 mounted RGB-D entry, disabled until a real Stage1 gate is supplied.

Original 575D history and the appended21 input ordering are unchanged. The
existing model loader alone expands/zero-initializes input columns. This task
uses encoder FK and IMU/foot odometry for guidance; native truth stays confined
to inherited safety, reward and the independent all-collider passage audit.
"""
import time
from pathlib import Path
import numpy as np
from sim5090_falcon_cloth_skills import ClothSkills
from sim5090_falcon_foundation import ArmKinematics
from run_sim5090_v1 import read, write, sha
try:  # V23 immutable source snapshots carry this module beside the entry.
    from rgbd_skill_targets import GroundedMask, RGBDGuidance, ProprioceptiveOdometry, save_rgbd_evidence
except ModuleNotFoundError as exc:
    if exc.name != 'rgbd_skill_targets':
        raise
    from lift_curtain.perception.rgbd_skill_targets import (
        GroundedMask, RGBDGuidance, ProprioceptiveOdometry, save_rgbd_evidence,
    )


class RGBDClothSkills(ClothSkills):
    def __init__(self, args):
        # Fail closed even when invoked outside the queue. No gate is supplied
        # in the provisional config: the current Stage1 has NOT passed.
        config = read(args.rgbd_config)
        gate_path = config.get('stage1_gate_report')
        if not gate_path:
            raise RuntimeError('STAGE1_NOT_VALIDATED: Stage2 remains disabled')
        gate = read(Path(gate_path))
        descendant=False
        if args.checkpoint and gate.get('checkpoint_sha256') != sha(args.checkpoint):
            import torch
            saved=torch.load(args.checkpoint,map_location='cpu',weights_only=False)
            descendant=saved.get('stage1_checkpoint_sha256')==gate.get('checkpoint_sha256')
        if (gate.get('stage1_passed') is not True or not gate.get('independent_physical_evaluations')
                or not args.checkpoint or (gate.get('checkpoint_sha256') != sha(args.checkpoint) and not descendant)):
            raise RuntimeError('STAGE1_NOT_VALIDATED_FOR_THIS_CHECKPOINT')
        super().__init__(args)

    def build_task(self, stage):
        self.camera_config = c = read(self.args.rgbd_config)
        if not np.isclose(c['swept_width_m'], self.args.swept_width_m) or not np.isclose(c['candidate_margin_m'], self.args.candidate_margin_m):
            raise ValueError('RGBD_AND_NATIVE_BODY_ENVELOPE_MUST_MATCH')
        if not self.args.foundation_bank:
            raise ValueError('FOUNDATION_REFERENCE_BANK_REQUIRED')
        self.bank = read(self.args.foundation_bank)
        references = [r for r in self.bank['references'] if np.isclose(r['requested_gap_m'], .4)
            and np.allclose(np.asarray(r['expected_palm_centroid_root_m'])[:,0],.4,atol=.002)
            and np.allclose(np.asarray(r['expected_palm_centroid_root_m'])[:,2],.37,atol=.002)]
        if len(references) != 1 or self.bank['schema'] != 'SIM5090_FOUNDATION_REFERENCE_BANK_V1':
            raise ValueError('NATURAL_40CM_REFERENCE_REQUIRED')
        self.approach_reference = np.asarray(references[0]['upper_reference'], dtype=float)
        self.palm_offsets = np.asarray(self.bank['palm_offsets'], dtype=float)
        if (self.approach_reference.shape != (14,) or not np.isfinite(self.approach_reference).all()
                or self.palm_offsets.shape != (2, 3) or not np.isfinite(self.palm_offsets).all()):
            raise ValueError('INVALID_FOUNDATION_REFERENCE')
        if sha(Path(self.bank['urdf'])) != self.bank['urdf_sha256']:
            raise ValueError('FOUNDATION_FK_URDF_CHANGED')
        self.kinematics = ArmKinematics(self.bank['urdf'])
        self.guidance = RGBDGuidance(c, self.args.side)
        self.odometry = ProprioceptiveOdometry()
        self.condition = None
        self.visual_records = []
        self.opening_rows = []
        self.episode_id = -1
        self.last_rgb_step = -10000
        self.last_odom_step = None
        self.invalid_since_step = 0
        self.raw_proprio=[];self.raw_chunks=[]
        self.raw_dir=self.args.run_root/'proprio_200hz';self.raw_dir.mkdir()
        super().build_task(stage)
        from isaaclab.sensors import Camera, CameraCfg
        from isaaclab.sim import PinholeCameraCfg, DomeLightCfg
        DomeLightCfg(intensity=1500).func('/World/SkillLight', DomeLightCfg(intensity=1500))
        # OffsetCfg's 'world' denotes axes (+x forward/+z up) in the PARENT
        # frame; it is not a measured world pose. Backprojection below uses ROS.
        self.camera = Camera(CameraCfg(
            prim_path='/World/envs/env_0/Robot/'+c['parent_link']+'/SkillRGBD',
            width=c['width'], height=c['height'], data_types=['rgb', 'distance_to_image_plane'],
            update_period=1/c['update_hz'],
            offset=CameraCfg.OffsetCfg(pos=tuple(c['position_link_m']),
                rot=tuple(c['orientation_world_convention_wxyz']), convention='world'),
            spawn=PinholeCameraCfg(focal_length=c['focal_length_mm'], horizontal_aperture=c['horizontal_aperture_mm'],
                clipping_range=tuple(c['clipping_range_m'])), update_latest_camera_pose=False))
        self.masker = GroundedMask(c['grounding_dino_local_path'], c['sam_local_path'],
                                  c.get('python_overlay_path'), c.get('vision_device', 'cuda:0'))

    def initialize_task(self, stage):
        super().initialize_task(stage)
        self.condition = self.torch.zeros((1, 21), device=self.device)
        write(self.args.run_root/'rgbd_preflight.json', self.masker.preflight(probe_dependencies=True))
        write(self.args.run_root/'rgbd_contract.json', dict(
            config_sha256=sha(self.args.rgbd_config), hardware_calibrated=self.camera_config['hardware_calibration_provided'],
            reference_bank_sha256=sha(self.args.foundation_bank), approach_reference='Natural 40cm bank, slew .15 rad/s',
            extra_inputs=['side1', 'body_goal_error3', 'left_edge3', 'right_edge3', 'optional_hand_targets6',
                          'surface_normal3', 'visual_valid1', 'uncertainty1'],
            actor_history='Original 575D unchanged; appended21 and zero input-column initialization remain in existing loader',
            hidden_state_in_actor=False, source='Actual mounted RGB and axial depth + encoder FK + IMU/foot odometry',
            original_boundary='First valid visible estimate, fixed per episode in odometry; never follows deformed edges',
            reachability='Provisional root-frame boxes; necessary check only, not certified IK or passage clearance',
            latency='Monotonic capture age includes rendering, segmentation and target computation; stale targets stop commands',
            opening_reward=dict(implemented=True, method='Conservative2cmYZ union raster of actual native triangles over ALLx,1cell dilation; pure forward cloth displacement earns no opening. Shaping only, native all-body gate remains authoritative.'),
            all_body_gate='Inherited native all-collider crossing + immutable scene width + stability + physical guards',
            evidence='rgbd_frames: lossless RGB/depth/mask/K/FK extrinsics/odometry/timestamps plus RGB and depth PNGs',
            limitation='Planar lowest-foot odometry can drift under slip; uncertainty stops guidance; no hardware calibration'))

    def reset(self, ids):
        if not len(ids):
            return
        super().reset(ids)
        # Native initialization calls reset before and after binding cloth.
        # Every real episode gets its own fixed initial visual boundary.
        self.guidance = RGBDGuidance(self.camera_config, self.args.side)
        self.odometry = ProprioceptiveOdometry()
        self.last_odom_step = None
        self.last_rgb_step = -10000
        self.episode_id += 1
        self.invalid_since_step = self.elapsed
        if self.condition is not None:
            self.condition.zero_()
        if hasattr(self, 'camera') and self.camera.is_initialized:
            self.camera.reset()

    def encoder_poses(self):
        """Only measured joint positions enter FK (never body/root world poses)."""
        q = self.robot.data.joint_pos[0].detach().cpu().numpy()
        joints = dict(zip(self.robot.joint_names, q))
        return {link: self.kinematics.pose(link, joints) for link in (
            self.camera_config['parent_link'], 'left_ankle_roll_link', 'right_ankle_roll_link',
            'left_rubber_hand', 'right_rubber_hand')}

    def record_physics_sample(self):
        # Called after every physics sample, using legal encoders and IMU only.
        if self.last_odom_step == self.elapsed:
            return
        poses = self.encoder_poses()
        feet = np.array([poses[s+'_ankle_roll_link'][:3, 3] for s in ('left', 'right')])
        yaw_rate = float(self.robot.data.root_ang_vel_b[0, 2])
        self.odometry.update(feet, yaw_rate, self.dt)
        self.last_odom_step = self.elapsed
        if self.args.record_200hz and self.elapsed>0:
            d=self.robot.data
            self.raw_proprio.append(dict(step=np.int64(self.elapsed),time=np.float64(self.elapsed*self.dt),
                q=d.joint_pos.cpu().numpy().copy(),qdot=d.joint_vel.cpu().numpy().copy(),
                q_cmd=self.target[:,self.to_isaac].cpu().numpy().copy(),effort=d.applied_torque.cpu().numpy().copy(),
                root_audit_only=d.root_state_w.cpu().numpy().copy(),imu_ang_vel=d.root_ang_vel_b.cpu().numpy().copy(),
                gravity=d.projected_gravity_b.cpu().numpy().copy(),base_command=self.command.cpu().numpy().copy(),
                executed_action=self.previous_action.cpu().numpy().copy(),condition21=self.condition.cpu().numpy().copy(),
                policy_update=np.int64((self.elapsed-1)//self.decimation)))
            if len(self.raw_proprio)>=400:self.flush_proprio()

    def flush_proprio(self):
        if not self.raw_proprio:return
        path=self.raw_dir/f'chunk_{len(self.raw_chunks):05d}.npz'
        temporary=path.with_suffix('.tmp')
        with temporary.open('wb') as handle:
            np.savez_compressed(handle,**{k:np.stack([r[k] for r in self.raw_proprio]) for k in self.raw_proprio[0]})
        temporary.replace(path);self.raw_chunks.append(dict(path=str(path),samples=len(self.raw_proprio),sha256=sha(path)))
        self.raw_proprio=[]
        write(self.raw_dir/'index.json',dict(unfiltered=True,physics_hz=1/self.dt,policy_hz=50,chunks=self.raw_chunks,
            root_state_is='Audit only; RGBD guidance/actor never receives world pose'))

    def camera_extrinsic(self, parent_pose):
        from scipy.spatial.transform import Rotation
        c = self.camera_config
        w, x, y, z = c['orientation_world_convention_wxyz']
        mount = np.eye(4)
        mount[:3, :3] = Rotation.from_quat([x, y, z, w]).as_matrix()
        mount[:3, 3] = c['position_link_m']
        # ROS optical basis columns in camera world-convention axes:
        # right=-y, down=-z, forward=+x.
        optical = np.eye(4)
        optical[:3, :3] = [[0., 0., 1.], [-1., 0., 0.], [0., -1., 0.]]
        return parent_pose @ mount @ optical

    def acquire_rgbd(self):
        c = self.camera_config
        stamp = time.monotonic()
        self.sim.render()
        self.camera.update(1/c['update_hz'], force_recompute=True)
        rgb = self.camera.data.output['rgb'][0, :, :, :3].cpu().numpy().copy()
        depth = self.camera.data.output['distance_to_image_plane'][0].cpu().numpy().squeeze().copy()
        intrinsic = self.camera.data.intrinsic_matrices[0].cpu().numpy().copy()
        poses = self.encoder_poses()
        transform = self.camera_extrinsic(poses[c['parent_link']])
        mask = np.zeros(depth.shape, dtype=bool)
        error = None
        try:
            mask = self.masker(rgb, depth, box=c['initial_image_box'])
        except (ValueError, RuntimeError, ImportError, OSError) as exc:
            error = str(exc)
        visual = self.guidance.observe(rgb, depth, intrinsic, transform, mask, self.odometry.pose, stamp=stamp)
        if error:
            self.guidance.reason = error
        self.last_rgb_step = self.elapsed
        # Save failures too: no valid geometry is required to retain the sensor
        # evidence. Saved before control resumes, with no truth substituted.
        path = save_rgbd_evidence(self.args.run_root/'rgbd_frames', len(self.visual_records), rgb, depth,
            intrinsic, transform, mask, capture_monotonic_s=stamp, physics_step=self.elapsed,
            episode_id=self.episode_id, simulation_time_s=self.elapsed*self.dt,
            robot_to_odometry=self.odometry.pose.copy(), odometry_uncertainty_m=self.odometry.uncertainty_m,
            joint_pos=self.robot.data.joint_pos[0].cpu().numpy(),
            joint_names=np.array(self.robot.joint_names), valid=visual.valid, reason=error or visual.reason)
        # Evidence I/O is also included in the age check before commands move.
        self.visual_records.append(dict(step=self.elapsed, episode=self.episode_id, valid=visual.valid,
            reason=error or visual.reason, evidence=str(path.relative_to(self.args.run_root)),
            latency_s=time.monotonic()-stamp, uncertainty_m=visual.uncertainty_m,
            initial_boundary_odometry=None if self.guidance.initial_boundary is None else dict(
                left=self.guidance.initial_boundary.left_robot_m.tolist(), right=self.guidance.initial_boundary.right_robot_m.tolist())))

    def observation(self):
        base = super().observation()
        return self.torch.cat((base, self.condition), -1)

    def commands(self):
        torch = self.torch
        if self.condition is None:
            self.condition = torch.zeros((1, 21), device=self.device)
        # The shared Stage1 approach reference always advances; never call the
        # parent's timed/per-hand opening commands. PPO controls residual skill.
        desired = torch.as_tensor(self.approach_reference, dtype=self.upper.dtype, device=self.device)
        if self.last_odom_step is None:
            self.record_physics_sample()
        if (self.elapsed-self.last_rgb_step)*self.dt >= 1/self.camera_config['update_hz']:
            self.acquire_rgbd()
        values = self.guidance.condition(self.odometry.pose, odometry_uncertainty=self.odometry.uncertainty_m)
        self.condition[0] = torch.as_tensor(values, device=self.device)
        valid = bool(values[19] > .5)
        if valid:self.invalid_since_step=None
        elif self.invalid_since_step is None:self.invalid_since_step=self.elapsed
        velocity = torch.zeros((1, 3), device=self.device)
        if valid:
            self.upper += (desired-self.upper).clamp(-.15*.02, .15*.02)
            error = self.condition[:, 1:3]
            error = torch.where(error.abs() > self.camera_config['body_goal_tolerance_m'], error, 0.)
            velocity[:, :2] = (.5*error).clamp(-.06, .06)*self.args.command_speed_scale
            # Keep heading in the initial odometry frame. IMU yaw only.
            yaw = np.arctan2(self.odometry.pose[1, 0], self.odometry.pose[0, 0])
            if np.linalg.norm(values[1:3]) > self.camera_config['body_goal_tolerance_m'] and abs(yaw) > .05:
                velocity[:, 2] = float(np.clip(-.5*yaw, -.10, .10))
            self.command = self.last_command+(velocity-self.last_command).clamp(-.002, .002)
        else:
            # A stale/invalid frame must not leave a previous velocity active.
            self.command = velocity
        self.last_command = self.command.clone()
        self.walk = (self.command.norm(dim=-1) > .001).float()
        self.goal_y = self.condition[:, 2].clone()  # legacy telemetry only; relative goal error
        if self.visual_records:
            self.visual_records[-1].update(goal_valid=valid, goal_reason=self.guidance.reason,
                target_age_s=time.monotonic()-self.guidance.stamp, condition21=values.tolist())
        return self.command

    def task_safety(self):
        failure=super().task_safety()
        if failure:return failure
        if self.invalid_since_step is not None and (self.elapsed-self.invalid_since_step)*self.dt>=2.:
            self.physical_error='VISION_PERSISTENTLY_INVALID: '+self.guidance.reason
            return self.physical_error

    def task_reward(self):
        values = self.guidance.condition(self.odometry.pose, odometry_uncertainty=self.odometry.uncertainty_m)
        if values[19]<=.5:
            return self.torch.zeros(self.n,device=self.device)  # no blind-progress shaping
        reward = super().task_reward()  # real progress + unchanged all-body gate
        # Privileged geometric shaping never enters the21D visual/proprio actor.
        from sim5090_opening_reward import projected_clear_fraction
        from physics_scene_builder import array
        nodes=array(self.cloth.get_nodal_positions()[0])[0]
        clear=projected_clear_fraction(nodes,self.guard.faces,self.side_y,self.args.swept_width_m)
        reward+=2*clear
        if self.elapsed%20==0:self.opening_rows.append(dict(step=self.elapsed,episode=self.episode_id,conservative_projected_clear_fraction=clear))
        # Avoid forcing both palms onto one point. Reward the better feasible
        # hand, leaving selection/cooperation to the original actor residuals.
        if values[19] > .5:
            poses = self.encoder_poses()
            palms = np.array([poses[s+'_rubber_hand'][:3, :3] @ self.palm_offsets[i]
                              + poses[s+'_rubber_hand'][:3, 3] for i, s in enumerate(('left', 'right'))])
            targets = self.torch.as_tensor(values[10:16], device=self.device).reshape(2, 3)
            actual = self.torch.as_tensor(palms, dtype=targets.dtype, device=self.device)
            feasible = targets.abs().sum(-1) > 0
            score = self.torch.exp(-(actual-targets).square().sum(-1)/.01)
            reward += 2*score[feasible].max()
        return reward

    def save_task(self):
        self.flush_proprio()
        super().save_task()
        write(self.args.run_root/'rgbd_observations.json', dict(records=self.visual_records,
            opening_metric='Conservative2cm projected triangle union across ALLx, not a success certificate',
            privileged_opening_reward_records=self.opening_rows,
            initial_boundary_frame='Per-episode fixed proprioceptive odometry; recorded with every frame',
            no_traversability_model=True))
