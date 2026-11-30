"""Stage-2 original-FALCON residual contact skill task; no opening trajectory.

Known task side and visible geometry condition the existing arm reference input.
The opening arm receives a stationary side target; residual coordination must be
learned. Native cloth truth is reward/audit only and never enters actor history.
"""
import copy
from pathlib import Path
import numpy as np
from sim5090_falcon_skills import NativeSkills
from sim5090_falcon_skill_model import candidate_offset
from run_sim5090_v1 import ROOT, read, write, sha


class ClothSkills(NativeSkills):
    def build_task(self, stage):
        if self.n != 1 or self.args.swept_width_m is None:
            raise ValueError('Cloth pilot requires one isolated native process and measured swept width')
        from bimanual_dynamic_scene_builder import BimanualSceneComposer
        from physics_scene_builder import serialize_bundle
        from pxr import UsdGeom
        source = self.args.scene_config or ROOT/'research/round4070_comprehensive_traversability/bimanual_v1_assets/scene_specs/BI_A01_BASIC_CLOTH.json'
        self.asset = copy.deepcopy(read(source))
        if self.asset['scene_id'] != 'BI_A01_BASIC_CLOTH':
            raise ValueError('Stage 2 starts with ordinary free cloth only')
        self.plane = .72
        self.asset['scene_config']['geometry']['center_x_m'] = self.plane
        self.offset = candidate_offset(self.args.visible_width_m, self.args.swept_width_m, self.args.candidate_margin_m)
        self.sign = 1 if self.args.side == 'left' else -1
        self.side_y = self.sign*self.offset
        UsdGeom.Xform.Define(stage, '/World/Bimanual')
        result = BimanualSceneComposer().build_native(stage, self.asset, prim_root='/World/Bimanual')
        self.bundle = result['fabric_bundle']
        self.binding = serialize_bundle(self.bundle, door=result['door'], prim_root='/World/Bimanual')
        stage.GetPrimAtPath('/World/Bimanual').SetCustomDataByKey('round4070BundleMetadataJson', __import__('json').dumps(self.binding))
        write(self.args.run_root/'effective_scene.json', dict(asset=self.asset, source_sha256=sha(source),
            candidate_y=self.side_y, measured_swept_width_m=self.args.swept_width_m,
            visible_plane_stand_off_m=self.args.cloth_stand_off_m,
            opening_hand='right' if self.args.side == 'left' else 'left',
            rule='Visible geometry goal only, not fixed steps or material-specific trajectory'))
        self.cloth = None
        self.guard = None
        self.cloth_positions = []
        self.cloth_steps = []
        self.physical_error = None
        self.failure_sample = None
        self.pass_records = []
        self.reward_progress = 0.
        self.settled = 0
        self.audit_ready = False

    def initialize_task(self, stage):
        from physics_native_bind import query_native_inventory
        import omni.kit.app
        omni.kit.app.get_app().get_extension_manager().set_extension_enabled_immediate('isaacsim.core.experimental.prims', True)
        self.cloth = self.bundle.make_deformable()
        from physics_scene_builder import array
        self.rest = array(self.cloth.get_nodal_positions()[0])[0].copy()
        self.rest_velocity = array(self.cloth.get_nodal_velocities())[0].copy()
        inventory = query_native_inventory(stage, self.robot)
        write(self.args.run_root/'native_body_inventory.json', inventory)
        layers={str(Path(l.realPath)):sha(l.realPath) for l in stage.GetUsedLayers() if l.realPath and Path(l.realPath).is_file()}
        write(self.args.run_root/'asset_evidence.json', dict(layer_hashes=layers))
        stage.GetRootLayer().Export(str(self.args.run_root/'g1_safety_scene.usd'))
        from sim5090_v4_cloth_guard import NativeClothGuard
        self.guard = NativeClothGuard(self.args.run_root, self.bundle)
        from audit_sim5090_cloth import bind_library, prepared_parts
        self.library = bind_library(self.args.run_root, ROOT/'outputs/round4070_comprehensive_traversability/sim5090_v2/native_calibration01/native_collision_library_5090.json')
        self.parts=[dict(p, geometry=g) for p,g in prepared_parts(self.library)]
        self.audit_ready = True
        # Near-candidate initialization is the explicitly requested curriculum.
        self.reset(self.torch.arange(self.n, device=self.device))

    def reset(self, ids):
        if not len(ids):
            return  # Never reset live deformable nodes on a nonterminal step.
        if not getattr(self, 'audit_ready', False):
            return super().reset(ids)
        if self.physical_error:
            raise RuntimeError('ISOLATED_CLOTH_TECHNICAL_FAILURE: '+self.physical_error)
        # Native lifecycle stays in one stage. Reset actual nodes and velocities,
        # not reopen/recreate PhysX deformables during a rollout.
        offset = 0
        for part, info in zip(self.cloth.parts, self.bundle.infos):
            count = len(info.rest_points)
            part.set_nodal_positions(self.rest[None, offset:offset+count])
            part.set_nodal_velocities(self.rest_velocity[None, offset:offset+count])
            offset += count
        super().reset(ids)
        root = self.robot.data.root_state_w[ids].clone() if self.initial_pose else self.robot.data.default_root_state[ids].clone()
        root[:, 0] = self.plane-self.args.cloth_stand_off_m
        root[:, 1] = self.side_y
        if not self.initial_pose:
            root[:, 2] = .8
            root[:, 7:] = 0
        self.robot.write_root_state_to_sim(root, env_ids=ids)
        self.reward_progress = 0.
        self.settled = 0

    def commands(self):
        torch=self.torch
        t=self.age.float()*.02
        desired=torch.zeros((1,14), device=self.device)
        desired[:,0]=-.9;desired[:,7]=-.9
        desired[:,1]=.15;desired[:,8]=-.15
        desired[:,3]=.4;desired[:,10]=.4
        opening=0 if self.args.side=='right' else 7
        desired[:,opening]=-1.2
        desired[:,opening+1]=.65 if opening==0 else -.65
        self.upper+=(desired-self.upper).clamp(-.003,.003)
        # Modest task velocity is the same for both sides. No cloth or wall truth.
        vel=torch.zeros((1,3),device=self.device)
        x=self.robot.data.root_pos_w[:,0]
        y=self.robot.data.root_pos_w[:,1]
        vel[:,0]=torch.where((t>=12)&(x<self.plane+.65),.05,0.)
        vel[:,1]=torch.where(t>=12,((self.side_y-y)*.6).clamp(-.06,.06),0.)
        q=self.robot.data.root_quat_w
        yaw=torch.atan2(2*(q[:,0]*q[:,3]+q[:,1]*q[:,2]),1-2*(q[:,2]**2+q[:,3]**2))
        vx,vy=vel[:,0].clone(),vel[:,1].clone()
        vel[:,0]=torch.cos(yaw)*vx+torch.sin(yaw)*vy
        vel[:,1]=-torch.sin(yaw)*vx+torch.cos(yaw)*vy
        vel[:,2]=torch.where((t>=12)&(yaw.abs()>.05),(-yaw*.5).clamp(-.10,.10),0.)
        if self.settled>=round(.5/self.dt):
            vel[:]=0
        vel[:,:2]*=self.args.command_speed_scale
        self.command=self.last_command+(vel-self.last_command).clamp(-.002,.002)
        self.last_command=self.command.clone()
        self.goal_y=torch.full((1,),self.side_y,device=self.device)
        self.walk=(self.command.norm(dim=-1)>.001).float()
        return self.command

    def task_safety(self):
        if self.cloth is None:
            return
        from physics_scene_builder import array
        nodes=array(self.cloth.get_nodal_positions()[0])[0].copy()
        velocity=array(self.cloth.get_nodal_velocities())[0].copy()
        if not np.isfinite(nodes).all() or not np.isfinite(velocity).all():
            self.physical_error='NONFINITE_CLOTH'
        else:
            drift=self.bundle.constraint_drifts(nodes,self.rest)
            stretch=self.bundle.max_neighbor_stretch(nodes,self.rest)
            if max(drift)>.02 or stretch>3 or np.linalg.norm(velocity,axis=1).max()>5:
                self.physical_error='CLOTH_ATTACHMENT_STRETCH_OR_SPEED'
        poses=self.robot.data.body_link_pos_w[0].cpu().numpy()
        quats=self.robot.data.body_link_quat_w[0].cpu().numpy()
        # task_safety runs after sim.step and before elapsed is incremented.
        # Match deformable samples to the same completed robot physics step.
        completed_step=self.elapsed+1
        failure=self.guard.check(completed_step,nodes,poses,quats)
        if failure:
            self.physical_error=failure['status']
        if completed_step%self.record_stride==0:
            self.cloth_positions.append(nodes)
            self.cloth_steps.append(completed_step)
        # Original near-field hand speed protection is retained, not raised.
        hands=self.robot.data.body_link_pos_w[0,self.hands].cpu().numpy()
        hand_speed=self.robot.data.body_link_lin_vel_w[0,self.hands].cpu().numpy()
        if np.any(np.abs(hands[:,0]-self.plane)<.15):
            if np.max(np.abs(hand_speed[:,0]))>.20 or np.max(np.linalg.norm(hand_speed,axis=1))>.50:
                self.physical_error='HAND_NEARFIELD_SPEED_LIMIT'
        if self.physical_error and self.failure_sample is None:
            self.failure_sample=dict(completed_physics_step=completed_step,
                plane_x_m=self.plane,hand_world_m=hands.tolist(),
                hand_velocity_mps=hand_speed.tolist(),
                root_state=self.robot.data.root_state_w[0].cpu().tolist(),
                q=self.robot.data.joint_pos[0].cpu().tolist(),
                qdot=self.robot.data.joint_vel[0].cpu().tolist(),
                q_cmd=self.target[0,self.to_isaac].cpu().tolist(),
                reason=self.physical_error)
        from collision_clearance import actual_collider_min_world_x
        clearance=actual_collider_min_world_x(self.parts,poses,quats,
            expected_body_indices=self.library['expected_collision_body_indices'])
        # Pass reward requires all native body colliders, not hands/pelvis only.
        full_clear=clearance['min_world_x_m']>=self.plane+.10
        from audit_sim5090_cloth import world_aabb
        from collision_clearance import _rotations
        rotations,_=_rotations(quats,1e-4)
        bounds=[world_aabb(p['geometry']['aabb'],rotations[p['body_index']],poses[p['body_index']]) for p in self.parts]
        inside=(min(lo[1] for lo,hi in bounds)>=-self.args.visible_width_m/2+self.args.candidate_margin_m and
                max(hi[1] for lo,hi in bounds)<= self.args.visible_width_m/2-self.args.candidate_margin_m)
        stable=float(self.robot.data.projected_gravity_b[0,:2].norm())<.12
        if full_clear and inside and stable and not self.physical_error:
            self.settled+=1
        else:
            self.settled=0
        settle_steps=round(.5/self.dt)
        if self.settled==settle_steps:
            self.pass_records.append(dict(step=completed_step,side=self.args.side,
                native_all_body_min_x=clearance['min_world_x_m'],full_body=True,
                inside_original_width=True,stable_settle_s=.5,
                interpretation='Native physical passage evidence; repeatability and retention evaluation still required'))
        return self.physical_error

    def task_reward(self):
        # Actual task progress and independent all-body outcome are privileged
        # reward inputs. They never enter the actor's 575D legal observation.
        x=float(self.robot.data.root_pos_w[0,0])
        progress=max(-.05,min(.02,x-self.reward_progress)) if self.reward_progress else 0.
        self.reward_progress=x
        if self.args.cloth_reward_version == 'progress_v2':
            # Old 5*dx (~0.0035/step) was dominated by posture holding.
            # Reward real forward work, not hand spacing or a claimed opening.
            # Full native-collider passage and all safety gates stay unchanged.
            inside = abs(float(self.robot.data.root_pos_w[0,1])) < self.args.visible_width_m/2-self.args.candidate_margin_m
            progress = progress if inside and not self.physical_error else min(progress, 0.)
            reward=1000*progress+(100. if self.settled==round(.5/self.dt) else 0.)
        else:
            reward=5*progress+(10. if self.settled==round(.5/self.dt) else 0.)
        return self.torch.tensor([reward],device=self.device)

    def save_task(self):
        if self.cloth_positions:
            np.savez_compressed(self.args.run_root/'cloth_states.npz',
                step=np.array(self.cloth_steps),time=np.array(self.cloth_steps)*self.dt,
                positions=np.array(self.cloth_positions))
        write(self.args.run_root/'cloth_skill_result.json',dict(pass_records=self.pass_records,
            actual_repeated_passes=len(self.pass_records),physical_error=self.physical_error,
            failure_sample=self.failure_sample,
            guard=self.guard.report(),no_traversability_model=True,
            outcome='TECHNICAL_FAILURE' if self.physical_error else 'PASSAGE_EVIDENCE' if self.pass_records else 'TASK_NOT_COMPLETED',
            opening_motion='Original FALCON residual actor, single stationary task reference; no material-specific opening trajectory'))
