"""Targeted existing-FALCON gait adaptation, separate from traversability.

The unchanged two actors see their original 575D command/proprioception history.
True body state is reward/evaluation only. No cloth and no material classifier.
"""
import numpy as np
from sim5090_falcon_foundation import FoundationSkills
from run_sim5090_v1 import read,write,sha


class NormalGaitSkills(FoundationSkills):
    def initialize_task(self,stage):
        super().initialize_task(stage)
        from isaaclab.utils.math import quat_apply
        self.curriculum=read(self.args.normal_gait_config)
        self.bank_indices[:]=1
        self.reference_local[:]=self.expected_bank[1]
        self.stop_anchor=self.robot.data.root_pos_w[:,:2].clone()
        self.previous_stop=self.torch.ones(self.n,device=self.device,dtype=self.torch.bool)
        self.surface_peak=self.torch.zeros((self.n,2),device=self.device)
        self.gait_rows=[]
        self.surface_failure_events=[]
        lib=read(self.curriculum['native_library'])
        self.surface_vertices=[self.torch.tensor(next(p['vertices_body_m'] for p in lib['parts'] if p['body_name']==s+'_rubber_hand'),device=self.device,dtype=self.upper.dtype) for s in ('left','right')]
        self.virtual_plane=self.origins[:,0]+self.curriculum['evaluation_virtual_plane_from_initial_root_m']
        write(self.args.run_root/'normal_gait_contract.json',dict(config_sha256=sha(self.args.normal_gait_config),
            original_actors=True,new_intermediate_policy=False,actor_input_dim=575,
            original_optimizer_restored=False,actor_initialization='Frozen original ONNX, or explicitly saved checkpoint of this curriculum',
            reward_privilege='Native root and hand surface velocities in reward/evaluation only',
            evaluation_plane='Empty-scene speed assay; not obstacle interaction or a traversability label',
            strict_surface_guard_in_evaluation=True,strict_surface_guard_in_training=True,
            training_scene='Empty, unchanged motor/ground/contact/stability guards; per-environment virtual-plane hand surface termination',
            no_traversability_model=True))

    def commands(self):
        if not hasattr(self,'curriculum'):return super().commands()
        torch=self.torch;t=self.age.float()*.02;c=self.curriculum
        moving=((t>=11)&(t<16))|((t>=21)&(t<26))
        tapping=((t>=10)&(t<11))|((t>=20)&(t<21))
        braking=((t>=16)&(t<16.5))|((t>=26)&(t<26.5))
        speed=torch.where(t<20,c['free_speed_mps'],c['near_speed_mps'])
        # Direction is an explicit task command, not privileged goal geometry.
        direction=self.curriculum['direction_body_xy']
        command=torch.zeros((self.n,3),device=self.device)
        command[:,0]=speed*direction[0]*moving;command[:,1]=speed*direction[1]*moving
        self.command=command;self.last_command=command.clone()
        self.walk=(moving|tapping|braking).float();self.heights[:]=.75
        self.goal_y=torch.zeros(self.n,device=self.device)
        stopped=~moving;new_stop=stopped&~self.previous_stop
        self.stop_anchor[new_stop]=self.robot.data.root_pos_w[new_stop,:2]
        self.previous_stop=stopped.clone()
        desired=self.reference_bank[1]
        self.upper+=(desired[None]-self.upper).clamp(-.003,.003)
        self.reference_velocity_local[:]=0
        self.surface_peak[:]=0
        return command

    def record_physics_sample(self):
        super().record_physics_sample()
        if not hasattr(self,'curriculum'):return
        from isaaclab.utils.math import quat_apply
        d=self.robot.data;torch=self.torch;peak=[]
        for h,body in enumerate(self.hands):
            vertices=self.surface_vertices[h];offset=quat_apply(d.body_link_quat_w[:,body,None].expand(-1,len(vertices),-1),vertices[None].expand(self.n,-1,-1))
            vel=d.body_link_lin_vel_w[:,body,None]+torch.cross(d.body_link_ang_vel_w[:,body,None].expand_as(offset),offset,dim=-1)
            peak.append(vel[:,:,0].abs().max(-1).values)
        self.surface_peak=torch.maximum(self.surface_peak,torch.stack(peak,-1))
        if self.elapsed%20==0:
            self.gait_rows.append(dict(step=self.elapsed,time_s=self.elapsed*self.dt,
                episode_time_s=(self.age.float()*.02).cpu().tolist(),
                surface_peak_abs_x_mps=self.surface_peak.cpu().tolist(),
                root=d.root_state_w.cpu().tolist(),command=self.command.cpu().tolist(),
                stop_anchor_audit_only=self.stop_anchor.cpu().tolist()))

    def task_reward(self):
        base=super().task_reward()
        if not hasattr(self,'curriculum'):return base
        torch=self.torch;d=self.robot.data;t=self.age.float()*.02
        # Do not penalize intended free-space movement at0.25m/s. The lower
        #0.16m/s command is explicitly being learned, not called in-distribution.
        near=(t>=21)&(t<26)
        allowed=torch.where(near,.15,.33)
        excess=(self.surface_peak-allowed[:,None]).clamp(min=0)
        hand_cost=4*(excess/.10).square().mean(-1).clamp(max=5)
        stopped=(self.walk<.5)&(t>10)
        displacement=(d.root_pos_w[:,:2]-self.stop_anchor).norm(dim=-1)
        stop_cost=2*((displacement-.04).clamp(min=0)/.10).square().clamp(max=4)*stopped
        rotation_cost=.02*d.body_link_ang_vel_w[:,self.hands].square().sum(-1).mean(-1)
        cost=hand_cost+stop_cost+rotation_cost
        # Share the same physical cost between the existing actor advantages.
        self.last_upper_reward=base-.5*cost
        return base-cost

    def task_safety(self):
        if not hasattr(self,'curriculum'):return None
        # The original .20/.50 surface caps apply in training and evaluation;
        # a violated rollout is terminated before any additional substep.
        from isaaclab.utils.math import quat_apply
        d=self.robot.data;torch=self.torch
        failed=torch.zeros(self.n,dtype=torch.bool,device=self.device)
        for h,body in enumerate(self.hands):
            v=self.surface_vertices[h];offset=quat_apply(d.body_link_quat_w[:,body,None].expand(-1,len(v),-1),v[None].expand(self.n,-1,-1))
            point=d.body_link_pos_w[:,body,None]+offset
            velocity=d.body_link_lin_vel_w[:,body,None]+torch.cross(d.body_link_ang_vel_w[:,body,None].expand_as(offset),offset,dim=-1)
            near=(point[:,:,0]-self.virtual_plane[:,None]).abs().min(-1).values<.15
            bad=near&((velocity[:,:,0].abs().max(-1).values>.20)|(velocity.norm(dim=-1).max(-1).values>.50))
            if bad.any():
                event=dict(step=self.elapsed+1,
                    reason='HAND_SURFACE_NEARFIELD_SPEED_LIMIT',phase='training' if self.args.mode=='train' else 'evaluation',
                    hand=h,environments=torch.nonzero(bad).flatten().cpu().tolist(),
                    root_audit_only=d.root_state_w.cpu().tolist(),velocity_audit_only=velocity.cpu().tolist())
                self.surface_failure_events.append(event)
                write(self.args.run_root/'normal_gait_surface_failure.json',event)
                write(self.args.run_root/'normal_gait_surface_failure_events.json',self.surface_failure_events)
                failed |= bad
        return {'HAND_SURFACE_NEARFIELD_SPEED_LIMIT':failed} if failed.any() else None

    def save_task(self):
        super().save_task()
        write(self.args.run_root/'normal_gait_measurements.json',dict(rows=self.gait_rows,
            no_traversability_model=True,not_a_cloth_passage_test=True,
            training_completion_is_not_skill_acceptance=True))
