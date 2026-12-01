"""Opt-in upper-residual pilot for the observed V33 surface-norm failure.

No cloth, new architecture or lower-actor update. The declared forward command
is .22m/s, binary walk, with the existing chest40cm reference. Privileged native
surface measurements are reward/protection only. Single environment until the
legacy parallel early-substep termination has a separate verified repair.
"""
from sim5090_falcon_normal_gait import NormalGaitSkills
from sim5090_falcon_foundation import FoundationSkills
from run_sim5090_v1 import write


class ProtectedGaitSkills(NormalGaitSkills):
    def initialize_task(self,stage):
        super().initialize_task(stage)
        if self.n!=1:raise ValueError('PROTECTED_GAIT_SINGLE_ENV_TIME_ALIGNMENT_ONLY')
        self.norm_peak=self.torch.zeros((self.n,2),device=self.device)
        self.forward_peak=self.norm_peak.clone()
        self.protected_events=[]
        self.previous_moving=self.torch.zeros(self.n,device=self.device,dtype=self.torch.bool)
        write(self.args.run_root/'protected_gait_contract.json',dict(
            actor_input='Original575D own proprioception/command history',
            lower_actor='Frozen original bitwise; upper residual only in pilot',
            command_speed_mps=.22,binary_walk=True,standing_height=.77,walking_height=.75,
            stationary_x_cap_mps=.20,moving_additional_forward_cap_mps=.20,
            absolute_surface_norm_cap_mps=.50,other_native_guards_unchanged=True,
            no_cloth=True,no_traversability_model=True,
            single_environment_reason='Do not train surviving parallel envs with shortened substeps and fixed20ms age increments',
            original_optimizer_restored=False,training_does_not_certify_passage=True))

    def commands(self):
        if not hasattr(self,'norm_peak'):return super().commands()
        torch=self.torch;t=self.age.float()*.02
        moving=(t>=25)&(t<35)
        tapping=(t>=24)&(t<25)
        braking=(t>=35)&(t<36)
        command=torch.zeros((self.n,3),device=self.device)
        command[:,0]=.22*moving
        self.command=command;self.last_command=command.clone()
        self.walk=(moving|tapping|braking).float()
        self.heights[:]=torch.where(t<14,.77,.75)
        self.goal_y=torch.zeros(self.n,device=self.device)
        new_stop=~moving & self.previous_moving
        self.stop_anchor[new_stop]=self.robot.data.root_pos_w[new_stop,:2]
        self.previous_moving=moving.clone()
        self.upper+=(self.reference_bank[1][None]-self.upper).clamp(-.003,.003)
        self.reference_velocity_local[:]=0
        self.surface_peak[:]=0;self.norm_peak[:]=0;self.forward_peak[:]=0
        return command

    def task_safety(self):
        if not hasattr(self,'norm_peak'):return None
        from isaaclab.utils.math import quat_apply
        torch=self.torch;d=self.robot.data;root=d.root_link_state_w
        failed=torch.zeros(self.n,dtype=torch.bool,device=self.device)
        walking=self.walk>.5
        for h,body in enumerate(self.hands):
            v=self.surface_vertices[h]
            offset=quat_apply(d.body_link_quat_w[:,body,None].expand(-1,len(v),-1),v[None].expand(self.n,-1,-1))
            point=d.body_link_pos_w[:,body,None]+offset
            velocity=d.body_link_lin_vel_w[:,body,None]+torch.cross(d.body_link_ang_vel_w[:,body,None].expand_as(offset),offset,dim=-1)
            coherent=root[:,None,7:10]+torch.cross(root[:,None,10:13].expand_as(point),point-root[:,None,:3],dim=-1)
            relative=velocity-coherent
            x=torch.where(walking,relative[:,:,0].max(-1).values,velocity[:,:,0].abs().max(-1).values)
            norm=velocity.norm(dim=-1).max(-1).values
            self.forward_peak[:,h]=torch.maximum(self.forward_peak[:,h],x.clamp(min=0))
            self.norm_peak[:,h]=torch.maximum(self.norm_peak[:,h],norm)
            near=(point[:,:,0]-self.virtual_plane[:,None]).abs().min(-1).values<.15
            bad=near&((x>.20)|(norm>.50));failed|=bad
            if bad.any():
                self.protected_events.append(dict(step=self.elapsed+1,reason='HAND_SURFACE_NEARFIELD_SPEED_LIMIT',hand=h,
                    episode_time_s=(self.age.float()*.02).cpu().tolist(),surface_norm_mps=norm.cpu().tolist(),
                    guarded_x_mps=x.cpu().tolist(),root_link_state_audit_only=root.cpu().tolist()))
        return {'HAND_SURFACE_NEARFIELD_SPEED_LIMIT':failed} if failed.any() else None

    def task_reward(self):
        base=FoundationSkills.task_reward(self)
        if not hasattr(self,'norm_peak'):return base
        t=self.age.float()*.02;torch=self.torch;d=self.robot.data
        # Penalize only excess surface motion, not all intended locomotion.
        # The lower actor remains frozen and base velocity reward is retained.
        excess=((self.norm_peak-.38).clamp(min=0)/.12).square().mean(-1).clamp(max=6)
        forward=((self.forward_peak-.15).clamp(min=0)/.05).square().mean(-1).clamp(max=6)
        stopped=(t>=36)
        displacement=(d.root_pos_w[:,:2]-self.stop_anchor).norm(dim=-1)
        stop_cost=((displacement-.05).clamp(min=0)/.10).square().clamp(max=4)*stopped
        rotation=.01*d.body_link_ang_vel_w[:,self.hands].square().sum(-1).mean(-1)
        cost=3*excess+forward+stop_cost+rotation
        self.last_upper_reward=base-cost
        return base-cost

    def save_task(self):
        super().save_task()
        write(self.args.run_root/'protected_gait_events.json',dict(events=self.protected_events,
            no_relaxed_caps=True,no_cloth_passage_claim=True))
