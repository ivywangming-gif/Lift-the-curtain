"""Native Stage-1 curriculum on the existing FALCON two-actor interface.

No hidden scene state enters the actor. Reference positions are proprioceptive
FK targets; external force truth is reward/evaluation only. World-frame wrench
semantics and link-centroid references are explicit, unlike legacy local forces.
"""
from pathlib import Path
import json
import xml.etree.ElementTree as ET
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.optimize import least_squares
from sim5090_falcon_skills import NativeSkills
from run_sim5090_v1 import ROOT, read, write, sha
from lift_curtain.control.falcon_contract import OFFICIAL_POLICY_JOINT_ORDER, JOINT_POS_LOWER, JOINT_POS_UPPER


class ArmKinematics:
    def __init__(self, urdf):
        tree=ET.parse(urdf);self.joints={j.find('child').get('link'):j for j in tree.findall('joint')}
    def pose(self, link, q):
        chain=[]
        while link in self.joints:
            j=self.joints[link];chain.append(j);link=j.find('parent').get('link')
        transform=np.eye(4)
        for j in reversed(chain):
            origin=j.find('origin'); xyz=np.fromstring(origin.get('xyz','0 0 0'),sep=' ') if origin is not None else np.zeros(3)
            rpy=np.fromstring(origin.get('rpy','0 0 0'),sep=' ') if origin is not None else np.zeros(3)
            t=np.eye(4);t[:3,:3]=Rotation.from_euler('xyz',rpy).as_matrix();t[:3,3]=xyz;transform=transform@t
            if j.get('type')!='fixed':
                axis=np.fromstring(j.find('axis').get('xyz'),sep=' ');t=np.eye(4);t[:3,:3]=Rotation.from_rotvec(axis*q.get(j.get('name'),0.)).as_matrix();transform=transform@t
        return transform


def make_bank(path,varied=False):
    urdf=Path('/home/ivy/robotics/FALCON-original/humanoidverse/data/robots/g1/g1_29dof_fakehand.urdf')
    library=ROOT/'outputs/round4070_comprehensive_traversability/sim5090_v2/native_calibration01/native_collision_library_5090.json'
    kin=ArmKinematics(urdf);lib=read(library);offsets=[]
    for side in ('left','right'):
        p=next(p for p in lib['parts'] if p['body_name']==side+'_rubber_hand')
        offsets.append(np.asarray(p['vertices_body_m']).mean(0))
    rows=[]
    targets=[(gap,.40,.37) for gap in (.30,.40,.50)]
    if varied:
        targets.extend((gap,x,z) for gap in (.30,.40,.50) for x in (.37,.43) for z in (.34,.40))
    for gap,forward,vertical in targets:
        uppers=[];actual=[]
        for h,side in enumerate(('left','right')):
            names=list(OFFICIAL_POLICY_JOINT_ORDER[15+7*h:22+7*h]);target=np.array([forward, (1 if h==0 else -1)*gap/2,vertical])
            def fk(q):
                t=kin.pose(side+'_rubber_hand',dict(zip(names,q)));return t[:3,3]+t[:3,:3]@offsets[h]
            start=np.array([-1.,.20 if h==0 else -.20,0.,.4,0.,0.,0.])
            def error(q):return np.r_[10*(fk(q)-target),.025*(q-start)]
            low=JOINT_POS_LOWER[15+7*h:22+7*h]+.03;high=JOINT_POS_UPPER[15+7*h:22+7*h]-.03
            # Keep useful elbow reserve; this is a target feasibility bound,
            # not a change to actual motor safety limits.
            low=low.copy();low[3]=.15
            fit=least_squares(error,start,bounds=(low,high),max_nfev=200)
            uppers.extend(fit.x);actual.append(fk(fit.x).tolist())
        rows.append(dict(requested_gap_m=gap,forward_m=forward,vertical_m=vertical,upper_reference=uppers,expected_palm_centroid_root_m=actual,
            fitted_gap_m=float(actual[0][1]-actual[1][1]),maximum_target_error_m=float(max(np.linalg.norm(np.array(actual[h])-np.array([forward,(1 if h==0 else -1)*gap/2,vertical])) for h in range(2)))))
    result=dict(schema='SIM5090_FOUNDATION_REFERENCE_BANK_V1',urdf=str(urdf),urdf_sha256=sha(urdf),native_library_sha256=sha(library),palm_reference='Fixed centroid of native convex vertices in rubber-hand link frame; not AABB front',palm_offsets= [o.tolist() for o in offsets],references=rows,reference_is='Robot proprioceptive FK only, not scene truth',physical_feasibility_not_certified=True)
    write(path,result);return result


class FoundationSkills(NativeSkills):
    def build_task(self,stage):
        self.bank=read(self.args.foundation_bank)
        self.raw=[];self.raw_chunks=[];self.policy_rows=[];self.bank_indices=None;self.raw_part=0
        self.force_current=None;self.max_fk_error=0.;self.curriculum_progress=0.
        self.record_dir=self.args.run_root/'proprio_200hz';self.record_dir.mkdir()
    def initialize_task(self,stage):
        torch=self.torch
        self.centroid_offset=torch.tensor(self.bank['palm_offsets'],device=self.device,dtype=torch.float32)
        self.bank_indices=torch.arange(self.n,device=self.device)%3
        self.reference_bank=torch.tensor([r['upper_reference'] for r in self.bank['references']],device=self.device)
        self.expected_bank=torch.tensor([r['expected_palm_centroid_root_m'] for r in self.bank['references']],device=self.device)
        self.reference_local=self.expected_bank[self.bank_indices].clone()
        self.reference_velocity_local=torch.zeros_like(self.reference_local)
        rng=np.random.default_rng(self.args.seed)
        self.target_sequences=torch.tensor(rng.integers(3,len(self.reference_bank),size=(self.n,16)),device=self.device) if len(self.reference_bank)>3 else None
        self.goal_offsets=torch.tensor(rng.uniform(.15,.23,self.n),device=self.device,dtype=torch.float32)
        self.previous_centroid_velocity=torch.zeros((self.n,2,3),device=self.device)
        self.previous_reward_target=self.target.clone()
        self.nominal_goal=self.origins[:,:2].clone();self.goal_error=torch.zeros((self.n,2),device=self.device)
        self.force_history=torch.zeros((self.n,2,3),device=self.device)
        self.actor_reward_groups=torch.zeros((self.n,2),device=self.device)
        self.last_reward_terms={}
        write(self.args.run_root/'foundation_contract.json',dict(reference_bank_sha256=sha(self.args.foundation_bank),
            force_frame='World',force_profiles='zero,light_both,symmetric,left_strong,right_strong,transient_release',
            force_truth_in_actor=False,policy_hz=50,upper_policy_hz=50,lower_policy_hz=50,physics_hz=1/self.dt,
            stage1='Original FALCON actors jointly trainable unless explicitly freeze_lower',
            nominal_hand_reference='Centroid in yaw-aligned root frame; expected world velocity includes base translation and yaw',
            raw_proprioception='200Hz unfiltered chunked NPZ, actual actions/commands and physical timestamps',
            old_reference=self.args.foundation_old_reference))
    def centroids(self):
        from isaaclab.utils.math import quat_apply
        d=self.robot.data;rotated=quat_apply(d.body_link_quat_w[:,self.hands],self.centroid_offset[None].expand(self.n,-1,-1))
        position=d.body_link_pos_w[:,self.hands]+rotated
        velocity=d.body_link_lin_vel_w[:,self.hands]+self.torch.cross(d.body_link_ang_vel_w[:,self.hands],rotated,dim=-1)
        return position,velocity
    def commands(self):
        if self.bank_indices is None:
            return super().commands()
        torch=self.torch;t=self.age.float()*.02;data=self.robot.data
        desired=self.reference_bank[self.bank_indices].clone()
        old_reference=self.reference_local.clone()
        if self.args.foundation_level>=2 and self.target_sequences is not None:
            phase=((t-10)/8).clamp(min=0);index=phase.long().clamp(max=14)
            # Smooth bounded target interpolation, independently seeded for
            # held-out evaluation. No force truth enters the reference.
            blend=(phase-index).clamp(0,1);blend=blend.square()*(3-2*blend)
            env=torch.arange(self.n,device=self.device)
            current_index=self.target_sequences[env,index];next_index=self.target_sequences[env,index+1]
            desired=(1-blend[:,None])*self.reference_bank[current_index]+blend[:,None]*self.reference_bank[next_index]
            self.reference_local=(1-blend[:,None,None])*self.expected_bank[current_index]+blend[:,None,None]*self.expected_bank[next_index]
        self.reference_velocity_local=(self.reference_local-old_reference)/.02
        self.reference_velocity_local[t<10]=0
        if self.args.foundation_old_reference:
            desired[:]=0;desired[:,0]=self.pitches;desired[:,7]=self.pitches
            desired[:,1]=.22;desired[:,8]=-.22;desired[:,3]=.4;desired[:,10]=.4
        self.upper+=(desired-self.upper).clamp(-.003,.003)
        q=data.root_quat_w;yaw=torch.atan2(2*(q[:,0]*q[:,3]+q[:,1]*q[:,2]),1-2*(q[:,2]**2+q[:,3]**2))
        vel=torch.zeros((self.n,3),device=self.device)
        if self.args.foundation_level>=1:
            vel[:,0]=torch.where((t>=12)&(t<20),.08,0.)
            vel[:,0]=torch.where((t>=23)&(t<29),-.06,vel[:,0])
            sign=torch.where(torch.arange(self.n,device=self.device)%2==0,1.,-1.)
            lateral=(t>=32)&(t<self.args.episode_s-4)
            new=lateral & ~self.lateral_started
            self.lateral_start_x[new]=data.root_pos_w[new,0]
            self.lateral_started|=lateral
            lateral_distance=self.goal_offsets if self.args.foundation_level>=2 else torch.full((self.n,),.20,device=self.device)
            target_y=self.origins[:,1]+sign*lateral_distance
            self.goal_error=torch.stack((self.lateral_start_x-data.root_pos_w[:,0],target_y-data.root_pos_w[:,1]),-1)
            self.goal_integral+=torch.where(lateral[:,None],self.goal_error*.02,0.);self.goal_integral.clamp_(-.25,.25)
            self.goal_reached &= self.goal_error.abs().max(-1).values<=.05
            self.goal_reached |= lateral & (self.goal_error.abs().max(-1).values<=.025)
            self.goal_integral[self.goal_reached]=0
            world=(.8*self.goal_error+.25*self.goal_integral).clamp(-.08,.08)
            world[self.goal_reached]=0
            vel[:,:2]=torch.where(lateral[:,None],world,vel[:,:2]);self.goal_y=sign*lateral_distance
        else:self.goal_y=torch.zeros(self.n,device=self.device)
        vx,vy=vel[:,0].clone(),vel[:,1].clone()
        vel[:,0]=torch.cos(yaw)*vx+torch.sin(yaw)*vy;vel[:,1]=-torch.sin(yaw)*vx+torch.cos(yaw)*vy
        moving=vel[:,:2].norm(dim=-1)>.001
        vel[:,2]=torch.where(moving & (yaw.abs()>.05),(-yaw*.5).clamp(-.12,.12),0.)
        vel[:,:2]*=self.args.command_speed_scale
        self.command=self.last_command+(vel-self.last_command).clamp(-.004,.004)
        self.last_command=self.command.clone();self.walk=(self.command.norm(dim=-1)>.001).float()
        return self.command
    def external_forces(self):
        torch=self.torch
        if self.bank_indices is None:return super().external_forces()
        force=torch.zeros((self.n,2,3),device=self.device)
        if self.args.foundation_level>=3:
            t=self.age.float()*.02;profile=(torch.arange(self.n,device=self.device)+self.args.force_profile_offset)%6
            # Same direction profiles paired across actors. Initial modest range;
            # torque-aware cap considers combined left+right Jacobian loads.
            ramp=((t-14)/1.).clamp(0,1)*((25-t)/1.).clamp(0,1)
            pulse=((t>=18)&(t<19)).float()
            maxforce=self.args.perturbation_n
            for h in range(2):
                scale=torch.where(profile==0,0.,torch.where(profile==1,.25,torch.where(profile==2,.65,
                    torch.where(profile==(3 if h==0 else 4),1.,torch.where(profile==5,1.,.15)))))
                amplitude=maxforce*scale*torch.where(profile==5,pulse,ramp)
                force[:,h,0]=-amplitude
                force[:,h,1]=amplitude*.15*(1 if h==0 else -1)
                force[:,h,2]=-amplitude*.20
            jac=self.robot.root_physx_view.get_jacobians()[:,self.hands,:3,6:]
            # Jacobian and native wrench are at the body COM. Original torque
            # limit-aware curriculum idea; combined load bounded conservatively.
            load=self.torch.einsum('nhij,nhi->nj',jac,force).abs()
            current=self.robot.data.applied_torque.abs()
            limits=self.elim[self.torch.tensor(self.to_isaac,device=self.device)]
            reserve=(.65*limits[None]-current).clamp(min=0)
            ratio=(reserve/(load+1.e-6)).amin(-1).clamp(0,1)
            force*=ratio[:,None,None]
        self.force_current=force.clone()
        return force,True
    def record_physics_sample(self):
        if self.bank_indices is None:return
        torch=self.torch;d=self.robot.data;pos,vel=self.centroids()
        if self.args.record_200hz:
            row=dict(step=np.int64(self.elapsed),time=np.float64(self.elapsed*self.dt),episode_time=self.age.detach().cpu().numpy().copy()*.02,
                root=d.root_state_w.detach().cpu().numpy().copy(),q=d.joint_pos.detach().cpu().numpy().copy(),qdot=d.joint_vel.detach().cpu().numpy().copy(),
                q_cmd=self.target[:,self.to_isaac].detach().cpu().numpy().copy(),effort=d.applied_torque.detach().cpu().numpy().copy(),
                palm=pos.detach().cpu().numpy().copy(),palm_velocity=vel.detach().cpu().numpy().copy(),
                imu_ang_vel=d.root_ang_vel_b.detach().cpu().numpy().copy(),gravity=d.projected_gravity_b.detach().cpu().numpy().copy(),
                torso_quat=d.body_link_quat_w[:,self.torso].detach().cpu().numpy().copy(),
                base_command=self.command.detach().cpu().numpy().copy(),upper_ref=self.upper.detach().cpu().numpy().copy(),
                action=self.previous_action.detach().cpu().numpy().copy(),force_truth=self.force_current.detach().cpu().numpy().copy(),
                reference_local=self.reference_local.detach().cpu().numpy().copy(),profile=((torch.arange(self.n,device=self.device)+self.args.force_profile_offset)%6).cpu().numpy(),
                reference_velocity_local=self.reference_velocity_local.detach().cpu().numpy().copy(),
                bank_index=self.bank_indices.cpu().numpy(),policy_update=np.int64((self.elapsed-1)//self.decimation))
            self.raw.append(row)
            if len(self.raw)>=400:self.flush_raw()
    def flush_raw(self):
        if not self.raw:return
        path=self.record_dir/f'chunk_{self.raw_part:05d}.npz';tmp=path.with_suffix('.tmp')
        with tmp.open('wb') as handle:np.savez_compressed(handle,**{k:np.stack([r[k] for r in self.raw]) for k in self.raw[0]})
        tmp.replace(path);self.raw_chunks.append(dict(path=str(path),samples=len(self.raw),sha256=sha(path)))
        self.raw=[];self.raw_part+=1
        write(self.record_dir/'index.json',dict(physics_hz=1/self.dt,policy_hz=50,chunks=self.raw_chunks,unfiltered=True))
    def task_reward(self):
        if self.bank_indices is None:return super().task_reward()
        torch=self.torch;d=self.robot.data;pos,vel=self.centroids();q=d.root_quat_w
        yaw=torch.atan2(2*(q[:,0]*q[:,3]+q[:,1]*q[:,2]),1-2*(q[:,2]**2+q[:,3]**2));c,s=torch.cos(yaw),torch.sin(yaw)
        local=pos-d.root_pos_w[:,None]
        x=c[:,None]*local[:,:,0]+s[:,None]*local[:,:,1];y=-s[:,None]*local[:,:,0]+c[:,None]*local[:,:,1]
        current=torch.stack((x,y,local[:,:,2]),-1)
        error=(current-self.reference_local).square().sum(-1)
        # Follow intended body translation/yaw; penalize only excess motion,
        # not every world hand movement. No filtering of recorded observations.
        expected=d.root_lin_vel_w[:,None,:]+torch.cross(torch.stack((yaw*0,yaw*0,d.root_ang_vel_w[:,2]),-1)[:,None].expand(-1,2,-1),local,dim=-1)
        rv=self.reference_velocity_local
        expected+=torch.stack((c[:,None]*rv[:,:,0]-s[:,None]*rv[:,:,1],s[:,None]*rv[:,:,0]+c[:,None]*rv[:,:,1],rv[:,:,2]),-1)
        unwanted=vel-expected
        gap=(y[:,0]-y[:,1]-self.reference_local[:,0,1]+self.reference_local[:,1,1]).square()
        target_rate=(self.target-self.previous_reward_target)/.02
        self.previous_reward_target=self.target.clone()
        height=(d.root_pos_w[:,2]-self.heights).square()
        reward=4*torch.exp(-error.mean(-1)/.0036)+2*torch.exp(-gap/.0025)+4*torch.exp(-height/.0016)
        reward-=.6*unwanted.square().sum(-1).mean(-1)+.002*target_rate.square().mean(-1)
        if self.args.foundation_level>=1:
            reward+=2*torch.exp(-self.goal_error.square().sum(-1)/.01)*(self.age.float()*.02>=32)
        # Initial transition is not held to final reach geometry instantly.
        reward*=torch.clamp(self.age.float()*.02/10,0,1)
        self.last_upper_reward=reward
        return reward
    def step(self,action,training=False):
        result=super().step(action,training)
        reward,done,bad,reasons=result
        # Separate lower/upper task advantages follow original FALCON's
        # joint two-actor training idea, not a new intermediate controller.
        # Actual privileged disturbance is excluded from both actors.
        self.actor_reward_groups=self.torch.stack((reward-self.last_upper_reward,self.last_upper_reward-20*bad.float()),-1)
        return result
    def save_task(self):
        self.flush_raw()
        write(self.args.run_root/'foundation_result.json',dict(stage1_passed=False,
            independent_metrics_required=True,no_traversability_model=True,raw_index=str(self.record_dir/'index.json'),
            interpretation='Physics completion and PPO reward do not certify foundation skills'))
