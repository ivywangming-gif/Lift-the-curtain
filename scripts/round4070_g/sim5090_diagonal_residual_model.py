"""Minimal shared mirrored task-reference residual; frozen FALCON underneath.

One bounded action is sampled at visible contact planning and held for the
trajectory. This is episodic/contextual PPO, not a new whole-body controller.
There is no original FALCON optimizer/critic restoration claim.
"""
import numpy as np
import torch
from torch import nn

CONTEXT_DIM=31
ACTION_DIM=7
ACTION_NAMES=['inward_contact_offset','contact_depth','sweep_lateral','palm_yaw','sweep_forward_support','release_progress','body_tangent_correction']
ACTION_BOUNDS=[.05,.015,.10,np.deg2rad(20),.015,.20,.04]

class TaskResidual(nn.Module):
    def __init__(self):
        super().__init__();self.actor=nn.Sequential(nn.Linear(CONTEXT_DIM,64),nn.Tanh(),nn.Linear(64,64),nn.Tanh(),nn.Linear(64,ACTION_DIM));self.critic=nn.Sequential(nn.Linear(CONTEXT_DIM,64),nn.Tanh(),nn.Linear(64,1));self.log_std=nn.Parameter(torch.full((ACTION_DIM,),-.9))
        nn.init.zeros_(self.actor[-1].weight);nn.init.zeros_(self.actor[-1].bias)
    def distribution(self,x):return torch.distributions.Normal(self.actor(x),self.log_std.exp().clamp(.15,.65))

def legal_context(e,hand,point,normal,vertices):
    from lift_curtain.control.falcon_contract import OFFICIAL_POLICY_JOINT_ORDER as N
    sign=1 if hand==0 else -1;qs=dict(zip(e.robot.joint_names,e.robot.data.joint_pos[0].cpu().numpy()));tt=e.kinematics.pose(('left'if hand==0 else'right')+'_rubber_hand',qs);tip=tt[:3,3]+tt[:3,:3]@e.tip_offsets[hand].cpu().numpy()
    values,axes=np.linalg.eigh(np.cov(np.asarray(vertices).T));palm=tt[:3,:3]@axes[:,np.argmin(values)]
    if palm@(-normal)<0:palm=-palm
    ownheight=-min(e.kinematics.pose(s+'_ankle_roll_link',qs)[2,3]for s in ['left','right'])
    edge=e.guidance.live;width=float(edge.width_m)if edge is not None and edge.valid and edge.width_m is not None else 0.
    q=np.array([qs[n]for n in N[15+7*hand:22+7*hand]]);ref=e.upper[0,7*hand:7*hand+7].cpu().numpy();mirror=np.array([1,sign,sign,1,sign,1,sign]);gravity=e.robot.data.projected_gravity_b[0].cpu().numpy();velocity=np.r_[e.filtered_velocity]
    context=np.r_[float((tip-point)@normal),width,ownheight,np.asarray(point)*[1,sign,1],tip*[1,sign,1],gravity*[1,sign,1],q*mirror/3.,(ref-q)*mirror/.3,velocity[:2]*[1,sign]/.3,palm*[1,sign,1]]
    if context.shape!=(CONTEXT_DIM,)or not np.isfinite(context).all():raise ValueError('INVALID_LEGAL_TASK_RESIDUAL_CONTEXT')
    return np.clip(context,-5,5).astype(np.float32)

def select(e,hand,point,normal,vertices):
    from pathlib import Path
    from run_sim5090_v1 import sha,write
    spec=e.protocol['diagonal_task_residual_v48'];path=Path(spec['checkpoint'])
    if sha(path)!=spec['sha256']:raise ValueError('TASK_RESIDUAL_CHECKPOINT_HASH_CHANGED')
    state=torch.load(path,map_location='cpu',weights_only=False)
    if state['schema']!='SIM5090_DIAGONAL_TASK_REFERENCE_PPO_V48':raise ValueError('INVALID_TASK_REFERENCE_CHECKPOINT')
    if state['context_dim']!=CONTEXT_DIM or state['action_names']!=ACTION_NAMES or not np.allclose(state['physical_delta_bounds'],ACTION_BOUNDS):raise ValueError('TASK_REFERENCE_CHECKPOINT_CONTRACT_CHANGED')
    if state['frozen_onnx_sha256']!=sha(__import__('run_sim5090_v1').ROOT/'external_inputs/falcon/g1_29dof.onnx'):raise ValueError('FROZEN_FALCON_CHANGED')
    model=TaskResidual();model.load_state_dict(state['model']);model.eval();x=legal_context(e,hand,point,normal,vertices)
    with torch.no_grad():
        dist=model.distribution(torch.tensor(x)[None]);torch.manual_seed(int(spec['sample_seed']));latent=dist.mean if spec['deterministic']else dist.sample();log_prob=float(dist.log_prob(latent).sum());value=float(model.critic(torch.tensor(x)[None]).item())
    bounded=torch.tanh(latent[0]).numpy();record=dict(schema='SIM5090_TASK_RESIDUAL_ACTUAL_ACTION_V48',checkpoint=str(path),checkpoint_sha256=spec['sha256'],checkpoint_update=state['update'],context=x.tolist(),context_source='Current RGBD plane/width, encoder FK/q/q_cmd, IMU gravity, own foot odometry ONLY',latent_action=latent[0].tolist(),bounded_action=bounded.tolist(),action_names=ACTION_NAMES,physical_delta_bounds=ACTION_BOUNDS,old_log_prob=log_prob,old_value=value,deterministic=spec['deterministic'],hand='left'if hand==0 else'right',sample_seed=spec['sample_seed'],original_FALCON_unchanged=True,model_kind='Shared mirrored contextual PPO task-reference residual; one action per contact trajectory',no_original_optimizer_restored=True)
    write(e.args.run_root/'task_residual_action.json',record);return bounded
