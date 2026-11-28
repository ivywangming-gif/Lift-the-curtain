"""Causal reference-outcome models. No simulation or navigation control here.

Raw legal observations enter the model; reflection precedes Train-only scaling.
R1 is the versioned M1 shared-arm structure, R2-M/P toggle just their modules.
Joint-state order BB, PB, BP, PP. Labels refer to the full reference exploration,
not to unexecuted early-stop branch outcomes.
"""
import math
import torch
from torch import nn
import torch.nn.functional as F


def reflection_signs(names, groups):
    """Right -> left sagittal coordinates for official G1 local joint axes.

    Polar vectors reflect Y; axial joint rotations reflect X/Z (roll/yaw).
    Verified against the pinned fakehand URDF, not inferred from joint limits.
    Body stays in the original physical frame. Side identity is supplied later.
    """
    out = []
    for name, group in zip(names, groups):
        flip = group == 'right' and (('/right_' in name and
            any(v in name for v in ('_roll_joint', '_yaw_joint')))
            or (name.startswith('right/') and name.endswith('/y')))
        out.append(-1. if flip else 1.)
    return torch.tensor(out)


def canonicalize(x, names, groups):
    return x * reflection_signs(names, groups).to(x)


def joint_probabilities(logits):
    p = logits.softmax(-1)
    return torch.stack((p[...,1]+p[...,3], p[...,2]+p[...,3], 1-p[...,0]), -1)


def marginal_loss(logits, sides, mask=None):
    """Known side labels only; -1 is UNKNOWN, never a negative label."""
    states = logits.new_tensor(((0,0),(1,0),(0,1),(1,1)))
    known = sides >= 0
    consistent = ((states == sides.unsqueeze(-2)) | ~known.unsqueeze(-2)).all(-1)
    loss = -torch.logsumexp(logits.log_softmax(-1).masked_fill(~consistent, -torch.inf), -1)
    valid = known.any(-1)
    if mask is not None: valid &= mask
    return loss[valid].mean() if valid.any() else logits.sum()*0


class CausalMemory(nn.Module):
    """Two-head attention over 20 Hz cached GRU states, plus current state.

    GRU keeps every 200 Hz input. Cache covers 32 s (640 summaries); current
    state always connects directly. Offline chunks avoid quadratic T x T memory.
    The stride/window are physical-time constants, not outcome-selected events.
    """
    def __init__(self, dim=128, heads=2, stride=10, window_steps=6400):
        super().__init__()
        self.dim,self.heads,self.stride,self.window_steps=dim,heads,stride,window_steps
        self.q=nn.Linear(dim,dim);self.k=nn.Linear(dim,dim);self.v=nn.Linear(dim,dim)
        self.fuse=nn.Sequential(nn.Linear(2*dim,dim),nn.ReLU())

    def attend(self, query, keys, valid, indices, query_indices):
        b,t,d=query.shape; h=self.heads; w=d//h
        q=self.q(query).reshape(b,t,h,w)
        k=self.k(keys).reshape(b,-1,h,w);v=self.v(keys).reshape(b,-1,h,w)
        scores=torch.einsum('bthd,bshd->bhts',q,k)/math.sqrt(w)
        causal=(indices[None,:]<=query_indices[:,None]) & (indices[None,:]>query_indices[:,None]-self.window_steps)
        allowed=causal[None,None,:,:] & valid[:,None,None,:]
        scores=scores.masked_fill(~allowed,-torch.inf)
        # Current query participates if it is not already the cached sample.
        self_k=self.k(query).reshape(b,t,h,w);self_v=self.v(query).reshape(b,t,h,w)
        self_score=(q*self_k).sum(-1).permute(0,2,1)/math.sqrt(w)
        self_score=self_score.masked_fill((query_indices%self.stride==0)[None,None,:],-torch.inf)
        weights=torch.cat((scores,self_score[...,None]),-1).softmax(-1)
        memory=torch.einsum('bhts,bshd->bthd',weights[...,:-1],v)
        memory+=weights[...,-1].permute(0,2,1)[...,None]*self_v
        return self.fuse(torch.cat((query,memory.reshape(b,t,d)),-1))

    def forward(self, h, mask):
        positions=torch.arange(h.shape[1],device=h.device)
        ids=positions[::self.stride]
        return torch.cat([self.attend(h[:,lo:lo+128],h[:,::self.stride],mask[:,::self.stride],
            ids,positions[lo:lo+128]) for lo in range(0,h.shape[1],128)],1)

    def step(self, h, state):
        index=state.get('index',0)
        cache=state.get('cache',[])
        if index%self.stride==0:cache=cache+[(index,h)]
        cache=[(i,v) for i,v in cache if i>index-self.window_steps]
        keys=torch.cat([v for _,v in cache],1)
        ids=torch.tensor([i for i,_ in cache],device=h.device)
        valid=torch.ones(keys.shape[:2],device=h.device,dtype=torch.bool)
        value=self.attend(h,keys,valid,ids,torch.tensor([index],device=h.device))
        return value,dict(index=index+1,cache=cache)


class PredictiveMemoryNetwork(nn.Module):
    def __init__(self, names, groups, mean=None, std=None, memory=False,
                 prediction=False, response_indices=(), hidden=64, fusion=128, sample_dt=.005):
        super().__init__()
        self.channels=len(names);self.use_memory=memory;self.use_prediction=prediction;self.sample_dt=sample_dt
        for group in ('left','right','body','action'):
            self.register_buffer(group+'_indices',torch.tensor([i for i,g in enumerate(groups) if g==group]))
        if len(self.left_indices)!=len(self.right_indices):raise ValueError('Unpaired arm schema')
        self.register_buffer('reflection',reflection_signs(names,groups))
        self.register_buffer('mean',torch.zeros(len(names)) if mean is None else torch.as_tensor(mean,dtype=torch.float32))
        self.register_buffer('std',torch.ones(len(names)) if std is None else torch.as_tensor(std,dtype=torch.float32).clamp_min(1e-6))
        self.register_buffer('response_indices',torch.tensor(response_indices,dtype=torch.long))
        self.arm=nn.GRU(len(self.left_indices)+len(self.action_indices)+3,hidden,batch_first=True)
        self.body_action=nn.GRU(len(self.body_indices)+len(self.action_indices)+2,hidden,batch_first=True)
        self.fusion=nn.Sequential(nn.Linear(3*hidden,fusion),nn.ReLU())
        self.memory=CausalMemory(fusion,stride=max(1,round(.05/sample_dt)),window_steps=round(32/sample_dt)) if memory else None
        self.joint_head=nn.Linear(fusion,4)
        # Registered unified CONTINUE policy is a known constant, not future corrections.
        self.dynamics=nn.Sequential(nn.Linear(fusion+1,fusion),nn.ReLU(),nn.Linear(fusion,3*len(response_indices))) if prediction else None

    def encode(self,x,state=None,mask=None):
        state={} if state is None else state
        z=((x*self.reflection-self.mean)/self.std).clamp(-10,10)
        action=z.index_select(-1,self.action_indices)
        # Explicit dt and observation-valid; batches are right padded, invalid
        # outputs masked by caller and never become future prediction targets.
        timing=z.new_ones((*z.shape[:2],2));timing[...,0]=self.sample_dt
        if mask is not None:timing[...,1]=mask
        left=torch.cat((z.index_select(-1,self.left_indices),action,timing,-torch.ones_like(timing[...,:1])),-1)
        right=torch.cat((z.index_select(-1,self.right_indices),action,timing,torch.ones_like(timing[...,:1])),-1)
        both,hands=self.arm(torch.cat((left,right),0),state.get('arms'))
        l,r=both.chunk(2,0)
        body,body_state=self.body_action(torch.cat((z.index_select(-1,self.body_indices),action,timing),-1),state.get('body'))
        h=self.fusion(torch.cat((l,r,body),-1))
        return h,dict(arms=hands,body=body_state)

    def outputs(self,h):
        logits=self.joint_head(h)
        result=dict(joint_logits=logits,probabilities=joint_probabilities(logits),representation=h)
        if self.dynamics is not None:
            result['response']=self.dynamics(torch.cat((h,torch.ones_like(h[...,:1])),-1)).reshape(*h.shape[:2],3,-1)
        return result

    def forward(self,x,lengths):
        if x.ndim!=3 or x.shape[-1]!=self.channels:raise ValueError('Expected [B,T,C]')
        if len(lengths)!=len(x) or (lengths<=0).any() or (lengths>x.shape[1]).any():raise ValueError('Invalid causal lengths')
        mask=torch.arange(x.shape[1],device=x.device)[None,:]<lengths[:,None]
        h,_=self.encode(x,mask=mask)
        if self.memory is not None:h=self.memory(h,mask)
        result=self.outputs(h);result['valid']=mask
        result['final_probabilities']=result['probabilities'][torch.arange(len(x),device=x.device),lengths-1]
        return result

    def step(self,x,state=None):
        """Caller sets state=None only at episode start; one valid frame per call."""
        if x.ndim==2:x=x[:,None,:]
        if x.shape[1]!=1:raise ValueError('Streaming API accepts one frame')
        state={} if state is None else state
        h,new_state=self.encode(x,state)
        if self.memory is not None:h,new_state['memory']=self.memory.step(h,state.get('memory',{}))
        return self.outputs(h),new_state


def response_targets(x,timestamps,indices,horizons=(.1,.25,.5)):
    """Actual future observation deltas for loss only. End is masked, not filled."""
    y=x[:,indices];targets=[];masks=[]
    for dt in horizons:
        at=torch.searchsorted(timestamps,timestamps+dt-1e-7)
        valid=at<len(x)
        bounded=at.clamp(max=len(x)-1)
        valid &= (timestamps[bounded]-timestamps-dt).abs()<.0025
        targets.append(y[bounded]-y);masks.append(valid)
    return torch.stack(targets,1),torch.stack(masks,1)


def terminal_costs(probabilities,false_pass=20.,false_reject=1.):
    """Cost order PASS_LEFT, PASS_RIGHT, BLOCKED; no probability stopping gate."""
    return torch.stack((false_pass*(1-probabilities[...,0]),false_pass*(1-probabilities[...,1]),
        false_reject*probabilities[...,2]),-1)


class ContinueValue(nn.Module):
    """One observed CONTINUE policy, one-step expected-risk regression only."""
    def __init__(self,inputs):
        super().__init__();self.net=nn.Sequential(nn.Linear(inputs,64),nn.ReLU(),nn.Linear(64,1),nn.Softplus())
    def forward(self,x):return self.net(x).squeeze(-1)


def choose_cost_action(probabilities,q_continue,remaining,certified):
    costs=torch.cat((terminal_costs(probabilities),q_continue[...,None]),-1)
    action=costs.argmin(-1)  # Left, Right, Blocked, Continue.
    # Independent calibration must supply certified side/block masks. The
    # network never converts missing risk support into permission to advance.
    terminal=action<3
    allowed=certified.gather(-1,action.clamp(max=2)[...,None]).squeeze(-1)
    action=torch.where(terminal & ~allowed,torch.full_like(action,3),action)
    return torch.where((action==3)&~remaining,torch.full_like(action,4),action)  # NOT_CERTIFIED
