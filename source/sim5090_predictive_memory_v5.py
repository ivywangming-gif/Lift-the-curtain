"""Stage/side-conditioned memory for V5; frozen V3 prototypes stay unchanged."""
import math
import torch
from torch import nn
from sim5090_predictive_memory import PredictiveMemoryNetwork,joint_probabilities


class StageMemory(nn.Module):
    def __init__(self,dim,condition_size,sample_dt,seconds=90.):
        super().__init__();self.dim=dim;self.heads=2;self.window=max(1,round(seconds/sample_dt))
        self.q=nn.Linear(dim+condition_size,dim);self.k=nn.Linear(dim+condition_size,dim)
        self.v=nn.Linear(dim,dim);self.fuse=nn.Sequential(nn.Linear(2*dim,dim),nn.ReLU())

    def attend(self,h,e,keys,conditions,valid,positions,queries):
        b,t,d=h.shape;w=d//2
        q=self.q(torch.cat((h,e),-1)).reshape(b,t,2,w)
        k=self.k(torch.cat((keys,conditions),-1)).reshape(b,-1,2,w)
        v=self.v(keys).reshape(b,-1,2,w)
        scores=torch.einsum('bthd,bshd->bhts',q,k)/math.sqrt(w)
        mask=(positions[None,:]<=queries[:,None])&(positions[None,:]>queries[:,None]-self.window)
        weights=scores.masked_fill(~(mask[None,None]&valid[:,None,None]),-torch.inf).softmax(-1)
        memory=torch.einsum('bhts,bshd->bthd',weights,v).reshape(b,t,d)
        return self.fuse(torch.cat((h,memory),-1))

    def forward(self,h,e,mask):
        ids=torch.arange(h.shape[1],device=h.device)
        return torch.cat([self.attend(h[:,i:i+64],e[:,i:i+64],h,e,mask,ids,ids[i:i+64])
                          for i in range(0,h.shape[1],64)],1)

    def step(self,h,e,state):
        state={} if state is None else state
        hh=torch.cat((state['h'],h),1) if 'h' in state else h
        ee=torch.cat((state['e'],e),1) if 'e' in state else e
        hh=hh[:,-self.window:];ee=ee[:,-self.window:]
        n=hh.shape[1];ids=torch.arange(n,device=h.device)
        return self.attend(h,e,hh,ee,torch.ones(hh.shape[:2],dtype=torch.bool,device=h.device),ids,ids[-1:]),dict(h=hh,e=ee)


class PhasePredictiveMemory(PredictiveMemoryNetwork):
    def __init__(self,names,groups,mean=None,std=None,memory=False,prediction=False,response_indices=(),sample_dt=.05):
        super().__init__(names,groups,mean,std,False,False,response_indices,sample_dt=sample_dt)
        self.use_memory=memory;self.use_prediction=prediction
        indices=[i for i,n in enumerate(names) if n.startswith(('v5_phase/','candidate/'))]
        if not indices:raise ValueError('V5 phase/side input schema required')
        self.register_buffer('condition_indices',torch.tensor(indices))
        self.stage_memory=StageMemory(128,len(indices),sample_dt) if memory else None
        self.plan_response=nn.Sequential(nn.Linear(128+len(indices),128),nn.ReLU(),
            nn.Linear(128,3*len(response_indices))) if prediction else None

    def outputs_with_plan(self,h,e):
        result=super().outputs(h)
        if self.plan_response is not None:
            result['response']=self.plan_response(torch.cat((h,e),-1)).reshape(*h.shape[:2],3,-1)
        return result

    def forward(self,x,lengths):
        if x.ndim!=3 or (lengths<=0).any() or (lengths>x.shape[1]).any():raise ValueError('Invalid V5 causal batch')
        mask=torch.arange(x.shape[1],device=x.device)[None]<lengths[:,None]
        h,_=self.encode(x,mask=mask);e=x.index_select(-1,self.condition_indices)
        if self.stage_memory is not None:h=self.stage_memory(h,e,mask)
        out=self.outputs_with_plan(h,e);out['valid']=mask
        out['final_probabilities']=out['probabilities'][torch.arange(len(x)),lengths-1]
        return out

    def step(self,x,state=None):
        if x.ndim==2:x=x[:,None]
        if x.shape[1]!=1:raise ValueError('One valid frame per step')
        state={} if state is None else state
        h,new=self.encode(x,state);e=x.index_select(-1,self.condition_indices)
        if self.stage_memory is not None:h,new['stage_memory']=self.stage_memory.step(h,e,state.get('stage_memory'))
        return self.outputs_with_plan(h,e),new


def planned_response_mask(timestamps,phase,base_mask,horizons=(.1,.25,.5)):
    """Uniform current-phase short plan: mask targets crossing a phase change.

    Actual future control corrections are never supplied as conditioning.
    """
    mask=base_mask.clone()
    for j,dt in enumerate(horizons):
        at=torch.searchsorted(timestamps,timestamps+dt-1e-7).clamp(max=len(phase)-1)
        # Endpoint equality alone misses an intervening phase change.
        changes=torch.cat((torch.zeros(1,dtype=torch.long), (phase[1:]!=phase[:-1]).long())).cumsum(0)
        mask[:,j]&=changes[at]==changes
    return mask
