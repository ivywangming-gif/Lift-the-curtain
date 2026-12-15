"""Core-v1 causal model variants; the frozen V5 implementations are untouched."""
import torch
from torch import nn
import torch.nn.functional as F
from sim5090_predictive_memory_v5 import PhasePredictiveMemory,StageMemory


class CorePhaseMemory(PhasePredictiveMemory):
    """R1/R2 with current known short plans included in attention and prediction."""
    def __init__(self, names, groups, mean, std, memory=False, prediction=False,
                 response_indices=(), sample_dt=.05):
        super().__init__(names, groups, mean, std, memory, False, (), sample_dt)
        indices=[i for i,n in enumerate(names)
                 if n.startswith(('v5_phase/','candidate/','known_plan/'))]
        if not indices:raise ValueError('CORE_V1 phase/candidate/known-plan schema required')
        self.condition_indices=torch.tensor(indices,device=self.mean.device)
        self.stage_memory=StageMemory(128,len(indices),sample_dt)if memory else None
        self.plan_response=nn.Sequential(nn.Linear(128+len(indices),128),nn.ReLU(),
            nn.Linear(128,3*len(response_indices))) if prediction else None


class SequenceControl(nn.Module):
    """MLP-S, MLP-H and strictly causal dilated TCN comparison controls."""
    def __init__(self, kind, channels, hidden=128, history_frames=10):
        super().__init__();self.kind=kind;self.history_frames=history_frames
        if kind=='MLP-S':width=channels
        elif kind=='MLP-H':width=(channels+1)*history_frames
        elif kind=='Causal-TCN':
            self.inp=nn.Conv1d(channels,hidden,1)
            self.blocks=nn.ModuleList([nn.Conv1d(hidden,hidden,3,dilation=d) for d in (1,2,4,8)])
            width=hidden
        else:raise ValueError(kind)
        if kind!='Causal-TCN':self.mlp=nn.Sequential(nn.Linear(width,hidden),nn.ReLU(),nn.Linear(hidden,hidden),nn.ReLU())
        self.head=nn.Linear(hidden,4)

    def forward(self,x,lengths):
        if self.kind=='MLP-S':h=x[torch.arange(len(x),device=x.device),lengths-1]
        elif self.kind=='MLP-H':
            rows=[]
            for i,n in enumerate(lengths.tolist()):
                z=x[i,:n][-self.history_frames:];valid=z.new_ones(len(z));missing=self.history_frames-len(z)
                if missing:z=torch.cat((z.new_zeros((missing,z.shape[1])),z));valid=torch.cat((valid.new_zeros(missing),valid))
                rows.append(torch.cat((z.reshape(-1),valid)))
            h=torch.stack(rows)
        else:
            z=self.inp(x.transpose(1,2))
            for conv in self.blocks:z=F.relu(z+conv(F.pad(z,(2*conv.dilation[0],0))))
            h=z.transpose(1,2)[torch.arange(len(x),device=x.device),lengths-1]
        if self.kind!='Causal-TCN':h=self.mlp(h)
        return self.head(h)
