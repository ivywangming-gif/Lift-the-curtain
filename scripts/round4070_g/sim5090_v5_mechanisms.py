"""A11/A12: Train-only free response and causal matched-prefix diagnostics.

These are input/loss ablations of the existing R1, not new main networks.
No scene, wall distance or label is supplied to either predictor.
"""
import torch
from torch.nn import functional as F
from sim5090_predictive_memory import canonicalize
from sim5090_predictive_memory_v5 import PhasePredictiveMemory


def fit_free_response(data,names,groups,response):
    free=[r for r in data if r['episode']['split']=='train'
          and r['episode']['scene_id']=='BI_A03_EMPTY_CONTROL']
    if not free:raise ValueError('A11 needs real Train empty-control history')
    xx=[];yy=[]
    for r in free:
        x=canonicalize(r['x'],names,groups)
        xx.append(x[:-1]);yy.append(x[1:,response]-x[:-1,response])
    x=torch.cat(xx);y=torch.cat(yy);mean=x.mean(0);std=x.std(0,unbiased=False).clamp_min(1e-5)
    z=torch.cat((((x-mean)/std).clamp(-10,10),torch.ones((len(x),1))),-1)
    # Fixed ridge strength; fitted only on current/past Train empty responses.
    weight=torch.linalg.solve(z.T@z+torch.eye(z.shape[1]),z.T@y)
    residual=y-z@weight;scale=residual.std(0,unbiased=False).clamp_min(1e-4)
    return dict(mean=mean,std=std,weight=weight,scale=scale,response=torch.tensor(response),
                free_episode_ids=sorted({r['episode']['episode_id'] for r in free}))


class ResidualInputMemory(PhasePredictiveMemory):
    def __init__(self,names,groups,mean,std,free):
        n=len(free['response']);super().__init__(names+['interaction_residual/'+str(i) for i in range(n)],
            groups+['body']*n,torch.cat((mean,torch.zeros(n))),torch.cat((std,free['scale'])))
        self.raw_names=names;self.raw_groups=groups
        for key in ('mean','std','weight','response'):
            self.register_buffer('free_'+key,free[key])

    def augment(self,x,previous=None):
        z=canonicalize(x,self.raw_names,self.raw_groups)
        prev=torch.cat((z[:,:1] if previous is None else previous,z[:,:-1]),1)
        predictors=torch.cat((((prev-self.free_mean)/self.free_std).clamp(-10,10),torch.ones_like(prev[...,:1])),-1)
        residual=z.index_select(-1,self.free_response)-prev.index_select(-1,self.free_response)-predictors@self.free_weight
        if previous is None:residual[:,0]=0
        return torch.cat((x,residual),-1),z[:,-1:]

    def forward(self,x,lengths):return super().forward(self.augment(x)[0],lengths)

    def step(self,x,state=None):
        if x.ndim==2:x=x[:,None]
        state={} if state is None else state
        augmented,previous=self.augment(x,state.get('residual_previous'))
        out,new=super().step(augmented,state);new['residual_previous']=previous
        return out,new


def matched_history_pairs(data):
    """Pair registration first, without outcomes. Similarity uses legal history.

    Outer physical identity (including cloth material/topology) is frozen before
    outcomes. Compare only wall/no-wall, same branch, on their common past clock.
    Both histories MUST be Train. No Cal/Test histories enter the loss.
    """
    train=[r for r in data if r['episode']['split']=='train']
    pairs=[]
    wall=lambda r:r['episode']['scene_id'].startswith('BI_B_WALL_') and r['episode']['scene_id']!='BI_B_WALL_NOWALL'
    for i,a in enumerate(train):
        for b in train[:i]:
            if a['episode']['matched_family']!=b['episode']['matched_family'] or a['branch']!=b['branch']:continue
            if wall(a)==wall(b):continue
            if not wall(a) and a['episode']['scene_id'] not in ('BI_A01_BASIC_CLOTH','BI_B_WALL_NOWALL'):continue
            if not wall(b) and b['episode']['scene_id'] not in ('BI_A01_BASIC_CLOTH','BI_B_WALL_NOWALL'):continue
            pairs.append((a,b))
    return pairs


def repeat_dispersion(data,names,groups):
    """Train same-configuration repeats determine the similarity scale."""
    diffs=[];train=[r for r in data if r['episode']['split']=='train']
    for i,a in enumerate(train):
        for b in train[:i]:
            if a['episode']['group']!=b['episode']['group'] or a['branch']!=b['branch']:continue
            n=min(len(a['x']),len(b['x']));diffs.append(abs(a['x'][:n]-b['x'][:n]))
    if not diffs:raise ValueError('A12 needs Train repeat dispersion, no held-out fallback')
    return torch.cat(diffs).square().mean(0).sqrt().clamp_min(1e-4)


def prefix_similarity(a,b,scale,names,groups):
    n=min(len(a['x']),len(b['x']))
    ta=a['t'][:n]-a['t'][0];tb=b['t'][:n]-b['t'][0]
    if not torch.allclose(ta,tb,atol=1e-6):raise ValueError('Match needs same current clock')
    # Includes executed base commands, q_cmd, phase and candidate, alongside
    # paired measured responses. Excluding commands can match different actions.
    ix=list(range(len(names)))
    # Whole command and feedback vectors remain paired. A running maximum
    # permanently disables consistency after the first observed divergence.
    distance=(((a['x'][:n,ix]-b['x'][:n,ix])/scale[ix]).square().mean(-1)).sqrt()
    worst=distance.cummax(0).values
    return torch.exp(-.5*worst.square())*(worst<=3.)


def consistency_loss(model,a,b,scale,names,groups):
    weight=prefix_similarity(a,b,scale,names,groups).detach();n=len(weight)
    p=model(a['x'][None,:n],torch.tensor([n]))['joint_logits'][0].softmax(-1)
    q=model(b['x'][None,:n],torch.tensor([n]))['joint_logits'][0].softmax(-1)
    middle=(p+q)/2
    js=(F.kl_div(middle.clamp_min(1e-8).log(),p,reduction='none').sum(-1)+
        F.kl_div(middle.clamp_min(1e-8).log(),q,reduction='none').sum(-1))/2
    return (weight*js).sum()/max(n,1),dict(matched_frames=n,active_frames=int((weight>0).sum()),
        mean_weight=float(weight.mean()))
