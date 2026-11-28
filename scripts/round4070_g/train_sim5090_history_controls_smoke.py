"""Independent Train-only history/hand controls, same legal data and fixed budget.

Each is retrained; frozen-model OOD masking is not treated as a fair ablation.
No held-out performance or causal/temporal advantage claim from tiny data.
"""
import os
os.environ['CUDA_VISIBLE_DEVICES']='';os.environ['OMP_NUM_THREADS']='1';os.environ['OPENBLAS_NUM_THREADS']='1'
from pathlib import Path
import argparse
from datetime import datetime,timezone
import time
import fcntl
import numpy as np
import psutil
import torch
from torch import nn
from run_sim5090_v1 import ROOT,read,sha,write
from sim5090_predictive_memory import PredictiveMemoryNetwork,marginal_loss,canonicalize
from train_sim5090_predictive_memory_smoke import load_train

METHODS=('SINGLE_FRAME','CAUSAL_MEAN_STD_TREND','CONCAT_GRU','JOINT_TIME_SHUFFLE',
    'PER_FRAME_RESET_GRU','LEFT_ONLY','RIGHT_ONLY','BOTH_NO_BODY')


class Control(nn.Module):
    def __init__(self,method,names,groups,mean,std):
        super().__init__();self.method=method;self.names=names;self.groups=groups
        self.register_buffer('mean',mean);self.register_buffer('std',std)
        c=len(names)
        if method in ('SINGLE_FRAME','CAUSAL_MEAN_STD_TREND'):
            self.net=nn.Sequential(nn.Linear(c*(3 if method=='CAUSAL_MEAN_STD_TREND' else 1),128),nn.ReLU(),nn.Linear(128,4))
        elif method=='CONCAT_GRU':
            self.gru=nn.GRU(c,64,batch_first=True);self.net=nn.Linear(64,4)
        else:self.net=PredictiveMemoryNetwork(names,groups,mean,std,sample_dt=.05)

    def forward(self,x,ids):
        z=((canonicalize(x,self.names,self.groups)-self.mean)/self.std).clamp(-10,10)
        if self.method=='SINGLE_FRAME':return self.net(z[ids])
        if self.method=='CAUSAL_MEAN_STD_TREND':
            n=torch.arange(1,len(x)+1,dtype=x.dtype,device=x.device)[:,None]
            mu=z.cumsum(0)/n;var=(z.square().cumsum(0)/n-mu.square()).clamp_min(0)
            tt=n-1;sumt=tt*n/2;sumtt=tt*n*(2*n-1)/6
            trend=((tt*z).cumsum(0)-sumt*mu)/(sumtt-sumt.square()/n).clamp_min(1)
            return self.net(torch.cat((mu,var.sqrt(),trend),-1)[ids])
        if self.method=='CONCAT_GRU':return self.net(self.gru(z[None])[0][0,ids])
        if self.method=='PER_FRAME_RESET_GRU':
            return self.net(x[ids,None,:],torch.ones(len(ids),dtype=torch.long))['joint_logits'][:,0]
        if self.method in ('LEFT_ONLY','RIGHT_ONLY','BOTH_NO_BODY'):
            keep={'LEFT_ONLY':{'left','action'},'RIGHT_ONLY':{'right','action'},'BOTH_NO_BODY':{'left','right','action'}}[self.method]
            masked=x.clone();remove=[i for i,g in enumerate(self.groups) if g not in keep]
            masked[:,remove]=(self.mean*self.net.reflection)[remove]
            x=masked
        return self.net(x[None],torch.tensor([len(x)]))['joint_logits'][0,ids]


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--cohort',type=Path,required=True);p.add_argument('--run',type=Path,required=True);a=p.parse_args()
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    folder=a.run.resolve();folder.mkdir(parents=True,exist_ok=True)
    lock=(folder/'training.lock').open('a+');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    data,names,groups=load_train(read(a.cohort))
    base=ROOT/'outputs/round4070_comprehensive_traversability/sim5090_v3/natural_learning/predictive_memory_smoke_v1'
    with np.load(base/'train_normalization.npz') as f:mean=torch.tensor(f['mean']);std=torch.tensor(f['std'])
    manifest=dict(schema='SIM5090_HISTORY_CONTROLS_TRAIN_SMOKE_V1',cohort_sha256=sha(a.cohort),train_run_ids=[e['run_id'] for e,_,_ in data],
        methods=list(METHODS),seeds=list(range(50900,50905)),epochs=8,maximum_fits=40,device='cpu',
        learning_rate=.001,weight_decay=.01,gradient_clip=5.,observation_dt_s=.05,
        sources={p.name:sha(p) for p in (Path(__file__),Path(__file__).with_name('sim5090_predictive_memory.py'))},
        normalizer_sha256=sha(base/'train_normalization.npz'),
        baseline_R1='Already trained R1_M1 in predictive_memory_smoke_v1. Same definition is not refit.',
        shuffle='One joint permutation for all sensor/command channels per epoch/episode. q and q_cmd remain paired; physical temporal order, derivative integration and action-response causality are destroyed. Must use same shuffle protocol in eventual held-out evaluation.',
        channel_ablation='Independent retraining with removed group set to Train mean (normalized zero); action retained, no Test tuning.',
        summary='Only current/past cumulative mean, std and linear trend at each supervised prefix, never full future history.',
        heldout_files_opened=0,no_method_ranking=True,not_a_temporal_advantage_proof=True,
        existing_split_limit='Legacy code smoke cohort, not new family-isolated method evaluation.')
    path=folder/'training_manifest.json'
    if path.exists() and read(path)!=manifest:raise ValueError('Control budget changed')
    if not path.exists():write(path,manifest)
    done=[];start=time.monotonic()
    def save(status,**extra):
        write(folder/'checkpoint.json',dict(status=status,time_utc=datetime.now(timezone.utc).isoformat(),manifest_sha256=sha(path),
            completed=done,research_complete=False,**extra));print(status,extra,flush=True)
    for method in METHODS:
        for seed in manifest['seeds']:
            dest=folder/(method+'_'+str(seed));dest.mkdir(exist_ok=True)
            if (dest/'result.json').exists():done.append(read(dest/'result.json'));continue
            torch.manual_seed(seed);m=Control(method,names,groups,mean,std)
            opt=torch.optim.AdamW(m.parameters(),lr=.001,weight_decay=.01);curve=[]
            for epoch in range(8):
                if psutil.virtual_memory().available/1024**2<8192 or time.monotonic()-start>3600:save('CPU_RESOURCE_STOP');return
                losses=[]
                for index in np.random.default_rng(seed+epoch).permutation(len(data)):
                    e,x,t=data[index];opt.zero_grad(set_to_none=True)
                    if method=='JOINT_TIME_SHUFFLE':
                        order=np.random.default_rng(seed+epoch*7919+int(index)).permutation(len(x));x=x[order]
                    ids=torch.unique(torch.cat((torch.arange(0,len(x),5),torch.tensor([len(x)-1]))))
                    label=torch.tensor([[int(e['labels'][s]=='PASSABLE') for s in ('left','right')]]).expand(len(ids),-1)
                    loss=marginal_loss(m(x,ids),label)
                    if not torch.isfinite(loss):raise ValueError('Nonfinite control fit')
                    loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),5.);opt.step();losses.append(float(loss.detach()))
                curve.append(float(np.mean(losses)));save('ACTUAL_CPU_CONTROL_TRAINING',method=method,seed=seed,epoch=epoch+1)
            torch.save(dict(model=m.state_dict(),method=method,seed=seed,manifest_sha256=sha(path)),dest/'model.pt')
            result=dict(method=method,seed=seed,epochs=8,loss_curve=curve,model_sha256=sha(dest/'model.pt'),manifest_sha256=sha(path),
                no_method_ranking=True,heldout_evaluated=False)
            write(dest/'result.json',result);done.append(result);save('ACTUAL_CONTROL_FIT_SAVED',method=method,seed=seed)
    save('HISTORY_CONTROLS_TRAIN_SMOKE_COMPLETE_RESEARCH_NOT_COMPLETE')


if __name__=='__main__':main()
