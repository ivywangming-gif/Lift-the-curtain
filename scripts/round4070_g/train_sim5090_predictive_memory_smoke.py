"""Actual CPU-only Train fits, not method ranking or calibrated decisions.

The tiny legacy natural cohort is code-verification only. Formal fits require a
new family-isolated cohort. This version uses registered 20 Hz input; original
200 Hz data remain unchanged and all future targets come from actual records.
"""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
os.environ['OMP_NUM_THREADS']='1'
os.environ['OPENBLAS_NUM_THREADS']='1'
import argparse
from datetime import datetime,timezone
import fcntl
import time
from pathlib import Path
import numpy as np
import psutil
import torch
import torch.nn.functional as F
from run_sim5090_v1 import ROOT,read,sha,write
from sim5090_predictive_memory import (PredictiveMemoryNetwork,canonicalize,
    marginal_loss,response_targets)

METHODS={'R1_M1':(False,False),'R2_M':(True,False),'R2_P':(False,True),'R2':(True,True)}
SEEDS=(50900,50901,50902,50903,50904)
EPOCHS=8


def load_train(cohort):
    episodes=[e for e in cohort['episodes'] if e['split']=='train']
    histories=[];schema=None
    for e in episodes:
        path=ROOT/e['observations_path']
        if sha(path)!=e['observations_sha256'] or sha(ROOT/e['metadata_path'])!=e['metadata_sha256']:
            raise ValueError('Train record changed')
        with np.load(path,allow_pickle=False) as f:
            names,groups=f['feature_names'].tolist(),f['feature_groups'].tolist()
            if schema is not None and schema!=(names,groups):raise ValueError('Schema differs')
            schema=names,groups
            if not np.all(f['prediction_mask']) or not np.allclose(np.diff(f['timestamps']),.005,atol=1e-6):raise ValueError('Invalid time history')
            # No interpolation: every tenth genuine frame of the whole history.
            x=torch.tensor(f['observations'][::10].copy());t=torch.tensor(f['timestamps'][::10].copy(),dtype=torch.float64)
            histories.append((e,x,t))
    if not histories:raise ValueError('No actual Train data')
    return histories,*schema


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--cohort',type=Path,required=True);parser.add_argument('--run',type=Path,required=True)
    args=parser.parse_args();torch.set_num_threads(1);torch.set_num_interop_threads(1)
    folder=args.run.resolve();folder.mkdir(parents=True,exist_ok=True)
    lock=(folder/'training.lock').open('a+');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    cohort=read(args.cohort);data,names,groups=load_train(cohort)
    transformed=torch.cat([canonicalize(x,names,groups) for _,x,_ in data])
    mean=transformed.mean(0);std=transformed.std(0,unbiased=False).clamp_min(1e-6)
    # Corresponding canonical arm channels share scaling, as well as weights.
    left=[i for i,g in enumerate(groups) if g=='left'];right=[i for i,g in enumerate(groups) if g=='right']
    pair=torch.cat((transformed[:,left],transformed[:,right]),0)
    mean[left]=mean[right]=pair.mean(0);std[left]=std[right]=pair.std(0,unbiased=False).clamp_min(1e-6)
    response=[i for i,n in enumerate(names) if n.startswith(('tracking_error/left_','tracking_error/right_',
        'pd_effort_proxy/left_','pd_effort_proxy/right_','base_lin_vel_b/','base_ang_vel_b/','projected_gravity_b/'))
        or ('/hand_pos_relative_visible_estimate/' in n)]
    targets=[response_targets(x,t,response) for _,x,t in data]
    pooled=torch.cat([y[m] for y,m in targets])
    target_std=pooled.std(0,unbiased=False).clamp_min(1e-5)
    here=Path(__file__).resolve()
    manifest=dict(schema='SIM5090_PREDICTIVE_MEMORY_TRAIN_SMOKE_V1',cohort=str(args.cohort.resolve().relative_to(ROOT)),cohort_sha256=sha(args.cohort),
        train_run_ids=[e['run_id'] for e,_,_ in data],train_groups=sorted({e['group'] for e,_,_ in data}),
        methods=METHODS,seeds=SEEDS,epochs=EPOCHS,maximum_fits=20,device='cpu',threads=1,
        source_sha256={str(p.relative_to(ROOT)):sha(p) for p in (here,here.with_name('sim5090_predictive_memory.py'))},
        observation_dt=.05,raw_dt=.005,resampling='Every tenth recorded frame; no interpolation; code smoke only.',
        learning_rate=.001,weight_decay=.01,gradient_clip=5.,lambda_d=.1,
        lambda_selection='Fixed engineering value, not Validation-selected; cannot rank models.',
        arm_hidden=64,body_action_hidden=64,fusion_hidden=128,
        normalization='Train-only canonical reflection before scaling; corresponding arms share mean/std.',
        response_channels=[names[i] for i in response],response_horizons_s=[.1,.25,.5],
        future_action_condition='Registered unified CONTINUE token only; no actual future command corrections.',
        label_scope='Predict independently executed side outcomes after FULL reference exploration; early stop success is unvalidated.',
        heldout_files_opened=0,calibration_attempted=False,online_control=False,no_method_ranking=True,
        existing_split_limit='Legacy physical-group split has not established matched-family isolation; code smoke only.',
        maximum_wall_s=5400,maximum_rss_mib=12288,minimum_available_ram_mib=8192,
        exact_resume_command=f'{__import__("sys").executable} {here} --cohort {args.cohort.resolve()} --run {folder}')
    path=folder/'training_manifest.json'
    # JSON serializes tuples to lists; compare canonical persisted bytes/values.
    import json
    manifest=json.loads(json.dumps(manifest))
    if path.exists() and read(path)!=manifest:raise ValueError('Registered fit changed')
    if not path.exists():write(path,manifest)
    normalizer=folder/'train_normalization.npz'
    values=dict(mean=mean.numpy(),std=std.numpy(),response_std=target_std.numpy(),feature_names=np.array(names),feature_groups=np.array(groups))
    if normalizer.exists():
        with np.load(normalizer,allow_pickle=False) as saved:
            if any(not np.array_equal(saved[k],v) for k,v in values.items()):raise ValueError('Train scaling changed')
    else:np.savez_compressed(normalizer,**values)
    completed=[];start=time.monotonic()
    def save(status,**extra):
        write(folder/'checkpoint.json',dict(status=status,time_utc=datetime.now(timezone.utc).isoformat(),
            training_manifest_sha256=sha(path),completed=completed,heldout_evaluated=False,
            no_method_ranking=True,research_complete=False,**extra));print(status,extra,flush=True)
    for method,(memory,prediction) in METHODS.items():
        for seed in SEEDS:
            dest=folder/(method+'_'+str(seed));dest.mkdir(exist_ok=True)
            if (dest/'result.json').exists():
                result=read(dest/'result.json')
                if result['model_sha256']!=sha(dest/'model.pt') or result['manifest_sha256']!=sha(path):raise ValueError('Fit artifact changed')
                completed.append(dict(method=method,seed=seed,result=str((dest/'result.json').relative_to(ROOT))));continue
            torch.manual_seed(seed)
            model=PredictiveMemoryNetwork(names,groups,mean,std,memory,prediction,response,sample_dt=.05)
            optim=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.01)
            curve=[];resume=dest/'resume.pt'
            if resume.exists():
                old=torch.load(resume,map_location='cpu',weights_only=True)
                if old['manifest_sha256']!=sha(path):raise ValueError('Fit resume differs')
                model.load_state_dict(old['model']);optim.load_state_dict(old['optimizer']);curve=old['curve']
            for epoch in range(len(curve),EPOCHS):
                mem=psutil.virtual_memory();rss=psutil.Process().memory_info().rss/1024**2
                if torch.cuda.is_initialized() or rss>=12288 or mem.available/1024**2<8192 or time.monotonic()-start>5400:
                    save('CPU_RESOURCE_STOP',method=method,seed=seed,epoch=epoch);return
                total=[];model.train()
                for i in np.random.default_rng(seed+epoch).permutation(len(data)):
                    e,x,t=data[i];dy,dm=targets[i];optim.zero_grad(set_to_none=True)
                    out=model(x[None],torch.tensor([len(x)]))
                    # Every 250 ms plus final legal time, same supervision for all.
                    ids=torch.unique(torch.cat((torch.arange(0,len(x),5),torch.tensor([len(x)-1]))))
                    labels=torch.tensor([[1 if e['labels'][s]=='PASSABLE' else 0 if e['labels'][s]=='BLOCKED' else -1 for s in ('left','right')]]).expand(len(ids),-1)
                    trav=marginal_loss(out['joint_logits'][0,ids],labels)
                    dynamics=trav*0
                    if prediction:
                        err=F.smooth_l1_loss(out['response'][0,ids],dy[ids]/target_std,reduction='none').mean(-1)
                        dynamics=err[dm[ids]].mean()
                    loss=trav+.1*dynamics
                    if not torch.isfinite(loss):raise ValueError('Nonfinite training loss')
                    loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5.);optim.step()
                    total.append(dict(loss=float(loss.detach()),trav=float(trav.detach()),dynamics=float(dynamics.detach())))
                curve.append(dict(epoch=epoch+1,**{k:float(np.mean([v[k] for v in total])) for k in total[0]}))
                torch.save(dict(model=model.state_dict(),optimizer=optim.state_dict(),curve=curve,manifest_sha256=sha(path)),resume)
                save('ACTUAL_CPU_PREDICTIVE_MEMORY_TRAINING',method=method,seed=seed,epoch=epoch+1,rss_mib=rss)
            torch.save(dict(model=model.state_dict(),method=method,seed=seed,manifest_sha256=sha(path)),dest/'model.pt')
            write(dest/'result.json',dict(method=method,seed=seed,epochs=EPOCHS,curve=curve,
                parameters=sum(p.numel() for p in model.parameters()),model_sha256=sha(dest/'model.pt'),
                manifest_sha256=sha(path),no_method_ranking=True))
            completed.append(dict(method=method,seed=seed,result=str((dest/'result.json').relative_to(ROOT))))
            save('ACTUAL_FIT_SAVED',method=method,seed=seed)
    save('TRAIN_ONLY_SMOKE_COMPLETE_RESEARCH_NOT_COMPLETE')


if __name__=='__main__':main()
