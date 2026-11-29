"""V5 family-cross-fitted OFFLINE continuation value, never early-pass risk.

Uses OOF probabilities, physical observations and fixed causal remaining time.
No encoder hidden coordinates are mixed between folds. Y_ref is not Y_now.
"""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
os.environ['OMP_NUM_THREADS']='1'
import argparse
import copy
from pathlib import Path
import time
import fcntl
import numpy as np
import psutil
import torch
import torch.nn.functional as F
from run_sim5090_v1 import ROOT,read,sha,write
from train_sim5090_v5_formal import load_data,split_integrity,normalizer,make_model,SETTINGS,SEEDS,prefix_ids,atomic_torch_save
from sim5090_predictive_memory import canonicalize,marginal_loss,terminal_costs,ContinueValue,response_targets
from sim5090_predictive_memory_v5 import planned_response_mask


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--cohort',type=Path,required=True);p.add_argument('--run',type=Path,required=True);p.add_argument('--representation-run',type=Path,required=True)
    a=p.parse_args();torch.set_num_threads(1);torch.set_num_interop_threads(1)
    out=a.run;out.mkdir(parents=True,exist_ok=True);lock=(out/'training.lock').open('a+');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    cohort=read(a.cohort);split_integrity(cohort)
    train_cohort=dict(episodes=[e for e in cohort['episodes'] if e['split']=='train'],
                      partial=[e for e in cohort.get('partial',[]) if e['split']=='train'])
    data,names,groups=load_data(train_cohort);global_mean,global_std=normalizer(data,names,groups)
    selected=read(a.representation_run/'lambda_selection.json')['selected']['R2']
    response=[i for i,n in enumerate(names) if n.startswith(('tracking_error/','pd_effort_proxy/','base_lin_vel_b/','base_ang_vel_b/','projected_gravity_b/')) or '/hand_pos_relative_visible_estimate/' in n]
    for r in data:
        dy,mask=response_targets(r['x'],r['t'],response)
        phases=torch.tensor([list(dict.fromkeys(r['phase'])).index(v) for v in r['phase']])
        r['response_targets']=(dy,planned_response_mask(r['t'],phases,mask))
    families=sorted({r['episode']['matched_family'] for r in data})
    folds={f:int(f[:8],16)%3 for f in families}
    fold_audit=[]
    for fold in range(3):
        fitting=[r for r in data if folds[r['episode']['matched_family']]!=fold]
        held=[r for r in data if folds[r['episode']['matched_family']]==fold]
        classes={int(bool(int(r['labels'].max()))) for r in fitting if min(r['labels'])>=0}
        if not fitting or not held or classes!={0,1}:
            write(out/'support_block.json',dict(reason='Insufficient class/family support in OOF fold',fold=fold,
                fit_classes=sorted(classes),held_families=sum(folds[f]==fold for f in families),online_authority=False));return
        fold_audit.append(dict(fold=fold,fitting_groups=sorted({r['episode']['group'] for r in fitting}),
                              held_groups=sorted({r['episode']['group'] for r in held}),fit_classes=sorted(classes)))
    manifest=dict(schema='SIM5090_V5_OFFLINE_R3_CROSSFIT_V1',cohort_sha256=sha(a.cohort),folds=fold_audit,
        seeds=SEEDS,classifier_epochs=12,value_epochs=60,horizon_s=.25,
        maximum_classifier_fits=15,maximum_value_fits=5,registered_budget_s=90.,
        representation='R2 memory plus phase-conditioned response prediction',lambda_d=selected,
        lambda_selection_sha256=sha(a.representation_run/'lambda_selection.json'),
        costs=dict(false_pass=20.,false_reject=1.,time_per_s=.01,motion_per_m=.01,load_proxy_per_Nm_s=.0001),
        target='Observed next-250ms cost plus OOF future reference-proxy terminal Bayes risk, not a hindsight best stop',
        features='OOF probabilities + current canonical observations + observed elapsed/fixed remaining; no fold hidden states',
        future_commands_or_total_length_used=False,actual_early_pass_risk=False,
        heldout_observation_files_opened=0,online_control=False,
        sources={f.name:sha(f) for f in (Path(__file__),Path(__file__).with_name('train_sim5090_v5_formal.py'))})
    frozen=out/'training_manifest.json'
    if frozen.exists() and read(frozen)!=manifest:raise ValueError('R3 registration differs')
    if not frozen.exists():write(frozen,manifest)
    digest=sha(frozen);completed=[];start=time.monotonic()
    def save(status,**extra):
        write(out/'checkpoint.json',dict(status=status,completed=completed,manifest_sha256=digest,research_complete=False,**extra));print(status,extra,flush=True)
    def resources():
        return time.monotonic()-start<13800 and psutil.Process().memory_info().rss/1024**2<12288 and psutil.virtual_memory().available/1024**2>8192
    for seed in SEEDS:
        folder=out/str(seed);folder.mkdir(exist_ok=True)
        if (folder/'result.json').exists():completed.append(str(seed));continue
        all_x=[];all_y=[];all_w=[];provenance=[]
        for fold in range(3):
            if not resources():save('RESOURCE_STOP_RESUMABLE',seed=seed,fold=fold);return
            fitting=[r for r in data if folds[r['episode']['matched_family']]!=fold]
            held=[r for r in data if folds[r['episode']['matched_family']]==fold]
            mean,std=normalizer(fitting,names,groups);torch.manual_seed(seed)
            response_std=torch.cat([dy[mask] for r in fitting for dy,mask in [r['response_targets']] if mask.any()]).std(0,unbiased=False).clamp_min(1e-5)
            model=make_model('R2',names,groups,mean,std,response)
            optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.01)
            artifact=folder/('fold'+str(fold)+'.pt');resume=folder/('fold'+str(fold)+'_resume.pt');curve=[]
            if artifact.exists():model.load_state_dict(torch.load(artifact,map_location='cpu',weights_only=True)['model'])
            else:
                if resume.exists():
                    saved=torch.load(resume,map_location='cpu',weights_only=True)
                    if saved['manifest_sha256']!=digest:raise ValueError('R3 resume source mismatch')
                    model.load_state_dict(saved['model']);optimizer.load_state_dict(saved['optimizer']);curve=saved['curve']
                for epoch in range(len(curve),12):
                    if not resources():save('RESOURCE_STOP_RESUMABLE',seed=seed,fold=fold);return
                    model.train();losses=[]
                    for i in np.random.default_rng(seed+epoch).permutation(len(fitting)):
                        r=fitting[i];x=r['x'];ids=prefix_ids(r['t']);optimizer.zero_grad()
                        prediction=model(x[None],torch.tensor([len(x)]));z=prediction['joint_logits'][0,ids]
                        loss=marginal_loss(z,r['labels'].expand(len(ids),-1))*r['weight']
                        dy,mask=r['response_targets'];valid=mask[ids]
                        if valid.any():
                            err=F.smooth_l1_loss(prediction['response'][0,ids],dy[ids]/response_std,reduction='none').mean(-1)
                            loss=loss+selected*err[valid].mean()*r['weight']
                        loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5.);optimizer.step();losses.append(float(loss.detach()))
                    curve.append(float(np.mean(losses)));atomic_torch_save(dict(model=model.state_dict(),optimizer=optimizer.state_dict(),curve=curve,manifest_sha256=digest),resume)
                    save('ACTUAL_R3_OOF_CLASSIFIER',seed=seed,fold=fold,epoch=epoch+1)
                atomic_torch_save(dict(model=model.state_dict(),manifest_sha256=digest,fold=fold,seed=seed),artifact)
            model.eval()
            with torch.no_grad():
                for r in held:
                    x=r['x'];prob=model(x[None],torch.tensor([len(x)]))['probabilities'][0]
                    # Elapsed and remaining use the fixed registered 90 seconds,
                    # never the actual future final length or stop reason.
                    elapsed=(r['t']-r['t'][0]).float();remaining=(90.-elapsed).clamp_min(0)
                    z=((canonicalize(x,names,groups)-global_mean)/global_std).clamp(-10,10)
                    features=torch.cat((prob,elapsed[:,None]/90.,remaining[:,None]/90.,z),-1)
                    ids=torch.arange(0,len(x)-5,5);future=ids+5
                    move=[names.index('root_translation/'+axis) for axis in 'xyz']
                    effort=[i for i,n in enumerate(names) if n.startswith('pd_effort_proxy/')]
                    motion=(x[future][:,move]-x[ids][:,move]).norm(dim=-1)
                    load=torch.stack([x[i:i+5,effort].abs().mean() for i in ids]) if len(ids) else torch.zeros(0)
                    target=.01*.25+.01*motion+.0001*.25*load+terminal_costs(prob[future]).min(-1).values
                    all_x.append(features[ids]);all_y.append(target);all_w.append(torch.full((len(ids),),r['weight']/max(1,len(ids))))
                    provenance.append(dict(episode_id=r['episode']['episode_id'],branch=r['branch'],held_fold=fold,
                        rows=len(ids),oof_classifier_sha256=sha(artifact),future_is_target_only=True))
        xx=torch.cat(all_x);yy=torch.cat(all_y);weights=torch.cat(all_w);mean=xx.mean(0);std=xx.std(0,unbiased=False).clamp_min(1e-6)
        torch.manual_seed(seed);value=ContinueValue(xx.shape[-1]);optimizer=torch.optim.AdamW(value.parameters(),lr=.001,weight_decay=.01);curve=[]
        for epoch in range(60):
            optimizer.zero_grad();loss=(F.smooth_l1_loss(value(((xx-mean)/std).clamp(-10,10)),yy,reduction='none')*weights).sum()/weights.sum()
            loss.backward();optimizer.step();curve.append(float(loss.detach()))
        atomic_torch_save(dict(model=value.state_dict(),mean=mean,std=std,manifest_sha256=digest),folder/'value.pt')
        write(folder/'result.json',dict(seed=seed,rows=len(xx),loss_curve=curve,provenance=provenance,
            value_sha256=sha(folder/'value.pt'),offline_Y_ref_proxy_only=True,actual_early_branch_success=False))
        completed.append(str(seed));save('ACTUAL_OFFLINE_R3_VALUE_SAVED',seed=seed)
    write(out/'complete.json',dict(completed=completed,manifest_sha256=digest,online_authority=False,
        actual_Y_now_branches=0,research_complete=False))


if __name__=='__main__':main()
