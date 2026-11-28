"""Cross-fitted one-step CONTINUE cost smoke on legacy Train data only.

Not an optimal hindsight stopping-time label. Targets are the conditional
terminal Bayes risk from a classifier never trained on that matched family,
250 ms later, plus observed time/motion/load cost. Uncalibrated, exploratory,
no Isaac action authority; no claim about actual early branch success.
"""
import os
os.environ['CUDA_VISIBLE_DEVICES']='';os.environ['OMP_NUM_THREADS']='1';os.environ['OPENBLAS_NUM_THREADS']='1'
import argparse
from pathlib import Path
from datetime import datetime,timezone
import json
import numpy as np
import psutil
import torch
import torch.nn.functional as F
from run_sim5090_v1 import ROOT,read,sha,write
from train_sim5090_predictive_memory_smoke import load_train
from sim5090_predictive_memory import (PredictiveMemoryNetwork,canonicalize,
    marginal_loss,terminal_costs,ContinueValue,response_targets)


def family(scene):
    if scene.startswith('BI_B_'):return 'wall_no_wall_matched'
    if scene.startswith('BI_C_'):return 'mirror_fixed'
    if 'MESH' in scene:return 'mesh_proxy'
    if 'PVC' in scene:return 'pvc_proxy'
    return scene


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--cohort',required=True,type=Path);parser.add_argument('--run',required=True,type=Path)
    args=parser.parse_args();torch.set_num_threads(1);torch.set_num_interop_threads(1)
    dest=args.run.resolve();dest.mkdir(parents=True,exist_ok=True)
    import fcntl
    lock=(dest/'training.lock').open('a+');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    data,names,groups=load_train(read(args.cohort));families=sorted({family(e['scene_id']) for e,_,_ in data})
    manifest=dict(schema='SIM5090_R3_ONE_STEP_CROSSFIT_SMOKE_V2',cohort_sha256=sha(args.cohort),
        train_run_ids=[e['run_id'] for e,_,_ in data],heldout_observation_files_opened=0,
        families=families,seeds=list(range(50900,50905)),classifier_epochs=5,value_epochs=60,
        maximum_classifier_fits=5*len(families),maximum_value_fits=5,
        source_sha256={p.name:sha(p) for p in (Path(__file__),Path(__file__).with_name('sim5090_predictive_memory.py'),Path(__file__).with_name('train_sim5090_predictive_memory_smoke.py'))},
        target='Observed cost over next 250 ms + minimum expected terminal cost from family-out-of-fold classifier at t+250ms. No oracle future best stopping time.',
        continue_policy='Only actually recorded unified continuous probe; no lateral action counterfactual.',
        false_pass_cost=20.,false_reject_cost=1.,time_cost_per_s=.01,motion_cost_per_m=.01,load_cost_per_mean_proxy_Nm_s=.0001,
        normalization='Each OOF encoder normalizer uses its fold training families only; value normalizer uses Train only.',
        risk_calibration_status='NOT_ATTEMPTED_INSUFFICIENT_INDEPENDENT_CALIBRATION',
        maximum_rss_mib=8192,minimum_available_ram_mib=8192,no_method_ranking=True,
        legacy_split_limit='Old cohort is code smoke, not proof of family-separated population evaluation.',
        actual_early_stop_branch_validation=False,online_control=False,
        remaining_budget='Fixed registered 32 s maximum minus causal elapsed time; actual future stopping duration forbidden.',
        value_features='OOF left/right/overall probabilities, causal elapsed and fixed remaining budget, current normalized proprioception; no incompatible hidden coordinates from separately trained fold encoders.',
        classifier='R2 memory + dynamics prediction, lambda_d=.1 fixed code smoke, not Validation-selected.')
    path=dest/'training_manifest.json'
    if path.exists() and read(path)!=manifest:raise ValueError('R3 smoke registration changed')
    if not path.exists():write(path,manifest)
    response=[i for i,n in enumerate(names) if '/hand_pos_relative_visible_estimate/' in n or n.startswith(('tracking_error/','pd_effort_proxy/','base_lin_vel_b/','base_ang_vel_b/'))]
    completed=[]
    def save(status,**extra):
        write(dest/'checkpoint.json',dict(status=status,time_utc=datetime.now(timezone.utc).isoformat(),completed=completed,
            manifest_sha256=sha(path),research_complete=False,**extra));print(status,extra,flush=True)
    for seed in manifest['seeds']:
        folder=dest/str(seed);folder.mkdir(exist_ok=True)
        if (folder/'result.json').exists():completed.append(read(folder/'result.json'));continue
        xs=[];ys=[];provenance=[];folds=[]
        for held in families:
            fold_data=[row for row in data if family(row[0]['scene_id'])!=held]
            fold_groups={e['group'] for e,_,_ in fold_data}
            hold_data=[row for row in data if family(row[0]['scene_id'])==held]
            if fold_groups & {e['group'] for e,_,_ in hold_data}:raise ValueError('Physical group crosses OOF fold')
            pooled=torch.cat([canonicalize(x,names,groups) for _,x,_ in fold_data])
            mean,std=pooled.mean(0),pooled.std(0,unbiased=False).clamp_min(1e-6)
            torch.manual_seed(seed)
            response_data={e['run_id']:response_targets(x,t,response) for e,x,t in fold_data}
            response_std=torch.cat([v[m] for v,m in response_data.values()]).std(0,unbiased=False).clamp_min(1e-5)
            m=PredictiveMemoryNetwork(names,groups,mean,std,memory=True,prediction=True,response_indices=response,sample_dt=.05)
            opt=torch.optim.AdamW(m.parameters(),lr=.001,weight_decay=.01)
            for epoch in range(5):
                for e,x,t in fold_data:
                    if psutil.Process().memory_info().rss/1024**2>8192 or psutil.virtual_memory().available/1024**2<8192:raise RuntimeError('CPU_RESOURCE_STOP')
                    opt.zero_grad(set_to_none=True);out=m(x[None],torch.tensor([len(x)]))
                    ids=torch.arange(0,len(x),5)
                    labels=torch.tensor([[1 if e['labels'][s]=='PASSABLE' else 0 for s in ('left','right')]]).expand(len(ids),-1)
                    dy,dm=response_data[e['run_id']]
                    dyn=F.smooth_l1_loss(out['response'][0,ids],dy[ids]/response_std,reduction='none').mean(-1)
                    loss=marginal_loss(out['joint_logits'][0,ids],labels)+.1*dyn[dm[ids]].mean()
                    loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),5.);opt.step()
            artifact=folder/(held+'_oof_classifier.pt')
            torch.save(dict(model=m.state_dict(),held_family=held,train_groups=sorted(fold_groups),manifest_sha256=sha(path)),artifact)
            folds.append(dict(held_family=held,model_sha256=sha(artifact),train_groups=sorted(fold_groups),
                training_labels=sorted({e['labels']['overall'] for e,_,_ in fold_data}),
                warning='Missing negative family in this fold' if not any(e['labels']['overall']=='BLOCKED' for e,_,_ in fold_data) else None))
            m.eval()
            with torch.no_grad():
                for e,x,t in hold_data:
                    out=m(x[None],torch.tensor([len(x)]));p=out['probabilities'][0]
                    ids=torch.arange(0,len(x)-5,5);future=ids+5
                    elapsed=(t-t[0]).float();remaining=(32.-elapsed).clamp_min(0)/32.
                    legal_current=((canonicalize(x,names,groups)-mean)/std).clamp(-10,10)
                    current=torch.cat((p,elapsed[:,None]/32.,remaining[:,None],legal_current),-1)
                    move_ids=[names.index('root_translation/'+axis) for axis in 'xyz']
                    effort_ids=[i for i,n in enumerate(names) if n.startswith('pd_effort_proxy/')]
                    motion=(x[future][:,move_ids]-x[ids][:,move_ids]).norm(dim=-1)
                    load=torch.stack([x[i:i+5,effort_ids].abs().mean() for i in ids])
                    costs=.01*.25+.01*motion+.0001*.25*load
                    target=costs+terminal_costs(p[future]).min(-1).values
                    xs.append(current[ids]);ys.append(target)
                    provenance.append(dict(run_id=e['run_id'],group=e['group'],held_family=held,
                        sample_count=len(ids),source_classifier_sha256=sha(artifact),future_used_for_targets_only=True))
            save('ACTUAL_FAMILY_CROSSFIT_RECORDED',seed=seed,held_family=held)
        xx=torch.cat(xs);yy=torch.cat(ys);mean=xx.mean(0);std=xx.std(0,unbiased=False).clamp_min(1e-6)
        torch.manual_seed(seed);value=ContinueValue(xx.shape[-1]);opt=torch.optim.AdamW(value.parameters(),lr=.001,weight_decay=.01)
        curve=[]
        for epoch in range(60):
            opt.zero_grad();pred=value(((xx-mean)/std).clamp(-10,10));loss=F.smooth_l1_loss(pred,yy)
            loss.backward();opt.step();curve.append(float(loss.detach()))
        torch.save(dict(model=value.state_dict(),mean=mean,std=std,manifest_sha256=sha(path)),folder/'continue_value.pt')
        np.savez_compressed(folder/'crossfit_train_targets.npz',features=xx.numpy(),target=yy.numpy())
        result=dict(seed=seed,oof_classifiers=len(folds),folds=folds,provenance=provenance,
            actual_regression_samples=len(xx),value_epochs=60,loss_curve=curve,
            model_sha256=sha(folder/'continue_value.pt'),targets_sha256=sha(folder/'crossfit_train_targets.npz'),
            offline_training_only=True,no_method_ranking=True,risk_calibrated=False)
        write(folder/'result.json',result);completed.append(result);save('ACTUAL_ONE_STEP_VALUE_FIT_SAVED',seed=seed)
    save('R3_CROSSFIT_SMOKE_COMPLETE_RESEARCH_NOT_COMPLETE')


if __name__=='__main__':main()
