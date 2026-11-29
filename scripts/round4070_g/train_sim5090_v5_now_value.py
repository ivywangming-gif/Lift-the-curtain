"""R3 with REAL Y_now branches: family-cross-fitted continuation targets.

The old offline Y_ref proxy is preserved. Only semantic OOF probabilities and
canonical current observations cross folds; encoder hidden states never do.
"""
import argparse
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from run_sim5090_v1 import read,write,sha
from train_sim5090_v5_formal import load_data,normalizer,make_model,SEEDS,atomic_torch_save
from sim5090_predictive_memory import marginal_loss,joint_probabilities,canonicalize,ContinueValue
from calibrate_sim5090_v5_episode_risk import calibrate,evaluate


def main():
    p=argparse.ArgumentParser();p.add_argument('--cohort',type=Path,required=True);p.add_argument('--now-run',type=Path,required=True);p.add_argument('--run',type=Path,required=True);a=p.parse_args()
    torch.set_num_threads(1);a.run.mkdir(parents=True,exist_ok=True)
    source=read(a.cohort)
    train_source=dict(episodes=[e for e in source['episodes'] if e['split']=='train'],
        partial=[e for e in source.get('partial',[]) if e['split']=='train'])
    data,names,groups=load_data(train_source)
    for r in data:r['labels'][0 if r['branch']=='right' else 1]=-1
    families=sorted({r['episode']['matched_family'] for r in data})
    folds={f:i%3 for i,f in enumerate(families)}
    if len(families)<6:raise ValueError('Actual R3 needs >=6 independent Train families')
    pairs={}
    for r in data:pairs.setdefault((r['episode']['episode_id'].split('_now')[0],r['branch']),[]).append(r)
    pairs=[sorted(v,key=lambda r:r['episode']['early_probe_s']) for v in pairs.values() if len(v)==2]
    if not pairs:raise ValueError('No two real matched release opportunities')
    for fold in range(3):
        fitting=[r for r in data if folds[r['episode']['matched_family']]!=fold]
        known={int(r['labels'][0 if r['branch']=='left' else 1]) for r in fitting}
        if known!={0,1}:raise ValueError('Insufficient fit-fold actual Y_now class support')
    manifest=dict(cohort_sha256=sha(a.cohort),seeds=SEEDS,folds=folds,classifier_epochs=12,value_epochs=60,
        target='Observed continuation cost + OOF next-real-opportunity terminal action loss',
        probabilities='Family-out-of-fold; no hidden-space mixing',fixed_budget_s=90.,
        costs=dict(false_pass=20.,false_reject=1.,seconds=.01,motion=.01,effort=.0001),
        future_is_loss_target_only=True,source_sha256=sha(__file__))
    frozen=a.run/'training_manifest.json'
    if frozen.exists() and read(frozen)!=manifest:raise ValueError('Actual R3 registration differs')
    write(frozen,manifest);complete=[]
    global_mean,global_std=normalizer(data,names,groups)
    for seed in SEEDS:
        folder=a.run/str(seed);folder.mkdir(exist_ok=True)
        if (folder/'complete.json').exists():complete.append(seed);continue
        features=[];targets=[];provenance=[]
        for fold in range(3):
            fitting=[r for r in data if folds[r['episode']['matched_family']]!=fold]
            mean,std=normalizer(fitting,names,groups);torch.manual_seed(seed+fold)
            model=make_model('R1_M1',names,groups,mean,std,[]);opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.01)
            path=folder/f'fold{fold}.pt'
            if path.exists():
                saved=torch.load(path,map_location='cpu',weights_only=True)
                if saved['manifest_sha256']!=sha(frozen):raise ValueError('Fold hash differs')
                model.load_state_dict(saved['model'])
            else:
                for epoch in range(12):
                    for i in np.random.default_rng(seed+fold+epoch).permutation(len(fitting)):
                        r=fitting[i];loss=marginal_loss(model(r['x'][None],torch.tensor([len(r['x'])]))['joint_logits'][0,-1:],r['labels'][None])
                        opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5.);opt.step()
                atomic_torch_save(dict(model=model.state_dict(),manifest_sha256=sha(frozen)),path)
            model.eval()
            with torch.no_grad():
                for current,future in pairs:
                    if folds[current['episode']['matched_family']]!=fold:continue
                    ps=[joint_probabilities(model(r['x'][None],torch.tensor([len(r['x'])]))['joint_logits'][0,-1]) for r in (current,future)]
                    elapsed=float(current['t'][-1]-current['t'][0]);dt=float(future['t'][-1]-current['t'][-1])
                    if dt<=0:continue
                    k=0 if current['branch']=='left' else 1
                    terminal=20*(1-int(future['labels'][k])) if ps[1][k]>=.95 else float(future['episode']['overall_reference'])
                    # Future path/load enter observed supervision cost only.
                    mask=future['t']>current['t'][-1]
                    motion=[i for i,n in enumerate(names) if n.startswith('base_lin_vel_b/')]
                    effort=[i for i,n in enumerate(names) if n.startswith('pd_effort_proxy/')]
                    cost=.01*dt+.01*.05*future['x'][mask][:,motion].abs().sum()+.0001*.05*future['x'][mask][:,effort].abs().sum()
                    observation=((canonicalize(current['x'][-1],names,groups)-global_mean)/global_std).clamp(-10,10)
                    features.append(torch.cat((ps[0],observation,torch.tensor([elapsed/90.,max(0,90-elapsed)/90.]))))
                    targets.append(float(cost)+terminal);provenance.append(dict(episode=current['episode']['episode_id'],fold=fold,encoder_sha256=sha(path)))
        if not features:raise ValueError('No actual OOF continuation targets')
        x=torch.stack(features);y=torch.tensor(targets);mean=x.mean(0);std=x.std(0,unbiased=False).clamp_min(1e-5)
        torch.manual_seed(seed);value=ContinueValue(x.shape[1]);opt=torch.optim.AdamW(value.parameters(),lr=.001,weight_decay=.01);curve=[]
        for epoch in range(60):
            loss=F.smooth_l1_loss(value(((x-mean)/std).clamp(-10,10)),y)
            opt.zero_grad();loss.backward();opt.step();curve.append(float(loss.detach()))
        atomic_torch_save(dict(model=value.state_dict(),mean=mean,std=std,manifest_sha256=sha(frozen)),folder/'value.pt')
        # Same frozen full-Train classifier as the fixed-budget/probability rules.
        saved=torch.load(a.now_run/str(seed)/'model.pt',map_location='cpu',weights_only=True)
        classifier=make_model('R1_M1',names,groups,global_mean,global_std,[]);classifier.load_state_dict(saved['model']);classifier.eval();value.eval()
        predictions=read(a.now_run/str(seed)/'predictions.json')
        held,_,_=load_data(dict(episodes=[e for e in source['episodes'] if e['split']!='train'],partial=[]))
        with torch.no_grad():
            for e in predictions['episodes']:
                for o in e['opportunities']:
                    r=next(r for r in held if r['episode']['episode_id'].split('_now')[0]+'_'+r['branch']==e['episode_id'] and r['episode']['early_probe_s']==o['registered_prefix_s'])
                    prob=joint_probabilities(classifier(r['x'][None],torch.tensor([len(r['x'])]))['joint_logits'][0,-1])
                    elapsed=float(r['t'][-1]-r['t'][0]);obs=((canonicalize(r['x'][-1],names,groups)-global_mean)/global_std).clamp(-10,10)
                    xx=torch.cat((prob,obs,torch.tensor([elapsed/90.,max(0,90-elapsed)/90.])))
                    o.update(continue_cost=float(value(((xx-mean)/std).clamp(-10,10))),p_any_ref=1.,
                        continue_cost_validated=True,continue_value_checkpoint_sha256=sha(folder/'value.pt'))
        cal=calibrate([e for e in predictions['episodes'] if e['split']=='calibration'],'r3')
        test=evaluate([e for e in predictions['episodes'] if e['split']=='test'],cal['threshold'],'r3')
        write(folder/'predictions.json',predictions);write(folder/'complete.json',dict(seed=seed,curve=curve,provenance=provenance,
            calibration=cal,test=test,actual_Y_now_value=True,closed_loop_robot_evaluation=False,
            p_any_reference_uses_conservative_constant=True))
        complete.append(seed)
    write(a.run/'complete.json',dict(seeds=complete,actual_Y_now_offline_rule_evaluation=True,online_authority=False))


if __name__=='__main__':main()
