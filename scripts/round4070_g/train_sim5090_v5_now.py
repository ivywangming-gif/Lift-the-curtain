"""Five-initialization Y_now fits using real early branches, never Y_ref labels.

Only the actually executed candidate label is supervised. Predictions at any
earlier, unexecuted prefix are NOT assigned this label. The offline R3 Y_ref
cross-fit remains a separate experiment and has no online release authority.
"""
import argparse
import copy
from pathlib import Path
import numpy as np
import torch
from run_sim5090_v1 import ROOT,read,write,sha
from train_sim5090_v5_formal import load_data,normalizer,make_model,SEEDS,atomic_torch_save
from sim5090_predictive_memory import marginal_loss,joint_probabilities
from calibrate_sim5090_v5_episode_risk import calibrate,evaluate


def main():
    p=argparse.ArgumentParser();p.add_argument('--cohort',type=Path,required=True);p.add_argument('--run',type=Path,required=True);a=p.parse_args()
    torch.set_num_threads(1);out=a.run;out.mkdir(parents=True,exist_ok=True)
    cohort=read(a.cohort);data,names,groups=load_data(cohort)
    for r in data:
        r['labels'][0 if r['branch']=='right' else 1]=-1
    train=[r for r in data if r['episode']['split']=='train'];val=[r for r in data if r['episode']['split']=='validation']
    known=lambda rows:{int(r['labels'][0 if r['branch']=='left' else 1]) for r in rows}
    if known(train)!={0,1} or known(val)!={0,1}:raise ValueError('Train/Validation Y_now class support insufficient')
    for role in ('calibration','test'):
        if not any(r['episode']['split']==role for r in data):raise ValueError('Missing independent '+role)
    mean,std=normalizer(data,names,groups)
    manifest=dict(cohort_sha256=sha(a.cohort),seeds=SEEDS,epochs=12,target='Y_now only at actual release prefix',
        methods=['R1_M1'],reason='Hold representation fixed while establishing actual early-execution probability support',
        future_prefix_label_reuse=False,other_candidate_masked=True,online_authority_requires_episode_risk_support=True,
        sources={Path(__file__).name:sha(__file__)})
    path=out/'training_manifest.json'
    if path.exists() and read(path)!=manifest:raise ValueError('Frozen now registration differs')
    write(path,manifest);complete=[]
    for seed in SEEDS:
        folder=out/str(seed);folder.mkdir(exist_ok=True)
        if (folder/'complete.json').exists():complete.append(seed);continue
        torch.manual_seed(seed);model=make_model('R1_M1',names,groups,mean,std,[])
        opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.01)
        best=float('inf');best_state=None;curve=[];resume=folder/'resume.pt'
        if resume.exists():
            saved=torch.load(resume,map_location='cpu',weights_only=True)
            if saved['manifest_sha256']!=sha(path):raise ValueError('Now resume registration changed')
            model.load_state_dict(saved['model']);opt.load_state_dict(saved['optimizer'])
            best=saved['best'];best_state=saved['best_state'];curve=saved['curve']
        for epoch in range(len(curve),12):
            losses=[];model.train()
            for i in np.random.default_rng(seed+epoch).permutation(len(train)):
                r=train[i];x=r['x'];logits=model(x[None],torch.tensor([len(x)]))['joint_logits'][0,-1]
                loss=marginal_loss(logits[None],r['labels'][None]);opt.zero_grad();loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),5.);opt.step();losses.append(float(loss.detach()))
            model.eval()
            with torch.no_grad():
                score=float(np.mean([float(marginal_loss(model(r['x'][None],torch.tensor([len(r['x'])]))['joint_logits'][0,-1:],r['labels'][None])) for r in val]))
            if score<best:best=score;best_state=copy.deepcopy(model.state_dict())
            curve.append(dict(epoch=epoch+1,train_loss=float(np.mean(losses)),validation_loss=score))
            atomic_torch_save(dict(model=model.state_dict(),optimizer=opt.state_dict(),best=best,best_state=best_state,
                curve=curve,manifest_sha256=sha(path)),resume)
        model.load_state_dict(best_state);atomic_torch_save(dict(model=best_state,seed=seed,manifest_sha256=sha(path)),folder/'model.pt')
        episodes={};model.eval()
        with torch.no_grad():
            for r in data:
                if r['episode']['split']=='train':continue
                e=r['episode'];key=(e['episode_id'].split('_now')[0],r['branch'])
                current=episodes.setdefault(key,dict(episode_id=e['episode_id'].split('_now')[0]+'_'+r['branch'],
                    family=e['matched_family'],group=e['group'],split=e['split'],overall_reference=e['overall_reference'],opportunities=[]))
                index=0 if r['branch']=='left' else 1
                probability=float(joint_probabilities(model(r['x'][None],torch.tensor([len(r['x'])]))['joint_logits'][0,-1])[index])
                probs=[0.,0.];probs[index]=probability
                current['opportunities'].append(dict(time_s=float(e['actual_side_probe_s'][r['branch']]),
                    registered_prefix_s=float(e['early_probe_s']),probabilities_now=probs,
                    labels_now=r['labels'].tolist(),label_kind='Y_now',truth_source=e['truth_source'],
                    protection_allows_attempt=e['protected_confirmation_requested'][r['branch']],forced_candidate=r['branch']))
        pred=dict(probability_semantics='Y_now',frozen_checkpoint_sha256=sha(folder/'model.pt'),
            episodes=list(episodes.values()),forced_candidate_reference_not_autonomous_navigation=True)
        write(folder/'predictions.json',pred)
        reports={}
        for mode in ('fixed_budget','fixed_probability'):
            cal=calibrate([e for e in pred['episodes'] if e['split']=='calibration'],mode)
            cal['frozen_checkpoint_sha256']=sha(folder/'model.pt')
            test=evaluate([e for e in pred['episodes'] if e['split']=='test'],cal['threshold'],mode)
            reports[mode]=dict(calibration=cal,test=test)
            if mode=='fixed_probability':write(folder/'episode_calibration.json',cal)
        write(folder/'complete.json',dict(seed=seed,curve=curve,reports=reports,
            best_validation_loss=best,R3_online_value='NOT_VALIDATED',model_closed_loop_evaluation=False))
        complete.append(seed)
    selected=min(SEEDS,key=lambda seed:read(out/str(seed)/'complete.json')['best_validation_loss'])
    folder=out/str(selected);cal=read(folder/'episode_calibration.json')
    if cal['online_release_supported']:
        write(out/'online_policy_registration.json',dict(checkpoint=str((folder/'model.pt').relative_to(ROOT)),
            checkpoint_sha256=sha(folder/'model.pt'),calibration=str((folder/'episode_calibration.json').relative_to(ROOT)),
            calibration_sha256=sha(folder/'episode_calibration.json'),feature_names=names,feature_groups=groups,
            seed_selection='Lowest Validation loss only',supported_candidates='FIRST ONLY',
            supported_looks_side_s=[2,6],new_confirmation_claim=False))
    write(out/'complete.json',dict(seeds=complete,actual_Y_now_training=True,
        selected_seed=selected,closed_loop_release_authority=cal['online_release_supported']))


if __name__=='__main__':main()
