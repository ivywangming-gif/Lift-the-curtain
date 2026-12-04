"""Exact current-command event matching; immutable Train/Validation fits."""
from pathlib import Path
import numpy as np
import torch
from run_sim5090_core_v4_experiment_a import A,ROOT,read,write,sha
from train_sim5090_expa_v2 import load_histories,normal_residual_features
from sim5090_expa_v2_models import make_model
from audit_sim5090_expa_censoring import metrics


def main():
    torch.set_num_threads(1)
    d=A/'continuation_r4/confound_audit';td=Path(read(A/'LATEST_TRAINING.json')['output'])
    manifest=read(td/'frozen_training_manifest.json');results=read(td/'results.json')
    data,names,groups=load_histories(manifest['cohort'],td/'frozen_training_manifest.json','exploratory')
    ix=[i for i,n in enumerate(names)if n.endswith('/reference_progress/x')]
    events=[]
    for r in data:
        if r['e']['label']<0:continue
        progress=r['x'][:,ix].mean(-1)
        for target in(.04,.06,.08):
            at=torch.nonzero((progress>=target)&torch.tensor(r['phase']=='ADVANCE')).flatten()
            if not len(at):continue
            k=int(at[0]);events.append((target,dict(r,x=r['x'][:k+1],t=r['t'][:k+1],phase=r['phase'][:k+1])))
    predictions=[]
    for fit in results['selected']:
        if sha(fit['checkpoint'])!=fit['checkpoint_sha256']:raise ValueError('CHECKPOINT_CHANGED')
        s=torch.load(fit['checkpoint'],map_location='cpu',weights_only=True)
        m=make_model(s['method'],s['feature_names'],s['feature_groups'],s['mean'],s['std'],response=any(k.startswith('heads.response_heads.')for k in s['model']))
        m.load_state_dict(s['model'],strict=True);m.eval()
        with torch.inference_mode():
            for target,r in events:
                n=s.get('normal_response');residual=None if n is None else normal_residual_features(r,n,names,groups,s['response_layout'])[None]
                p=float(m(r['x'][None],torch.tensor([len(r['x'])]),residual)['p_trav'][0,-1])
                predictions.append(dict(method=fit['method'],seed=fit['seed'],episode_id=r['e']['episode_id'],label=r['e']['label'],split=r['e']['split'],
                    physical_config_id=r['e']['physical_config_id'],physical_family=r['e']['physical_family'],target_m=target,
                    actual_reference_m=float(r['x'][-1,ix].mean()),elapsed_s=float(r['t'][-1]-r['t'][0]),current_phase='ADVANCE',p_trav=p,pred=int(p>=.5)))
    write(d/'EXACT_REFERENCE_PROGRESS_PREDICTIONS.json',dict(actual_prefix_inference=True,no_future_normalization=True,no_test=True,rows=predictions))
    summary=[];rng=np.random.default_rng(50904)
    for method in dict.fromkeys(x['method']for x in predictions):
        for target in(.04,.06,.08):
            rows=[x for x in predictions if x['method']==method and x['target_m']==target and x['split']=='validation']
            byseed=[dict(seed=s,**metrics([(r,r['pred'])for r in rows if r['seed']==s]))for s in range(50900,50905)]
            families=sorted({r['physical_family']for r in rows});scores=[]
            # Family bootstrap, retaining all repeats and all five fits within
            # a sampled family. Prefixes are never independent resamples.
            for _ in range(2000):
                if not families:break
                sample=[r for f in rng.choice(families,len(families),replace=True)for r in rows if r['physical_family']==f]
                mm=metrics([(r,r['pred'])for r in sample])
                if mm['balanced_accuracy']is not None:scores.append(mm['balanced_accuracy'])
            summary.append(dict(method=method,target_m=target,per_seed=byseed,
                average_accuracy=float(np.mean([x['accuracy']for x in byseed]))if rows else None,
                average_balanced_accuracy=float(np.mean([x['balanced_accuracy']for x in byseed]))if rows and byseed[0]['P']and byseed[0]['B']else None,
                family_bootstrap_balanced_accuracy_95=np.quantile(scores,[.025,.975]).tolist()if scores else None,
                valid_bootstrap_replicates=len(scores),exploratory_small_family_sample=True))
    write(d/'EXACT_REFERENCE_PROGRESS_METRICS.json',summary)
    print(dict(actual_predictions=len(predictions),configurations=len({r['physical_config_id']for r in predictions}),test_opened=False),flush=True)


if __name__=='__main__':main()
