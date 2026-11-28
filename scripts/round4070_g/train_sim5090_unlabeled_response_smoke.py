"""Use independently verified unlabeled Train histories for dynamics only.

Warm-start actual R2 smoke weights, preserve supervision/checkpoints. UNKNOWN
does not enter traversability loss. No held-out history and no model ranking.
"""
import os
os.environ['CUDA_VISIBLE_DEVICES']='';os.environ['OMP_NUM_THREADS']='1';os.environ['OPENBLAS_NUM_THREADS']='1'
from pathlib import Path
import json
from datetime import datetime,timezone
import numpy as np
import torch
import torch.nn.functional as F
from run_sim5090_v1 import ROOT,read,sha,write
from sim5090_predictive_memory import PredictiveMemoryNetwork,response_targets


def main():
    torch.set_num_threads(1)
    out=ROOT/'outputs/round4070_comprehensive_traversability/sim5090_v3'
    data_state=read(out/'natural_coverage_dataset_v1/state.json');cohort=read(ROOT/data_state['cohort'])
    if sha(ROOT/data_state['cohort'])!=data_state['cohort_sha256']:raise ValueError('Cohort changed')
    aux=cohort['auxiliary_train_histories']
    if not aux or any(e['split']!='train' for e in aux):raise ValueError('No independently verified unlabeled Train histories')
    baseline=out/'natural_learning/predictive_memory_smoke_v1';base=read(baseline/'training_manifest.json')
    folder=out/'natural_learning/unlabeled_response_smoke_v1'
    if folder.exists():raise FileExistsError('Auxiliary fit is append-only')
    folder.mkdir()
    with np.load(baseline/'train_normalization.npz',allow_pickle=False) as f:
        mean=f['mean'].copy();std=f['std'].copy();scale=torch.tensor(f['response_std'].copy());names=f['feature_names'].tolist();groups=f['feature_groups'].tolist()
    response=[names.index(n) for n in base['response_channels']];data=[]
    for e in aux:
        if sha(ROOT/e['observations_path'])!=e['observations_sha256']:raise ValueError('Unlabeled history changed')
        with np.load(ROOT/e['observations_path'],allow_pickle=False) as f:
            if f['feature_names'].tolist()!=names or f['feature_groups'].tolist()!=groups or not np.all(f['prediction_mask']):raise ValueError('Unlabeled input schema changed')
            x=torch.tensor(f['observations'][::10].copy());t=torch.tensor(f['timestamps'][::10].copy(),dtype=torch.float64)
        target,mask=response_targets(x,t,response);data.append((e,x,target,mask))
    manifest=dict(schema='SIM5090_UNLABELED_TRAIN_RESPONSE_SMOKE_V1',cohort_path=data_state['cohort'],cohort_sha256=data_state['cohort_sha256'],
        history_ids=[e['run_id'] for e in aux],independent_configs=len({e['group'] for e in aux}),
        frozen_source_manifest_sha256=sha(baseline/'training_manifest.json'),seeds=list(range(50900,50905)),epochs=4,
        normalization='Frozen earlier Train normalizer/response scale; no held-out data.',
        inputs='Every tenth actual 200Hz frame; response targets actual +100/250/500ms; missing horizons masked.',
        traversability_loss_used=False,labels_used=False,unknown_is_not_blocked=True,
        source_sha256=sha(__file__),network_sha256=sha(Path(__file__).with_name('sim5090_predictive_memory.py')),
        online_control=False,no_method_ranking=True,device='cpu',maximum_fits=5)
    path=folder/'training_manifest.json';write(path,manifest);completed=[]
    def save(status,**extra):
        write(folder/'checkpoint.json',dict(status=status,time_utc=datetime.now(timezone.utc).isoformat(),
            manifest_sha256=sha(path),completed=completed,research_complete=False,**extra));print(status,extra,flush=True)
    for seed in manifest['seeds']:
        torch.manual_seed(seed);source=baseline/('R2_'+str(seed))/'model.pt'
        old=torch.load(source,map_location='cpu',weights_only=True)
        m=PredictiveMemoryNetwork(names,groups,mean,std,memory=True,prediction=True,response_indices=response,sample_dt=.05)
        m.load_state_dict(old['model']);opt=torch.optim.AdamW(m.parameters(),lr=.001,weight_decay=.01);curve=[]
        for epoch in range(4):
            losses=[]
            for e,x,y,mask in data:
                opt.zero_grad(set_to_none=True);pred=m(x[None],torch.tensor([len(x)]))['response'][0]
                ids=torch.arange(0,len(x),5);loss=F.smooth_l1_loss(pred[ids],y[ids]/scale,reduction='none').mean(-1)[mask[ids]].mean()
                if not torch.isfinite(loss):raise ValueError('Nonfinite actual dynamics loss')
                loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),5.);opt.step();losses.append(float(loss.detach()))
            curve.append(float(np.mean(losses)));save('ACTUAL_UNLABELED_TRAIN_RESPONSE_FIT',seed=seed,epoch=epoch+1)
        dest=folder/('R2_UNLABELED_RESPONSE_'+str(seed));dest.mkdir()
        torch.save(dict(model=m.state_dict(),manifest_sha256=sha(path),source_checkpoint_sha256=sha(source)),dest/'model.pt')
        result=dict(method='R2_UNLABELED_RESPONSE',seed=seed,epochs=4,model_sha256=sha(dest/'model.pt'),
            source_checkpoint_sha256=sha(source),loss_curve=curve,normalization_unchanged=True,traversability_loss_used=False)
        write(dest/'result.json',result);completed.append(result);save('ACTUAL_UNLABELED_RESPONSE_MODEL_SAVED',seed=seed)
    save('UNLABELED_TRAIN_RESPONSE_SMOKE_COMPLETE_RESEARCH_NOT_COMPLETE')


if __name__=='__main__':main()
