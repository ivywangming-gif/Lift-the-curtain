"""Reload every actual smoke checkpoint and audit causal inference on Train.

No test/validation observations, ranking, threshold fitting or action execution.
"""
from pathlib import Path
import os
os.environ['CUDA_VISIBLE_DEVICES']='';os.environ['OMP_NUM_THREADS']='1'
import numpy as np
import torch
from run_sim5090_v1 import ROOT,read,sha,write
from sim5090_predictive_memory import PredictiveMemoryNetwork


def main():
    torch.set_num_threads(1)
    folder=ROOT/'outputs/round4070_comprehensive_traversability/sim5090_v3/natural_learning/predictive_memory_smoke_v1'
    manifest=read(folder/'training_manifest.json');cohort=read(ROOT/manifest['cohort'])
    episode=next(e for e in cohort['episodes'] if e['run_id']==manifest['train_run_ids'][0])
    with np.load(ROOT/episode['observations_path'],allow_pickle=False) as f:
        names=f['feature_names'].tolist();groups=f['feature_groups'].tolist();x=torch.tensor(f['observations'][::10].copy())[None]
    with np.load(folder/'train_normalization.npz',allow_pickle=False) as f:mean=f['mean'].copy();std=f['std'].copy()
    response=[names.index(n) for n in manifest['response_channels']]
    result=[]
    for path in sorted(folder.glob('*/result.json')):
        info=read(path);method=info['method'];memory,prediction=manifest['methods'][method]
        if sha(path.parent/'model.pt')!=info['model_sha256']:raise ValueError('Model artifact changed')
        m=PredictiveMemoryNetwork(names,groups,mean,std,memory,prediction,response,sample_dt=.05)
        checkpoint=torch.load(path.parent/'model.pt',map_location='cpu',weights_only=True)
        if checkpoint['manifest_sha256']!=sha(folder/'training_manifest.json'):raise ValueError('Wrong model manifest')
        m.load_state_dict(checkpoint['model'],strict=True);m.eval()
        with torch.no_grad():
            full=m(x,torch.tensor([x.shape[1]]));state=None;stream=[]
            for t in range(x.shape[1]):
                out,state=m.step(x[:,t],state);stream.append(out['probabilities'])
            stream=torch.cat(stream,1)
            causal=x.clone();cut=min(177,x.shape[1]//2)
            causal[:,cut:]=torch.randn_like(causal[:,cut:])*100
            changed=m(causal,torch.tensor([x.shape[1]]))
            stream_error=float((full['probabilities']-stream).abs().max())
            future_error=float((full['probabilities'][:,:cut]-changed['probabilities'][:,:cut]).abs().max())
            partial=m(x[:,:cut],torch.tensor([cut]))
            prefix_error=float((full['probabilities'][:,cut-1]-partial['final_probabilities']).abs().max())
            if not torch.isfinite(full['joint_logits']).all() or stream_error>2e-6 or future_error>2e-6 or prefix_error>2e-6:
                raise ValueError('Actual learned checkpoint causal/streaming regression')
            reset=torch.cat([m.step(x[:,t],None)[0]['probabilities'] for t in range(x.shape[1])],1)
            result.append(dict(method=method,seed=info['seed'],model_sha256=info['model_sha256'],
                strict_independent_checkpoint_reload=True,actual_train_frames=x.shape[1],stream_error=stream_error,
                future_mutation_error=future_error,prefix_recomputation_error=prefix_error,
                per_frame_reset_output_difference=float((reset-full['probabilities']).abs().max()),
                recurrence_effect_is_not_population_performance_proof=True))
    if len(result)!=20 or len({r['model_sha256'] for r in result})!=20:raise ValueError('Missing/reused smoke checkpoints')
    destination=folder/'actual_checkpoint_causal_audit.json'
    evidence=dict(status='PASS',source_script_sha256=sha(__file__),manifest_sha256=sha(folder/'training_manifest.json'),
        actual_train_episode=episode['run_id'],observation_sha256=episode['observations_sha256'],
        checkpoints=result,unique_weight_files=20,heldout_files_opened=0,no_method_ranking=True,
        scope='A recurrence-dependent output and correct causality do not establish that history improves independent physical generalization.')
    if destination.exists() and read(destination)!=evidence:raise ValueError('Append-only audit differs')
    if not destination.exists():write(destination,evidence)
    print('ACTUAL_CHECKPOINT_AUDIT',len(result),'distinct weights, streaming/future/prefix PASS',flush=True)


if __name__=='__main__':main()
