"""Causal dense inference of frozen M1 on the already-used wall8 Validation.

No training, thresholds, held-out test/confirmation data or model control. The
new saved predictions are diagnostic and do not become fresh confirmation.
"""
import os
os.environ['CUDA_VISIBLE_DEVICES']='';os.environ['OMP_NUM_THREADS']='1'
from pathlib import Path
import numpy as np
import torch
from run_sim5090_v1 import ROOT,read,sha,write
from sim5090_natural_gru import InputLayout,ActionConditionedBimanualGRU,ConcatenatedNaturalGRU


def main():
    torch.set_num_threads(1)
    out=ROOT/'outputs/round4070_comprehensive_traversability/sim5090_v3'
    source=out/'natural_learning/m1_density20_validation_v1/validation_predictions.json'
    saved=read(source);episode=next(e for e in saved['episodes'] if e['scene_id']=='BI_B_WALL_08CM')
    train=out/'natural_learning/m1_train_only_density20_v1'
    folder=out/'natural_learning/wall8_dense_validation_diagnostic_v1'
    if folder.exists():raise FileExistsError('Diagnostic inference append-only')
    folder.mkdir()
    obs=out/'natural_diagnostic_histories'/episode['run_id']/'observations.npz'
    with np.load(obs,allow_pickle=False) as a:
        x=a['observations'].copy();ts=a['timestamps'].copy();elapsed=a['time_from_extension_s'].copy();names=a['feature_names'].copy();groups=a['feature_groups'].copy()
    with np.load(train/'train_only_normalization.npz',allow_pickle=False) as a:mean=a['mean'];std=a['std']
    z=torch.tensor(np.clip((x.astype(np.float64)-mean)/std,-10,10).astype(np.float32))[None]
    records=[];scores=[]
    for method,rows in episode['methods'].items():
        for row in rows:
            path=train/(method+'_'+str(row['seed']))/'model.pt'
            if sha(path)!=row['model_sha256']:raise ValueError('Frozen model changed')
            m=ActionConditionedBimanualGRU(InputLayout.from_features(names,groups)) if method=='M1_SHARED_HAND_ACTION' else ConcatenatedNaturalGRU(len(names))
            m.load_state_dict(torch.load(path,map_location='cpu',weights_only=True)['state_dict']);m.eval()
            with torch.inference_mode():
                p=m(z,torch.tensor([len(x)]),True)[0].sigmoid().numpy()
                for fraction,s in row['fraction_outputs'].items():
                    i=max(1,int(len(x)*float(fraction)))-1
                    if np.max(abs(p[i]-s['sigmoid_scores']))>2e-6:raise ValueError('Saved prefix predictions differ')
                for i in (0,500,2000,4000,len(x)-1):
                    direct=m(z[:,:i+1],torch.tensor([i+1]))[0].sigmoid().numpy()
                    if np.max(abs(p[i]-direct))>2e-6:raise ValueError('Noncausal dense prediction')
            high=p[:,2]>=.95
            changes=np.flatnonzero(high[1:]!=high[:-1])+1
            records.append(dict(method=method,seed=row['seed'],model_sha256=sha(path),
                prefix_consistency_verified=True,descriptive_0_95_high_score_fraction=float(high.mean()),
                descriptive_high_score_runs_starts_s=elapsed[np.flatnonzero(high & ~np.r_[False,high[:-1]])].tolist(),
                high_score_transitions_s=elapsed[changes].tolist(),
                threshold_is_diagnostic_not_a_calibrated_stop_rule=True))
            scores.append(p)
    np.savez_compressed(folder/'dense_predictions.npz',probabilities=np.stack(scores),timestamps=ts,time_from_extension_s=elapsed,
        model_names=np.array([r['method']+'_'+str(r['seed']) for r in records]))
    write(folder/'prediction_manifest.json',dict(status='ACTUAL_SAVED_CAUSAL_VALIDATION_INFERENCE',episode=episode['run_id'],
        independent_labels=episode['independent_labels'],models=records,source_prediction_sha256=sha(source),
        observation_sha256=sha(obs),dense_prediction_sha256=sha(folder/'dense_predictions.npz'),
        source_script_sha256=sha(__file__),actual_new_physics_steps=0,training_steps=0,
        test_confirmation_files_opened=0,online_control=False,diagnostic_only_not_new_confirmation=True))
    print('DENSE_SAVED_PREDICTIONS',len(records),len(x),'actual legal frames',flush=True)


if __name__=='__main__':main()
