"""Frozen-model dense inference on previously used Train/Validation only."""
import os
os.environ['CUDA_VISIBLE_DEVICES']='';os.environ['OMP_NUM_THREADS']='1'
import csv
from pathlib import Path
import numpy as np
import torch
from run_sim5090_v1 import ROOT,read,write,sha
from sim5090_natural_gru import InputLayout,ActionConditionedBimanualGRU,ConcatenatedNaturalGRU


def main():
    torch.set_num_threads(1)
    old=ROOT/'outputs/round4070_comprehensive_traversability/sim5090_v3'
    train=old/'natural_learning/m1_train_only_density20_v1';manifest=read(train/'training_manifest.json')
    source=ROOT/manifest['cohort_path']
    if sha(source)!=manifest['cohort_sha256']:raise ValueError('Frozen cohort changed')
    cohort=read(source);episodes=[e for e in cohort['episodes'] if e['split'] in ('train','validation')]
    used=read(old/'natural_learning/m1_density20_validation_v1/validation_predictions.json')
    for e in used['episodes']:
        if e['run_id'] not in {r['run_id'] for r in episodes}:
            episodes.append(dict(run_id=e['run_id'],scene_id=e['scene_id'],split=e['split'],
                group=e['physical_configuration_group_sha256'],metadata_path=str((old/'natural_diagnostic_histories'/e['run_id']/'metadata.json').relative_to(ROOT))))
    out=ROOT/'outputs/round4070_comprehensive_traversability/sim5090_v5/diagnostics/multicondition_oscillation_v2'
    out.mkdir(parents=True,exist_ok=True);rows=[];provenance=[]
    with np.load(train/'train_only_normalization.npz') as f:mean=f['mean'];std=f['std']
    for e in episodes:
        meta=read(ROOT/e['metadata_path']);path=ROOT/meta.get('observations_path',str((old/'natural_diagnostic_histories'/e['run_id']/'observations.npz').relative_to(ROOT)))
        if not path.exists():path=old/'natural_diagnostic_histories'/e['run_id']/'observations.npz'
        if sha(path)!=meta['observations_sha256']:raise ValueError('Frozen observation bytes changed')
        with np.load(path) as f:x=f['observations'];names=f['feature_names'];groups=f['feature_groups'];ts=f['timestamps'];elapsed=f['time_from_extension_s']
        if x.shape[1]!=len(mean):raise ValueError('Frozen schema mismatch')
        selection=(elapsed>=8.);dt=float(np.median(np.diff(ts)))
        z=torch.tensor(np.clip((x.astype(np.float64)-mean)/std,-10,10).astype(np.float32))[None]
        def spectrum(v):
            if len(v)<200 or v.std()<1e-7:return None
            v=v-np.polyval(np.polyfit(np.arange(len(v)),v,1),np.arange(len(v)))
            power=abs(np.fft.rfft(v*np.hanning(len(v))))**2;freq=np.fft.rfftfreq(len(v),dt)
            band=(freq>=.3)&(freq<=5);return float(freq[band][power[band].argmax()])
        scores=[];models=[]
        for method in manifest['methods']:
            for seed in manifest['seeds']:
                checkpoint=train/f'{method}_{seed}'/'model.pt'
                if sha(checkpoint)!=read(checkpoint.parent/'result.json')['artifact_sha256']['model.pt']:raise ValueError('Frozen checkpoint changed')
                model=ActionConditionedBimanualGRU(InputLayout.from_features(names,groups)) if method=='M1_SHARED_HAND_ACTION' else ConcatenatedNaturalGRU(len(names))
                model.load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=True)['state_dict']);model.eval()
                with torch.inference_mode():
                    probability=model(z,torch.tensor([len(x)]),True)[0].sigmoid().numpy()
                    for cutoff in (min(1000,len(x)-1),len(x)-1):
                        direct=model(z[:,:cutoff+1],torch.tensor([cutoff+1]))[0].sigmoid().numpy()
                        if not np.allclose(probability[cutoff],direct,atol=2e-6):raise ValueError('Noncausal inference')
                model_id=f'{method}_{seed}';models.append(model_id);scores.append(probability)
                p=probability[selection,2]
                for channel in ('q/left_knee_joint','q/right_knee_joint','left/hand_vel/x','right/hand_vel/x','base_lin_vel_b/x'):
                    ids=np.flatnonzero(names==channel)
                    if not len(ids):continue
                    signal=x[selection,int(ids[0])];peak=spectrum(p);signal_peak=spectrum(signal)
                    if peak is None or signal_peak is None:continue
                    correlations=[]
                    for lag in range(-round(1/dt),round(1/dt)+1,5):
                        a,b=(p[-lag:],signal[:lag]) if lag<0 else (p[:-lag],signal[lag:]) if lag>0 else (p,signal)
                        if a.std()>1e-7 and b.std()>1e-7:correlations.append((float(np.corrcoef(a,b)[0,1]),lag*dt))
                    correlation,lag=max(correlations,key=lambda v:abs(v[0]))
                    rows.append(dict(run_id=e['run_id'],scene_id=e['scene_id'],split=e['split'],group=e['group'],
                        model=model_id,channel=channel,probability_std=float(p.std()),score_peak_hz=peak,
                        signal_peak_hz=signal_peak,zero_lag_r=float(np.corrcoef(p,signal)[0,1]),max_abs_lag_r=correlation,lag_s=lag,
                        independent_confirmation=False))
        np.savez_compressed(out/(e['run_id']+'.npz'),probabilities=np.stack(scores),model_names=np.asarray(models),timestamps=ts)
        provenance.append(dict(run_id=e['run_id'],group=e['group'],split=e['split'],observations_sha256=sha(path),
            models={model:sha(train/model/'model.pt') for model in models}))
        print('ACTUAL_FROZEN_INFERENCE',e['scene_id'],e['split'],len(x),flush=True)
    with (out/'MULTICONDITION_SPECTRAL_LAG.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    write(out/'complete.json',dict(episodes=len(episodes),groups=len({e['group'] for e in episodes}),rows=len(rows),
        provenance=provenance,source_sha256=sha(__file__),test_confirmation_observation_files_opened=0,new_training_steps=0,
        interpretation='Multiple already-used conditions. Descriptive frequency/lag association only, not causal attribution.',
        exact_matched_empty_heavy_wall_controls_available=False))


if __name__=='__main__':main()
