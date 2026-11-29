"""Descriptive synchronized spectral/lag audit; no fit or threshold selection."""
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from run_sim5090_v1 import ROOT,read,sha,write


def main():
    old=ROOT/'outputs/round4070_comprehensive_traversability/sim5090_v3'
    source=old/'natural_learning/wall8_dense_validation_diagnostic_v1'
    manifest=read(source/'prediction_manifest.json');obs=old/'natural_diagnostic_histories'/manifest['episode']/'observations.npz'
    if sha(obs)!=manifest['observation_sha256'] or sha(source/'dense_predictions.npz')!=manifest['dense_prediction_sha256']:raise ValueError('Frozen evidence changed')
    out=ROOT/'outputs/round4070_comprehensive_traversability/sim5090_v5/diagnostics/wall8_spectral_v1'
    out.mkdir(parents=True,exist_ok=False)
    with np.load(obs,allow_pickle=False) as a:x=a['observations'];names=a['feature_names'].tolist();time=a['timestamps'];elapsed=a['time_from_extension_s']
    with np.load(source/'dense_predictions.npz',allow_pickle=False) as a:
        score=a['probabilities'][:,:,2];models=a['model_names'].tolist()
        if not np.array_equal(a['timestamps'],time):raise ValueError('Telemetry/prediction clocks differ')
    dt=float(np.median(np.diff(time)));selection=elapsed>=8.
    selected=['q/left_knee_joint','q/right_knee_joint','base_lin_vel_b/x','base_lin_vel_b/y',
        'executed_base_command/vx','root_translation/z','projected_gravity_b/x',
        'left/hand_vel/x','right/hand_vel/x','left/hand_pos_relative_visible_estimate/x','right/hand_pos_relative_visible_estimate/x',
        'tracking_error/left_elbow_joint','tracking_error/right_elbow_joint',
        'pd_effort_proxy/left_shoulder_pitch_joint','pd_effort_proxy/right_shoulder_pitch_joint']
    def spectrum(v):
        t=np.arange(len(v));v=v-np.polyval(np.polyfit(t,v,1),t)
        power=abs(np.fft.rfft(v*np.hanning(len(v))))**2;freq=np.fft.rfftfreq(len(v),dt)
        band=(freq>=.3)&(freq<=5.);peak=float(freq[band][np.argmax(power[band])])
        return freq,power,peak
    rows=[]
    for i,model in enumerate(models):
        s=score[i,selection];_,_,sf=spectrum(s)
        for channel in selected:
            if channel not in names:continue
            y=x[selection,names.index(channel)];_,_,yf=spectrum(y)
            if y.std()<1e-7:continue
            correlations=[]
            for lag in range(-round(1/dt),round(1/dt)+1,5):
                left,right=(s[-lag:],y[:lag]) if lag<0 else (s[:-lag],y[lag:]) if lag>0 else (s,y)
                correlations.append((float(np.corrcoef(left,right)[0,1]),lag*dt))
            value,lag=max(correlations,key=lambda item:abs(item[0]))
            rows.append(dict(model=model,channel=channel,score_peak_hz=sf,signal_peak_hz=yf,
                zero_lag_r=float(np.corrcoef(s,y)[0,1]),max_abs_lag_r=value,lag_signal_after_score_s=lag,
                maximum_lag_s=1.,analysis_start_s=8.,single_used_validation_episode=True))
    with (out/'SYNCHRONIZED_SPECTRAL_LAG.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    fig,axes=plt.subplots(3,1,figsize=(11,8),constrained_layout=True)
    for i in range(5):axes[0].plot(elapsed,score[i],alpha=.65,label=models[i])
    axes[0].set(ylabel='Frozen M1 score',xlim=(8,16));axes[0].legend(fontsize=6,ncol=2)
    for channel in ('q/left_knee_joint','q/right_knee_joint','left/hand_vel/x','right/hand_vel/x'):
        y=x[:,names.index(channel)];axes[1].plot(elapsed,(y-y.mean())/max(y.std(),1e-6),label=channel)
        freq,power,_=spectrum(y[selection]);axes[2].plot(freq,power/max(power.max(),1e-9),label=channel)
    freq,power,_=spectrum(score[0,selection]);axes[2].plot(freq,power/power.max(),color='black',label='M1 score 40700')
    axes[1].set(xlim=(8,16),ylabel='Normalized telemetry',xlabel='Time from extension (s)')
    axes[2].set(xlim=(.3,5),ylabel='Normalized power',xlabel='Frequency (Hz)')
    axes[2].legend(fontsize=7);fig.savefig(out/'synchronized_evidence.png',dpi=160);fig.savefig(out/'synchronized_evidence.pdf');plt.close(fig)
    write(out/'provenance.json',dict(episode=manifest['episode'],frames=len(time),dt_s=dt,
        source_sha256=sha(source/'dense_predictions.npz'),telemetry_sha256=sha(obs),
        script_sha256=sha(__file__),actual_new_physics_steps=0,training_steps=0,
        interpretation='Temporal association in ONE already-selected Validation episode. Lag search is descriptive, not causal inference or independent confirmation.',
        independent_matched_empty_heavy_wall_controls='NOT_YET_ANALYZED; no causal attribution established'))
    print(dict(output=str(out.relative_to(ROOT)),rows=len(rows),models=len(models),frames=len(time)))


if __name__=='__main__':main()
