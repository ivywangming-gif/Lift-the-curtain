"""Actual same-clock hand/cloth/corridor curves; no reconstructed physics."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from run_sim5090_ordinary_skills_queue import ROOT,read,sha

REP=ROOT/'research/round4070_comprehensive_traversability/sim5090_skills_v1'

def main():
    results=read(REP/'DIAGONAL_SWEEP_ACTUAL_RESULTS.json')
    out=REP/'DIAGONAL_SWEEP_FIGURES';out.mkdir(exist_ok=True)
    for trial in results['trials']:
        m=trial['mechanism'];rows=m['records'];t=np.array([r['time_s']for r in rows]);nudge=np.array([r['phase']=='nudge'for r in rows]);tip=np.array([r['active_tip_root_m']for r in rows]);origin=tip[np.flatnonzero(nudge)[0]] if nudge.any() else tip[0]
        fig,axes=plt.subplots(3,1,figsize=(10,8),sharex=True)
        axes[0].plot(t,100*(tip[:,0]-origin[0]),label='Actual fixed tip X in root (audit only)')
        axes[0].plot(t,100*(tip[:,1]-origin[1]),label='Actual tip Y in root')
        axes[0].set_ylabel('Hand displacement (cm)');axes[0].legend(fontsize=8)
        side=np.maximum(abs(np.array([r['max_cloth_signed_lateral_m']for r in rows])),abs(np.array([r['min_cloth_signed_lateral_m']for r in rows])))
        axes[1].plot(t,100*side,label='Max actual cloth lateral displacement')
        axes[1].plot(t,100*np.array([r['max_cloth_forward_m']for r in rows]),label='Max actual cloth forward displacement')
        axes[1].set_ylabel('Cloth displacement (cm)');axes[1].legend(fontsize=8)
        axes[2].plot(t,[r['body_corridor_clear_fraction']for r in rows],label='Conservative all-X YZ body-corridor clearance')
        axes[2].plot(t,[r['hand_height_corridor_clear_fraction']for r in rows],label='Hand-height strip clearance',linestyle='--')
        axes[2].set_ylabel('Clear fraction');axes[2].set_xlabel('Actual native physics time (s)');axes[2].legend(fontsize=8)
        for ax in axes:
            if nudge.any():ax.axvspan(t[nudge][0],t[nudge][-1],alpha=.13,color='orange',label='Stationary nudge')
            ax.grid(alpha=.2)
        fig.suptitle(trial['id']+'\n'+str(trial.get('physical_error')or trial.get('technical_error')or trial['phase']),fontsize=10)
        fig.tight_layout();fig.savefig(out/(trial['id']+'.png'),dpi=160);plt.close(fig)
    (out/'PROVENANCE.json').write_text(json.dumps(dict(source=str(REP/'DIAGONAL_SWEEP_ACTUAL_RESULTS.json'),sha256=sha(REP/'DIAGONAL_SWEEP_ACTUAL_RESULTS.json'),figures=len(results['trials']),raw_trials_unchanged=True,privileged_cloth_geometry_for_evaluation_only=True),indent=2)+'\n')

if __name__=='__main__':main()
