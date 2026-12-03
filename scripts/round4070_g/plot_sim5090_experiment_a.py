"""Scientific figures from immutable raw Experiment A runs, no simulation."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from run_sim5090_core_v4_experiment_a import A,ROOT,REV,read,write,sha
from sim5090_core_v4_dataset import load_chunks
from report_sim5090_experiment_a import R


def plot():
    out=R/'FIGURES';out.mkdir(exist_ok=True,parents=True);index=[]
    for item in read(A/'CATALOG.json')['jobs']:
        run=Path(item['run'])
        if item['protocol_revision']!=REV or not(run/'ordinary_skill_result.json').exists():continue
        try:_,raw,_=load_chunks(run,'legal_proprio_200hz')
        except(ValueError,FileNotFoundError):continue
        probe=np.isin(raw['phase'],['ADVANCE','HOLD']);ids=np.flatnonzero(probe)
        if not len(ids):continue
        trace=read(run/'online_decision_trace.json')if(run/'online_decision_trace.json').exists()else{}
        start=raw['time'][ids[0]];end=raw['time'][-1]
        fig,axes=plt.subplots(4,1,figsize=(10,10),sharex=True)
        plane=float(read(run/'effective_scene.json')['asset']['scene_config']['geometry']['center_x_m'])
        with np.load(run/'standing_trace.npz',allow_pickle=False)as z:
            mask=(z['time_s']>=start-.25);t=z['time_s'][mask]-start
            for h,side in enumerate(('left','right')):axes[0].plot(t,100*(z['tip'][mask,h,0]-plane),label=side)
        idx=read(run/'legal_proprio_200hz/index.json')['joint_names'];t=raw['time']-start
        for side in ('left','right'):
            joints=[j for j,n in enumerate(idx)if n.startswith(side+'_')and any(s in n for s in('shoulder','elbow','wrist'))]
            axes[1].plot(t,np.sqrt(np.mean((raw['q_cmd'][:,joints]-raw['q'][:,joints])**2,axis=1)),label=side)
            axes[2].plot(t,np.linalg.norm(raw['effort'][:,joints],axis=1),label=side)
        probability=[r for r in trace.get('trace',[])if r.get('p_trav')is not None]
        if probability:axes[3].plot([r['simulation_time_s']-start for r in probability],[r['p_trav']for r in probability],label='saved online p_trav')
        else:axes[3].text(.02,.5,'Independent reference; no model controls this run',transform=axes[3].transAxes)
        decision=trace.get('committed_decision')or{};timing=decision.get('control_timing')or{}
        events=[(decision.get('simulation_time_s'),'decision','red'),(timing.get('t_actual_advance_stopped'),'actual stop','orange'),(timing.get('t_retract_complete'),'return complete','green')]
        for ax,label in zip(axes,['Actual fixed-tip depth (cm)','Arm tracking RMS (rad)','Effort proxy L2 (not force)','p_trav']):
            ax.set_ylabel(label);ax.grid(alpha=.25);ax.set_xlim(-.25,end-start)
            for stamp,text,color in events:
                if stamp is not None:ax.axvline(stamp-start,color=color,ls='--',alpha=.6,label=text if ax is axes[0]else None)
            if ax.get_legend_handles_labels()[0]:ax.legend(loc='best',fontsize=8)
        axes[3].set_ylim(-.02,1.02);axes[3].set_xlabel('Time from actual probe start (s)')
        fig.suptitle(f"{item['scene_family']} / {item['method']} / DEVELOPMENT UNCALIBRATED\n{run.name}",fontsize=9)
        fig.tight_layout();p=out/(run.name+'.png');fig.savefig(p,dpi=160);plt.close(fig)
        index.append(dict(episode_id=item['id'],figure=str(p),source_index_sha256=sha(run/'legal_proprio_200hz/index.json'),sha256=sha(p)))
    write(A/'FIGURE_INDEX.json',dict(figures=index,no_synthetic_data=True));return index


if __name__=='__main__':plot()
