"""Report actual selected-only physical runs, separate classification/execution."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from collections import Counter
import numpy as np
from run_sim5090_expa_r5 import D,R,read,write,catalog,done,queue,SCENES


def wilson(k,n):
    if not n:return None
    z=1.959963984540054;p=k/n;d=1+z*z/n
    mid=(p+z*z/(2*n))/d;half=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/d
    return [float(max(0,mid-half)),float(min(1,mid+half))]


def report():
    from sim5090_core_dataset import _passage_proof
    from sim5090_core_v4_dataset import raw_probe_return
    from report_sim5090_experiment_a import rigid_return_audit
    proofs={e['id']:e for e in read(D/'REFERENCE_EVIDENCE.json')['references']}
    finished=done();rows=[]
    for item in catalog():
        if item.get('input_revision')!='R2M_PROPRIO_SENSOR_ASSUMPTIONS_V1' or item['id'] not in finished:continue
        run=Path(item['run']);raw=read(run/'ordinary_skill_result.json')
        trace=read(run/'online_decision_trace.json') if (run/'online_decision_trace.json').exists() else {}
        dec=trace.get('committed_decision')or{};timing=dec.get('control_timing')or{}
        label=proofs.get(item.get('source_independent_reference'),{}).get('label',-1)
        clean=not any(raw.get(k) for k in ('physical_error','technical_error','failures'))
        ret={};passage=None
        if clean:
            ret=rigid_return_audit(run,{}) if item['scene_family']=='S3' else raw_probe_return(run,{},True)
            if dec.get('decision')=='PASSABLE':passage=_passage_proof(run)
        correct=label>=0 and dec.get('decision')==('PASSABLE' if label==1 else 'BLOCKED')
        success=bool(correct and clean and raw.get('phase')=='complete' and ret.get('valid') and (label==0 or passage))
        rows.append(dict(id=item['id'],scene=item['scene_family'],split=item['split'],physical_family=item['physical_family'],reference_label=label,
            decision=dec.get('decision'),source=dec.get('decision_source'),classification_correct=correct,task_success=success,
            return_valid=ret.get('valid',False),independent_passage_proof=passage,return_audit=ret,
            elapsed_decision_s=dec.get('elapsed_probe_s'),control_timing=timing,
            actual_stop_latency_s=None if timing.get('t_actual_advance_stopped') is None else timing['t_actual_advance_stopped']-timing['t_committed_decision'],
            physical_error=raw.get('physical_error'),technical_error=raw.get('technical_error'),
            native_steps=raw.get('native_steps',0),checkpoint=trace.get('fit'),
            inference_ms_p95=trace.get('inference_time_ms_p95'),run=str(run)))
    def metrics(rr):
        p=[r for r in rr if r['reference_label']==1];b=[r for r in rr if r['reference_label']==0]
        pc=sum(r['classification_correct'] for r in p);bc=sum(r['classification_correct'] for r in b)
        ps=sum(r['task_success'] for r in p);bs=sum(r['task_success'] for r in b)
        return dict(executed=len(rr),P=len(p),B=len(b),P_classification_correct=pc,B_classification_correct=bc,
            P_full_task_success=ps,B_full_return_success=bs,FP=sum(r['decision']=='PASSABLE' for r in b),FN=sum(r['decision']=='BLOCKED' for r in p),
            balanced_task_success=(ps/len(p)+bs/len(b))/2 if p and b else None,
            active_correct_B=sum(r['decision']=='BLOCKED' and r['source']=='EARLY_EVIDENCE_BLOCKED' for r in b),
            B_budget_fallback=sum(r['source']=='BUDGET_FALLBACK_BLOCKED' for r in b),
            independent_protection=sum(bool(r['physical_error']) for r in rr),no_decision=sum(r['decision'] is None for r in rr))
    result=dict(utc=queue.now(),rows=rows,overall=metrics(rows),scenes={s:metrics([r for r in rows if r['scene']==s]) for s,_,_ in SCENES},
        research_complete=False,development_not_unseen_confirmation=True,old_reference_videos_not_model_evidence=True)
    write(D/'r2m_final_v1/ONLINE_ACTUAL_RESULTS.json',result)
    result['uncertainty']=dict(
        interpretation='Wilson 95% binomial intervals for these development episodes only; correlated physical families are not independent risk certification',
        full_task_success_wilson95=wilson(sum(r['task_success'] for r in rows),len(rows)),
        FP_wilson95=wilson(result['overall']['FP'],result['overall']['B']),
        FN_wilson95=wilson(result['overall']['FN'],result['overall']['P']))
    write(D/'r2m_final_v1/ONLINE_ACTUAL_RESULTS.json',result)
    for row in rows:
        plot_actual(row)
        plot_mechanism(row)
    return result


def plot_actual(row):
    target=D/'r2m_final_v1/figures'/f'{row["id"]}.png'
    run=Path(row['run'])
    if target.exists() or not (run/'r5_actual_online_inputs.npz').exists():return
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    with np.load(run/'r5_actual_online_inputs.npz') as z:
        x=z['observations'];names=z['feature_names'].tolist();times=z['timestamps']
    trace=read(run/'online_decision_trace.json');tt=np.array([r['simulation_time_s'] for r in trace['trace']]);pp=[r['p_trav'] for r in trace['trace']]
    start=tt[0];decision=(trace.get('committed_decision')or{}).get('simulation_time_s')
    with np.load(run/'standing_trace.npz') as z:
        t=z['time_s'];tip=z['tip']
    scene=read(run/'effective_scene.json')['asset']['scene_config'];plane=scene['geometry']['center_x_m']
    fig,axes=plt.subplots(4,1,figsize=(10,9),sharex=True)
    mask=(t>=start-.5)&(t<=tt[-1]+2.)
    for h,side in enumerate(('left','right')):
        axes[0].plot(t[mask]-start,(tip[mask,h,0]-plane)*100,label=f'{side}: actual depth (evaluation only)')
        col=names.index(side+'/reference_progress/x');axes[1].plot(times-start,x[:,col]*100,label=side+' reference progress')
        js=[j for j,n in enumerate(names) if n.startswith('tracking_error/'+side+'_') and any(k in n for k in ('shoulder','elbow','wrist'))]
        axes[2].plot(times-start,np.sqrt(np.mean(x[:,js]**2,axis=1)),label=side+' tracking RMS')
    axes[0].axhline(0,color='gray',ls=':');axes[0].set_ylabel('Depth cm')
    axes[1].set_ylabel('Reference cm');axes[2].set_ylabel('Tracking rad')
    axes[3].plot(tt-start,pp,label='saved actual R2-M p_trav');axes[3].set_ylim(-.05,1.05);axes[3].set_ylabel('Probability');axes[3].set_xlabel('Seconds from first legal probe observation')
    for ax in axes:
        if decision is not None:ax.axvline(decision-start,color='red',ls='--',label='committed decision')
        ax.grid(alpha=.2);ax.legend(loc='best',fontsize=8)
    fig.suptitle(row['scene']+' / actual R2-M / '+str(row['decision'])+' / task success='+str(row['task_success']))
    fig.tight_layout();target.parent.mkdir(parents=True,exist_ok=True);fig.savefig(target,dpi=150);plt.close(fig)


def plot_mechanism(row):
    target=D/'r2m_final_v1/figures'/f'{row["id"]}_mechanism_v2.png'
    run=Path(row['run'])
    if target.exists() or not (run/'r5_actual_online_inputs.npz').exists():return
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    with np.load(run/'r5_actual_online_inputs.npz') as z:
        x=z['observations'];names=z['feature_names'].tolist();times=z['timestamps']
    trace=read(run/'online_decision_trace.json');rr=trace['trace']
    tt=np.array([r['simulation_time_s'] for r in rr]);start=tt[0]
    decision=(trace.get('committed_decision')or{}).get('simulation_time_s')
    with np.load(run/'standing_trace.npz') as z:t=z['time_s'];tip=z['tip']
    plane=read(run/'effective_scene.json')['asset']['scene_config']['geometry']['center_x_m']
    mask=(t>=start-.5)&(t<=tt[-1]+1.)
    fig,axes=plt.subplots(7,1,figsize=(11,14),sharex=True)
    for h,side in enumerate(('left','right')):
        axes[0].plot(t[mask]-start,(tip[mask,h,0]-plane)*100,label=side+' actual depth (audit geometry)')
        speed=np.gradient(tip[:,h,0],t)
        axes[1].plot(t[mask]-start,speed[mask],label=side+' actual 200Hz forward speed')
        axes[2].plot(times-start,x[:,names.index(side+'/reference_progress/x')]*100,label=side+' executed reference')
        for ax,prefix in ((axes[3],'tracking_error/'),(axes[4],'effort/')):
            js=[j for j,n in enumerate(names) if n.startswith(prefix+side+'_') and any(k in n for k in ('shoulder','elbow','wrist'))]
            if js:ax.plot(times-start,np.sqrt(np.mean(x[:,js]**2,axis=1)),label=side+' '+('tracking RMS' if prefix.startswith('tracking') else 'PD-command proxy RMS'))
    gravity=[j for j,n in enumerate(names) if 'gravity' in n]
    for j in gravity:axes[5].plot(times-start,x[:,j],label=names[j])
    axes[6].plot(tt-start,[r['p_trav'] for r in rr],label='saved online R2-M p_trav');axes[6].set_ylim(-.05,1.05)
    labels=['Depth cm','Speed m/s','Reference cm','Tracking rad','Proxy Nm','Legal IMU gravity','Probability']
    for ax,label in zip(axes,labels):
        ax.set_ylabel(label);ax.grid(alpha=.2);ax.legend(fontsize=8,loc='best')
        if decision is not None:
            ax.axvline(decision-start,color='red',ls='--')
            if times[-1]>decision:ax.axvspan(decision-start,max(t[mask][-1],tt[-1])-start,color='gray',alpha=.12)
    axes[-1].set_xlabel('Seconds since first legal probe observation; red = committed decision, gray = post-decision evidence')
    fig.suptitle(row['id']+'\nActual saved causal inputs and independent geometry audit; no future data used to explain earlier decisions',fontsize=10)
    fig.tight_layout();target.parent.mkdir(parents=True,exist_ok=True);fig.savefig(target,dpi=130);plt.close(fig)


if __name__=='__main__':
    import json
    print(json.dumps(report()['overall']))
