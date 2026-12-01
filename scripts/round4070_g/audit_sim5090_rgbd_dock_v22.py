"""Recompute the actual V22 stopped-pose transition and truncated contact run."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from run_sim5090_v1 import ROOT, read, write, sha


def main():
    out=ROOT/'outputs/round4070_comprehensive_traversability/sim5090_skills_v1'
    report=ROOT/'research/round4070_comprehensive_traversability/sim5090_skills_v1'
    run=out/'ordinary_skills_queue/ordinary_v22_rgbd_governed_raise_dock_s7351'
    result=read(run/'ordinary_skill_result.json');commands=read(run/'ordinary_commands.json')
    failure=read(run/'cloth_skill_result.json')['failure_sample']
    with np.load(run/'standing_trace.npz') as z:
        trace={k:z[k] for k in ('time_s','phase','root','tip')}
    t=trace['time_s'];root=trace['root'];prep=trace['phase']=='normal_probe_prepare'
    events=commands['events'];rows=commands['rows']
    prepare=[r for r in rows if r['phase']=='normal_probe_prepare']
    def native_at(time):return root[int(np.argmin(abs(t-time))),:3]
    stop=result['stop_info'];brake=native_at(stop['stop_command_time_s']);settled=native_at(stop['stopped_sim_time_s'])
    audit=dict(schema='RGBD_DOCK_V22_REAL_RUN_AUDIT_V1',episode=run.name,
        sources={str(run/f):sha(run/f) for f in ('ordinary_skill_result.json','ordinary_commands.json','standing_trace.npz','cloth_skill_result.json')},
        source_scope='Saved same actual Native episode only; no continuation beyond guard, no counterfactual success',
        vision_loss_stop_and_stationary_recovery_exercised=any(e['reason']=='FRESH_RGBD_RECOVERED_WHILE_STOPPED_REMEASURE_GOAL' for e in events),
        stop_command_s=stop['stop_command_time_s'],settled_s=stop['stopped_sim_time_s'],
        native_braking_displacement_audit_only_m=(settled-brake).tolist(),
        visual_body_gap_at_stop_m=stop['visual_body_gap_at_stop_m'],
        native_initial_tip_gap_m=result['initial_tip_gap_m'],
        preparation=dict(recorded_commands=len(prepare),governed_commands=sum(r.get('governor_scale',1)<.999 for r in prepare),
            start_s=float(t[prep][0]),last_s=float(t[prep][-1]),
            actual_pelvis_height_range_m=[float(root[prep,2].min()),float(root[prep,2].max())],
            reached_preserved_probe_reference=any(e['phase']=='extend' for e in events)),
        guard=dict(time_s=failure['time_s'],hand=failure['hand'],reason=failure['reason'],
            native_surface_max_abs_x_mps=failure['hand_surface_max_abs_x_speed_mps'],
            native_surface_max_norm_mps=failure['hand_surface_max_speed_mps']),
        actual_max_probe_depth_m=result['peak_depth_behind_initial_plane_m'],
        full_probe_and_return_accepted=False,all_body_passage=False,
        inference='RGBD reached an initial fingertip geometry comparable to the successful controlled stand-off. One governed preparation completed; subsequent contact dynamics still failed. No robustness or passage certification.',
        no_traversability_model=True)
    write(report/'RGBD_DOCK_V22_REAL_RUN_AUDIT.json',audit)
    fig,axes=plt.subplots(3,1,figsize=(12,9),sharex=True)
    axes[0].plot(t,root[:,0],label='Native pelvis X (audit only)');axes[0].set_ylabel('World X (m)')
    axes[1].plot(t,root[:,2],label='Actual pelvis height');axes[1].set_ylabel('Height (m)')
    for h,name in enumerate(('Left','Right')):axes[2].plot(t,(trace['tip'][:,h,0]-.72)*100,label=name+' actual fingertip')
    axes[2].axhline(0,color='k',ls=':');axes[2].axhline(10,color='k',ls='--',label='Nominal 10 cm')
    axes[2].set_ylabel('Depth behind initial plane (cm)');axes[2].set_xlabel('Actual simulation time (s)')
    for ax in axes:
        ax.axvline(stop['stop_command_time_s'],color='tab:orange',ls='--',label='Stop command')
        ax.axvspan(float(t[prep][0]),float(t[prep][-1]),color='tab:blue',alpha=.1,label='Governed raising')
        ax.axvline(failure['time_s'],color='red',ls='--',label='Technical guard; history ends')
        ax.grid(alpha=.25);ax.legend(fontsize=8,loc='best')
    fig.suptitle('Same real RGB-D episode: approach, stop, governed raising, truncated contact\nNO TRAVERSABILITY MODEL; no full probe/return or passage certification')
    fig.tight_layout();target=report/'ORDINARY_SKILL_FIGURES/RGBD_DOCK_V22_ACTUAL.png';target.parent.mkdir(exist_ok=True)
    fig.savefig(target,dpi=150);plt.close(fig)
    print(json.dumps(audit,ensure_ascii=False))


if __name__=='__main__':main()
