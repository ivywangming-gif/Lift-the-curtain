"""Measure actual curtain trials; no relabeling, simulation or model fitting."""
import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from run_sim5090_v1 import ROOT,read,write,sha


def main():
    out=ROOT/'outputs/round4070_comprehensive_traversability/sim5090_v5'
    target=out/'diagnostics/curtain_execution_audit_v1';target.mkdir(parents=True,exist_ok=True)
    runs=['BI_A01_BASIC_CLOTH_d0_s31_right_repair2_repair4',
          'BI_A01_BASIC_CLOTH_d0_s31_right_executor5',
          'BI_A01_BASIC_CLOTH_d0_s31_right_executor5_repair6']
    rows=[];provenance=[];fig,axes=plt.subplots(3,1,figsize=(11,9),constrained_layout=True)
    for name in runs:
        run=out/'raw'/name
        if not (run/'summary.json').exists():continue
        s=read(run/'summary.json');steps=read(run/'steps.json')
        with np.load(run/'synchronized_bilateral_diagnostic.npz') as f:
            a={k:f[k] for k in ('step','physics_time_s','root','q','q_cmd','hand_pos','hand_depth_from_surface_m','hand_velocity_native','projected_gravity_b','probe_command_world_m')}
        phase=np.asarray([r['phase'] for r in steps[:len(a['step'])]])
        interaction=read(run/'cloth_hand_interaction_diagnostic.json')
        for p in ('ARMS_EXTENDED','CENTRAL_PROBE','UNLOAD','REPOSITION','SIDE_EXTEND','SIDE_PROBE','PASSAGE','RETREAT'):
            ix=np.flatnonzero(phase==p)
            if not len(ix):continue
            first,last=ix[0],ix[-1];contacts=[r for r in interaction if first<=r['step']<=last]
            row=dict(task_id=name,phase=p,duration_s=len(ix)*.005,root_start_x=float(a['root'][first,0]),root_end_x=float(a['root'][last,0]),
                root_delta_x=float(a['root'][last,0]-a['root'][first,0]),root_delta_z=float(a['root'][last,2]-a['root'][first,2]),
                end_y=float(a['root'][last,1]),upper_tracking_rms=float(np.sqrt(np.mean((a['q'][ix,15:]-a['q_cmd'][ix,15:])**2))))
            for h,side in enumerate(('left','right')):
                row[side+'_world_FK_delta_x']=float(a['hand_pos'][last,h,0]-a['hand_pos'][first,h,0])
                row[side+'_maximum_native_front_depth']=float(a['hand_depth_from_surface_m'][ix,h].max())
                row[side+'_maximum_hand_height']=float(a['hand_pos'][ix,h,2].max())
                row[side+'_interaction_candidate_samples']=sum(r['interaction_candidate_each'][h] for r in contacts)
                row[side+'_max_near_native_bounds_cloth_deformation']=max((r['hands'][h]['maximum_displacement_near_native_hand_bounds_m'] for r in contacts),default=0.)
            rows.append(row)
        time=a['step']*.005;selection=np.isin(phase,('ARMS_EXTENDED','CENTRAL_PROBE','UNLOAD','REPOSITION','SIDE_EXTEND','SIDE_PROBE','PASSAGE'))
        axes[0].plot(time[selection],a['root'][selection,0]-5.4,label=name.replace('BI_A01_BASIC_CLOTH_d0_s31_right','cloth'))
        axes[1].plot(time[selection],a['hand_depth_from_surface_m'][selection].max(1))
        axes[2].plot(time[selection],a['root'][selection,2])
        provenance.append(dict(task_id=name,status=s['status'],hard_stop=s.get('hard_stop'),
            reference_reason=s.get('reference_reason'),unlabelled=True,
            source_summary_sha256=sha(run/'summary.json'),telemetry_sha256=sha(run/'synchronized_bilateral_diagnostic.npz')))
    for ax in axes:ax.grid(alpha=.2);ax.set_xlabel('Actual control time (s)')
    axes[0].set_ylabel('Pelvis x - initial plane (m)');axes[0].legend(fontsize=7)
    axes[1].set_ylabel('Max native hand-front depth (m)');axes[1].axhline(.10,color='black',ls='--',label='Exploration budget; traversal is separate')
    axes[2].set_ylabel('Pelvis height (m)');fig.savefig(target/'ACTUAL_CURTAIN_TRAJECTORIES.png',dpi=160);plt.close(fig)
    with (target/'CURTAIN_PHASE_METRICS.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    write(target/'provenance.json',dict(trials=provenance,script_sha256=sha(__file__),new_physics_steps=0,
        contact_scope='Local native-bounds proximity + recorded cloth deformation; contact candidate is not a force/callback assertion',
        negative_label_created=False))
    print('ACTUAL_CURTAIN_AUDIT',len(provenance),'trials',len(rows),'phase rows')


if __name__=='__main__':main()
