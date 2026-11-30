"""Read-only, censored-history diagnostics for the V63+ concrete repair runs."""
import csv
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from analyze_sim5090_foundation import load_raw
from run_sim5090_v1 import ROOT,read,write,sha
from run_sim5090_falcon_skill_queue import OUT
from lift_curtain.control.falcon_contract import OFFICIAL_POLICY_JOINT_ORDER,JOINT_EFFORT_LIMIT

REPORT=ROOT/'research/round4070_comprehensive_traversability/sim5090_skills_v1'


def evidence(run):
    raw=load_raw(run);z=np.load(run/'standing_trace.npz');t=z['time_s']
    if not np.allclose(t,raw['time'],atol=1.e-8):raise ValueError('RAW_TRACE_CLOCK_ALIGNMENT')
    contract=read(run/'native_contract.json');order=[contract['joint_names'].index(n) for n in OFFICIAL_POLICY_JOINT_ORDER]
    q=raw['q'][:,0,order];target=raw['q_cmd'][:,0,order]
    error=np.sqrt(np.mean((target[:,15:].reshape(-1,2,7)-q[:,15:].reshape(-1,2,7))**2,axis=-1))
    effort=(abs(raw['effort'][:,0,order])/np.asarray(JOINT_EFFORT_LIMIT))[:,15:].reshape(-1,2,7).max(-1)
    return raw,z,error,effort,target,q


def audit(run):
    raw,z,error,effort,target,q=evidence(run);t=z['time_s'];result=read(run/'standing_result.json')
    final=t>=t[-1]-.75;start=int(np.argmin(abs(t-13.5)));probe=z['phase']=='extend'
    active=np.isin(z['phase'],['extend','hold']);rows=read(run/'proprio_200hz/index.json')['chunks']
    out=dict(id=run.name,native_steps=result['native_steps'],physical_error=result['physical_error'],
        program_complete=result['program_complete'],incomplete=result.get('technical_incomplete_reason'),
        terminal_s=float(t[-1]),terminal_phase=str(z['phase'][-1]),
        source_sha256={str(run/p):sha(run/p) for p in ('standing_result.json','standing_trace.npz','run_config.json','proprio_200hz/index.json')},
        raw_sha256_valid=all(sha(c['path'])==c['sha256'] for c in rows),raw_chunks=len(rows),
        initial_sample_time_s=float(t[start]),initial_tip_depth_each_m=(z['tip'][start,:,0]-.72).tolist(),
        initial_hand_x_difference_m=float(abs(np.diff(z['tip'][start,:,0])[0])),
        tracking_peak_each_rad=error[final].max(0).tolist(),effort_peak_each_fraction=effort[final].max(0).tolist(),
        native_hand_link_velocity_peak_mps=np.max(abs(z['hand_link_velocity'][final]),axis=0).tolist(),
        native_hand_angular_velocity_peak_rad_s=np.max(abs(z['hand_link_angular_velocity'][final]),axis=0).tolist(),
        actor_output_step_peak=float(np.max(abs(np.diff(raw['action'][final,0],axis=0)))) if final.sum()>1 else None,
        upper_reference_step_peak_rad=float(np.max(abs(np.diff(raw['upper_ref'][final,0],axis=0)))) if final.sum()>1 else None,
        pd_target_step_peak_rad=float(np.max(abs(np.diff(target[final,15:],axis=0)))) if final.sum()>1 else None,
        base_command_max_mps=float(abs(z['command']).max()),supervised_label_created=False,
        guard_sample=result.get('failure_sample'),events=result.get('dock_events'))
    if active.any():
        i=np.flatnonzero(probe)[0];m=active
        out.update(max_observed_depth_each_m=np.max(z['tip'][m,:,0]-.72,axis=0).tolist(),
            tip_progress_each_m=np.max(z['tip'][m,:,0]-z['tip'][i,:,0],axis=0).tolist(),
            probe_root_min_height_change_m=float(z['root'][m,2].min()-z['root'][i,2]),
            probe_root_max_backward_m=float(z['root'][i,0]-z['root'][m,0].min()),
            probe_command_max_mps=float(abs(z['command'][m]).max()))
    retreat=np.flatnonzero(z['phase']=='retract')
    if len(retreat):
        a=retreat[0];b=len(t)-1;finalmask=t>=t[-1]-1
        back=z['tip'][a,:,0]-z['tip'][b,:,0]
        drop=z['tip'][a,:,2]-z['tip'][a:,:,2].min(0)
        posture=np.isin(z['phase'],['extend','hold','retract','recovered'])
        excursion=np.max(abs(z['tip'][posture,:,2]-z['tip'][start,:,2]),axis=0)
        out['actual_retreat']=dict(start_s=float(t[a]),backward_world_each_m=back.tolist(),
            maximum_tip_height_drop_each_m=drop.tolist(),final_tracking_each_rad=error[finalmask].mean(0).tolist(),
            maximum_height_excursion_from_quiet_each_m=excursion.tolist(),
            final_effort_each_fraction=effort[finalmask].mean(0).tolist(),
            physical_disengagement_practical_check=bool(result['program_complete'] and not result['physical_error']
                and np.all(back>=.02) and np.all(drop<=.10) and np.all(excursion<=.15) and np.all(error[finalmask].mean(0)<=error[start]+.05)),
            interpretation='Independent actual motion check, not a passage label. Require both>=20mm retreat,<=100mm retreat height loss,<=150mm total height excursion, no guard, and tracking<=quiet+0.05rad. Program stage alone never proves retraction.')
    return out


def sustained_onset(t,value,threshold,n=20):
    hit=np.convolve((value>threshold).astype(int),np.ones(n,dtype=int),'valid')
    ids=np.flatnonzero(hit>=n)
    return float(t[ids[0]]) if len(ids) else None


def matched(version):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    reference=OUT/'queue'/('standing_v61_E5_nowall_control' if version==61 else 'standing_v65_nowall')
    if not (reference/'standing_trace.npz').exists():return []
    base=evidence(reference);rows=[];fig,ax=plt.subplots(3,2,figsize=(13,10),layout='constrained')
    for gap in (0,2,4,6,8):
        name=reference.name if gap==0 else f'standing_v{version}_'+('E5_' if version==61 else '')+f'wall{gap:02d}'
        p=OUT/'queue'/name
        if not (p/'standing_result.json').exists():continue
        raw,z,error,effort,target,q=evidence(p);t=z['time_s'];select=t>=14
        color={0:'black',2:'tab:purple',4:'tab:red',6:'tab:orange',8:'tab:blue'}[gap]
        for h in range(2):
            ax[0,h].plot(t[select]-14,100*(z['tip'][select,h,0]-.72),label=f'{gap}cm wall' if gap else 'no wall',color=color)
            ax[1,h].plot(t[select]-14,error[select,h],color=color)
            ax[2,h].plot(t[select]-14,effort[select,h],color=color)
        n=min(len(t),len(base[1]['time_s']));tt=t[:n];mask=tt>=14
        if not np.allclose(tt,base[1]['time_s'][:n],atol=1.e-8):raise ValueError('MATCHED_CLOCKS_DIFFER')
        delta=abs(z['tip'][:n,:,0]-base[1]['tip'][:n,:,0]);de=abs(error[:n]-base[2][:n]);df=abs(effort[:n]-base[3][:n])
        command_diff=abs(target[:n]-base[4][:n]).max(1);changes=np.flatnonzero((command_diff>1.e-4)&mask)
        row=dict(id=name,wall_gap_cm=gap,actual_terminal_s=float(t[-1]),common_end_s=float(tt[-1]),
            observed_probe=bool(mask.any()),first_pd_target_difference_s=float(tt[changes[0]]) if len(changes) else None,
            cutoff='Only common recorded pre-protection times. Response-dependent reference changes are reported; no future padding or labels.',
            preprobe_q_max_difference_rad=float(abs(q[:n][tt<14]-base[5][:n][tt<14]).max()) if (tt<14).any() else None)
        for h,side in enumerate(('left','right')):
            for key,value,threshold in [('tip5mm',delta[:,h],.005),('tracking003rad',de[:,h],.03),('effort01fraction',df[:,h],.10)]:
                row[side+'_'+key+'_100ms_onset_s']=sustained_onset(tt[mask],value[mask],threshold) if mask.sum()>=20 else None
        rows.append(row)
    for h,side in enumerate(('Left','Right')):
        for j,label in enumerate(('Fixed native tip depth (cm)','Tracking RMS (rad)','Effort / motor limit')):
            ax[j,h].set(xlabel='Time from common probe start (s)',ylabel=label,title=side);ax[j,h].grid(alpha=.25)
        ax[0,h].legend(fontsize=8)
    fig.suptitle(f'Actual matched V{version} histories; protected runs are censored, no traversability labels')
    fig.savefig(REPORT/f'HIDDEN_WALL_MATCHED_V{version}.png',dpi=150);plt.close(fig)
    return rows


def main():
    paths=[p for p in (OUT/'queue').glob('standing_v*') if (p/'standing_result.json').exists() and int(p.name.split('_')[1][1:])>=63]
    data=[audit(p) for p in sorted(paths)]
    # Keep large native vertices in raw evidence; compact report links their hash.
    for r in data:
        sample=r.get('guard_sample')
        if sample:
            for key in ('hand_surface_vertices_w','hand_surface_velocity_mps','trigger_surface_velocity_mps','actual_cloth_nodes_at_guard_m'):
                sample.pop(key,None)
    pairs=matched(61)+matched(65)
    write(REPORT/'STANDING_REPAIR_ACTUAL_RESULTS.json',dict(runs=data,matched=pairs,
        experiment_complete=False,no_supervised_labels=True,thresholds_predetermined=dict(tip_m=.005,tracking_rad=.03,effort_fraction=.10,sustain_s=.1)))
    if pairs:
        with (REPORT/'HIDDEN_WALL_MATCHED_REPAIR.csv').open('w') as f:
            w=csv.DictWriter(f,fieldnames=list(pairs[0]),lineterminator='\n');w.writeheader();w.writerows(pairs)
    print('AUDITED',len(data),'matched',len(pairs),'steps',sum(r['native_steps'] for r in data))


if __name__=='__main__':main()
