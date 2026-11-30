"""Summarize completed technical diagnostics without promoting process completion to skills."""
from datetime import datetime,timezone
from pathlib import Path
import csv
import numpy as np
from run_sim5090_v1 import ROOT,read,write,sha
from analyze_sim5090_foundation import load_raw

OUT=ROOT/'outputs/round4070_comprehensive_traversability/sim5090_skills_v1'
REPORT=ROOT/'research/round4070_comprehensive_traversability/sim5090_skills_v1'

def report():
    state=read(OUT/'PROGRESS_CHECKPOINT.json');rows=[]
    for finished in state['completed']:
        name=finished['id']
        if not name.startswith('technical_'):continue
        run=OUT/'queue'/name;p=run/'summary.json';contact=run/'foundation_contact_result.json'
        s=read(p) if p.exists() else {};r=read(contact) if contact.exists() else {}
        final=read(run/'final_physics_state.json') if (run/'final_physics_state.json').exists() else {}
        row=dict(id=name,queue_status=finished['status'],native_kit_initialized=(run/'run_config.json').exists(),
                 native_physics_steps=s.get('native_physics_steps',final.get('native_physics_steps',0)),
                 native_failures=s.get('failures'),physical_error=r.get('physical_error'),
                 actual_updates=s.get('actual_updates',0),checks=r.get('checks'),
                 actual_contact_capabilities=r.get('capabilities_passed'),
                 reason=finished.get('reason'),resource_peak=s.get('resource_peak'),summary_sha256=sha(p) if p.exists() else None,
                 contact_result_sha256=sha(contact) if contact.exists() else None)
        if (run/'proprio_200hz/index.json').exists():
            raw=load_raw(run);row['raw_index_sha256']=sha(run/'proprio_200hz/index.json')
            row['actual_raw_samples']=len(raw['step'])
            row['timestamps_contiguous_200hz']=bool(np.allclose(np.diff(raw['time']),.005,atol=1.e-8))
        if r:
            row['phases']={k:{f:v.get(f) for f in ('duration_s','root_displacement_m','palm_displacement_each_m','palm_tracking_rmse_m','palm_gap_rmse_m','max_command_mps','pelvis_p10_m')} for k,v in r['phases'].items()}
            row['physical_response']=r.get('physical_response');row['failure_sample']=r.get('failure_sample')
        rows.append(row)
    ledger=read(OUT/'budget_ledger.json');used=len(list(OUT.rglob('run_config.json')))+len(list(OUT.glob('render_baseline_*.log')))
    updates=sum(len(read(p)) for p in OUT.rglob('training_updates.json'))
    protected=read(OUT/'continuation_v19_initial_state.json')['dirty_scene_sha256']
    changes=[str(p) for p,h in protected.items() if sha(ROOT/p)!=h]
    latest=max(OUT.glob('skill_queue_v*.json'),key=lambda p:int(p.stem.split('_v')[-1]))
    result=dict(schema='SIM5090_STAGE1_TECHNICAL_RESULTS_V1',utc=datetime.now(timezone.utc).isoformat(),
        jobs=rows,completed_diagnostic_job_ids=[r['id'] for r in rows if r['queue_status']=='COMPLETED'],
        queue_state={k:state.get(k) for k in ('status','current_job','heartbeat_utc','remaining_jobs')},
        budget=dict(used_native_launches=used,cap_native_launches=ledger['events'][-1]['new_total_native_invocations'],
            used_training_updates=updates,cap_training_updates=ledger['events'][-1]['new_total_training_updates'],
            remaining_updates=ledger['events'][-1]['new_total_training_updates']-updates,
            original_ledger_preserved=True,ledger_sha256=sha(OUT/'budget_ledger.json')),
        original_actor_sha256=sha(ROOT/'external_inputs/falcon/g1_29dof.onnx'),protected_dirty_scene_count=len(protected),protected_dirty_scene_changes=changes,
        stage1_contact_certified=False,stage2_opening_started_this_revision=False,checkpoint192='QUARANTINED_NO_FURTHER_PPO',
        primary_controller='Original frozen FALCON + corrected reference, official maximum height .75m',
        official_command_resampling=dict(source='/home/ivy/robotics/FALCON-original/humanoidverse/envs/decoupled_locomotion/decoupled_locomotion_stand_height_waist_wbc_ma.py:171',
            sampled_linear_velocity_norm_le_02_zeroed=True,
            implication='0.025m/s crawling is not directly covered by sampled training commands. Plausible contributor, not a causal proof; do not increase actual physical protection caps.'),
        native_manifest=dict(path=str(latest),sha256=sha(latest),source_snapshot=read(latest)['source_snapshot']),
        representative_video_count=3,representative_video_cap=8,formal_supervised_acquisition_paused=True,research_complete=False)
    write(REPORT/'STAGE1_TECHNICAL_RESULTS.json',result)
    with (REPORT/'STAGE1_TECHNICAL_RUNS.csv').open('w',newline='') as f:
        cols=['id','queue_status','native_physics_steps','native_failures','physical_error','actual_updates','actual_contact_capabilities']
        w=csv.DictWriter(f,cols,extrasaction='ignore',lineterminator='\n');w.writeheader();w.writerows(rows)
    # Unfiltered, actual sample time. These are palm-centroid speeds, not
    # rubber-hand-link guard measurements; the distinction stays in labels.
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(3,1,figsize=(11,8),sharex=True)
    for name,label in [('technical_v27_empty_legacy6300','Empty .80m / .025m/s'),('technical_v33_empty_officialheight','Empty .75m / .025m/s'),('technical_v33_normal_officialheight','Cloth .75m / .025m/s'),('technical_v36_empty_clearinit_08_fix','Empty .75m / .080m/s'),('technical_v37_empty_continuous_gait','Empty .75m / .080m/s, continuous gait')]:
        run=OUT/'queue'/name
        if not (run/'summary.json').exists() or not (run/'proprio_200hz/index.json').exists():continue
        a=load_raw(run);t=a['time'];i=int(np.argmin(abs(t-14)));root=a['root'][:,0]
        ax[0].plot(t,root[:,0]-root[i,0],label=label,lw=.8)
        ax[1].plot(t,root[:,1]-root[i,1],lw=.8)
        ax[2].plot(t,a['palm_velocity'][:,0,0,0],lw=.6)
    ax[0].set_ylabel('World X displacement (m)');ax[0].legend(fontsize=8)
    ax[1].set_ylabel('World Y displacement (m)')
    ax[2].set_ylabel('L palm centroid VX (m/s)');ax[2].set_xlabel('Actual simulation time (s)')
    for a in ax:a.grid(alpha=.2)
    fig.tight_layout();fig.savefig(REPORT/'STAGE1_PAIRED_ACTUAL_MOTION.png',dpi=140);plt.close(fig)
    print(result['queue_state']);print(result['budget']);print('diagnostics',len(rows),'steps',sum(r['native_physics_steps'] or 0 for r in rows),'dirty changes',len(changes))
    return result
if __name__=='__main__':report()
