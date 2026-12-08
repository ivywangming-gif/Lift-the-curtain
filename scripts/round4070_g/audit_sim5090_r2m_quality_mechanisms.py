"""Measured historical failures, native geometry and wall-clock accounting.

Offline diagnostics never feed simulator truth back into the controller.
"""
import json,sys,time,os
from pathlib import Path
from collections import Counter,defaultdict
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'scripts/round4070_g')]
from run_sim5090_expa_r5 import D,BASE,read,write,sha,catalog,queue
from audit_sim5090_r2m_probe_quality import OUT,ERRORS,chunks_window
from sim5090_expa_r5_models import make_model
from collision_clearance import _rotations

def read_geometry(run,start,end):
    parts=[]
    for c in read(run/'geometry_audit_states/index.json')['chunks']:
        with np.load(c['path']) as z:
            keep=(z['time_s']>=start)&(z['time_s']<=end)
            if not keep.any():continue
            if sha(c['path'])!=c['sha256']:raise ValueError('GEOMETRY_CHUNK_HASH')
            parts.append({k:z[k][keep] for k in z.files})
    return {k:np.concatenate([p[k] for p in parts]) for k in parts[0]}

def probabilities(e,fit):
    z=torch.load(fit['checkpoint'],map_location='cpu',weights_only=True)
    if sha(fit['checkpoint'])!=fit['checkpoint_sha256']:raise ValueError('MODEL_HASH')
    m=make_model('R2-M',z['feature_names'],z['feature_groups'],z['mean'],z['std'],False)
    m.load_state_dict(z['model']);m.eval()
    with np.load(e['history']['observations_path']) as h:
        x=h['observations'];t=h['timestamps'];names=h['feature_names'].tolist()
    with torch.inference_mode():p=m(torch.tensor(x)[None],torch.tensor([len(x)]))['p_trav'][0].tolist()
    return dict(time=t.tolist(),p_trav=p,checkpoint_sha256=sha(fit['checkpoint']),offline_replay=True),x,names

def return_decomposition(row):
    run=Path(row['run']);windows=row['return_audit'];a,b=windows['baseline_window_s'];c,d=windows['final_window_s']
    with np.load(run/'standing_trace.npz') as z:
        t=z['time_s'];start=(t>=a)&(t<=b);end=(t>=c)&(t<=d)
        tip=z['palm'];root=z['root'];rot,_=_rotations(root[:,3:7],1e-4)
        rel=np.einsum('tji,thj->thi',rot,tip-root[:,:3,None].transpose(0,2,1))
        delta=tip[end].mean(0)-tip[start].mean(0);dr=root[end,:3].mean(0)-root[start,:3].mean(0)
        body=rel[end].mean(0)-rel[start].mean(0)
        refs=z['reference_local'];ref=refs[end].mean(0)-refs[start].mean(0)
    return dict(id=row['id'],scene=row['scene'],historical_return_valid=windows['valid'],world_palm_delta_LR_cm=(delta*100).tolist(),
        pelvis_delta_xyz_cm=(dr*100).tolist(),body_relative_palm_delta_LR_cm=(body*100).tolist(),
        body_relative_return_error_LR_cm=(np.linalg.norm(body,axis=-1)*100).tolist(),
        reference_delta_LR_cm=(ref*100).tolist(),existing_pelvis_range_cm=(np.array(windows['pelvis_xyz_range_m'])*100).tolist(),
        limits_and_old_result_unchanged=True,note='Body-relative orientation uses native root only for offline decomposition; not a new acceptance rule')

def historical_timing(items):
    by=defaultdict(list);peaks=[]
    for i in items:
        p=Path(i['run'])/'summary.json'
        if not p.exists():continue
        s=read(p);w=s.get('wall_s');n=s.get('native_physics_steps',0)
        if not w or not n:continue
        by[i['scene_family']].append(dict(id=i['id'],worker_loop_wall_s=w,steps=n,simulation_s=n*.005,steps_per_wall_s=n/w,sim_to_wall=n*.005/w,status=s['status']))
        peaks.append(s.get('resource_peak',{}))
    result={k:dict(n=len(v),mean_worker_wall_s=float(np.mean([r['worker_loop_wall_s'] for r in v])),median_worker_wall_s=float(np.median([r['worker_loop_wall_s'] for r in v])),median_physics_steps_per_wall_s=float(np.median([r['steps_per_wall_s'] for r in v])),median_simulation_to_wall_ratio=float(np.median([r['sim_to_wall'] for r in v]))) for k,v in by.items()}
    return dict(scenes=result,runs=by,peak_gpu_mib=max(p.get('gpu_mib',0) for p in peaks),peak_process_rss_mib=max(p.get('rss_mib',0) for p in peaks),
        measured_scope='Existing summary wall_s covers worker execution loop; Kit startup not separately timed. Do not call this pure PhysX kernel time.',
        historical_components_unavailable=['A startup/build','B settling/initialization separate','C rendering versus vision separate','D pure PhysX step separate','F training fit wall-clock','G five-fit wall-clock','H validation/calibration separate'],no_estimated_component_presented_as_measurement=True)

def matched_outer_comparison(items,cohort,audit,fit):
    """Show the exact shared outer, retaining initialization/action confounds."""
    import matplotlib.pyplot as plt
    target=items[ERRORS[0]];lookup={e['episode_id']:e for e in cohort['episodes']}
    matches=[i for i in items.values() if i['id'] in lookup and i['scene_family']=='S1' and i['outer_physical_fingerprint']==target['outer_physical_fingerprint']]
    rows=[];fig,axes=plt.subplots(3,2,figsize=(12,9),sharex=True)
    for i in matches+[target]:
        e=lookup[i['id']];a=next(r for r in audit['rows'] if r['episode_id']==i['id']);p,x,names=probabilities(e,fit);t=np.asarray(p['time'])-a['start_s'];protocol=read(i['protocol'])
        rows.append(dict(id=i['id'],label=e['label'],scene=i['scene_family'],initialization=i['r5_design']['mode'],initial_depth_LR_cm=a['initial_depth_LR_cm'],max_depth_LR_cm=a['max_depth_LR_cm'],history_s=a['duration_s'],outer_fingerprint=i['outer_physical_fingerprint'],reference_path_sha256=queue.digest([protocol['initial_upper_reference'],protocol['extended_upper_reference']]),final_offline_p=p['p_trav'][-1]))
        with np.load(Path(i['run'])/'standing_trace.npz') as z:
            m=(z['time_s']>=a['start_s'])&(z['time_s']<=a['end_s']);rt=z['time_s'][m]-a['start_s'];plane=read(Path(i['run'])/'effective_scene.json')['asset']['scene_config']['geometry']['center_x_m']
            for h,side in enumerate(('left','right')):axes[0,h].plot(rt,(z['tip'][m,h,0]-plane)*100,label=i['scene_family']+' '+i['r5_design']['mode'])
        for h,side in enumerate(('left','right')):
            axes[1,h].plot(t,x[:,names.index(side+'/reference_progress/x')]*100,label=i['scene_family'])
            js=[j for j,n in enumerate(names) if n.startswith('tracking_error/'+side+'_') and any(s in n for s in ('shoulder','elbow','wrist'))]
            axes[2,h].plot(t,np.sqrt(np.mean(x[:,js]**2,axis=1)),label=i['scene_family'])
    for row,title in zip(axes,['actual depth cm','reference displacement cm','tracking RMS rad']):
        for h,ax in enumerate(row):ax.set_ylabel(('left ' if h==0 else 'right ')+title);ax.grid(alpha=.2);ax.legend(fontsize=8)
    for ax in axes[-1]:ax.set_xlabel('Seconds from first legal probe observation')
    fig.suptitle('Same outer cloth, different initialization: descriptive comparison, NOT an action-matched causal test');fig.tight_layout();fig.savefig(OUT/'diagnostics/MATCHED_OUTER_INITIALIZATION_CONFOUND.png',dpi=140);plt.close(fig)
    write(OUT/'MATCHED_OUTER_COMPARISON.json',dict(rows=rows,outer_exactly_matched=True,initial_states_and_commands_not_matched=True,no_causal_wall_effect_claim=True))

def new_dock_comparison():
    """Fixed Train pair, same outer and explicit RGB-D contract; descriptive."""
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    ids=['r2m_quality_v2_train_S1_reference_b176fdd3307abe0d67c1','r2m_quality_v2_train_S6_reference_937c70ff2a11b5f93477']
    items={i['id']:i for i in catalog()};rows=[];fig,axes=plt.subplots(4,2,figsize=(12,10),sharex=True)
    for eid in ids:
        item=items[eid];proof=read(OUT/'probe_evidence'/f'{eid}.json');h=proof['reference']['history'];quality=proof['quality'];run=Path(item['run']);start=quality['start_s'];end=quality['end_s'];protocol=read(item['protocol'])
        with np.load(h['observations_path']) as z:x=z['observations'];t=z['timestamps']-start;names=z['feature_names'].tolist()
        with np.load(run/'standing_trace.npz') as z:
            keep=(z['time_s']>=start)&(z['time_s']<=end);rt=z['time_s'][keep]-start;plane=read(run/'effective_scene.json')['asset']['scene_config']['geometry']['center_x_m'];depth=(z['tip'][keep,:,0]-plane)*100
        for hand,side in enumerate(('left','right')):
            axes[0,hand].plot(rt,depth[:,hand],label=item['scene_family'])
            axes[1,hand].plot(t,x[:,names.index(side+'/reference_progress/x')]*100,label=item['scene_family'])
            for ax,prefix in [(axes[2,hand],'tracking_error/'),(axes[3,hand],'effort/')]:
                js=[j for j,name in enumerate(names) if name.startswith(prefix+side+'_') and any(k in name for k in ('shoulder','elbow','wrist'))]
                ax.plot(t,np.sqrt(np.mean(x[:,js]**2,axis=1)),label=item['scene_family'])
        rows.append(dict(id=eid,scene=item['scene_family'],split=item['split'],contract=item['acquisition_contract'],reference_label=proof['reference']['label'],outer_fingerprint=item['outer_physical_fingerprint'],reference_path_sha256=queue.digest([protocol['initial_upper_reference'],protocol['extended_upper_reference']]),initial_depth_LR_cm=quality['initial_depth_LR_cm'],max_depth_LR_cm=quality['max_depth_LR_cm'],tracking_RMS_LR_rad=quality['tracking_rms_LR_rad'],PD_proxy_RMS_LR=quality['exported_effort_proxy_rms_LR'],pelvis_range_xyz_cm=quality['pelvis_xyz_range_cm'],history_path=h['observations_path'],history_sha256=h['observations_sha256']))
    for row,title in zip(axes,['tip depth (cm)','reference progress (cm)','tracking RMS (rad)','PD proxy RMS']):
        for hand,ax in enumerate(row):ax.set_ylabel(('L ' if hand==0 else 'R ')+title);ax.grid(alpha=.2);ax.legend(fontsize=8)
    for ax in axes[-1]:ax.set_xlabel('Seconds since first legal probe observation')
    fig.suptitle('New explicit RGB-D 2cm closure: fixed Train S1 / S6 pair\nSame outer; initial gap / reference confounds remain. Depth: offline geometry; PD proxy is not force.',fontsize=12)
    fig.tight_layout();image=OUT/'diagnostics/NEW_DOCK02_S1_S6_PHYSICAL_RESPONSE.png';fig.savefig(image,dpi=140);plt.close(fig)
    result=dict(rows=rows,same_outer=rows[0]['outer_fingerprint']==rows[1]['outer_fingerprint'],same_nominal_reference_path=rows[0]['reference_path_sha256']==rows[1]['reference_path_sha256'],same_acquisition_contract=rows[0]['contract']==rows[1]['contract'],actual_initial_gap_difference_LR_cm=(np.asarray(rows[1]['initial_depth_LR_cm'])-rows[0]['initial_depth_LR_cm']).tolist(),strict_initial_state_and_action_matched=False,no_formal_causal_or_information_sufficiency_claim=True,figure=str(image),source_sha256=sha(Path(__file__)))
    write(OUT/'NEW_DOCK02_MATCHED_OUTER_RESPONSE.json',result)
    rep=ROOT/'research/round4070_comprehensive_traversability/sim5090_core_v1/experiment_a/R2M_FINAL_DEVELOPMENT/QUALITY_REPAIR_20261209'
    for path in [image,OUT/'NEW_DOCK02_MATCHED_OUTER_RESPONSE.json']:(rep/path.name).write_bytes(path.read_bytes())
    print(json.dumps(result));return result

def main():
    if os.environ.get('R2M_GEOMETRY_RUNTIME')!='1':
        env=queue.runtime_environment();env['R2M_GEOMETRY_RUNTIME']='1';os.execve(sys.executable,[sys.executable,__file__,*sys.argv[1:]],env)
    if '--new-dock' in sys.argv:return new_dock_comparison()
    torch.set_num_threads(2);OUT.mkdir(parents=True,exist_ok=True);start=time.perf_counter()
    items={i['id']:i for i in catalog()};audit=read(OUT/'PROBE_QUALITY_225.json');cohort=read(audit['source_cohort']);es={e['episode_id']:e for e in cohort['episodes']}
    fit=next(r for r in read(D/'r2m_final_v1/fits/5e4be89f574b1a46a6c7/training/results.json')['selected'] if r['seed']==50900)
    lib=read(ROOT/'outputs/round4070_comprehensive_traversability/sim5090_v2/native_calibration01/native_collision_library_5090.json')
    from audit_sim5090_expa_hidden_geometry import wall_geometry,hands
    cases=[]
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for eid in ERRORS:
        row=next(r for r in audit['rows'] if r['episode_id']==eid);i=items[eid];run=Path(i['run']);pred,x,names=probabilities(es[eid],fit)
        geo=read_geometry(run,row['start_s'],row['end_s']);wall=wall_geometry(run);physical={}
        if 'front_x_m' in wall:
            front=wall['front_x_m'];gaps=[];local=[]
            for j in range(len(geo['time_s'])):
                hp=hands({k:v[j] for k,v in geo.items()},lib);gaps.append([front-v[:,0].max() for v in hp]);nodes=geo['positions'][j]
                near=np.min(np.stack([np.linalg.norm(nodes[:,1:]-p[:,1:].mean(0),axis=1) for p in hp]),axis=0)<.10
                local.append(front-float(nodes[near,0].max()) if near.any() else np.nan)
            physical=dict(native_hand_vertex_min_wall_gap_LR_m=np.min(gaps,axis=0).tolist(),local_cloth_min_wall_gap_m=float(np.nanmin(local)),
                cloth_global_min_wall_gap_m=float(front-geo['positions'][...,0].max()),native_geometry_frames=len(geo['time_s']),
                exact_contact_certificate=False,hand_library_sha256=sha(ROOT/'outputs/round4070_comprehensive_traversability/sim5090_v2/native_calibration01/native_collision_library_5090.json'))
        case=dict(audit=row,wall=wall,geometry_200hz=physical,prediction=pred,interpretation='Shortened history and unproven wall constraint; model false-pass retained' if i['scene_family']=='S6' else 'Substantial cloth response observed; false-reject cannot be dismissed as no-contact; early motor HOLD and body compensation truncate evidence')
        cases.append(case);write(OUT/'diagnostics'/f'{eid}.json',case)
        t=np.array(pred['time'])-row['start_s'];fig,axes=plt.subplots(5,1,figsize=(12,12),sharex=True)
        with np.load(run/'standing_trace.npz') as z:
            keep=(z['time_s']>=row['start_s'])&(z['time_s']<=row['end_s']);rt=z['time_s'][keep]-row['start_s'];plane=read(run/'effective_scene.json')['asset']['scene_config']['geometry']['center_x_m']
            for h,side in enumerate(('left','right')):axes[0].plot(rt,(z['tip'][keep,h,0]-plane)*100,label=side)
            axes[3].plot(rt,(z['root'][keep,0]-z['root'][keep,0][0])*100,label='pelvis forward cm (offline truth)')
            axes[3].plot(rt,z['tilt'][keep]*180/np.pi,label='tilt deg')
        for h,side in enumerate(('left','right')):
            axes[1].plot(t,x[:,names.index(side+'/reference_progress/x')]*100,label=side+' reference cm')
            for ax,prefix in [(axes[2],'tracking_error/'),(axes[3],'effort/')]:
                ids=[j for j,n in enumerate(names) if n.startswith(prefix+side+'_') and any(v in n for v in ('shoulder','elbow','wrist'))]
                ax.plot(t,np.sqrt(np.mean(x[:,ids]**2,axis=1)),label=side+' '+prefix)
        axes[4].plot(t,pred['p_trav'],label='OFFLINE replay: latest177 seed50900');axes[4].axhline(.5,color='gray',ls='--');axes[4].set_ylim(0,1)
        for ax in axes:
            for event in row['motor_events']:
                if row['start_s']<=event['time_s']<=row['end_s']:ax.axvline(event['time_s']-row['start_s'],color='orange',alpha=.4)
            ax.legend(fontsize=8);ax.grid(alpha=.2)
        for ax,label in zip(axes,['Actual depth cm','Command progress cm','Tracking RMS rad','Body / PD proxy (not force)','p_trav']):ax.set_ylabel(label)
        axes[-1].set_xlabel('Seconds since first legal observation');fig.suptitle(eid+'\nOFFLINE REPLAY; reference label '+('B' if i['scene_family']=='S6' else 'P')+'; no online action claimed',fontsize=10)
        fig.tight_layout();fig.savefig(OUT/'diagnostics'/f'{eid}.png',dpi=120);plt.close(fig)
    matched_outer_comparison(items,cohort,audit,fit)
    online=read(D/'r2m_final_v1/ONLINE_ACTUAL_RESULTS.json')['rows'];returns=[return_decomposition(r) for r in online if r['scene'] in ('S3','S4','S5','S6') and r.get('return_audit',{}).get('baseline_window_s')]
    write(OUT/'RETURN_DECOMPOSITION.json',dict(rows=returns,original_failures_not_relabeled=True))
    write(OUT/'HISTORICAL_TIMING.json',historical_timing(list(items.values())))
    counts=Counter();failures=Counter();alignment=Counter();unknown=[]
    proofs={p['id']:p for p in read(D/'REFERENCE_EVIDENCE.json')['references']}
    for i in items.values():
        if not i.get('r5_design',{}).get('r2m_final_dr'):continue
        p=Path(i['run'])/'ordinary_skill_result.json'
        if not p.exists():continue
        r=read(p);counts[i['scene_family']]+=1;reason=r.get('technical_error') or r.get('physical_error')
        if reason:failures[(i['scene_family'],str(reason))]+=1
        alignment[(i['scene_family'],i['r5_design']['mode'],read(i['protocol']).get('core_alignment_readiness_revision','MISSING'))]+=1
        if i['method']=='REFERENCE' and proofs.get(i['id'],{}).get('label',-1)<0:unknown.append(dict(id=i['id'],scene=i['scene_family'],split=i['split'],reason=proofs.get(i['id'],{}).get('reason','NOT_YET_REAUDITED')))
    old_unknown=[dict(id=eid,scene=items[eid]['scene_family'],split=items[eid]['split'],reason=proof['reason']) for eid,proof in proofs.items() if proof.get('label',-1)<0 and items[eid].get('repair_revision')!='R2M_EFFECTIVE_PROBE_V2']
    write(OUT/'SCENE_FAULT_AND_ALIGNMENT_AUDIT.json',dict(actual_DR_runs=dict(counts),failures=[dict(scene=s,reason=r,n=n) for (s,r),n in failures.items()],alignment=[dict(scene=s,mode=m,revision=r,n=n) for (s,m,r),n in alignment.items()],DR_unknown_or_pending=unknown,DR_unknown_or_pending_by_scene=dict(Counter(r['scene'] for r in unknown)),original_unknown_references=old_unknown,original_unknown_by_scene=dict(Counter(r['scene'] for r in old_unknown)),original_unknown_count=len(old_unknown),pending_audit_is_not_unknown_ground_truth=True))
    write(OUT/'MECHANISM_AUDIT.json',dict(cases=cases,wall_s=time.perf_counter()-start,old_calibration_used_for_diagnosis_not_training=True,source_sha256=sha(Path(__file__))))
    print(json.dumps(dict(cases=len(cases),returns=len(returns),wall_s=time.perf_counter()-start)))

if __name__=='__main__':main()
