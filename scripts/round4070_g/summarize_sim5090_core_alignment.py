"""Offline paired mechanism figures; no controller inputs or inferred labels."""
import argparse
import numpy as np
from scipy.spatial.transform import Rotation
from audit_sim5090_core_alignment import OUT, REP, FIG, audit_one
from audit_sim5090_core_gates import chunks
from run_sim5090_v1 import read, write, sha
from sim5090_falcon_foundation import ArmKinematics
from sim5090_falcon_foundation_contact import _finite_json


def series(item):
    from pathlib import Path
    p=Path(item['run']);l=chunks(p/'legal_proprio_200hz');n=chunks(p/'proprio_200hz')
    root=n['root'][:,0];rot=Rotation.from_quat(root[:,[4,5,6,3]]).as_matrix()
    world=np.einsum('nij,nhj->nhi',rot,l['fk'])+root[:,None,:3]
    plane=read(read(p/'run_config.json')['scene_config'])['scene_config']['geometry'].get('center_x_m',.72)
    ids=np.where(l['phase']=='ADVANCE')[0]
    if not len(ids):return None
    t=l['time']-l['time'][ids[0]]
    names=read(p/'legal_proprio_200hz/index.json')['joint_names']
    arm=[[i for i,s in enumerate(names)if s.startswith(h+'_') and any(j in s for j in ('shoulder','elbow','wrist'))]for h in ('left','right')]
    errors=np.stack([np.sqrt(np.mean((l['q_cmd'][:,ix]-l['q'][:,ix])**2,axis=1))for ix in arm],axis=1)
    effort=np.stack([np.linalg.norm(l['effort'][:,ix],axis=1)for ix in arm],axis=1)
    return dict(t=t,depth=world[:,:,0]-plane,error=errors,effort=effort,legal=l,start=ids[0])


def summarize(variant='rgbd_r6'):
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    FIG.mkdir(exist_ok=True,parents=True)
    kin=ArmKinematics(read(OUT.parent/'sim5090_skills_v1/foundation_reference_bank_v2.json')['urdf'])
    catalog=read(OUT/'job_catalog_v1.json')['jobs']
    items=[i for i in catalog if f'_{variant}_s' in i['id'] and i['id'].startswith('ordinary_core_align_v3_')]
    rows=[];traces={}
    for item in items:
        row,trace=audit_one(item,kin,plot=True)
        rows.append(row)
        if trace:
            write(OUT/'alignment_audit_traces'/(item['id']+'.json'),trace)
            traces[item['scene_id']]=series(item)
    for row in rows:
        from pathlib import Path
        p=Path(next(i['run']for i in items if i['id']==row['id']))
        if not(p/'ordinary_skill_result.json').exists():continue
        actual=read(p/'ordinary_skill_result.json');trial=read(p/'core_trial_result.json')if(p/'core_trial_result.json').exists()else{}
        if(p/'summary.json').exists():
            peak=read(p/'summary.json').get('resource_peak',{})
            row.update(peak_gpu_mib=peak.get('gpu_mib'),peak_worker_rss_mib=peak.get('rss_mib'),minimum_available_ram_mib=peak.get('available_ram_mib'),minimum_free_disk_gib=peak.get('disk_gib'))
        row.update(native_steps=actual['native_steps'],full_return=actual.get('acceptance',{}).get('full_return'),motion_quality=actual.get('acceptance',{}).get('motion_quality'),
                   per_hand_peak_reference_fraction=trial.get('per_hand_peak_reference_fraction'),
                   motor_response_hold_events=trial.get('blocked_reference_events'),
                   label='UNLABELLED_ALIGNMENT_DIAGNOSTIC_NOT_SUPERVISION')
        if(p/'ordinary_commands.json').exists():
            commands=read(p/'ordinary_commands.json')['rows'];events=trial.get('blocked_reference_events',[])
            first_hold=min([e['time_s']for e in events],default=float('inf'))
            synchronized=[c for c in commands if c['phase']=='extend'and c['time_s']<first_hold and isinstance(c.get('alpha'),list)]
            if synchronized:
                row['initial_shared_progress_left']=synchronized[0]['alpha'][0];row['initial_shared_progress_right']=synchronized[0]['alpha'][1]
                row['max_lr_reference_progress_difference_before_first_motor_hold']=max(abs(c['alpha'][0]-c['alpha'][1])for c in synchronized)
        if row.get('topology_semantic_kind')in('BOTTOM_LEFT_CORNER','BOTTOM_RIGHT_CORNER'):
            row['representative_hanging_asymmetric_curtain']=False
            row['topology_diagnostic_scope']='Original single-bottom-anchor scene retained; not a top-suspended standing curtain.'
        if(p/'cloth_guard_200hz/index.json').exists():
            guard=chunks(p/'cloth_guard_200hz')
            row.update(closest_left_node_AABB_gap_m=float(guard['hand_left_node_aabb_gap_m'].min()),
                       closest_right_node_AABB_gap_m=float(guard['hand_right_node_aabb_gap_m'].min()),
                       peak_edge_stretch_ratio=float(guard['stretch'].max()),
                       peak_attachment_drift_m=float(max(guard['drift_top_m'].max(),guard['drift_other_m'].max())))
        if row.get('probe_start_s') is not None and(p/'native_states.npz').exists():
            with np.load(p/'native_states.npz',allow_pickle=False)as native:
                t=native['time'];cut=(trial.get('observation_cutoff_step')or actual['native_steps'])*.005
                use=(t>=row['probe_start_s'])&(t<=cut);names=read(p/'native_contract.json')['body_names']
                if(p/'core_initial_rigid_clearance.json').exists() and use.any():
                    library=read(OUT.parent/'sim5090_v2/native_calibration01/native_collision_library_5090.json');front=read(p/'core_initial_rigid_clearance.json')['actual_front_x_m']
                    for side in ('left','right'):
                        verts=np.asarray(next(x for x in library['parts']if x['body_name']==side+'_rubber_hand')['vertices_body_m'])
                        body=native['body'][use,0,names.index(side+'_rubber_hand')];rot=Rotation.from_quat(body[:,[4,5,6,3]]).as_matrix()
                        surfaces=np.einsum('nij,vj->nvi',rot,verts)+body[:,None,:3]
                        row[side+'_minimum_native_convex_wall_gap_m']=float(front-surfaces[:,:,0].max())
                    row['wall_gap_scope']='Offline native convex geometry at recorded10Hz; proximity to wall is not an exact contact callback.'
        if row.get('probe_start_s') is not None and(p/'cloth_states.npz').exists():
            with np.load(p/'cloth_states.npz',allow_pickle=False)as cloth:
                t=cloth['time'];pos=cloth['positions'];k=int(np.argmin(abs(t-row['probe_start_s'])));cut=(trial.get('observation_cutoff_step')or actual['native_steps'])*.005
                use=(t>=row['probe_start_s'])&(t<=cut)
                if use.any():row['max_actual_cloth_displacement_from_probe_start_m']=float(np.linalg.norm(pos[use]-pos[k],axis=2).max())
    labels=[('BI_B_WALL_NOWALL','No wall'),('BI_B_WALL_02CM','2cm'),('BI_B_WALL_04CM','4cm'),('BI_B_WALL_06CM','6cm')]
    fig,axes=plt.subplots(3,2,figsize=(12,10),sharex=True)
    for sid,label in labels:
        if sid not in traces:continue
        a=traces[sid];mask=(a['t']>=-.5)&(a['t']<=7)
        for h in range(2):
            for k,key,scale in ((0,'depth',100),(1,'error',1),(2,'effort',1)):
                axes[k,h].plot(a['t'][mask],a[key][mask,h]*scale,label=label)
    for k,name in enumerate(('Depth from initial plane (cm)','Arm PD target RMS error (rad)','Arm effort norm (Nm)')):
        for h,side in enumerate(('Left','Right')):
            axes[k,h].set_title(side+': '+name);axes[k,h].grid(alpha=.2);axes[k,h].legend();axes[k,h].axvline(0,color='k',lw=.5)
    axes[-1,0].set_xlabel('Seconds from shared ADVANCE');axes[-1,1].set_xlabel('Seconds from shared ADVANCE')
    fig.suptitle('Development matched outer cloth; true physical histories, no label inference')
    fig.tight_layout();paired=FIG/(variant+'_MATCHED_WALL_RESPONSES.png');fig.savefig(paired,dpi=150);plt.close(fig)
    old=next(i for i in catalog if i['id']=='ordinary_core_recovery_v2_recovery_matched_train_001_BI_B_WALL_06CM_probe_s7364')
    oldrow,_=audit_one(old,kin);oldtrace=series(old)
    fig,axes=plt.subplots(1,2,figsize=(12,4.5))
    for a,title,ax in ((oldtrace,'Before: legacy wall6',axes[0]),(traces.get('BI_B_WALL_06CM'),'After: new wall6',axes[1])):
        if a is None:continue
        mask=(a['t']>=-1)&(a['t']<=9)
        for h,side in enumerate(('Left','Right')):ax.plot(a['t'][mask],100*a['depth'][mask,h],label=side)
        ax.set_title(title);ax.set_xlabel('Seconds from ADVANCE');ax.set_ylabel('True fixed-tip depth (cm)');ax.legend();ax.grid(alpha=.2);ax.axhline(0,color='k',lw=.5)
    fig.suptitle('Recorded episodes, different protocol versions; diagnostic comparison, not a causal trial')
    fig.tight_layout();beforeafter=FIG/(variant+'_BEFORE_AFTER_WALL6.png');fig.savefig(beforeafter,dpi=150);plt.close(fig)
    fig,axes=plt.subplots(3,2,figsize=(12,10),sharex=True)
    for sid,label in(('BI_C_THREE_MISSING_BOTTOM_LEFT','Triangle missing bottom-left'),('BI_C_THREE_MISSING_BOTTOM_RIGHT','Mirror missing bottom-right'),('BI_C_FOUR_CORNERS','Four corners')):
        if sid not in traces:continue
        a=traces[sid];mask=(a['t']>=-.5)&(a['t']<=10)
        for h in range(2):
            for k,key,scale in((0,'depth',100),(1,'error',1),(2,'effort',1)):
                axes[k,h].plot(a['t'][mask],a[key][mask,h]*scale,label=label)
    for k,name in enumerate(('Depth from initial plane (cm)','Arm PD target RMS error (rad)','Arm effort norm (Nm)')):
        for h,side in enumerate(('Left','Right')):
            axes[k,h].set_title(side+': '+name);axes[k,h].grid(alpha=.2);axes[k,h].legend();axes[k,h].axvline(0,color='k',lw=.5)
    axes[-1,0].set_xlabel('Seconds from shared ADVANCE');axes[-1,1].set_xlabel('Seconds from shared ADVANCE')
    fig.suptitle('True hanging fixtures; exploratory one-seed histories, no passage labels')
    fig.tight_layout();topology=FIG/(variant+'_HANGING_TOPOLOGY_RESPONSES.png');fig.savefig(topology,dpi=150);plt.close(fig)
    matchchecks={}
    base=traces.get('BI_B_WALL_NOWALL')
    if base:
        for sid,_ in labels[1:]:
            if sid not in traces:continue
            a=traces[sid];i=a['start'];j=base['start'];ref=np.asarray(a['legal']['upper_ref'][i]);bref=np.asarray(base['legal']['upper_ref'][j])
            matchchecks[sid]=dict(initial_reference_max_abs_difference_rad=float(abs(ref-bref).max()),
                initial_legal_joint_rms_difference_rad=float(np.sqrt(np.mean((a['legal']['q'][i]-base['legal']['q'][j])**2))),
                note='Initial state comparability only. Geometry and contact after onset legitimately differ; exact cloth contact time is not certified.')
            count=min(len(a['t'])-i,len(base['t'])-j)
            ta=a['t'][i:i+count];la=a['legal'];lb=base['legal']
            ref_error=np.max(abs((la['upper_ref'][i:i+count]-la['upper_ref'][i])-(lb['upper_ref'][j:j+count]-lb['upper_ref'][j])),axis=1)
            same_phase=(la['phase'][i:i+count]=='ADVANCE')&(lb['phase'][j:j+count]=='ADVANCE')
            different=np.where((ref_error>.005)|(~same_phase))[0];end=int(different[0])if len(different)else count
            matchchecks[sid].update(descriptive_common_reference_prefix_s=float(ta[max(0,end-1)]),reference_increment_tolerance_rad=.005,depth_difference_threshold_m=.01,sustain_s=.1,not_a_statistical_discrimination_test=True)
            for h,side in enumerate(('left','right')):
                delta=(a['depth'][i:i+count,h]-a['depth'][i,h])-(base['depth'][j:j+count,h]-base['depth'][j,h])
                exceed=np.abs(delta[:end])>.01
                sustained=np.convolve(exceed.astype(int),np.ones(20,dtype=int),mode='valid')if len(exceed)>=20 else np.array([])
                hit=np.where(sustained==20)[0]
                matchchecks[sid][side+'_progress_difference_1cm_for100ms_onset_in_matched_prefix_s']=float(ta[hit[0]])if len(hit)else None
    result=dict(schema='CORE_ALIGNMENT_PAIRED_ACTUAL_V3',variant=variant,rows=rows,legacy_wall6=oldrow,
                matching_checks=matchchecks,figures=[str(paired),str(beforeafter),str(topology)],
                inference_limits='No new traversability labels. Plane crossing and node/AABB proximity are not exact contact callbacks. No old/new cohort mixing or held-out tuning.',
                source_protocol_sha256={i['id']:sha(i['protocol'])for i in items})
    write(REP/'ALIGNMENT_PAIRED_ACTUAL_V3.json',_finite_json(result))
    cols=list(dict.fromkeys(k for r in rows for k in r if not isinstance(r[k],(list,dict))))
    write(OUT/'alignment_paired_csv_source.json',_finite_json(dict(columns=cols,rows=rows)))
    print({r['scene_id']:{k:r.get(k)for k in('status','left_minus_right_depth_m','pelvis_yaw_deg','left_max_advance_depth_m','right_max_advance_depth_m','physical_error','full_return')}for r in rows})


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--variant',default='rgbd_r6');a=p.parse_args();summarize(a.variant)
