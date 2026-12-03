"""Offline native range/response evidence. Never supplies geometry to a model."""
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from run_sim5090_core_v4 import V,REP,BASE,OUT,CAT,queue
from run_sim5090_v1 import read,write,sha
from audit_sim5090_core_gates import chunks
from sim5090_falcon_foundation_contact import _finite_json

FIG=REP/'CORE_V4_FIGURES'

def one(item,plot=True):
    import audit_sim5090_core_alignment as audit
    from sim5090_falcon_foundation import ArmKinematics
    from summarize_sim5090_core_alignment import series
    run=Path(item['run'])
    if not(run/'ordinary_skill_result.json').exists():return dict(id=item['id'],status='NOT_COMPLETED'),None
    kin=ArmKinematics(read(BASE/'foundation_reference_bank_v2.json')['urdf']);audit.FIG=FIG
    row,trace=audit.audit_one(item,kin,plot=False)
    row.update(dock_shift_m=item.get('dock_shift_m',0.),protocol_revision=item.get('protocol_revision','LEGACY_R6_DIAGNOSTIC_CONTROL'))
    r=read(run/'ordinary_skill_result.json');c=read(run/'core_trial_result.json');row.update(full_return=r.get('acceptance',{}).get('full_return'),probe_complete=c['probe_complete'],per_hand_peak_reference_fraction=c['per_hand_peak_reference_fraction'],motor_hold_events=c['blocked_reference_events'],failure_reason=r.get('physical_error')or r.get('technical_error'),result_sha256=sha(run/'ordinary_skill_result.json'),label_inferred_from_motion=False)
    row.update(resource_peak=read(run/'summary.json').get('resource_peak'),native_steps=r['native_steps'])
    if trace:write(OUT/'alignment_audit_traces'/(run.name+'.json'),trace)
    if row.get('probe_start_s')is None:return row,None
    s=series(item);l=s['legal'];n=chunks(run/'proprio_200hz');idx=np.where(np.isin(l['phase'],['ADVANCE','HOLD']))[0];start=idx[0];root=n['root'][:,0]
    row.update(pelvis_forward_excursion_m=float(np.ptp(root[idx,0])),pelvis_min_height_m=float(root[idx,2].min()),pelvis_height_change_min_m=float(root[idx,2].min()-root[start,2]),peak_recorded_joint_speed_rad_s=float(abs(l['qdot'][idx,:]).max()))
    commands=read(run/'ordinary_commands.json')['rows'];commands=[x for x in commands if isinstance(x.get('alpha'),list)];ct=np.array([x['time_s']for x in commands]);alpha=np.asarray([x['alpha']for x in commands]);ix=np.maximum(0,np.searchsorted(ct,l['time'],side='right')-1);s['alpha']=alpha[ix]
    if(run/'cloth_guard_200hz/index.json').exists():
        g=chunks(run/'cloth_guard_200hz');use=(g['time_s']>=l['time'][idx[0]])&(g['time_s']<=l['time'][idx[-1]])
        row.update(closest_left_cloth_node_aabb_gap_m=float(g['hand_left_node_aabb_gap_m'][use].min()),closest_right_cloth_node_aabb_gap_m=float(g['hand_right_node_aabb_gap_m'][use].min()),peak_cloth_speed_mps=float(g['speed_mps'].max()),peak_cloth_stretch=float(g['stretch'].max()),peak_attachment_drift_m=float(max(g['drift_top_m'].max(),g['drift_other_m'].max())))
    native=np.load(run/'native_states.npz',allow_pickle=False);times=native['time'];use=(times>=l['time'][idx[0]])&(times<=l['time'][idx[-1]]);body=native['body'][use,0];names=read(run/'native_contract.json')['body_names']
    lib=read(OUT.parent/'sim5090_v2/native_calibration01/native_collision_library_5090.json');minimum={};plane=read(item['scene_config'])['scene_config']['geometry'].get('center_x_m',.72)
    for part in lib['parts']:
        name=part['body_name'];pose=body[:,names.index(name)];rot=Rotation.from_quat(pose[:,[4,5,6,3]]).as_matrix()
        if part['type']!='convex':continue
        vertices=np.asarray(part['vertices_body_m']);world=np.einsum('nij,vj->nvi',rot,vertices)+pose[:,None,:3];gap=float(plane-world[:,:,0].max());minimum[name]=min(minimum.get(name,float('inf')),gap)
        if name.endswith('rubber_hand')and(run/'core_initial_rigid_clearance.json').exists():
            front=read(run/'core_initial_rigid_clearance.json')['actual_front_x_m'];row[name.split('_')[0]+'_minimum_native_convex_wall_gap_m']=float(front-world[:,:,0].max())
    critical={k:v for k,v in minimum.items()if not any(x in k for x in ('shoulder','elbow','wrist','rubber_hand'))}
    row['native_nonarm_convex_plane_gaps_m']=critical
    row['minimum_native_nonarm_convex_plane_gap_m']=min(critical.values())
    row['geometry_scope']='10Hz recorded native convex geometry, offline initial-plane clearance; not exact cloth contact/separation.'
    if(run/'cloth_states.npz').exists():
        with np.load(run/'cloth_states.npz')as cloth:
            k=np.argmin(abs(cloth['time']-row['probe_start_s']));mask=(cloth['time']>=row['probe_start_s'])&(cloth['time']<=l['time'][idx[-1]])
            row['cloth_max_displacement_from_probe_start_m']=float(np.linalg.norm(cloth['positions'][mask]-cloth['positions'][k],axis=2).max())
    if plot:
        import matplotlib;matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        FIG.mkdir(exist_ok=True,parents=True);fig,axs=plt.subplots(4,2,figsize=(12,11),sharex=True);mask=(s['t']>=-1)&(s['t']<=min(20,s['t'][-1]))
        for h,side in enumerate(('Left','Right')):
            for k,key,scale,title in((0,'depth',100,'Fixed-tip depth from initial plane (cm)'),(1,'alpha',1,'Actual executed reference fraction'),(2,'error',1,'PD target tracking RMS (rad)'),(3,'effort',1,'Arm effort proxy norm (Nm)')):
                axs[k,h].plot(s['t'][mask],s[key][mask,h]*scale,label=side);axs[k,h].axvline(0,c='k',lw=.5);axs[k,h].set_title(side+': '+title);axs[k,h].grid(alpha=.25)
        for ax in axs[-1]:ax.set_xlabel('Seconds from shared ADVANCE; all recorded phases retained')
        fig.suptitle(item['id'],fontsize=8);fig.tight_layout();fig.savefig(FIG/(item['id']+'.png'),dpi=150);plt.close(fig)
    return _finite_json(row),s

def main():
    catalog=read(CAT)['jobs']if CAT.exists()else[]
    old=next(i for i in read(OUT/'job_catalog_v1.json')['jobs']if i['id']=='ordinary_core_align_v3_BI_B_WALL_NOWALL_rgbd_r6_s7364');old=dict(old,scene_config=old['path'],dock_shift_m=0.)
    rows=[];series={}
    for item in [old]+catalog:
        row,s=one(item);rows.append(row)
        if s is not None:series[item['id']]=s
    write(REP/'CORE_V4_RANGE_AND_PHYSICS_ACTUAL.json',dict(utc=queue.now(),rows=rows,diagnostic_control_legacy_only=True,model_inputs_exclude_native_truth=True,exact_first_cloth_contact_not_certified=True))
    write(V/'physics_audit.json',dict(utc=queue.now(),rows=rows))
    comparisons=[]
    for item in catalog:
        if item['id']not in series or item['scene_id']not in('BI_B_WALL_02CM','BI_B_WALL_04CM','BI_B_WALL_06CM'):continue
        controls=[c for c in catalog if c['scene_id']=='BI_B_WALL_NOWALL'and c['id']in series
                  and c['protocol_revision']==item['protocol_revision']and c['physical_family']==item['physical_family']]
        if not controls:continue
        audited={r['id']:r for r in rows};wr=audited[item['id']]
        def start_distance(c):
            cr=audited[c['id']]
            return sum((cr[k]-wr[k])**2 for k in('left_initial_depth_m','right_initial_depth_m'))+(.01*(cr['pelvis_yaw_deg']-wr['pelvis_yaw_deg']))**2
        # The registered reference episodes have the identical bounded probe
        # before their cutoff. Include those prefixes; match ONLY initial state,
        # never labels, classifier predictions or later physics outcomes.
        control=min(controls,key=start_distance);cr=audited[control['id']]
        start_gaps=[abs(cr[k]-wr[k])for k in('left_initial_depth_m','right_initial_depth_m')]
        comparable=max(start_gaps)<=.02 and abs(cr['pelvis_yaw_deg']-wr['pelvis_yaw_deg'])<=2.
        a=series[control['id']];b=series[item['id']];points=[]
        for t in(.5,1.,2.,3.,4.,5.,6.):
            if min(a['t'][-1],b['t'][-1])<t:continue
            ka=abs(a['t']-t).argmin();kb=abs(b['t']-t).argmin()
            if a['legal']['phase'][ka]not in('ADVANCE','HOLD')or b['legal']['phase'][kb]not in('ADVANCE','HOLD'):continue
            points.append(dict(seconds_from_shared_advance=t,
                normal_depth_LR_m=a['depth'][ka].tolist(),wall_depth_LR_m=b['depth'][kb].tolist(),
                normal_reference_LR=a['alpha'][ka].tolist(),wall_reference_LR=b['alpha'][kb].tolist(),
                normal_tracking_LR_rad=a['error'][ka].tolist(),wall_tracking_LR_rad=b['error'][kb].tolist(),
                normal_effort_LR_nm=a['effort'][ka].tolist(),wall_effort_LR_nm=b['effort'][kb].tolist()))
        comparisons.append(dict(control=control['id'],wall=item['id'],protocol=item['protocol_revision'],points=points,
             matching_rule='Initial fixed-tip gaps plus1cm/degree pelvis yaw distance, no labels/predictions/outcomes; reference episodes supply only their same registered pre-cutoff probe.',
             initial_gap_differences_LR_m=start_gaps,initial_yaw_difference_deg=abs(cr['pelvis_yaw_deg']-wr['pelvis_yaw_deg']),
             comparable_initial_state_2cm_2deg=comparable,
             interpretation='Single paired development trial, descriptive only. Actual references may diverge after motor HOLD; not a causal effect estimate or complete traversability supervision.'))
        if comparable and item['scene_id']=='BI_B_WALL_06CM'and item['protocol_revision'].endswith('HOLD80'):
            import matplotlib;matplotlib.use('Agg')
            import matplotlib.pyplot as plt
            fig,axs=plt.subplots(4,2,figsize=(12,11),sharex=True)
            for label,s in [('No wall: registered reference prefix',a),('6cm wall: same outer cloth',b)]:
                mask=(s['t']>=-.5)&(s['t']<=5)&np.isin(s['legal']['phase'],['ADVANCE','HOLD'])
                for h in range(2):
                    for k,key,scale,title in((0,'depth',100,'Fixed-tip depth (cm)'),(1,'alpha',1,'Executed reference fraction'),(2,'error',1,'Tracking RMS (rad)'),(3,'effort',1,'Effort proxy norm (Nm)')):
                        axs[k,h].plot(s['t'][mask],s[key][mask,h]*scale,label=label)
                        axs[k,h].set_title(('Left: 'if h==0 else'Right: ')+title);axs[k,h].grid(alpha=.25)
            for ax in axs[0]:ax.legend(fontsize=7)
            for ax in axs[-1]:ax.set_xlabel('Seconds from shared ADVANCE; stop at recorded cutoff, no suffix imputation')
            fig.suptitle('Development matched outer-cloth pair: closest initial state, not outcome-selected',fontsize=11)
            fig.tight_layout();FIG.mkdir(exist_ok=True,parents=True)
            # Keep each new pair separate. A later, failed draw must not replace
            # the named development comparison already cited in the report.
            pair_figure=FIG/('PAIR_'+item['id']+'.png')
            fig.savefig(pair_figure,dpi=150)
            comparisons[-1]['figure_path']=str(pair_figure)
            if item['id']=='ordinary_core_v4_safepair_q06_h80_BI_B_WALL_06CM_d040_probe_s7364':
                fig.savefig(FIG/'PAIRED_WALL6_HOLD80.png',dpi=150)
            plt.close(fig)
    write(REP/'CORE_V4_MATCHED_RESPONSE_WINDOWS.json',dict(utc=queue.now(),comparisons=comparisons,
        preserved_200hz_source=True,wall_truth_is_audit_only=True,no_future_completion_imputed=True))
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axs=plt.subplots(3,2,figsize=(12,10),sharex=True)
    for row in rows:
        if row['id']not in series:continue
        s=series[row['id']];mask=(s['t']>=-.5)&(s['t']<=8)
        for h in range(2):
            for k,key,scale in((0,'depth',100),(1,'error',1),(2,'effort',1)):
                axs[k,h].plot(s['t'][mask],s[key][mask,h]*scale,label=row['id'].replace('ordinary_core_v4_','')[-65:])
    for k,title in enumerate(('Actual depth (cm)','PD tracking RMS (rad)','Effort norm (Nm)')):
        for h,side in enumerate(('Left','Right')):axs[k,h].set_title(side+' '+title);axs[k,h].grid(alpha=.25);axs[k,h].legend(fontsize=6)
    for ax in axs[-1]:ax.set_xlabel('Seconds from shared ADVANCE; suffix actions may differ after motor HOLD')
    fig.tight_layout();FIG.mkdir(exist_ok=True,parents=True);fig.savefig(FIG/'PAIRED_ACTUAL_RESPONSES.png',dpi=150);plt.close(fig)
    print([{k:r.get(k)for k in('id','status','left_max_advance_depth_m','right_max_advance_depth_m','full_return','failure_reason')}for r in rows])

if __name__=='__main__':main()
