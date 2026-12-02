"""Fixed, label-blind native/proprioceptive protocol-quality audit.

World state is used offline only. Plane crossing and node/AABB proximity are
explicitly geometric proxies, never asserted to be an exact cloth contact.
"""
import argparse,json
from datetime import datetime,timezone
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from run_sim5090_v1 import ROOT,read,write,sha
from audit_sim5090_core_gates import chunks
from sim5090_falcon_foundation import ArmKinematics
from lift_curtain.control.falcon_contract import OFFICIAL_POLICY_JOINT_ORDER
from sim5090_falcon_foundation_contact import _finite_json

OUT=ROOT/'outputs/round4070_comprehensive_traversability/sim5090_core_v1'
REP=ROOT/'research/round4070_comprehensive_traversability/sim5090_core_v1'
FIG=REP/'ALIGNMENT_FIGURES_V1'

def angles(q):
    return Rotation.from_quat(np.asarray(q)[...,[1,2,3,0]]).as_euler('xyz')

def audit_one(item,kin,plot=False):
    run=Path(item['run']); row={k:item.get(k,'')for k in('id','scene_id','split','role','matched_family','physical_config_id','acquisition_contract')}
    row.update(status='NOT_RUN',first_contact_evidence='NOT_CERTIFIED: plane crossing and node/AABB proximity are proxies',controller_tuning_eligible=item.get('split','').lower()in('train','development'))
    if item.get('cancelled_before_native'):row['status']='CANCELLED_OR_SUPERSEDED_BEFORE_NATIVE';return row,None
    result=read(run/'ordinary_skill_result.json')if(run/'ordinary_skill_result.json').exists()else{}
    row.update(physical_error=result.get('physical_error'),technical_error=result.get('technical_error'),native_steps=result.get('native_steps'))
    row['execution_acceptance_status']=('PROTECTION_STOP_UNLABELLED'if result.get('physical_error')else'TECHNICAL_STOP_UNLABELLED'if result.get('technical_error')else'PROBE_RETURN_EXECUTED_NOT_A_TRAVERSABILITY_LABEL'if result.get('acceptance',{}).get('full_return')is True else'RETURN_ACCEPTANCE_FAILED_UNLABELLED'if result.get('phase')=='complete'else'NOT_COMPLETED')
    if not(run/'legal_proprio_200hz/index.json').exists():return row,None
    l=chunks(run/'legal_proprio_200hz');n=chunks(run/'proprio_200hz')
    if 'own_pose'not in l:
        cmd=read(run/'ordinary_commands.json')['rows'];st=np.array([r['time_s']for r in cmd]);at=np.maximum(0,np.searchsorted(st,l['time'],side='right')-1)
        l['own_pose']=np.array([cmd[i]['odometry']for i in at])
        row['own_odometry_provenance']='Saved50Hz command odometry, last-known sample; not native world pose'
    else:row['own_odometry_provenance']='Recorded legal200Hz own_pose'
    row['status']='NO_ADVANCE'; row['raw_samples']=len(l['time'])
    if not np.array_equal(l['step'],n['step']):raise ValueError('NATIVE_LEGAL_SAMPLE_MISALIGNMENT:'+item['id'])
    if np.any(np.diff(l['step'])!=1)or not np.allclose(np.diff(l['time']),.005,atol=1e-7):raise ValueError('NOT_CONTIGUOUS_200HZ:'+item['id'])
    ids=np.where(l['phase']=='ADVANCE')[0]
    if not len(ids):return row,None
    start=ids[0];t=l['time'];t0=t[start];root=n['root'][:,0];rot=Rotation.from_quat(root[:,[4,5,6,3]]).as_matrix()
    world=np.einsum('nij,nhj->nhi',rot,l['fk'])+root[:,None,:3]
    config=read(read(run/'run_config.json')['scene_config']);plane=config['scene_config']['geometry'].get('center_x_m',.72)
    depth=world[:,:,0]-plane;vel=np.gradient(world,t,axis=0);yaw=angles(root[:,3:7])[:,2];tyaw=angles(n['torso_quat'][:,0])[:,2]
    ownyaw=np.arctan2(l['own_pose'][:,1,0],l['own_pose'][:,0,0]);qmap=dict(zip(read(run/'legal_proprio_200hz/index.json')['joint_names'],l['q'][start]))
    shoulders=[kin.pose(s+'_shoulder_pitch_link',qmap)[:3,3]for s in('left','right')]
    sw=rot[start]@(shoulders[0]-shoulders[1]);shoulder_yaw=np.arctan2(-sw[0],sw[1])
    protocol=read(item['protocol']);mapfile=run/'core_navigation_map.json';nav=read(mapfile)['map']if mapfile.exists()else None
    normal_yaw=np.arctan2(-nav['normal'][1],-nav['normal'][0])if nav else np.nan
    wrap=lambda a:float(np.arctan2(np.sin(a),np.cos(a)))
    row.update(status='AUDITED',probe_start_s=float(t0),raw_index_sha256=sha(run/'proprio_200hz/index.json'),legal_index_sha256=sha(run/'legal_proprio_200hz/index.json'),protocol_sha256=sha(item['protocol']),
        pelvis_yaw_deg=float(np.degrees(yaw[start])),torso_yaw_deg=float(np.degrees(tyaw[start])),shoulder_line_yaw_deg=float(np.degrees(shoulder_yaw)),
        estimated_heading_error_deg=float(np.degrees(wrap(normal_yaw-ownyaw[start]))),
        left_initial_depth_m=float(depth[start,0]),right_initial_depth_m=float(depth[start,1]),left_minus_right_depth_m=float(depth[start,0]-depth[start,1]),
        local_left_minus_right_x_m=float(l['fk'][start,0,0]-l['fk'][start,1,0]),yaw_rotation_contribution_m=float((world[start,0,0]-world[start,1,0])-(l['fk'][start,0,0]-l['fk'][start,1,0])),
        initial_height_difference_m=float(world[start,0,2]-world[start,1,2]),initial_world_spacing_m=float(np.linalg.norm(world[start,0,:2]-world[start,1,:2])),
        probe_reference_initial_lr_mirror_error_rad=float(np.max(abs(l['upper_ref'][start,:7]-l['upper_ref'][start,7:]*np.array([1,-1,-1,1,-1,1,-1])))),
        pelvis_drift_settle_to_probe_deg=float(np.degrees(wrap(yaw[start]-yaw[max(0,start-400)]))),
        initial_geometry_good_2cm=bool(abs(depth[start,0]-depth[start,1])<=.02),
        actual_first_contact_left_s=None,actual_first_contact_right_s=None)
    topology=config['scene_config'].get('topology',{});fixed=topology.get('local_fixed_vertex_indices')or[];columns=config['scene_config']['geometry'].get('columns',0)
    row.update(topology_semantic_kind=topology.get('semantic_kind',topology.get('kind')),authored_fixed_indices_json=json.dumps(fixed),explicit_top_row_fixed_vertices=sum(v<columns for v in fixed),local_surface_gap_scope='Offline nearest recorded pre-ADVANCE cloth-node patch within +/-10cm in Y/Z; median-X gap is not exact contact separation.')
    if(run/'cloth_states.npz').exists():
        row['cloth_states_sha256']=sha(run/'cloth_states.npz')
        with np.load(run/'cloth_states.npz',allow_pickle=False)as cloth:
            before=max(0,int(np.searchsorted(cloth['time'],t0,side='right')-1));points=cloth['positions'][before]
            row['initial_local_cloth_geometry_sample_s']=float(cloth['time'][before])
            row['initial_actual_cloth_min_z_m']=float(points[:,2].min());row['initial_actual_cloth_max_z_m']=float(points[:,2].max())
            for h,s in enumerate(('left','right')):
                nearby=(abs(points[:,1]-world[start,h,1])<=.10)&(abs(points[:,2]-world[start,h,2])<=.10)
                row[s+'_initial_local_cloth_patch_nodes']=int(nearby.sum())
                row[s+'_initial_local_surface_median_x_gap_m']=float(np.median(points[nearby,0])-world[start,h,0])if nearby.any()else None
    if protocol.get('core_empty_virtual_plane'):
        virtual_yaw=float(yaw[0]);direction=np.array([np.cos(virtual_yaw),np.sin(virtual_yaw),0.])
        row.update(empty_control_reference='Instructed virtual plane in initial robot heading frame; no physical cloth/contact',virtual_plane_native_world_yaw_deg=float(np.degrees(virtual_yaw)),virtual_plane_projected_lr_difference_m=float((world[start,0]-world[start,1])@direction),virtual_plane_relative_pelvis_yaw_deg=float(np.degrees(wrap(yaw[start]-virtual_yaw))))
    guard=chunks(run/'cloth_guard_200hz')if(run/'cloth_guard_200hz/index.json').exists()else None
    crossings=[]
    for h,s in enumerate(('left','right')):
        cross=ids[depth[ids,h]>=0];cross=float(t[cross[0]])if len(cross)else None;crossings.append(cross)
        close=None
        if guard is not None:
            k=(guard['time_s']>=t0)&(guard[f'hand_{s}_node_aabb_gap_m']<=.005)
            if k.any():close=float(guard['time_s'][np.where(k)[0][0]])
        # Same fixed common free-space window: up to earliest 5mm proximity,
        # plane crossing or 2 seconds; never infer contact solely from this.
        row[s+'_plane_crossing_proxy_s']=cross;row[s+'_node_aabb_5mm_proxy_s']=close
        row[s+'_max_advance_depth_m']=float(depth[ids,h].max())
        if cross is not None:row[s+'_progress_after_plane_crossing_m']=float(depth[ids,h].max())
    ends=[t0+2.]+[v for h in('left','right')for v in(row[h+'_plane_crossing_proxy_s'],row[h+'_node_aabb_5mm_proxy_s'])if v is not None]
    end=min(ends);free=ids[(t[ids]>=t0+.2)&(t[ids]<=end)]
    row['common_free_space_window_s']=float(max(0,end-t0))
    for h,s in enumerate(('left','right')):
        row[s+'_free_space_mean_x_mps']=float(vel[free,h,0].mean())if len(free)>10 else None
        row[s+'_progress_in_common_geometric_free_window_m']=float(world[free[-1],h,0]-world[start,h,0])if len(free)>10 else None
    speeds=[row[s+'_free_space_mean_x_mps']for s in('left','right')]
    row['free_space_speed_relative_difference']=float(abs(speeds[0]-speeds[1])/max(abs(sum(speeds)/2),.005))if all(v is not None for v in speeds)else None
    result=read(run/'ordinary_skill_result.json')if(run/'ordinary_skill_result.json').exists()else{}
    row['physical_error']=result.get('physical_error');row['probe_complete']=read(run/'core_trial_result.json').get('probe_complete')if(run/'core_trial_result.json').exists()else False
    # Native hand transform vs encoder-derived fixed vertices, independent of
    # any AABB extremum. This also checks the left/right video identity.
    if(run/'native_states.npz').exists():
        row['native_states_sha256']=sha(run/'native_states.npz')
        names=read(run/'native_contract.json')['body_names']
        with np.load(run/'native_states.npz',allow_pickle=False)as z:
            k=int(np.argmin(abs(z['time']-t0)));ni=int(np.argmin(abs(t-z['time'][k])));tips=[]
            for h,s in enumerate(('left','right')):
                b=z['body'][k,0,names.index(s+'_rubber_hand')];r=Rotation.from_quat(b[[4,5,6,3]]).as_matrix();tips.append(b[:3]+r@np.array(protocol['fixed_tip_offsets_m'][h]))
            row['encoder_native_tip_residual_max_m']=float(np.linalg.norm(np.array(tips)-world[ni],axis=1).max())
    # Reference curves evaluated with the same measured waist q and native root;
    # this is offline audit only, never fed to controller/model.
    if plot:
        import matplotlib;matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig,axs=plt.subplots(3,2,figsize=(13,10));keep=(t>=t0-2)&(t<=t0+14);ii=np.where(keep)[0][::10];refs=[];joints=read(run/'legal_proprio_200hz/index.json')['joint_names']
        for i in ii:
            qm=dict(zip(joints,l['q'][i]));qm.update(zip(OFFICIAL_POLICY_JOINT_ORDER[15:],l['upper_ref'][i]));points=[]
            for h,s in enumerate(('left','right')):
                tr=kin.pose(s+'_rubber_hand',qm);points.append(rot[i]@(tr[:3,3]+tr[:3,:3]@np.array(protocol['fixed_tip_offsets_m'][h]))+root[i,:3])
            refs.append(points)
        refs=np.array(refs)
        for h,s,c in((0,'left','tab:blue'),(1,'right','tab:orange')):
            axs[0,0].plot(t[keep]-t0,depth[keep,h]*100,label=s,color=c);axs[0,0].plot(t[ii]-t0,(refs[:,h,0]-plane)*100,'--',color=c,alpha=.65)
            axs[0,1].plot(t[keep]-t0,vel[keep,h,0],label=s,color=c)
            ix=[j for j,name in enumerate(joints)if name.startswith(s+'_')and any(v in name for v in('shoulder','elbow','wrist'))]
            axs[1,0].plot(t[keep]-t0,np.sqrt(np.mean((l['q_cmd'][keep][:,ix]-l['q'][keep][:,ix])**2,axis=1)),label=s,color=c)
            axs[1,1].plot(t[keep]-t0,np.linalg.norm(l['effort'][keep][:,ix],axis=1),label=s,color=c)
        axs[2,0].plot(t[keep]-t0,np.degrees(yaw[keep]),label='pelvis');axs[2,0].plot(t[keep]-t0,np.degrees(tyaw[keep]),label='torso');axs[2,1].plot(t[keep]-t0,(depth[keep,0]-depth[keep,1])*100,label='L-R depth')
        for a,title in zip(axs.flat,('Actual depth / dashed reference (cm)','Fixed-tip world velocity (m/s)','PD target error RMS (rad)','Arm effort norm (Nm)','Yaw relative true initial plane (deg)','Initial/ongoing fore-aft difference (cm)')):
            a.set_title(title);a.set_xlabel('Seconds from ADVANCE');a.legend();a.grid(alpha=.2);a.axvline(0,color='k',lw=.6)
        fig.suptitle(item['id'],fontsize=8);fig.tight_layout();FIG.mkdir(parents=True,exist_ok=True);fig.savefig(FIG/(item['id']+'.png'),dpi=130);plt.close(fig)
    # 10Hz audit trace can be overlaid on original native-state replay.
    use=np.arange(0,len(t),20)
    if(run/'native_states.npz').exists():
        with np.load(run/'native_states.npz',allow_pickle=False)as z:frame_times=z['time'].copy()
        right=np.clip(np.searchsorted(t,frame_times),0,len(t)-1);left=np.maximum(0,right-1)
        use=np.where(abs(t[left]-frame_times)<abs(t[right]-frame_times),left,right)
        if np.max(abs(t[use]-frame_times))>1e-7:raise ValueError('VIDEO_NATIVE_AND_200HZ_TIME_MISMATCH')
    trace=dict(schema='CORE_NATIVE_TIME_ALIGNED_AUDIT_TRACE_V2',time_s=t[use].tolist(),depth_m=depth[use].tolist(),velocity_mps=vel[use].tolist(),yaw_deg=np.degrees(yaw[use]).tolist(),initial_lr_difference_m=row['left_minus_right_depth_m'],phase=l['phase'][use].tolist(),first_contact_status=row['first_contact_evidence'])
    return row,trace

def main():
    p=argparse.ArgumentParser();p.add_argument('--only');a=p.parse_args()
    bank=read(OUT.parent/'sim5090_skills_v1/foundation_reference_bank_v2.json');kin=ArmKinematics(bank['urdf']);catalog=read(OUT/'job_catalog_v1.json')['jobs'];rows=[]
    if len({i['id']for i in catalog})!=len(catalog):raise ValueError('DUPLICATE_CATALOG_TRIAL_ID')
    checkpoint=read(OUT.parent/'sim5090_skills_v1/ORDINARY_SKILLS_CHECKPOINT.json')
    running_id=checkpoint.get('current_job')
    cohort=read(OUT/'cohort_v1.json');labels={run:e.get('labels',{})for e in cohort['episodes']+cohort.get('partial',[])for run in e.get('source_runs',[])};plots={'BI_B_WALL_06CM','BI_B_WALL_NOWALL','BI_C_LEFT_BOTTOM_CORNER','BI_C_RIGHT_BOTTOM_CORNER'}
    for item in catalog:
        if a.only and a.only not in item['id']:continue
        try:
            if item['id']==running_id:
                row={k:item.get(k,'')for k in('id','scene_id','split','role','matched_family')};row['status']='RUNNING_EXCLUDED_UNTIL_BOUNDARY';trace=None
            else:
                row,trace=audit_one(item,kin,plot=item['scene_id']in plots and ('recovery_matched_train' in item['id']or 'align_v3' in item['id']))
        except Exception as e:row={k:item.get(k,'')for k in('id','scene_id','split','role','matched_family')};row.update(status='AUDIT_ERROR',error=repr(e));trace=None
        label=labels.get(item['id'],{})
        row['existing_side_labels']=json.dumps(label,sort_keys=True)
        row['existing_label_group']='P'if 1 in label.values()else'B'if label.get('left')==0 and label.get('right')==0 else'U_OR_UNLABELLED'
        row['existing_positive_candidate']='both'if label.get('left')==1 and label.get('right')==1 else'left'if label.get('left')==1 else'right'if label.get('right')==1 else'none'
        rows.append(row)
        if trace:write(OUT/'alignment_audit_traces'/f"{item['id']}.json",trace)
    good=[r for r in rows if r['status']=='AUDITED'];groups={}
    for key in('acquisition_contract','split','scene_id','role','existing_label_group','existing_positive_candidate'):
        groups[key]={}
        for value in sorted({str(r.get(key))for r in good}):
            rr=[r for r in good if str(r.get(key))==value];ds=np.array([r['left_minus_right_depth_m']for r in rr]);groups[key][value]=dict(n=len(rr),median_lr_cm=float(np.median(ds)*100),right_ahead_gt2cm=int((ds<-.02).sum()),left_ahead_gt2cm=int((ds>.02).sum()),median_abs_yaw_deg=float(np.median([abs(r['pelvis_yaw_deg'])for r in rr])))
    result=dict(schema='CORE_ALIGNMENT_OFFLINE_AUDIT_V1',utc=datetime.now(timezone.utc).isoformat(),catalog_sha256=sha(OUT/'job_catalog_v1.json'),running_id_excluded=running_id,quality_metrics_fixed_before_control_repair=True,held_out_geometry_audit_only_not_tuning=True,world_truth_scope='offline audit and safety only',actual_contact_times_not_inferred_from_plane_crossing=True,rows=rows,groups=groups)
    target=REP/('ALIGNMENT_AUDIT_V1.json'if not a.only else'ALIGNMENT_AUDIT_SUBSET.json');write(target,_finite_json(result))
    columns=list(dict.fromkeys(k for r in rows for k in r));write(OUT/'alignment_audit_csv_source.json',_finite_json(dict(columns=columns,rows=rows)))
    print(json.dumps(dict(rows=len(rows),audited=len(good),errors=[r for r in rows if r['status']=='AUDIT_ERROR'],groups=groups),ensure_ascii=False))

if __name__=='__main__':main()
